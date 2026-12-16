/*
 * 4 bit product quantization (pq4) with k=16 centroids per subspace and
 * transposed 16 vector fastscan block layout for i8x16_swizzle parallel luts
 */

pub const PQ4_K: usize = 16;

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[derive(Clone)]
pub struct Pq4Codebook {
    pub dims: usize,
    pub subdim: usize,
    pub num_subspaces: usize, // always even so 2 subspaces pack into 1 byte
    pub pair_count: usize,
    pub centroids: Vec<f32>, // [num_subspaces * 16 * subdim]
}

pub struct Pq4QueryLut {
    pub lut_u8: Vec<u8>, // [num_subspaces * 16] == [pair_count * 32]
    pub bias: f32,
    pub scale: f32,
}

impl Pq4QueryLut {
    #[inline]
    pub fn decode_score(&self, sum_u32: u32) -> f32 {
        self.bias + (sum_u32 as f32) * self.scale
    }
}

/**
 * transposed 16 vector block arena for fastscan
 * block b covers vectors 16*b .. 16*b + 16,
 * within block b, byte p * 16 + lane stores (code(2p+1) << 4) | code(2p)
 */
#[derive(Clone, Default)]
pub struct Pq4BlockArena {
    pub pair_count: usize,
    pub count: usize,
    pub blocks: Vec<u8>,
}

impl Pq4BlockArena {
    pub fn new(pair_count: usize) -> Self {
        Self {
            pair_count,
            count: 0,
            blocks: Vec::new(),
        }
    }

    pub fn reserve(&mut self, additional: usize) {
        let total_blocks = self.count.saturating_add(additional).div_ceil(16);
        let needed = total_blocks
            .saturating_mul(self.pair_count)
            .saturating_mul(16);
        if needed > self.blocks.len() {
            self.blocks.reserve(needed - self.blocks.len());
        }
    }

    #[inline]
    pub fn push_codes(&mut self, packed_pairs: &[u8]) {
        debug_assert_eq!(packed_pairs.len(), self.pair_count);
        let block_idx = self.count >> 4;
        let lane = self.count & 15;
        let block_stride = self.pair_count * 16;
        if lane == 0 {
            self.blocks.resize((block_idx + 1) * block_stride, 0);
        }
        let base = block_idx * block_stride;
        for (p, &byte) in packed_pairs.iter().enumerate() {
            self.blocks[base + p * 16 + lane] = byte;
        }
        self.count += 1;
    }

    #[inline]
    pub fn extract_codes(&self, pos: usize, out: &mut [u8]) {
        debug_assert!(pos < self.count);
        debug_assert_eq!(out.len(), self.pair_count);
        let block_idx = pos >> 4;
        let lane = pos & 15;
        let base = block_idx * self.pair_count * 16;
        for p in 0..self.pair_count {
            out[p] = self.blocks[base + p * 16 + lane];
        }
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.count.div_ceil(16)
    }

    #[inline]
    pub fn block_slice(&self, block_idx: usize) -> &[u8] {
        let stride = self.pair_count * 16;
        let start = block_idx * stride;
        &self.blocks[start..start + stride]
    }

    pub fn clear(&mut self) {
        self.count = 0;
        self.blocks.clear();
        self.blocks.shrink_to_fit();
    }

    pub fn memory_bytes(&self) -> usize {
        self.blocks.len()
    }
}

impl Pq4Codebook {
    pub fn compute_layout(dims: usize, subdim: usize) -> (usize, usize) {
        let sd = subdim.max(1);
        let mut m = dims.div_ceil(sd);
        if m < 2 {
            m = 2;
        }
        if m % 2 != 0 {
            m += 1;
        }
        (sd, m)
    }

    /**
     * deterministic strided sample of at most max(max_samples, 16) row indices out of
     * total (all rows, in order, when total is small enough); these are exactly the rows
     * train will look at, so preprocessing only them and passing them back to
     * train yields the identical codebook
     */
    pub fn sample_indices(total: usize, max_samples: usize) -> Vec<usize> {
        let sample_n = total.min(max_samples.max(PQ4_K));
        if sample_n == total {
            return (0..total).collect();
        }
        let step = (total as f64) / (sample_n as f64);
        (0..sample_n)
            .map(|i| (((i as f64) * step) as usize).min(total - 1))
            .collect()
    }

    /// trains k=16 kmeans++ codebooks independently for each subspace on a
    /// deterministic subsample of rotated vectors
    pub fn train(
        rotated_flat: &[f32],
        dims: usize,
        subdim: usize,
        max_samples: usize,
        iters: usize,
        seed: u64,
    ) -> Result<Self, &'static str> {
        if dims == 0 || rotated_flat.is_empty() || rotated_flat.len() % dims != 0 {
            return Err("invalid training buffer for PQ4");
        }
        let total_vecs = rotated_flat.len() / dims;
        let (sd, num_subspaces) = Self::compute_layout(dims, subdim);
        let pair_count = num_subspaces / 2;

        let sample_idx = Self::sample_indices(total_vecs, max_samples);
        let sample_n = sample_idx.len();
        let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
        if rng == 0 {
            rng = 1;
        }

        let mut centroids = vec![0.0f32; num_subspaces * PQ4_K * sd];
        let mut sub_vecs = vec![0.0f32; sample_n * sd];
        let mut min_dist = vec![0.0f32; sample_n];
        let mut sums = vec![0.0f32; PQ4_K * sd];
        let mut counts = vec![0u32; PQ4_K];

        for m in 0..num_subspaces {
            let d_start = m * sd;
            let d_len = dims.saturating_sub(d_start).min(sd);

            // extract subspace samples (zero padded if trailing subspace exceeds dims)
            sub_vecs.fill(0.0);
            if d_len > 0 {
                for (si, &vi) in sample_idx.iter().enumerate() {
                    let src = &rotated_flat[vi * dims + d_start..vi * dims + d_start + d_len];
                    sub_vecs[si * sd..si * sd + d_len].copy_from_slice(src);
                }
            }

            let c_base = m * PQ4_K * sd;
            let cb = &mut centroids[c_base..c_base + PQ4_K * sd];

            // kmeans++ initialization
            let first = (xorshift64(&mut rng) as usize) % sample_n;
            cb[0..sd].copy_from_slice(&sub_vecs[first * sd..(first + 1) * sd]);
            for si in 0..sample_n {
                min_dist[si] = sq_l2(&sub_vecs[si * sd..(si + 1) * sd], &cb[0..sd]);
            }

            for k in 1..PQ4_K {
                let total_d: f32 = min_dist.iter().sum();
                let chosen = if total_d <= 1e-12 {
                    (xorshift64(&mut rng) as usize) % sample_n
                } else {
                    let r = ((xorshift64(&mut rng) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                    let target = (r as f32) * total_d;
                    let mut acc = 0.0f32;
                    let mut pick = sample_n - 1;
                    for si in 0..sample_n {
                        acc += min_dist[si];
                        if acc >= target {
                            pick = si;
                            break;
                        }
                    }
                    pick
                };
                cb[k * sd..(k + 1) * sd].copy_from_slice(&sub_vecs[chosen * sd..(chosen + 1) * sd]);
                for si in 0..sample_n {
                    let d = sq_l2(&sub_vecs[si * sd..(si + 1) * sd], &cb[k * sd..(k + 1) * sd]);
                    if d < min_dist[si] {
                        min_dist[si] = d;
                    }
                }
            }

            // lloyd iterations
            for _ in 0..iters.max(1) {
                sums.fill(0.0);
                counts.fill(0);

                for si in 0..sample_n {
                    let sv = &sub_vecs[si * sd..(si + 1) * sd];
                    let mut best_k = 0usize;
                    let mut best_d = f32::INFINITY;
                    for k in 0..PQ4_K {
                        let d = sq_l2(sv, &cb[k * sd..(k + 1) * sd]);
                        if d < best_d {
                            best_d = d;
                            best_k = k;
                        }
                    }
                    counts[best_k] += 1;
                    let s_off = best_k * sd;
                    for j in 0..sd {
                        sums[s_off + j] += sv[j];
                    }
                }

                for k in 0..PQ4_K {
                    if counts[k] > 0 {
                        let inv = 1.0 / (counts[k] as f32);
                        for j in 0..sd {
                            cb[k * sd + j] = sums[k * sd + j] * inv;
                        }
                    } else {
                        // reseed empty cluster deterministically
                        let pick = (xorshift64(&mut rng) as usize) % sample_n;
                        cb[k * sd..(k + 1) * sd]
                            .copy_from_slice(&sub_vecs[pick * sd..(pick + 1) * sd]);
                    }
                }
            }
        }

        Ok(Self {
            dims,
            subdim: sd,
            num_subspaces,
            pair_count,
            centroids,
        })
    }

    /// encodes one rotated vector into pair_count packed nibble bytes
    pub fn encode_into(&self, rot_vec: &[f32], out_pairs: &mut [u8]) {
        debug_assert_eq!(rot_vec.len(), self.dims);
        debug_assert_eq!(out_pairs.len(), self.pair_count);

        let sd = self.subdim;
        for p in 0..self.pair_count {
            let c_lo = self.nearest_code(2 * p, rot_vec, sd);
            let c_hi = self.nearest_code(2 * p + 1, rot_vec, sd);
            out_pairs[p] = (c_hi << 4) | c_lo;
        }
    }

    #[inline]
    fn nearest_code(&self, m: usize, rot_vec: &[f32], sd: usize) -> u8 {
        let d_start = m * sd;
        let d_len = self.dims.saturating_sub(d_start).min(sd);
        let c_base = m * PQ4_K * sd;
        let mut best_k = 0u8;
        let mut best_d = f32::INFINITY;

        for k in 0..PQ4_K {
            let c_off = c_base + k * sd;
            let mut dist = 0.0f32;
            for j in 0..d_len {
                let diff = rot_vec[d_start + j] - self.centroids[c_off + j];
                dist += diff * diff;
            }
            for j in d_len..sd {
                let c = self.centroids[c_off + j];
                dist += c * c;
            }
            if dist < best_d {
                best_d = dist;
                best_k = k as u8;
            }
        }
        best_k
    }

    /// reconstructs an approximate rotated vector from its packed nibble codes
    pub fn reconstruct_into(&self, packed_pairs: &[u8], out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.dims);
        let sd = self.subdim;
        for p in 0..self.pair_count {
            let byte = packed_pairs[p];
            let codes = [
                (2 * p, (byte & 0x0F) as usize),
                (2 * p + 1, (byte >> 4) as usize),
            ];
            for (m, k) in codes {
                let d_start = m * sd;
                let d_len = self.dims.saturating_sub(d_start).min(sd);
                if d_len > 0 {
                    let c_off = (m * PQ4_K + k) * sd;
                    out[d_start..d_start + d_len]
                        .copy_from_slice(&self.centroids[c_off..c_off + d_len]);
                }
            }
        }
    }

    /// builds the quantized u8 16 entry lut per subspace for fastscan scoring
    pub fn build_query_lut(&self, rot_query: &[f32]) -> Pq4QueryLut {
        let sd = self.subdim;
        let mut raw = vec![0.0f32; self.num_subspaces * PQ4_K];
        let mut mins = vec![0.0f32; self.num_subspaces];
        let mut max_span = 0.0f32;

        for m in 0..self.num_subspaces {
            let d_start = m * sd;
            let d_len = self.dims.saturating_sub(d_start).min(sd);
            let c_base = m * PQ4_K * sd;
            let r_base = m * PQ4_K;

            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;

            for k in 0..PQ4_K {
                let c_off = c_base + k * sd;
                let mut dot = 0.0f32;
                for j in 0..d_len {
                    dot += rot_query[d_start + j] * self.centroids[c_off + j];
                }
                raw[r_base + k] = dot;
                if dot < min_v {
                    min_v = dot;
                }
                if dot > max_v {
                    max_v = dot;
                }
            }

            mins[m] = min_v;
            let span = max_v - min_v;
            if span > max_span {
                max_span = span;
            }
        }

        let scale = if max_span > 1e-12 {
            max_span / 255.0
        } else {
            1.0
        };
        let inv_scale = 1.0 / scale;
        let mut bias = 0.0f32;
        let mut lut_u8 = vec![0u8; self.num_subspaces * PQ4_K];

        for m in 0..self.num_subspaces {
            let min_v = mins[m];
            bias += min_v;
            let base = m * PQ4_K;
            for k in 0..PQ4_K {
                let q = ((raw[base + k] - min_v) * inv_scale)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                lut_u8[base + k] = q;
            }
        }

        Pq4QueryLut {
            lut_u8,
            bias,
            scale,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.centroids.len() * 4
    }
}

#[inline]
fn sq_l2(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        s += d * d;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::pq4_fastscan_block16;

    #[test]
    fn pq4_fastscan_matches_exact_dot_ordering() {
        let dims = 64;
        let n = 64usize;
        let mut state = 12345u64;
        let mut flat = vec![0.0f32; n * dims];
        for i in 0..n {
            let mut norm_sq = 0.0f32;
            for d in 0..dims {
                let v = ((xorshift64(&mut state) as f32) / (u64::MAX as f32)) * 2.0 - 1.0;
                flat[i * dims + d] = v;
                norm_sq += v * v;
            }
            let inv = norm_sq.sqrt().recip();
            for d in 0..dims {
                flat[i * dims + d] *= inv;
            }
        }

        let cb = Pq4Codebook::train(&flat, dims, 4, 64, 8, 7).unwrap();
        let mut arena = Pq4BlockArena::new(cb.pair_count);
        let mut packed = vec![0u8; cb.pair_count];
        for i in 0..n {
            cb.encode_into(&flat[i * dims..(i + 1) * dims], &mut packed);
            arena.push_codes(&packed);
        }

        let q = &flat[7 * dims..8 * dims];
        let lut = cb.build_query_lut(q);
        let mut scores = [0u32; 16];
        pq4_fastscan_block16(
            arena.block_slice(0),
            &lut.lut_u8,
            cb.pair_count,
            &mut scores,
        );

        // lane 7 is the exact query vector and has the top score in block 0
        let best_lane = (0..16).max_by_key(|&l| scores[l]).unwrap();
        assert_eq!(best_lane, 7);
        assert!(lut.decode_score(scores[7]) > 0.75);
    }
}
