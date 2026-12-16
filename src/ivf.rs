/*
 * sqrt(n) inverted file (ivf) decomposition stored in flat compressed sparse row
 * (csr) arrays with zero pointer chasing, optional cluster aligned pq4 fastscan
 * blocks, and mo style primary cluster query sorting for cache locality
 */
use crate::distance::dot_f32;
use crate::quantise::normalize_into;

/// max training points per cluster for spherical kmeans (subsampled, strided)
const TRAIN_PER_CLUSTER: usize = 32;
/// hard cap on kmeans training points (bounds build time and peak memory)
const MAX_TRAIN: usize = 2048;
/// max lloyd iterations; stops earlier once no training point changes cluster
const MAX_LLOYD_ITERS: usize = 5;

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
pub struct IvfCsrIndex {
    pub num_clusters: usize,
    pub dims: usize,
    pub indexed_slots: usize,
    pub centroids: Vec<f32>,   // [num_clusters * dims], unit normalized
    pub offsets: Vec<u32>,     // [num_clusters + 1] csr row pointers
    pub slots: Vec<u32>,       // flat slot ids grouped by cluster
    pub pq4_pair_count: usize, // 0 if pq4 is disabled
    pub cluster_block_offsets: Vec<u32>, // [num_clusters + 1] in 16 vec block units
    pub pq4_blocks: Vec<u8>,   // cluster contiguous fastscan blocks
}

impl IvfCsrIndex {
    /**
     * builds an ivf csr index over live_slots
     *
     * reconstruct(i, out) writes the unit normalized rotated vector for live_slots[i]
     * into out (length dims); only the kmeans training sample is materialized at
     * once, the final assignment streams vectors through one reused buffer, so peak
     * memory is O(train_n * dims) rather than O(n * dims)
     *
     * if pq4_codes is Some((flat_codes, pair_count)), packs cluster aligned
     * 16 vector fastscan blocks in csr order
     */
    pub fn build<F: FnMut(usize, &mut [f32])>(
        dims: usize,
        requested_clusters: usize,
        live_slots: &[u32],
        mut reconstruct: F,
        indexed_slots: usize,
        pq4_codes: Option<(&[u8], usize)>,
        seed: u64,
    ) -> Result<Self, &'static str> {
        let n = live_slots.len();
        if dims == 0 || n == 0 || n.checked_mul(dims).is_none() {
            return Err("cannot build IVF on empty or malformed index");
        }
        if let Some((flat_codes, pair_count)) = pq4_codes {
            if n.checked_mul(pair_count) != Some(flat_codes.len()) {
                return Err("malformed PQ4 code buffer for IVF");
            }
        }

        let auto_k = (n as f32).sqrt().round().clamp(4.0, 256.0) as usize;
        let k = if requested_clusters == 0 {
            auto_k
        } else {
            requested_clusters
        }
        .clamp(1, n);

        let mut rng = seed ^ 0xDEAD_BEEF_CAFE_BABEu64;
        if rng == 0 {
            rng = 1;
        }

        // subsample training points for spherical kmeans
        let train_n = n.min(k.saturating_mul(TRAIN_PER_CLUSTER).min(MAX_TRAIN));
        let mut train_idx = Vec::with_capacity(train_n);
        if train_n == n {
            for i in 0..n {
                train_idx.push(i);
            }
        } else {
            let step = (n as f64) / (train_n as f64);
            for i in 0..train_n {
                train_idx.push((((i as f64) * step) as usize).min(n - 1));
            }
        }

        // materialize only the training sample (row ti = vector train_idx[ti])
        let mut train = vec![0.0f32; train_n * dims];
        for (ti, &vi) in train_idx.iter().enumerate() {
            reconstruct(vi, &mut train[ti * dims..(ti + 1) * dims]);
        }
        let row = |ti: usize| &train[ti * dims..(ti + 1) * dims];

        // spherical kmeans++ init (distance = 1 - dot)
        let mut centroids = vec![0.0f32; k * dims];
        let first = (xorshift64(&mut rng) as usize) % train_n;
        centroids[0..dims].copy_from_slice(row(first));

        let mut min_dist = vec![0.0f32; train_n];
        for ti in 0..train_n {
            let dot = dot_f32(row(ti), &centroids[0..dims]);
            min_dist[ti] = (1.0 - dot).max(0.0);
        }

        for c in 1..k {
            let total: f32 = min_dist.iter().sum();
            let pick_ti = if total <= 1e-12 {
                (xorshift64(&mut rng) as usize) % train_n
            } else {
                let r = ((xorshift64(&mut rng) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let target = (r as f32) * total;
                let mut acc = 0.0f32;
                let mut pick = train_n - 1;
                for ti in 0..train_n {
                    acc += min_dist[ti];
                    if acc >= target {
                        pick = ti;
                        break;
                    }
                }
                pick
            };
            centroids[c * dims..(c + 1) * dims].copy_from_slice(row(pick_ti));

            for ti in 0..train_n {
                let dot = dot_f32(row(ti), &centroids[c * dims..(c + 1) * dims]);
                let d = (1.0 - dot).max(0.0);
                if d < min_dist[ti] {
                    min_dist[ti] = d;
                }
            }
        }

        // spherical lloyd iterations
        let mut sums = vec![0.0f32; k * dims];
        let mut counts = vec![0u32; k];
        let mut norm_buf = vec![0.0f32; dims];
        let mut train_assign = vec![u32::MAX; train_n];

        for _ in 0..MAX_LLOYD_ITERS {
            sums.fill(0.0);
            counts.fill(0);
            let mut changed = 0usize;

            for ti in 0..train_n {
                let v = row(ti);
                let mut best_c = 0usize;
                let mut best_dot = f32::NEG_INFINITY;
                for c in 0..k {
                    let dot = dot_f32(v, &centroids[c * dims..(c + 1) * dims]);
                    if dot > best_dot {
                        best_dot = dot;
                        best_c = c;
                    }
                }
                if train_assign[ti] != best_c as u32 {
                    train_assign[ti] = best_c as u32;
                    changed += 1;
                }
                counts[best_c] += 1;
                let s_off = best_c * dims;
                for d in 0..dims {
                    sums[s_off + d] += v[d];
                }
            }

            // converged; assignments are stable, so centroids (their normalized means
            // from the previous update) would not move
            if changed == 0 {
                break;
            }

            for c in 0..k {
                if counts[c] > 0 {
                    let slice = &sums[c * dims..(c + 1) * dims];
                    if normalize_into(slice, &mut norm_buf) {
                        centroids[c * dims..(c + 1) * dims].copy_from_slice(&norm_buf);
                    }
                } else {
                    let ti = (xorshift64(&mut rng) as usize) % train_n;
                    centroids[c * dims..(c + 1) * dims].copy_from_slice(row(ti));
                }
            }
        }

        // assign all live vectors to nearest centroid & build csr in 2 linear passes
        drop(train);
        let mut assignments = vec![0u32; n];
        let mut cluster_sizes = vec![0u32; k];
        let mut v = vec![0.0f32; dims];

        for i in 0..n {
            reconstruct(i, &mut v);
            let v = &v[..];
            let mut best_c = 0usize;
            let mut best_dot = f32::NEG_INFINITY;
            for c in 0..k {
                let dot = dot_f32(v, &centroids[c * dims..(c + 1) * dims]);
                if dot > best_dot {
                    best_dot = dot;
                    best_c = c;
                }
            }
            assignments[i] = best_c as u32;
            cluster_sizes[best_c] += 1;
        }

        let mut offsets = vec![0u32; k + 1];
        for c in 0..k {
            offsets[c + 1] = offsets[c] + cluster_sizes[c];
        }

        let mut slots = vec![0u32; n];
        let mut cursor = offsets[0..k].to_vec();
        let mut pos_to_live_idx = if pq4_codes.is_some() {
            vec![0u32; n]
        } else {
            Vec::new()
        };

        for i in 0..n {
            let c = assignments[i] as usize;
            let dst = cursor[c] as usize;
            slots[dst] = live_slots[i];
            if !pos_to_live_idx.is_empty() {
                pos_to_live_idx[dst] = i as u32;
            }
            cursor[c] += 1;
        }

        // optional cluster aligned 16 vector fastscan blocks
        let (pq4_pair_count, cluster_block_offsets, pq4_blocks) = match pq4_codes {
            None => (0, Vec::new(), Vec::new()),
            Some((flat_codes, pair_count)) => {
                let mut blk_offsets = vec![0u32; k + 1];
                for c in 0..k {
                    let len = (offsets[c + 1] - offsets[c]) as usize;
                    blk_offsets[c + 1] = blk_offsets[c] + len.div_ceil(16) as u32;
                }
                let total_blocks = blk_offsets[k] as usize;
                let block_stride = pair_count * 16;
                let mut blocks = vec![0u8; total_blocks * block_stride];

                for c in 0..k {
                    let start = offsets[c] as usize;
                    let end = offsets[c + 1] as usize;
                    let base_blk = blk_offsets[c] as usize;
                    for (local_i, csr_pos) in (start..end).enumerate() {
                        let live_i = pos_to_live_idx[csr_pos] as usize;
                        let code = &flat_codes[live_i * pair_count..(live_i + 1) * pair_count];
                        let blk = base_blk + (local_i >> 4);
                        let lane = local_i & 15;
                        let b_off = blk * block_stride;
                        for p in 0..pair_count {
                            blocks[b_off + p * 16 + lane] = code[p];
                        }
                    }
                }
                (pair_count, blk_offsets, blocks)
            }
        };

        Ok(Self {
            num_clusters: k,
            dims,
            indexed_slots,
            centroids,
            offsets,
            slots,
            pq4_pair_count,
            cluster_block_offsets,
            pq4_blocks,
        })
    }

    /// returns the single closest cluster id for a rotated query (for mo style batch sorting)
    #[inline]
    pub fn primary_cluster(&self, rot_query: &[f32]) -> usize {
        let mut best_c = 0usize;
        let mut best_dot = f32::NEG_INFINITY;
        for c in 0..self.num_clusters {
            let d = dot_f32(
                rot_query,
                &self.centroids[c * self.dims..(c + 1) * self.dims],
            );
            if d > best_dot {
                best_dot = d;
                best_c = c;
            }
        }
        best_c
    }

    /// finds the top nprobe clusters for rot_query (ordered by descending dot product)
    pub fn probe_clusters(&self, rot_query: &[f32], nprobe: usize, out: &mut Vec<(f32, usize)>) {
        out.clear();
        if self.num_clusters == 0 {
            return;
        }
        let p = nprobe.clamp(1, self.num_clusters);
        out.reserve(p);

        for c in 0..self.num_clusters {
            let d = dot_f32(
                rot_query,
                &self.centroids[c * self.dims..(c + 1) * self.dims],
            );
            if out.len() == p && d.total_cmp(&out[p - 1].0).is_le() {
                continue;
            }
            let pos = out.partition_point(|x| x.0.total_cmp(&d).is_gt());
            if out.len() == p {
                out.pop();
            }
            out.insert(pos, (d, c));
        }
    }

    /// extracts a single slot's pq4 code from a cluster block
    #[inline]
    pub fn extract_pq4_code(&self, cluster: usize, local_i: usize, out: &mut [u8]) {
        let blk = (self.cluster_block_offsets[cluster] as usize) + (local_i >> 4);
        let lane = local_i & 15;
        let base = blk * self.pq4_pair_count * 16;
        for p in 0..self.pq4_pair_count {
            out[p] = self.pq4_blocks[base + p * 16 + lane];
        }
    }

    /// remaps csr slots and repacks cluster pq4 blocks after IndexCore::compact()
    /// without rerunning kmeans
    pub fn remap_after_compact(&mut self, old_to_new: &[u32], new_indexed_slots: usize) {
        let k = self.num_clusters;
        let has_pq4 = self.pq4_pair_count > 0;
        let pair_count = self.pq4_pair_count;
        let block_stride = pair_count * 16;

        let mut new_offsets = vec![0u32; k + 1];
        let mut new_slots = Vec::with_capacity(self.slots.len());
        let mut new_blk_offsets = if has_pq4 {
            vec![0u32; k + 1]
        } else {
            Vec::new()
        };
        let mut new_pq4_blocks = Vec::new();
        let mut tmp_code = vec![0u8; pair_count];

        for c in 0..k {
            let start = self.offsets[c] as usize;
            let end = self.offsets[c + 1] as usize;
            let mut cluster_live = 0usize;

            // collect live slots in cluster c
            let mut live_locals = Vec::new();
            for (local_i, pos) in (start..end).enumerate() {
                let old_slot = self.slots[pos] as usize;
                let mapped = old_to_new[old_slot];
                if mapped != u32::MAX {
                    new_slots.push(mapped);
                    if has_pq4 {
                        live_locals.push(local_i);
                    }
                    cluster_live += 1;
                }
            }
            new_offsets[c + 1] = new_slots.len() as u32;

            if has_pq4 {
                let num_blks = cluster_live.div_ceil(16);
                new_blk_offsets[c + 1] = new_blk_offsets[c] + (num_blks as u32);
                let base_byte = new_pq4_blocks.len();
                new_pq4_blocks.resize(base_byte + num_blks * block_stride, 0);

                for (new_local, &old_local) in live_locals.iter().enumerate() {
                    self.extract_pq4_code(c, old_local, &mut tmp_code);
                    let b_off = base_byte + (new_local >> 4) * block_stride;
                    let lane = new_local & 15;
                    for p in 0..pair_count {
                        new_pq4_blocks[b_off + p * 16 + lane] = tmp_code[p];
                    }
                }
            }
        }

        self.offsets = new_offsets;
        self.slots = new_slots;
        self.indexed_slots = new_indexed_slots;
        if has_pq4 {
            self.cluster_block_offsets = new_blk_offsets;
            self.pq4_blocks = new_pq4_blocks;
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.centroids.len() * 4
            + self.offsets.len() * 4
            + self.slots.len() * 4
            + self.cluster_block_offsets.len() * 4
            + self.pq4_blocks.len()
    }
}
