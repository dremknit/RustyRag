/**
 * randomized dyadic block diagonal fast walsh hadamard transform (fwht)
 *
 *   R = H_block * D_2 * P * H_block * D_1
 *
 * every factor is strictly orthogonal (D_i diagonal +-1, P a permutation,
 * H_block normalized power of 2 walsh hadamard blocks), so
 *   (R u) . (R v) == u . v   for any dimension D without zero padding
 *
 * applying R before quantization smears outlier coordinate energy uniformly
 * across all dimensions, improving bq, pq4 and sq8 recall at zero ram cost
 */
#[derive(Clone)]
pub struct OrthogonalRotator {
    seed: u64,
    dims: usize,
    blocks: Vec<(usize, usize, f32)>,
    signs1: Vec<f32>,
    signs2: Vec<f32>,
    perm: Vec<usize>,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn fwht_inplace(buf: &mut [f32]) {
    let n = buf.len();
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let x = buf[j];
                let y = buf[j + h];
                buf[j] = x + y;
                buf[j + h] = x - y;
            }
            i += step;
        }
        h = step;
    }
}

impl OrthogonalRotator {
    pub fn new(dims: usize, seed: u64) -> Self {
        let mut blocks = Vec::new();
        let mut offset = 0usize;
        let mut rem = dims;
        while rem > 0 {
            let block_len = 1usize << (usize::BITS - 1 - rem.leading_zeros());
            let inv_sqrt = (block_len as f32).sqrt().recip();
            blocks.push((offset, block_len, inv_sqrt));
            offset += block_len;
            rem -= block_len;
        }

        let mut rng = seed;
        let mut signs1 = Vec::with_capacity(dims);
        let mut signs2 = Vec::with_capacity(dims);
        for _ in 0..dims {
            signs1.push(if (splitmix64(&mut rng) & 1) == 0 {
                1.0
            } else {
                -1.0
            });
            signs2.push(if (splitmix64(&mut rng) & 1) == 0 {
                1.0
            } else {
                -1.0
            });
        }

        let mut perm: Vec<usize> = (0..dims).collect();
        for i in (1..dims).rev() {
            let j = (splitmix64(&mut rng) as usize) % (i + 1);
            perm.swap(i, j);
        }

        Self {
            seed,
            dims,
            blocks,
            signs1,
            signs2,
            perm,
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// rotates input into out using caller provided scratch (all length dims)
    pub fn rotate_into(&self, input: &[f32], scratch: &mut [f32], out: &mut [f32]) {
        debug_assert_eq!(input.len(), self.dims);
        debug_assert_eq!(scratch.len(), self.dims);
        debug_assert_eq!(out.len(), self.dims);

        // pass 1: H_block * D_1
        for i in 0..self.dims {
            scratch[i] = input[i] * self.signs1[i];
        }
        for &(off, len, inv_sqrt) in &self.blocks {
            let slice = &mut scratch[off..off + len];
            fwht_inplace(slice);
            for v in slice.iter_mut() {
                *v *= inv_sqrt;
            }
        }

        // pass 2: H_block * D_2 * P
        for i in 0..self.dims {
            out[i] = scratch[self.perm[i]] * self.signs2[i];
        }
        for &(off, len, inv_sqrt) in &self.blocks {
            let slice = &mut out[off..off + len];
            fwht_inplace(slice);
            for v in slice.iter_mut() {
                *v *= inv_sqrt;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_preserves_inner_product_and_smooths_outliers() {
        for &dims in &[100usize, 384, 768] {
            let rot = OrthogonalRotator::new(dims, 0x517C_C1B7_2722_0A95);
            let mut u = vec![0.01f32; dims];
            let mut v = vec![-0.02f32; dims];
            u[0] = 10.0; // extreme outlier dimension
            v[0] = 5.0;
            v[dims - 1] = -3.0;

            let dot_before: f64 = u
                .iter()
                .zip(v.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            let max_before = u.iter().fold(0.0f32, |m, &x| m.max(x.abs()));

            let mut scratch = vec![0.0f32; dims];
            let mut ru = vec![0.0f32; dims];
            let mut rv = vec![0.0f32; dims];
            rot.rotate_into(&u, &mut scratch, &mut ru);
            rot.rotate_into(&v, &mut scratch, &mut rv);

            let dot_after: f64 = ru
                .iter()
                .zip(rv.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            let max_after = ru.iter().fold(0.0f32, |m, &x| m.max(x.abs()));

            assert!(
                (dot_before - dot_after).abs() < 1e-3,
                "dims={dims}: {dot_before} vs {dot_after}"
            );
            assert!(
                max_after < max_before * 0.35,
                "outlier not smoothed: {max_before} -> {max_after}"
            );
        }
    }
}
