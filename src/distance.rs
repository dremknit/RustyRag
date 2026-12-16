/*
 * wasm simd128 distance and fastscan kernels with bit identical native fallbacks
 * portable scalar kernels -> the active implementation on non simd targets, eg native cargo test,
 * and the reference that tests/web.rs checks the simd128 kernels against;
 * dead stripped from simd wasm builds
 */

#[allow(dead_code)]
pub mod scalar {
    #[inline]
    pub fn hamming_distance(a: &[u8], b: &[u8]) -> u32 {
        debug_assert_eq!(a.len(), b.len());
        let mut dist = 0u32;
        for (ca, cb) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
            let xa = u64::from_ne_bytes([ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], ca[6], ca[7]]);
            let xb = u64::from_ne_bytes([cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7]]);
            dist += (xa ^ xb).count_ones();
        }
        dist
    }

    #[inline]
    pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
        debug_assert_eq!(a.len(), b.len());
        let mut sum = 0i32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            sum += (x as i32) * (y as i32);
        }
        sum
    }

    #[inline]
    pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let mut sum = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            sum += x * y;
        }
        sum
    }

    #[inline]
    pub fn pq4_fastscan_block16(block: &[u8], lut: &[u8], pair_count: usize, out: &mut [u32; 16]) {
        debug_assert!(block.len() >= pair_count * 16);
        debug_assert!(lut.len() >= pair_count * 32);

        out.fill(0);
        for p in 0..pair_count {
            let b_off = p * 16;
            let l_lo = p * 32;
            let l_hi = l_lo + 16;
            for lane in 0..16 {
                let packed = block[b_off + lane];
                let c_lo = (packed & 0x0F) as usize;
                let c_hi = (packed >> 4) as usize;
                out[lane] += (lut[l_lo + c_lo] as u32) + (lut[l_hi + c_hi] as u32);
            }
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
pub use scalar::{dot_f32, dot_i8, hamming_distance, pq4_fastscan_block16};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn hamming_distance(a: &[u8], b: &[u8]) -> u32 {
    use core::arch::wasm32::*;
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len() % 16, 0);

    let mut acc = u32x4_splat(0);
    let chunks = a.len() / 16;
    unsafe {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        for i in 0..chunks {
            let va = v128_load(pa.add(i * 16) as *const v128);
            let vb = v128_load(pb.add(i * 16) as *const v128);
            let pop = u8x16_popcnt(v128_xor(va, vb));
            let sum16 = u16x8_extadd_pairwise_u8x16(pop);
            let sum32 = u32x4_extadd_pairwise_u16x8(sum16);
            acc = u32x4_add(acc, sum32);
        }
    }
    u32x4_extract_lane::<0>(acc)
        + u32x4_extract_lane::<1>(acc)
        + u32x4_extract_lane::<2>(acc)
        + u32x4_extract_lane::<3>(acc)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    use core::arch::wasm32::*;
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len() % 16, 0);

    let mut acc = i32x4_splat(0);
    let chunks = a.len() / 16;
    unsafe {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        for i in 0..chunks {
            let va = v128_load(pa.add(i * 16) as *const v128);
            let vb = v128_load(pb.add(i * 16) as *const v128);
            let a_lo = i16x8_extend_low_i8x16(va);
            let b_lo = i16x8_extend_low_i8x16(vb);
            let a_hi = i16x8_extend_high_i8x16(va);
            let b_hi = i16x8_extend_high_i8x16(vb);
            let p_lo = i32x4_dot_i16x8(a_lo, b_lo);
            let p_hi = i32x4_dot_i16x8(a_hi, b_hi);
            acc = i32x4_add(acc, i32x4_add(p_lo, p_hi));
        }
    }
    i32x4_extract_lane::<0>(acc)
        + i32x4_extract_lane::<1>(acc)
        + i32x4_extract_lane::<2>(acc)
        + i32x4_extract_lane::<3>(acc)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::wasm32::*;
    debug_assert_eq!(a.len(), b.len());

    let chunks = a.len() / 4;
    let mut acc = f32x4_splat(0.0);
    unsafe {
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        for i in 0..chunks {
            let va = v128_load(pa.add(i * 4) as *const v128);
            let vb = v128_load(pb.add(i * 4) as *const v128);
            acc = f32x4_add(acc, f32x4_mul(va, vb));
        }
    }
    let mut sum = f32x4_extract_lane::<0>(acc)
        + f32x4_extract_lane::<1>(acc)
        + f32x4_extract_lane::<2>(acc)
        + f32x4_extract_lane::<3>(acc);
    for i in (chunks * 4)..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/**
 * 16 way parallel lut fastscan kernel using wasm simd128 i8x16_swizzle
 *
 * scores 16 vectors simultaneously against quantized 4 bit product quantization
 * lookup tables
 * block: length pair_count * 16; byte p * 16 + lane packs two 4 bit codes,
 *   low nibble = subspace 2p, high nibble = subspace 2p + 1 for vector lane
 * lut: length pair_count * 32; bytes p * 32..p * 32 + 16 are the 16 entry
 *   lut for subspace 2p, followed by 16 entries for subspace 2p + 1
 * out: receives the exact u32 accumulated lut sums for all 16 lanes
 */
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn pq4_fastscan_block16(block: &[u8], lut: &[u8], pair_count: usize, out: &mut [u32; 16]) {
    use core::arch::wasm32::*;
    debug_assert!(block.len() >= pair_count * 16);
    debug_assert!(lut.len() >= pair_count * 32);

    let mut acc32_0 = u32x4_splat(0);
    let mut acc32_1 = u32x4_splat(0);
    let mut acc32_2 = u32x4_splat(0);
    let mut acc32_3 = u32x4_splat(0);
    let mask_0f = u8x16_splat(0x0F);

    unsafe {
        let bp = block.as_ptr();
        let lp = lut.as_ptr();

        // flush u16x8 accumulators every 64 pairs (= 128 subspaces, max sum 32640 < 65535)
        let mut p = 0usize;
        while p < pair_count {
            let end = (p + 64).min(pair_count);
            let mut acc16_lo = u16x8_splat(0);
            let mut acc16_hi = u16x8_splat(0);

            while p < end {
                let codes = v128_load(bp.add(p * 16) as *const v128);
                let idx_lo = v128_and(codes, mask_0f);
                let idx_hi = u8x16_shr(codes, 4);

                let lut_lo = v128_load(lp.add(p * 32) as *const v128);
                let lut_hi = v128_load(lp.add(p * 32 + 16) as *const v128);

                let val_lo = i8x16_swizzle(lut_lo, idx_lo);
                let val_hi = i8x16_swizzle(lut_hi, idx_hi);

                acc16_lo = u16x8_add(acc16_lo, u16x8_extend_low_u8x16(val_lo));
                acc16_hi = u16x8_add(acc16_hi, u16x8_extend_high_u8x16(val_lo));
                acc16_lo = u16x8_add(acc16_lo, u16x8_extend_low_u8x16(val_hi));
                acc16_hi = u16x8_add(acc16_hi, u16x8_extend_high_u8x16(val_hi));
                p += 1;
            }

            acc32_0 = u32x4_add(acc32_0, u32x4_extend_low_u16x8(acc16_lo));
            acc32_1 = u32x4_add(acc32_1, u32x4_extend_high_u16x8(acc16_lo));
            acc32_2 = u32x4_add(acc32_2, u32x4_extend_low_u16x8(acc16_hi));
            acc32_3 = u32x4_add(acc32_3, u32x4_extend_high_u16x8(acc16_hi));
        }

        let op = out.as_mut_ptr() as *mut v128;
        v128_store(op, acc32_0);
        v128_store(op.add(1), acc32_1);
        v128_store(op.add(2), acc32_2);
        v128_store(op.add(3), acc32_3);
    }
}
