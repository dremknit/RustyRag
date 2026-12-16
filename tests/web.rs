/*!
 * simd128 kernel correctness; every distance::* kernel (simd on wasm32+simd128)
 * matches the portable distance::scalar::* reference on random inputs
 *
 * runs via wasm-pack test --node
 */
#![cfg(target_arch = "wasm32")]

use rusty_rag::distance::{self, scalar};
use wasm_bindgen_test::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

/// guards against a silent false pass; without simd128 enabled, distance::*
/// would just be the scalar functions compared against themselves
#[wasm_bindgen_test]
fn simd128_kernels_are_compiled_in() {
    assert!(cfg!(target_feature = "simd128"));
}

#[wasm_bindgen_test]
fn hamming_matches_scalar() {
    let mut r = Rng(0x1234_5678_9ABC_DEF1);
    for len in (16..=512).step_by(16).chain([1536, 3072]) {
        for _ in 0..20 {
            let (a, b) = (r.bytes(len), r.bytes(len));
            assert_eq!(
                distance::hamming_distance(&a, &b),
                scalar::hamming_distance(&a, &b),
                "len={len}"
            );
        }
        let ones = vec![0xFFu8; len];
        let zeros = vec![0u8; len];
        assert_eq!(distance::hamming_distance(&ones, &zeros), (len * 8) as u32);
    }
}

#[wasm_bindgen_test]
fn dot_i8_matches_scalar_full_range() {
    let mut r = Rng(0xDEAD_BEEF_0BAD_F00D);
    for len in (16..=512).step_by(16).chain([1536, 3072]) {
        for _ in 0..20 {
            let a: Vec<i8> = r.bytes(len).into_iter().map(|x| x as i8).collect();
            let b: Vec<i8> = r.bytes(len).into_iter().map(|x| x as i8).collect();
            assert_eq!(distance::dot_i8(&a, &b), scalar::dot_i8(&a, &b), "len={len}");
        }
        // extremes, including -128 * -128 which sq8 never emits but the kernel still survives
        let lo = vec![-128i8; len];
        let hi = vec![127i8; len];
        assert_eq!(distance::dot_i8(&lo, &lo), 16384 * len as i32);
        assert_eq!(distance::dot_i8(&lo, &hi), -16256 * len as i32);
    }
}

#[wasm_bindgen_test]
fn dot_f32_matches_scalar_any_length() {
    let mut r = Rng(0x0F0F_1234_5555_AAAB);
    for len in 1..=200usize {
        let a: Vec<f32> = (0..len).map(|_| (r.next() as f32 / u64::MAX as f32) - 0.5).collect();
        let b: Vec<f32> = (0..len).map(|_| (r.next() as f32 / u64::MAX as f32) - 0.5).collect();
        let (s, x) = (distance::dot_f32(&a, &b), scalar::dot_f32(&a, &b));
        // lane wise accumulation reorders additions, so rounding differences are allowed
        let tol = 1e-5 * (len as f32).sqrt().max(1.0);
        assert!((s - x).abs() <= tol, "len={len}: simd={s} scalar={x}");
    }
}

#[wasm_bindgen_test]
fn pq4_fastscan_matches_scalar_including_u16_flush() {
    let mut r = Rng(0xC0FF_EE00_1234_5679);
    // 64 pairs is the u16 flush boundary; covers below, at and above it (several flushes)
    for pair_count in [1usize, 2, 3, 48, 63, 64, 65, 96, 127, 128, 129, 192, 384] {
        for _ in 0..10 {
            let block = r.bytes(pair_count * 16);
            let lut = r.bytes(pair_count * 32);
            let (mut s, mut x) = ([0u32; 16], [0u32; 16]);
            distance::pq4_fastscan_block16(&block, &lut, pair_count, &mut s);
            scalar::pq4_fastscan_block16(&block, &lut, pair_count, &mut x);
            assert_eq!(s, x, "pair_count={pair_count}");
        }
        // worst case, every lookup returns 255, so each lane sums 2 * 255 per pair
        let block = r.bytes(pair_count * 16);
        let lut = vec![255u8; pair_count * 32];
        let mut s = [0u32; 16];
        distance::pq4_fastscan_block16(&block, &lut, pair_count, &mut s);
        assert_eq!(s, [(pair_count * 510) as u32; 16], "pair_count={pair_count}");
    }
}

/// lane order; lane i's sum lands in out[i] (codes differ per lane, lut = identity)
#[wasm_bindgen_test]
fn pq4_fastscan_lane_order() {
    let pair_count = 70;
    let mut block = vec![0u8; pair_count * 16];
    for p in 0..pair_count {
        for lane in 0..16 {
            block[p * 16 + lane] = ((lane as u8) << 4) | lane as u8;
        }
    }
    let lut: Vec<u8> = (0..pair_count * 32).map(|i| (i % 16) as u8).collect();
    let mut s = [0u32; 16];
    distance::pq4_fastscan_block16(&block, &lut, pair_count, &mut s);
    for lane in 0..16 {
        assert_eq!(s[lane], (2 * lane * pair_count) as u32, "lane={lane}");
    }
}
