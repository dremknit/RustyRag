/// 16 byte aligned stride for 1 bit packed vectors (128 dims per 16 bytes)
#[inline]
pub const fn bq_stride(dims: usize) -> usize {
    ((dims + 127) / 128) * 16
}

/// 16 byte aligned stride for sq8 vectors (16 dims per 16 bytes)
#[inline]
pub const fn sq8_stride(dims: usize) -> usize {
    ((dims + 15) / 16) * 16
}

/// l2 normalizes v into out; returns false if zero norm
pub fn normalize_into(v: &[f32], out: &mut [f32]) -> bool {
    let mut sum_sq = 0.0f32;
    for &x in v {
        sum_sq += x * x;
    }
    if sum_sq <= 1e-12 {
        out.fill(0.0);
        return false;
    }
    let inv = sum_sq.sqrt().recip();
    for (dst, &src) in out.iter_mut().zip(v.iter()) {
        *dst = src * inv;
    }
    true
}

/// packs sign bits (x >= mean[i] or x >= 0.0) into a zeroed 16 byte aligned buffer
pub fn quantise_bq_into(vec: &[f32], mean: Option<&[f32]>, out: &mut [u8]) {
    out.fill(0);
    match mean {
        Some(m) => {
            for (i, (&x, &mu)) in vec.iter().zip(m.iter()).enumerate() {
                if x >= mu {
                    out[i >> 3] |= 1u8 << (i & 7);
                }
            }
        }
        None => {
            for (i, &x) in vec.iter().enumerate() {
                if x >= 0.0 {
                    out[i >> 3] |= 1u8 << (i & 7);
                }
            }
        }
    }
}

/// reconstructs an approximate unit normalized vector from 1 bit bq codes
/// (used when building ivf centroids on a bq only index without raw f32 storage)
pub fn reconstruct_bq_into(bq: &[u8], dims: usize, out: &mut [f32]) {
    let inv = (dims as f32).sqrt().recip();
    for i in 0..dims {
        let bit = (bq[i >> 3] >> (i & 7)) & 1;
        out[i] = if bit != 0 { inv } else { -inv };
    }
}

/// symmetric per vector sq8 quantization, q[i] = round(v[i] / scale) in [-127, 127]
/// returns scale so dot(q1, q2) * scale1 * scale2 approximates dot(v1, v2)
pub fn quantise_sq8_into(vec: &[f32], out: &mut [i8]) -> f32 {
    out.fill(0);
    let mut max_abs = 0.0f32;
    for &x in vec {
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs <= 1e-12 {
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for (dst, &src) in out.iter_mut().zip(vec.iter()) {
        *dst = (src * inv_scale).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// dequantizes an sq8 vector back into f32 (length dims)
pub fn dequantise_sq8_into(sq8: &[i8], scale: f32, dims: usize, out: &mut [f32]) {
    for i in 0..dims {
        out[i] = (sq8[i] as f32) * scale;
    }
}
