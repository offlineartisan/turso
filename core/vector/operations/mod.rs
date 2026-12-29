use crate::{vector::vector_types::Vector, LimboError, Result};

pub mod concat;
pub(super) mod convert;
pub(super) mod distance_cos;
pub(super) mod distance_dot;
pub(super) mod distance_l2;
pub(crate) mod jaccard;
pub mod serialize;
pub mod slice;
pub mod text;

/// Evaluates `$simsimd` when the build has SimSIMD, and `$rust` when it does
/// not. SimSIMD does not support WASM, and Windows AArch64 has linker issues
/// with simsimd.lib.
macro_rules! simsimd_or_rust {
    ($simsimd:expr, $rust:expr) => {{
        #[cfg(all(
            feature = "simd",
            not(any(
                target_family = "wasm",
                all(target_os = "windows", target_arch = "aarch64")
            ))
        ))]
        let distance = $simsimd;
        #[cfg(not(all(
            feature = "simd",
            not(any(
                target_family = "wasm",
                all(target_os = "windows", target_arch = "aarch64")
            ))
        )))]
        let distance = $rust;
        distance
    }};
}
use simsimd_or_rust;

/// Returns an error unless the two operands of a distance function have the
/// same number of dimensions and the same vector type.
fn check_distance_operands(v1: &Vector, v2: &Vector) -> Result<()> {
    if v1.dims != v2.dims {
        return Err(LimboError::ConversionError(
            "Vectors must have the same dimensions".to_string(),
        ));
    }
    if v1.vector_type != v2.vector_type {
        return Err(LimboError::ConversionError(
            "Vectors must be of the same type".to_string(),
        ));
    }
    Ok(())
}

/// Number of bits that differ between two 1-bit vectors.
fn hamming_distance(v1: &Vector, v2: &Vector) -> u32 {
    let mut hamming = 0u32;
    for (&a, &b) in v1.as_1bit_data().iter().zip(v2.as_1bit_data().iter()) {
        hamming += (a ^ b).count_ones();
    }
    hamming
}

/// Number of quantized bytes processed per 32-bit inner accumulation block.
///
/// A 4096-byte block contributes at most `4096 * 255 * 255 = 266_342_400`, which
/// stays well below `i32::MAX` (`2_147_483_647`) and `u32::MAX` (`4_294_967_295`)
/// across scalar, AVX2 (`vpmaddwd`), and NEON (`vpadalq_u16`) accumulators.
const F8_BLOCK_LEN: usize = 4096;

/// Returns `(sum1, sum2, sumsq1, sumsq2, doti)` over two equal-length Float8 byte slices.
#[inline]
pub(super) fn f8_stats(data1: &[u8], data2: &[u8]) -> (u64, u64, u64, u64, u64) {
    debug_assert_eq!(data1.len(), data2.len());
    let len = data1.len().min(data2.len());
    let d1 = &data1[..len];
    let d2 = &data2[..len];
    if len < 32 {
        return f8_stats_scalar_short(d1, d2);
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime feature check confirmed AVX2 support; `d1` and `d2` have equal length.
        return unsafe { f8_stats_avx2(d1, d2) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; `d1` and `d2` have equal length.
        return unsafe { f8_stats_neon(d1, d2) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    f8_stats_scalar(d1, d2)
}

/// Returns `(sum1, sum2, doti)` over two equal-length Float8 byte slices.
#[inline]
pub(super) fn f8_dot_stats(data1: &[u8], data2: &[u8]) -> (u64, u64, u64) {
    debug_assert_eq!(data1.len(), data2.len());
    let len = data1.len().min(data2.len());
    let d1 = &data1[..len];
    let d2 = &data2[..len];
    if len < 32 {
        return f8_dot_stats_scalar_short(d1, d2);
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime feature check confirmed AVX2 support; `d1` and `d2` have equal length.
        return unsafe { f8_dot_stats_avx2(d1, d2) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; `d1` and `d2` have equal length.
        return unsafe { f8_dot_stats_neon(d1, d2) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    f8_dot_stats_scalar(d1, d2)
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(never)]
fn f8_stats_scalar(d1: &[u8], d2: &[u8]) -> (u64, u64, u64, u64, u64) {
    let (mut sum1, mut sum2, mut sumsq1, mut sumsq2, mut doti) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for (b1, b2) in d1.chunks(F8_BLOCK_LEN).zip(d2.chunks(F8_BLOCK_LEN)) {
        let (bs1, bs2, bsq1, bsq2, bdot) = f8_stats_scalar_short(b1, b2);
        sum1 += bs1;
        sum2 += bs2;
        sumsq1 += bsq1;
        sumsq2 += bsq2;
        doti += bdot;
    }
    (sum1, sum2, sumsq1, sumsq2, doti)
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(never)]
fn f8_dot_stats_scalar(d1: &[u8], d2: &[u8]) -> (u64, u64, u64) {
    let (mut sum1, mut sum2, mut doti) = (0u64, 0u64, 0u64);
    for (b1, b2) in d1.chunks(F8_BLOCK_LEN).zip(d2.chunks(F8_BLOCK_LEN)) {
        let (bs1, bs2, bdot) = f8_dot_stats_scalar_short(b1, b2);
        sum1 += bs1;
        sum2 += bs2;
        doti += bdot;
    }
    (sum1, sum2, doti)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn f8_stats_avx2(d1: &[u8], d2: &[u8]) -> (u64, u64, u64, u64, u64) {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    let (mut sum1, mut sum2, mut sumsq1, mut sumsq2, mut doti) = (0u64, 0u64, 0u64, 0u64, 0u64);

    for (b1, b2) in d1.chunks(F8_BLOCK_LEN).zip(d2.chunks(F8_BLOCK_LEN)) {
        let mut acc_s1 = zero;
        let mut acc_s2 = zero;
        let mut acc_sq1 = zero;
        let mut acc_sq2 = zero;
        let mut acc_dot = zero;

        let chunks1 = b1.chunks_exact(32);
        let chunks2 = b2.chunks_exact(32);
        let rem1 = chunks1.remainder();
        let rem2 = chunks2.remainder();

        for (c1, c2) in chunks1.zip(chunks2) {
            // SAFETY: `chunks_exact(32)` guarantees 32 readable bytes; unaligned load needs 1-byte alignment.
            let v1 = _mm256_loadu_si256(c1.as_ptr().cast());
            let v2 = _mm256_loadu_si256(c2.as_ptr().cast());

            acc_s1 = _mm256_add_epi64(acc_s1, _mm256_sad_epu8(v1, zero));
            acc_s2 = _mm256_add_epi64(acc_s2, _mm256_sad_epu8(v2, zero));

            let lo1 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v1));
            let hi1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v1, 1));
            let lo2 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v2));
            let hi2 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v2, 1));

            acc_sq1 = _mm256_add_epi32(
                acc_sq1,
                _mm256_add_epi32(_mm256_madd_epi16(lo1, lo1), _mm256_madd_epi16(hi1, hi1)),
            );
            acc_sq2 = _mm256_add_epi32(
                acc_sq2,
                _mm256_add_epi32(_mm256_madd_epi16(lo2, lo2), _mm256_madd_epi16(hi2, hi2)),
            );
            acc_dot = _mm256_add_epi32(
                acc_dot,
                _mm256_add_epi32(_mm256_madd_epi16(lo1, lo2), _mm256_madd_epi16(hi1, hi2)),
            );
        }

        sum1 += hsum_u64x4_avx2(acc_s1);
        sum2 += hsum_u64x4_avx2(acc_s2);
        sumsq1 += hsum_i32x8_avx2(acc_sq1);
        sumsq2 += hsum_i32x8_avx2(acc_sq2);
        doti += hsum_i32x8_avx2(acc_dot);

        if !rem1.is_empty() {
            let (rs1, rs2, rsq1, rsq2, rdot) = f8_stats_scalar_short(rem1, rem2);
            sum1 += rs1;
            sum2 += rs2;
            sumsq1 += rsq1;
            sumsq2 += rsq2;
            doti += rdot;
        }
    }

    (sum1, sum2, sumsq1, sumsq2, doti)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn f8_dot_stats_avx2(d1: &[u8], d2: &[u8]) -> (u64, u64, u64) {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    let (mut sum1, mut sum2, mut doti) = (0u64, 0u64, 0u64);

    for (b1, b2) in d1.chunks(F8_BLOCK_LEN).zip(d2.chunks(F8_BLOCK_LEN)) {
        let mut acc_s1 = zero;
        let mut acc_s2 = zero;
        let mut acc_dot = zero;

        let chunks1 = b1.chunks_exact(32);
        let chunks2 = b2.chunks_exact(32);
        let rem1 = chunks1.remainder();
        let rem2 = chunks2.remainder();

        for (c1, c2) in chunks1.zip(chunks2) {
            // SAFETY: `chunks_exact(32)` guarantees 32 readable bytes; unaligned load needs 1-byte alignment.
            let v1 = _mm256_loadu_si256(c1.as_ptr().cast());
            let v2 = _mm256_loadu_si256(c2.as_ptr().cast());

            acc_s1 = _mm256_add_epi64(acc_s1, _mm256_sad_epu8(v1, zero));
            acc_s2 = _mm256_add_epi64(acc_s2, _mm256_sad_epu8(v2, zero));

            let lo1 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v1));
            let hi1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v1, 1));
            let lo2 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v2));
            let hi2 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v2, 1));

            acc_dot = _mm256_add_epi32(
                acc_dot,
                _mm256_add_epi32(_mm256_madd_epi16(lo1, lo2), _mm256_madd_epi16(hi1, hi2)),
            );
        }

        sum1 += hsum_u64x4_avx2(acc_s1);
        sum2 += hsum_u64x4_avx2(acc_s2);
        doti += hsum_i32x8_avx2(acc_dot);

        if !rem1.is_empty() {
            let (rs1, rs2, rdot) = f8_dot_stats_scalar_short(rem1, rem2);
            sum1 += rs1;
            sum2 += rs2;
            doti += rdot;
        }
    }

    (sum1, sum2, doti)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_u64x4_avx2(v: std::arch::x86_64::__m256i) -> u64 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let sum128 = _mm_add_epi64(lo, hi);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    _mm_cvtsi128_si64(_mm_add_epi64(sum128, hi64)) as u64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32x8_avx2(v: std::arch::x86_64::__m256i) -> u64 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let sum128 = _mm_add_epi32(lo, hi);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi32(sum128, hi64);
    let hi32 = _mm_shuffle_epi32(sum64, 0x01);
    _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32)) as u32 as u64
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline(never)]
unsafe fn f8_stats_neon(d1: &[u8], d2: &[u8]) -> (u64, u64, u64, u64, u64) {
    use std::arch::aarch64::*;

    let (mut sum1, mut sum2, mut sumsq1, mut sumsq2, mut doti) = (0u64, 0u64, 0u64, 0u64, 0u64);

    for (b1, b2) in d1.chunks(F8_BLOCK_LEN).zip(d2.chunks(F8_BLOCK_LEN)) {
        let mut acc_s1 = vdupq_n_u32(0);
        let mut acc_s2 = vdupq_n_u32(0);
        let mut acc_sq1 = vdupq_n_u32(0);
        let mut acc_sq2 = vdupq_n_u32(0);
        let mut acc_dot = vdupq_n_u32(0);

        let chunks1 = b1.chunks_exact(16);
        let chunks2 = b2.chunks_exact(16);
        let rem1 = chunks1.remainder();
        let rem2 = chunks2.remainder();

        for (c1, c2) in chunks1.zip(chunks2) {
            // SAFETY: `chunks_exact(16)` guarantees 16 readable bytes.
            let v1 = vld1q_u8(c1.as_ptr());
            let v2 = vld1q_u8(c2.as_ptr());

            acc_s1 = vpadalq_u16(acc_s1, vpaddlq_u8(v1));
            acc_s2 = vpadalq_u16(acc_s2, vpaddlq_u8(v2));

            let lo1 = vget_low_u8(v1);
            let hi1 = vget_high_u8(v1);
            let lo2 = vget_low_u8(v2);
            let hi2 = vget_high_u8(v2);

            acc_sq1 = vpadalq_u16(acc_sq1, vmull_u8(lo1, lo1));
            acc_sq1 = vpadalq_u16(acc_sq1, vmull_u8(hi1, hi1));
            acc_sq2 = vpadalq_u16(acc_sq2, vmull_u8(lo2, lo2));
            acc_sq2 = vpadalq_u16(acc_sq2, vmull_u8(hi2, hi2));
            acc_dot = vpadalq_u16(acc_dot, vmull_u8(lo1, lo2));
            acc_dot = vpadalq_u16(acc_dot, vmull_u8(hi1, hi2));
        }

        sum1 += vaddvq_u32(acc_s1) as u64;
        sum2 += vaddvq_u32(acc_s2) as u64;
        sumsq1 += vaddvq_u32(acc_sq1) as u64;
        sumsq2 += vaddvq_u32(acc_sq2) as u64;
        doti += vaddvq_u32(acc_dot) as u64;

        if !rem1.is_empty() {
            let (rs1, rs2, rsq1, rsq2, rdot) = f8_stats_scalar_short(rem1, rem2);
            sum1 += rs1;
            sum2 += rs2;
            sumsq1 += rsq1;
            sumsq2 += rsq2;
            doti += rdot;
        }
    }

    (sum1, sum2, sumsq1, sumsq2, doti)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline(never)]
unsafe fn f8_dot_stats_neon(d1: &[u8], d2: &[u8]) -> (u64, u64, u64) {
    use std::arch::aarch64::*;

    let (mut sum1, mut sum2, mut doti) = (0u64, 0u64, 0u64);

    for (b1, b2) in d1.chunks(F8_BLOCK_LEN).zip(d2.chunks(F8_BLOCK_LEN)) {
        let mut acc_s1 = vdupq_n_u32(0);
        let mut acc_s2 = vdupq_n_u32(0);
        let mut acc_dot = vdupq_n_u32(0);

        let chunks1 = b1.chunks_exact(16);
        let chunks2 = b2.chunks_exact(16);
        let rem1 = chunks1.remainder();
        let rem2 = chunks2.remainder();

        for (c1, c2) in chunks1.zip(chunks2) {
            // SAFETY: `chunks_exact(16)` guarantees 16 readable bytes.
            let v1 = vld1q_u8(c1.as_ptr());
            let v2 = vld1q_u8(c2.as_ptr());

            acc_s1 = vpadalq_u16(acc_s1, vpaddlq_u8(v1));
            acc_s2 = vpadalq_u16(acc_s2, vpaddlq_u8(v2));

            let lo1 = vget_low_u8(v1);
            let hi1 = vget_high_u8(v1);
            let lo2 = vget_low_u8(v2);
            let hi2 = vget_high_u8(v2);

            acc_dot = vpadalq_u16(acc_dot, vmull_u8(lo1, lo2));
            acc_dot = vpadalq_u16(acc_dot, vmull_u8(hi1, hi2));
        }

        sum1 += vaddvq_u32(acc_s1) as u64;
        sum2 += vaddvq_u32(acc_s2) as u64;
        doti += vaddvq_u32(acc_dot) as u64;

        if !rem1.is_empty() {
            let (rs1, rs2, rdot) = f8_dot_stats_scalar_short(rem1, rem2);
            sum1 += rs1;
            sum2 += rs2;
            doti += rdot;
        }
    }

    (sum1, sum2, doti)
}

#[inline(always)]
fn f8_stats_scalar_short(d1: &[u8], d2: &[u8]) -> (u64, u64, u64, u64, u64) {
    debug_assert!(d1.len() <= F8_BLOCK_LEN);
    let (mut s1, mut s2, mut sq1, mut sq2, mut dot) = (0u32, 0u32, 0u32, 0u32, 0u32);
    for (&b1, &b2) in d1.iter().zip(d2.iter()) {
        let q1 = b1 as u32;
        let q2 = b2 as u32;
        s1 += q1;
        s2 += q2;
        sq1 += q1 * q1;
        sq2 += q2 * q2;
        dot += q1 * q2;
    }
    (s1 as u64, s2 as u64, sq1 as u64, sq2 as u64, dot as u64)
}

#[inline(always)]
fn f8_dot_stats_scalar_short(d1: &[u8], d2: &[u8]) -> (u64, u64, u64) {
    debug_assert!(d1.len() <= F8_BLOCK_LEN);
    let (mut s1, mut s2, mut dot) = (0u32, 0u32, 0u32);
    for (&b1, &b2) in d1.iter().zip(d2.iter()) {
        let q1 = b1 as u32;
        let q2 = b2 as u32;
        s1 += q1;
        s2 += q2;
        dot += q1 * q2;
    }
    (s1 as u64, s2 as u64, dot as u64)
}

#[cfg(test)]
fn make_f8_vector(data: &[u8], alpha: f32, shift: f32) -> Vector<'static> {
    let mut quantized = crate::alloc::vec![];
    quantized.extend_from_slice(data);
    Vector::from_f8(data.len(), quantized, alpha, shift).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f8_stats_matches_scalar_across_block_and_tail_lengths() {
        let lengths = [
            0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 1536, 4095, 4096, 4097, 8193,
        ];
        for &len in &lengths {
            let d1: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
            let d2: Vec<u8> = (0..len).map(|i| ((i * 197 + 131) & 0xff) as u8).collect();
            let expected = reference_f8_stats(&d1, &d2);
            assert_eq!(
                f8_stats(&d1, &d2),
                expected,
                "f8_stats mismatch at len={len}"
            );
            assert_eq!(
                f8_stats_scalar(&d1, &d2),
                expected,
                "f8_stats_scalar mismatch at len={len}"
            );
            let expected_dot = (expected.0, expected.1, expected.4);
            assert_eq!(
                f8_dot_stats(&d1, &d2),
                expected_dot,
                "f8_dot_stats mismatch at len={len}"
            );
            assert_eq!(
                f8_dot_stats_scalar(&d1, &d2),
                expected_dot,
                "f8_dot_stats_scalar mismatch at len={len}"
            );
        }
    }

    #[test]
    fn test_f8_stats_max_byte_multi_block_no_overflow() {
        let d1 = vec![255u8; F8_BLOCK_LEN * 2 + 17];
        let d2 = vec![255u8; F8_BLOCK_LEN * 2 + 17];
        let len = d1.len() as u64;
        let expected = (len * 255, len * 255, len * 65025, len * 65025, len * 65025);
        assert_eq!(f8_stats(&d1, &d2), expected);
        assert_eq!(f8_stats_scalar(&d1, &d2), expected);
        assert_eq!(f8_dot_stats(&d1, &d2), (expected.0, expected.1, expected.4));
        assert_eq!(
            f8_dot_stats_scalar(&d1, &d2),
            (expected.0, expected.1, expected.4)
        );
    }

    fn reference_f8_stats(d1: &[u8], d2: &[u8]) -> (u64, u64, u64, u64, u64) {
        let (mut s1, mut s2, mut sq1, mut sq2, mut dot) = (0u64, 0u64, 0u64, 0u64, 0u64);
        for (&b1, &b2) in d1.iter().zip(d2.iter()) {
            let q1 = b1 as u64;
            let q2 = b2 as u64;
            s1 += q1;
            s2 += q2;
            sq1 += q1 * q1;
            sq2 += q2 * q2;
            dot += q1 * q2;
        }
        (s1, s2, sq1, sq2, dot)
    }
}
