use super::{check_distance_operands, hamming_distance, simsimd_or_rust};
use crate::{
    vector::vector_types::{Vector, VectorSparse, VectorType},
    Result,
};

pub(in crate::vector) fn vector_distance_cos(v1: &Vector, v2: &Vector) -> Result<f64> {
    check_distance_operands(v1, v2)?;
    match v1.vector_type {
        VectorType::Float32Dense => Ok(vector_f32_distance_cos_simsimd(
            v1.as_f32_slice(),
            v2.as_f32_slice(),
        )),
        VectorType::Float64Dense => Ok(vector_f64_distance_cos_simsimd(
            v1.as_f64_slice(),
            v2.as_f64_slice(),
        )),
        VectorType::Float32Sparse => Ok(vector_f32_sparse_distance_cos(
            v1.as_f32_sparse(),
            v2.as_f32_sparse(),
        )),
        // For 1-bit vectors, cosine distance returns hamming distance (matching libsql)
        VectorType::Float1Bit => Ok(hamming_distance(v1, v2) as f64),
        VectorType::Float8 => Ok(vector_f8_distance_cos(v1, v2)),
    }
}

fn vector_f8_distance_cos(v1: &Vector, v2: &Vector) -> f64 {
    let (data1, alpha1, shift1) = v1.as_f8_data();
    let (data2, alpha2, shift2) = v2.as_f8_data();
    let dims = v1.dims;

    let (mut sum1, mut sum2, mut sumsq1, mut sumsq2, mut doti) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for i in 0..dims {
        let q1 = data1[i] as u64;
        let q2 = data2[i] as u64;
        sum1 += q1;
        sum2 += q2;
        sumsq1 += q1 * q1;
        sumsq2 += q2 * q2;
        doti += q1 * q2;
    }

    f8_cos_from_stats(
        dims,
        alpha1,
        shift1,
        alpha2,
        shift2,
        (sum1, sum2, sumsq1, sumsq2, doti),
    )
}

/// Computes cosine distance from the integer sums of two quantized Float8 vectors.
///
/// Uses the variance/covariance identity `d * sum((a*q + s)^2) = a^2 * (d*sumsq - sum^2) +
/// (a*sum + s*d)^2` so each norm is a sum of non-negative terms and cannot cancel below zero.
/// Zero-vector handling matches `simsimd` and the `f32`/`f64` Rust fallbacks: `0.0` when both
/// vectors are zero, and `1.0` when one is zero or the dot product is zero.
fn f8_cos_from_stats(
    dims: usize,
    alpha1: f32,
    shift1: f32,
    alpha2: f32,
    shift2: f32,
    (sum1, sum2, sumsq1, sumsq2, doti): (u64, u64, u64, u64, u64),
) -> f64 {
    if dims == 0 {
        return 0.0;
    }

    let a1 = alpha1 as f64;
    let a2 = alpha2 as f64;
    let s1 = shift1 as f64;
    let s2 = shift2 as f64;
    let d = dims as f64;

    // For dims <= 1 << 23, dims * sumsq <= dims^2 * 65025 <= 4.58e18 < i64::MAX,
    // so the exact integer variances and covariance fit in 64-bit hardware integers.
    let (var1, var2, cov) = if dims <= (1 << 23) {
        let du = dims as u64;
        (
            (du * sumsq1 - sum1 * sum1) as f64,
            (du * sumsq2 - sum2 * sum2) as f64,
            ((du * doti) as i64 - (sum1 * sum2) as i64) as f64,
        )
    } else {
        let du = dims as u128;
        (
            (du * sumsq1 as u128 - (sum1 as u128) * (sum1 as u128)) as f64,
            (du * sumsq2 as u128 - (sum2 as u128) * (sum2 as u128)) as f64,
            ((du * doti as u128) as i128 - (sum1 as i128) * (sum2 as i128)) as f64,
        )
    };

    let mean1 = a1 * sum1 as f64 + s1 * d;
    let mean2 = a2 * sum2 as f64 + s2 * d;
    let d_dot = a1 * a2 * cov + mean1 * mean2;
    let d_norm1 = a1 * a1 * var1 + mean1 * mean1;
    let d_norm2 = a2 * a2 * var2 + mean2 * mean2;

    // Matching simsimd and the f32/f64 Rust paths: two zero vectors have distance 0.0,
    // and any pair with dot == 0 (including a zero vector paired with a non-zero one,
    // since var == 0 && mean == 0 forces cov == 0 and d_dot == 0) has distance 1.0.
    // NaN inputs fail both equality checks and propagate NaN through the division.
    if d_norm1 == 0.0 && d_norm2 == 0.0 {
        return 0.0;
    }
    if d_dot == 0.0 {
        return 1.0;
    }

    1.0 - d_dot / (d_norm1 * d_norm2).sqrt()
}

fn vector_f32_distance_cos_simsimd(v1: &[f32], v2: &[f32]) -> f64 {
    simsimd_or_rust!(
        <f32 as simsimd::SpatialSimilarity>::cosine(v1, v2).unwrap_or(f64::NAN),
        vector_f32_distance_cos_rust(v1, v2)
    )
}

#[allow(dead_code)]
fn vector_f32_distance_cos_rust(v1: &[f32], v2: &[f32]) -> f64 {
    // Accumulate in f64 like the sparse path, so that dense and sparse results
    // agree on builds without simsimd. A single f32 sum over 100 elements
    // loses about 1e-6; simsimd splits the sum over f32 lanes, which loses less.
    let (mut dot, mut norm1, mut norm2) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in v1.iter().zip(v2.iter()) {
        let (a, b) = (a as f64, b as f64);
        dot += a * b;
        norm1 += a * a;
        norm2 += b * b;
    }
    // simsimd calls two zero vectors identical, and a zero vector maximally
    // distant from any other vector. Match it so the fallback and the SIMD
    // path agree.
    if norm1 == 0.0 && norm2 == 0.0 {
        return 0.0;
    }
    if dot == 0.0 {
        return 1.0;
    }
    1.0 - dot / (norm1 * norm2).sqrt()
}

fn vector_f64_distance_cos_simsimd(v1: &[f64], v2: &[f64]) -> f64 {
    simsimd_or_rust!(
        <f64 as simsimd::SpatialSimilarity>::cosine(v1, v2).unwrap_or(f64::NAN),
        vector_f64_distance_cos_rust(v1, v2)
    )
}

#[allow(dead_code)]
fn vector_f64_distance_cos_rust(v1: &[f64], v2: &[f64]) -> f64 {
    let (mut dot, mut norm1, mut norm2) = (0.0, 0.0, 0.0);
    for (a, b) in v1.iter().zip(v2.iter()) {
        dot += a * b;
        norm1 += a * a;
        norm2 += b * b;
    }
    // simsimd calls two zero vectors identical, and a zero vector maximally
    // distant from any other vector. Match it so the fallback and the SIMD
    // path agree.
    if norm1 == 0.0 && norm2 == 0.0 {
        return 0.0;
    }
    if dot == 0.0 {
        return 1.0;
    }
    1.0 - dot / (norm1 * norm2).sqrt()
}

fn vector_f32_sparse_distance_cos(v1: VectorSparse<f32>, v2: VectorSparse<f32>) -> f64 {
    let mut v1_pos = 0;
    let mut v2_pos = 0;
    // Accumulate in f64 like the sparse dot product: f32 sums over many
    // elements lose about 1e-6 of precision.
    let (mut dot, mut norm1, mut norm2) = (0.0f64, 0.0f64, 0.0f64);
    while v1_pos < v1.idx.len() && v2_pos < v2.idx.len() {
        let e1 = v1.values[v1_pos] as f64;
        let e2 = v2.values[v2_pos] as f64;
        if v1.idx[v1_pos] == v2.idx[v2_pos] {
            dot += e1 * e2;
            norm1 += e1 * e1;
            norm2 += e2 * e2;
            v1_pos += 1;
            v2_pos += 1;
        } else if v1.idx[v1_pos] < v2.idx[v2_pos] {
            norm1 += e1 * e1;
            v1_pos += 1;
        } else {
            norm2 += e2 * e2;
            v2_pos += 1;
        }
    }

    while v1_pos < v1.idx.len() {
        let e1 = v1.values[v1_pos] as f64;
        norm1 += e1 * e1;
        v1_pos += 1;
    }
    while v2_pos < v2.idx.len() {
        let e2 = v2.values[v2_pos] as f64;
        norm2 += e2 * e2;
        v2_pos += 1;
    }

    // Check for zero norms
    if norm1 == 0.0 || norm2 == 0.0 {
        return f64::NAN;
    }

    1.0 - dot / (norm1 * norm2).sqrt()
}

#[cfg(test)]
mod tests {
    use crate::vector::{
        operations::convert::vector_convert, vector_types::tests::ArbitraryVector,
    };

    use super::*;
    use quickcheck_macros::quickcheck;

    #[test]
    fn test_vector_distance_cos_f32() {
        assert_eq!(vector_f32_distance_cos_simsimd(&[], &[]), 0.0);
        assert_eq!(
            vector_f32_distance_cos_simsimd(&[1.0, 2.0], &[0.0, 0.0]),
            1.0
        );
        assert!(vector_f32_distance_cos_simsimd(&[1.0, 2.0], &[1.0, 2.0]).abs() < 1e-6);
        assert!((vector_f32_distance_cos_simsimd(&[1.0, 2.0], &[-1.0, -2.0]) - 2.0).abs() < 1e-6);
        assert!((vector_f32_distance_cos_simsimd(&[1.0, 2.0], &[-2.0, 1.0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_vector_distance_cos_f64() {
        assert_eq!(vector_f64_distance_cos_simsimd(&[], &[]), 0.0);
        assert_eq!(
            vector_f64_distance_cos_simsimd(&[1.0, 2.0], &[0.0, 0.0]),
            1.0
        );
        assert!(vector_f64_distance_cos_simsimd(&[1.0, 2.0], &[1.0, 2.0]).abs() < 1e-6);
        assert!((vector_f64_distance_cos_simsimd(&[1.0, 2.0], &[-1.0, -2.0]) - 2.0).abs() < 1e-6);
        assert!((vector_f64_distance_cos_simsimd(&[1.0, 2.0], &[-2.0, 1.0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_vector_distance_cos_f32_rust_zero_vectors() {
        assert_eq!(vector_f32_distance_cos_rust(&[], &[]), 0.0);
        assert_eq!(vector_f32_distance_cos_rust(&[1.0, 2.0], &[0.0, 0.0]), 1.0);
    }

    #[test]
    fn test_vector_distance_cos_f64_rust_zero_vectors() {
        assert_eq!(vector_f64_distance_cos_rust(&[], &[]), 0.0);
        assert_eq!(vector_f64_distance_cos_rust(&[1.0, 2.0], &[0.0, 0.0]), 1.0);
    }

    #[test]
    fn test_vector_distance_cos_f8_zero_vectors() {
        let empty1 = Vector::from_f8(0, crate::alloc::vec![], 0.0, 0.0).unwrap();
        let empty2 = Vector::from_f8(0, crate::alloc::vec![], 0.0, 0.0).unwrap();
        assert_eq!(vector_distance_cos(&empty1, &empty2).unwrap(), 0.0);

        let zero = vector_convert(
            Vector::from_f32(crate::alloc::vec![0.0, 0.0, 0.0]),
            VectorType::Float8,
        )
        .unwrap();
        let nonzero = vector_convert(
            Vector::from_f32(crate::alloc::vec![1.0, 2.0, 3.0]),
            VectorType::Float8,
        )
        .unwrap();
        let constant = vector_convert(
            Vector::from_f32(crate::alloc::vec![1.0, 1.0, 1.0]),
            VectorType::Float8,
        )
        .unwrap();

        assert_eq!(vector_distance_cos(&zero, &zero).unwrap(), 0.0);
        assert_eq!(vector_distance_cos(&nonzero, &zero).unwrap(), 1.0);
        assert_eq!(vector_distance_cos(&zero, &nonzero).unwrap(), 1.0);
        assert_eq!(vector_distance_cos(&constant, &zero).unwrap(), 1.0);

        // A quantized vector whose affine values evaluate to exact zero with non-zero alpha.
        let shifted_zero = Vector::from_f8(3, crate::alloc::vec![2, 2, 2], 0.5, -1.0).unwrap();
        assert_eq!(vector_distance_cos(&shifted_zero, &zero).unwrap(), 0.0);
        assert_eq!(vector_distance_cos(&shifted_zero, &nonzero).unwrap(), 1.0);

        // Two non-zero orthogonal vectors have dot == 0 and cosine distance 1.0.
        let e1 = vector_convert(
            Vector::from_f32(crate::alloc::vec![1.0, 0.0]),
            VectorType::Float8,
        )
        .unwrap();
        let e2 = vector_convert(
            Vector::from_f32(crate::alloc::vec![0.0, 1.0]),
            VectorType::Float8,
        )
        .unwrap();
        assert_eq!(vector_distance_cos(&e1, &e2).unwrap(), 1.0);

        // NaN parameters must still propagate NaN rather than matching zero guards.
        let nan_vec = Vector::from_f8(3, crate::alloc::vec![0, 1, 2], f32::NAN, 0.0).unwrap();
        assert!(vector_distance_cos(&nan_vec, &zero).unwrap().is_nan());
        assert!(vector_distance_cos(&zero, &nan_vec).unwrap().is_nan());
        assert!(vector_distance_cos(&nan_vec, &nonzero).unwrap().is_nan());
    }

    #[test]
    fn test_vector_distance_cos_f8_norm_cancellation() {
        // Expanded `a^2 * sumsq + 2 * a * s * sum + s^2 * d` cancels to -2.84e-14 here,
        // causing `(norm1 * norm2).sqrt()` to return NaN.
        let v1 = Vector::from_f8(10, crate::alloc::vec![11; 10], 1.0 / 3.0, -11.0 / 3.0).unwrap();
        let v2 = Vector::from_f8(
            10,
            crate::alloc::vec![0, 128, 255, 0, 128, 255, 0, 128, 255, 1],
            0.5,
            1.0,
        )
        .unwrap();

        let got = vector_distance_cos(&v1, &v2).unwrap();
        let d1 = vector_convert(
            Vector::from_f8(10, crate::alloc::vec![11; 10], 1.0 / 3.0, -11.0 / 3.0).unwrap(),
            VectorType::Float64Dense,
        )
        .unwrap();
        let d2 = vector_convert(
            Vector::from_f8(
                10,
                crate::alloc::vec![0, 128, 255, 0, 128, 255, 0, 128, 255, 1],
                0.5,
                1.0,
            )
            .unwrap(),
            VectorType::Float64Dense,
        )
        .unwrap();
        let expected = vector_f64_distance_cos_rust(d1.as_f64_slice(), d2.as_f64_slice());

        assert!(got.is_finite(), "expected finite distance, got {got}");
        assert!(
            (got - expected).abs() < 1e-12,
            "got {got} expected {expected}"
        );

        let self_dist = vector_distance_cos(&v1, &v1).unwrap();
        assert!(
            self_dist.is_finite() && self_dist.abs() < 1e-12,
            "expected ~0.0 self-distance, got {self_dist}"
        );
    }

    #[test]
    fn test_vector_distance_cos_f8_large_dims_u128_path() {
        // Synthetic stats for two identical alternating [0, 255] vectors with dims > 1 << 23,
        // exercising the u128 variance/covariance branch without allocating 16 MiB.
        let half: u64 = (1 << 22) + 1;
        let dims = (half * 2) as usize;
        let sum1 = half * 255;
        let sumsq1 = half * 255 * 255;
        let same = f8_cos_from_stats(
            dims,
            1.0,
            -127.5,
            1.0,
            -127.5,
            (sum1, sum1, sumsq1, sumsq1, sumsq1),
        );
        assert!(same.abs() < 1e-12, "expected ~0.0, got {same}");

        // Opposite alternating vectors ([0, 255] vs [255, 0]) have doti = 0 and distance 2.0.
        let opposite = f8_cos_from_stats(
            dims,
            1.0,
            -127.5,
            1.0,
            -127.5,
            (sum1, sum1, sumsq1, sumsq1, 0),
        );
        assert!(
            (opposite - 2.0).abs() < 1e-12,
            "expected ~2.0, got {opposite}"
        );
    }

    #[test]
    fn test_vector_distance_cos_f32_sparse() {
        assert!(
            (vector_f32_sparse_distance_cos(
                VectorSparse {
                    idx: &[0, 1],
                    values: &[1.0, 2.0]
                },
                VectorSparse {
                    idx: &[1, 2],
                    values: &[1.0, 3.0]
                },
            ) - vector_f32_distance_cos_simsimd(&[1.0, 2.0, 0.0], &[0.0, 1.0, 3.0]))
            .abs()
                < 1e-7
        );
    }

    /// Inputs for which prop_vector_distance_cos_dense_vs_sparse failed on
    /// x86_64 CI: the sparse path summed in f32 and was 1.2e-6 from simsimd.
    #[test]
    fn test_vector_distance_cos_f8_inputs_from_ci() {
        let v1 = f8_vector(&[
            124, 191, 191, 124, 124, 191, 124, 124, 221, 124, 191, 191, 191, 191, 191, 191, 17,
            124, 87, 124, 191, 191, 124, 191, 191, 0, 124, 191, 124, 124, 124, 124, 124, 191, 191,
            191, 191, 191, 124, 191, 124, 124, 157, 191, 124, 124, 191, 124, 191, 191, 191, 191,
            191, 191, 191, 124, 124, 191, 191, 191, 124, 191, 124, 191, 191, 124, 191, 124, 191,
            124, 124, 191, 191, 191, 124, 124, 191, 124, 124, 191, 124, 191, 191, 124, 191, 191,
            124, 124, 167, 191, 191, 255, 124, 124, 191, 74, 191, 191, 191, 191, 107, 177, 116, 60,
            186, 124, 54, 192,
        ]);
        let v2 = f8_vector(&[
            211, 211, 211, 211, 211, 93, 93, 211, 211, 93, 211, 93, 93, 211, 211, 211, 93, 211,
            211, 211, 211, 211, 93, 211, 93, 61, 211, 29, 93, 93, 93, 211, 93, 255, 93, 93, 211,
            211, 93, 211, 242, 211, 93, 211, 93, 211, 211, 93, 93, 211, 211, 93, 93, 93, 211, 93,
            0, 93, 93, 93, 211, 93, 211, 251, 93, 211, 211, 211, 211, 93, 211, 211, 93, 211, 211,
            211, 211, 211, 211, 211, 93, 93, 211, 93, 93, 211, 211, 93, 93, 211, 211, 211, 211, 93,
            211, 229, 211, 211, 211, 211, 83, 83, 11, 60, 0, 144, 229, 191,
        ]);
        let d = f32_cos_paths(v1, v2);
        assert_eq!(d.sparse, d.reference);
        assert_eq!(d.fallback, d.reference);
        assert!(
            (d.dense - d.sparse).abs() < 1e-6,
            "dense {:e} sparse {:e} delta {:e}",
            d.dense,
            d.sparse,
            (d.dense - d.sparse).abs()
        );
    }

    #[quickcheck]
    fn prop_vector_distance_cos_dense_vs_sparse(
        v1: ArbitraryVector<100>,
        v2: ArbitraryVector<100>,
    ) -> bool {
        let d = f32_cos_paths(
            v1.try_into().expect("generated vector must be valid"),
            v2.try_into().expect("generated vector must be valid"),
        );
        (d.dense.is_nan() && d.sparse.is_nan()) || (d.dense - d.sparse).abs() < 1e-6
    }

    /// The f32 Rust paths add the same f64 terms in the same order as the f64
    /// Rust path, so they give the same result. This does not depend on which
    /// simsimd kernel the CPU uses.
    #[quickcheck]
    fn prop_vector_distance_cos_f32_rust_paths_vs_f64(
        v1: ArbitraryVector<100>,
        v2: ArbitraryVector<100>,
    ) -> bool {
        let d = f32_cos_paths(
            v1.try_into().expect("generated vector must be valid"),
            v2.try_into().expect("generated vector must be valid"),
        );
        d.sparse == d.reference && d.fallback == d.reference
    }

    /// Cosine distances of the same values through each f32 path, and through
    /// the f64 Rust path as the reference.
    struct F32CosPaths {
        /// `vector_distance_cos` on Float32Dense: simsimd, or the fallback.
        dense: f64,
        fallback: f64,
        sparse: f64,
        reference: f64,
    }

    fn f32_cos_paths(v1: Vector<'static>, v2: Vector<'static>) -> F32CosPaths {
        let v1 = vector_convert(v1, VectorType::Float32Dense).unwrap();
        let v2 = vector_convert(v2, VectorType::Float32Dense).unwrap();
        let dense = vector_distance_cos(&v1, &v2).unwrap();
        let fallback = vector_f32_distance_cos_rust(v1.as_f32_slice(), v2.as_f32_slice());
        let f64_1: Vec<f64> = v1.as_f32_slice().iter().map(|&x| x as f64).collect();
        let f64_2: Vec<f64> = v2.as_f32_slice().iter().map(|&x| x as f64).collect();
        let reference = vector_f64_distance_cos_rust(&f64_1, &f64_2);
        let sparse1 = vector_convert(v1, VectorType::Float32Sparse).unwrap();
        let sparse2 = vector_convert(v2, VectorType::Float32Sparse).unwrap();
        let sparse =
            vector_f32_sparse_distance_cos(sparse1.as_f32_sparse(), sparse2.as_f32_sparse());
        F32CosPaths {
            dense,
            fallback,
            sparse,
            reference,
        }
    }

    /// Builds a Float8 vector from the 100 quantized bytes, alpha and shift
    /// that `ArbitraryVector<100>` prints.
    fn f8_vector(data: &[u8; 108]) -> Vector<'static> {
        let mut quantized = crate::alloc::vec![];
        quantized.extend_from_slice(&data[..100]);
        let alpha = f32::from_le_bytes(data[100..104].try_into().unwrap());
        let shift = f32::from_le_bytes(data[104..108].try_into().unwrap());
        Vector::from_f8(100, quantized, alpha, shift).unwrap()
    }

    /// simsimd sums f32 in f32 lanes and, without AVX-512, normalizes from an
    /// approximate reciprocal square root, so it differs from the f64 fallback.
    #[quickcheck]
    fn prop_vector_distance_cos_rust_vs_simsimd_f32(
        v1: ArbitraryVector<100>,
        v2: ArbitraryVector<100>,
    ) -> bool {
        let v1 = vector_convert(
            v1.try_into().expect("generated vector must be valid"),
            VectorType::Float32Dense,
        )
        .unwrap();
        let v2 = vector_convert(
            v2.try_into().expect("generated vector must be valid"),
            VectorType::Float32Dense,
        )
        .unwrap();
        let d1 = vector_f32_distance_cos_rust(v1.as_f32_slice(), v2.as_f32_slice());
        let d2 = vector_f32_distance_cos_simsimd(v1.as_f32_slice(), v2.as_f32_slice());
        println!("d1 vs d2: {d1} vs {d2}");
        (d1.is_nan() && d2.is_nan()) || (d1 - d2).abs() < 1e-4
    }

    #[quickcheck]
    fn prop_vector_distance_cos_rust_vs_simsimd_f64(
        v1: ArbitraryVector<100>,
        v2: ArbitraryVector<100>,
    ) -> bool {
        let v1 = vector_convert(
            v1.try_into().expect("generated vector must be valid"),
            VectorType::Float64Dense,
        )
        .unwrap();
        let v2 = vector_convert(
            v2.try_into().expect("generated vector must be valid"),
            VectorType::Float64Dense,
        )
        .unwrap();
        let d1 = vector_f64_distance_cos_rust(v1.as_f64_slice(), v2.as_f64_slice());
        let d2 = vector_f64_distance_cos_simsimd(v1.as_f64_slice(), v2.as_f64_slice());
        println!("d1 vs d2: {d1} vs {d2}");
        (d1.is_nan() && d2.is_nan()) || (d1 - d2).abs() < 1e-6
    }

    /// Float8 optimized cosine distance matches dequantized Float32 cosine distance.
    #[quickcheck]
    fn prop_vector_distance_cos_f8_vs_dequantized(
        v1: ArbitraryVector<100>,
        v2: ArbitraryVector<100>,
    ) -> bool {
        let v1 = vector_convert(
            v1.try_into().expect("generated vector must be valid"),
            VectorType::Float32Dense,
        )
        .unwrap();
        let v2 = vector_convert(
            v2.try_into().expect("generated vector must be valid"),
            VectorType::Float32Dense,
        )
        .unwrap();
        let v1_f8 = vector_convert(v1, VectorType::Float8).unwrap();
        let v2_f8 = vector_convert(v2, VectorType::Float8).unwrap();
        let d_f8 = vector_distance_cos(&v1_f8, &v2_f8).unwrap();
        let v1_deq = vector_convert(v1_f8, VectorType::Float32Dense).unwrap();
        let v2_deq = vector_convert(v2_f8, VectorType::Float32Dense).unwrap();
        let d_deq = vector_distance_cos(&v1_deq, &v2_deq).unwrap();
        (d_f8.is_nan() && d_deq.is_nan()) || (d_f8 - d_deq).abs() < 1e-4
    }

    /// Float1Bit cosine distance (hamming) matches dot-product relationship:
    /// hamming = (dims + dot_distance) / 2
    #[quickcheck]
    fn prop_vector_distance_cos_1bit_dot_relationship(
        v1: ArbitraryVector<100>,
        v2: ArbitraryVector<100>,
    ) -> bool {
        use crate::vector::operations::distance_dot::vector_distance_dot;
        let v1 = vector_convert(
            v1.try_into().expect("generated vector must be valid"),
            VectorType::Float1Bit,
        )
        .unwrap();
        let v2 = vector_convert(
            v2.try_into().expect("generated vector must be valid"),
            VectorType::Float1Bit,
        )
        .unwrap();
        let cos = vector_distance_cos(&v1, &v2).unwrap();
        let dot = vector_distance_dot(&v1, &v2).unwrap();
        // hamming = cos, dot = -(dims - 2*hamming), so cos = (dims + dot) / 2
        (cos - (100.0 + dot) / 2.0).abs() < 1e-10
    }
}
