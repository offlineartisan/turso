use super::{check_distance_operands, f8_stats, simsimd_or_rust};
use crate::{
    vector::vector_types::{Vector, VectorSparse, VectorType},
    LimboError, Result,
};

pub(in crate::vector) fn vector_distance_l2(v1: &Vector, v2: &Vector) -> Result<f64> {
    check_distance_operands(v1, v2)?;
    match v1.vector_type {
        VectorType::Float32Dense => Ok(vector_f32_distance_l2_simsimd(
            v1.as_f32_slice(),
            v2.as_f32_slice(),
        )),
        VectorType::Float64Dense => Ok(vector_f64_distance_l2_simsimd(
            v1.as_f64_slice(),
            v2.as_f64_slice(),
        )),
        VectorType::Float32Sparse => Ok(vector_f32_sparse_distance_l2(
            v1.as_f32_sparse(),
            v2.as_f32_sparse(),
        )),
        VectorType::Float1Bit => Err(LimboError::ConversionError(
            "L2 distance is not supported for float1bit vectors".to_string(),
        )),
        VectorType::Float8 => Ok(vector_f8_distance_l2(v1, v2)),
    }
}

fn vector_f8_distance_l2(v1: &Vector, v2: &Vector) -> f64 {
    let (data1, alpha1, shift1) = v1.as_f8_data();
    let (data2, alpha2, shift2) = v2.as_f8_data();
    let stats = f8_stats(data1, data2);
    f8_l2_from_stats(v1.dims, alpha1, shift1, alpha2, shift2, stats)
}

/// Computes L2 distance from the integer sums of two quantized Float8 vectors.
///
/// Uses the symmetric variance/covariance identity:
/// `d * sum(((a1*q1 + s1) - (a2*q2 + s2))^2)`
/// `= a1*a2*(v1 + v2 - 2*cov) + 0.5*(a1 - a2)*((a1 + a2)*(v1 - v2) + (a1 - a2)*(v1 + v2)) + dm^2`,
/// where `vk = d*sumsqk - sumk^2`, `cov = d*doti - sum1*sum2`, and
/// `dm = 0.5*((a1 + a2)*(sum1 - sum2) + (a1 - a2)*(sum1 + sum2)) + (s1 - s2)*d`.
///
/// Expanding in terms of exact integer variances and `(a1 - a2)` avoids catastrophic
/// cancellation when `shift` is large or the two vectors are close, and keeps the result
/// bit-exact symmetric when swapping `v1` and `v2`.
fn f8_l2_from_stats(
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

    // For dims <= 1 << 22, dims * sumsq <= dims^2 * 65025 <= 1.14e18 < i64::MAX / 4,
    // so v1, v2, cov, v1 + v2 - 2*cov, v1 - v2, and v1 + v2 all fit in signed i64.
    let (v_diff, v_sub, v_add, s_sub, s_add) = if dims <= (1 << 22) {
        let du = dims as u64;
        let v1 = (du * sumsq1 - sum1 * sum1) as i64;
        let v2 = (du * sumsq2 - sum2 * sum2) as i64;
        let cov = (du * doti) as i64 - (sum1 * sum2) as i64;
        (
            (v1 + v2 - 2 * cov) as f64,
            (v1 - v2) as f64,
            (v1 + v2) as f64,
            (sum1 as i64 - sum2 as i64) as f64,
            (sum1 + sum2) as f64,
        )
    } else {
        let du = dims as u128;
        let v1 = (du * sumsq1 as u128 - (sum1 as u128) * (sum1 as u128)) as i128;
        let v2 = (du * sumsq2 as u128 - (sum2 as u128) * (sum2 as u128)) as i128;
        let cov = (du * doti as u128) as i128 - (sum1 as i128) * (sum2 as i128);
        (
            (v1 + v2 - 2 * cov) as f64,
            (v1 - v2) as f64,
            (v1 + v2) as f64,
            (sum1 as i128 - sum2 as i128) as f64,
            (sum1 as u128 + sum2 as u128) as f64,
        )
    };

    let da = a1 - a2;
    let sa = a1 + a2;
    let dm = 0.5 * (sa * s_sub + da * s_add) + (s1 - s2) * d;
    let num = a1 * a2 * v_diff + 0.5 * da * (sa * v_sub + da * v_add) + dm * dm;
    // Clamp tiny negative floating-point rounding residue without swallowing NaN.
    if num < 0.0 {
        0.0
    } else {
        (num / d).sqrt()
    }
}

fn vector_f32_distance_l2_simsimd(v1: &[f32], v2: &[f32]) -> f64 {
    simsimd_or_rust!(
        <f32 as simsimd::SpatialSimilarity>::euclidean(v1, v2).unwrap_or(f64::NAN),
        vector_f32_distance_l2_rust(v1, v2)
    )
}

// Accumulate in f64 like the sparse path, so that dense and sparse results
// agree on builds without simsimd.
#[allow(dead_code)]
fn vector_f32_distance_l2_rust(v1: &[f32], v2: &[f32]) -> f64 {
    let sum = v1
        .iter()
        .zip(v2.iter())
        .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
        .sum::<f64>();
    sum.sqrt()
}

fn vector_f64_distance_l2_simsimd(v1: &[f64], v2: &[f64]) -> f64 {
    simsimd_or_rust!(
        <f64 as simsimd::SpatialSimilarity>::euclidean(v1, v2).unwrap_or(f64::NAN),
        vector_f64_distance_l2_rust(v1, v2)
    )
}

#[allow(dead_code)]
fn vector_f64_distance_l2_rust(v1: &[f64], v2: &[f64]) -> f64 {
    let sum = v1
        .iter()
        .zip(v2.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>();
    sum.sqrt()
}

fn vector_f32_sparse_distance_l2(v1: VectorSparse<f32>, v2: VectorSparse<f32>) -> f64 {
    let mut v1_pos = 0;
    let mut v2_pos = 0;
    // Accumulate in f64 like the sparse dot product: an f32 sum over many
    // elements loses about 1e-6 of precision.
    let mut sum = 0.0f64;
    while v1_pos < v1.idx.len() && v2_pos < v2.idx.len() {
        if v1.idx[v1_pos] == v2.idx[v2_pos] {
            sum += (v1.values[v1_pos] as f64 - v2.values[v2_pos] as f64).powi(2);
            v1_pos += 1;
            v2_pos += 1;
        } else if v1.idx[v1_pos] < v2.idx[v2_pos] {
            sum += (v1.values[v1_pos] as f64).powi(2);
            v1_pos += 1;
        } else {
            sum += (v2.values[v2_pos] as f64).powi(2);
            v2_pos += 1;
        }
    }
    while v1_pos < v1.idx.len() {
        sum += (v1.values[v1_pos] as f64).powi(2);
        v1_pos += 1;
    }
    while v2_pos < v2.idx.len() {
        sum += (v2.values[v2_pos] as f64).powi(2);
        v2_pos += 1;
    }
    sum.sqrt()
}

#[cfg(test)]
mod tests {
    use quickcheck_macros::quickcheck;

    use crate::vector::{
        operations::convert::vector_convert, vector_types::tests::ArbitraryVector,
    };

    use super::*;

    #[test]
    fn test_vector_distance_l2_f32_another() {
        let vectors = [
            (0..8).map(|x| x as f32).collect::<Vec<f32>>(),
            (1..9).map(|x| x as f32).collect::<Vec<f32>>(),
            (2..10).map(|x| x as f32).collect::<Vec<f32>>(),
            (3..11).map(|x| x as f32).collect::<Vec<f32>>(),
        ];
        let query = (2..10).map(|x| x as f32).collect::<Vec<f32>>();

        let expected: Vec<f64> = vec![
            32.0_f64.sqrt(),
            8.0_f64.sqrt(),
            0.0_f64.sqrt(),
            8.0_f64.sqrt(),
        ];
        let results = vectors
            .iter()
            .map(|v| vector_f32_distance_l2_rust(&query, v))
            .collect::<Vec<f64>>();
        assert_eq!(results, expected);
    }

    #[test]
    fn test_vector_distance_l2_odd_len() {
        let v = (0..5).map(|x| x as f32).collect::<Vec<f32>>();
        let query = (2..7).map(|x| x as f32).collect::<Vec<f32>>();
        assert_eq!(vector_f32_distance_l2_rust(&v, &query), 20.0_f64.sqrt());
    }

    #[test]
    fn test_vector_distance_l2_f32() {
        assert_eq!(vector_f32_distance_l2_rust(&[], &[]), 0.0);
        assert_eq!(
            vector_f32_distance_l2_rust(&[1.0, 2.0], &[0.0, 0.0]),
            (1f64 + 2f64 * 2f64).sqrt()
        );
        assert_eq!(vector_f32_distance_l2_rust(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
        assert_eq!(
            vector_f32_distance_l2_rust(&[1.0, 2.0], &[-1.0, -2.0]),
            (2f64 * 2f64 + 4f64 * 4f64).sqrt()
        );
        assert_eq!(
            vector_f32_distance_l2_rust(&[1.0, 2.0], &[-2.0, 1.0]),
            (3f64 * 3f64 + 1f64 * 1f64).sqrt()
        );
    }

    #[test]
    fn test_vector_distance_l2_f64() {
        assert_eq!(vector_f64_distance_l2_rust(&[], &[]), 0.0);
        assert_eq!(
            vector_f64_distance_l2_rust(&[1.0, 2.0], &[0.0, 0.0]),
            (1f64 + 2f64 * 2f64).sqrt()
        );
        assert_eq!(vector_f64_distance_l2_rust(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
        assert_eq!(
            vector_f64_distance_l2_rust(&[1.0, 2.0], &[-1.0, -2.0]),
            (2f64 * 2f64 + 4f64 * 4f64).sqrt()
        );
        assert_eq!(
            vector_f64_distance_l2_rust(&[1.0, 2.0], &[-2.0, 1.0]),
            (3f64 * 3f64 + 1f64 * 1f64).sqrt()
        );
    }

    #[test]
    fn test_vector_distance_l2_f32_sparse() {
        assert!(
            (vector_f32_sparse_distance_l2(
                VectorSparse {
                    idx: &[0, 1],
                    values: &[1.0, 2.0]
                },
                VectorSparse {
                    idx: &[1, 2],
                    values: &[1.0, 3.0]
                },
            ) - vector_f32_distance_l2_rust(&[1.0, 2.0, 0.0], &[0.0, 1.0, 3.0]))
            .abs()
                < 1e-7
        );
    }

    #[quickcheck]
    fn prop_vector_distance_l2_dense_vs_sparse(
        v1: ArbitraryVector<100>,
        v2: ArbitraryVector<100>,
    ) -> bool {
        // Dense uses simsimd when it is available, which sums in f32 lanes, so
        // the two paths agree only to f32 precision. L2 distances here reach
        // about 40, so the tolerance is relative.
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
        let d1 = vector_distance_l2(&v1, &v2).unwrap();

        let sparse1 = vector_convert(v1, VectorType::Float32Sparse).unwrap();
        let sparse2 = vector_convert(v2, VectorType::Float32Sparse).unwrap();
        let d2 = vector_f32_sparse_distance_l2(sparse1.as_f32_sparse(), sparse2.as_f32_sparse());

        (d1.is_nan() && d2.is_nan()) || (d1 - d2).abs() < 1e-6 * d1.max(1.0)
    }

    /// The f32 Rust paths add the same f64 terms in the same order as the f64
    /// Rust path, so they give the same result.
    #[quickcheck]
    fn prop_vector_distance_l2_f32_rust_paths_vs_f64(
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
        let fallback = vector_f32_distance_l2_rust(v1.as_f32_slice(), v2.as_f32_slice());
        let f64_1: Vec<f64> = v1.as_f32_slice().iter().map(|&x| x as f64).collect();
        let f64_2: Vec<f64> = v2.as_f32_slice().iter().map(|&x| x as f64).collect();
        let reference = vector_f64_distance_l2_rust(&f64_1, &f64_2);

        let sparse1 = vector_convert(v1, VectorType::Float32Sparse).unwrap();
        let sparse2 = vector_convert(v2, VectorType::Float32Sparse).unwrap();
        let sparse =
            vector_f32_sparse_distance_l2(sparse1.as_f32_sparse(), sparse2.as_f32_sparse());

        sparse == reference && fallback == reference
    }

    #[quickcheck]
    fn prop_vector_distance_l2_rust_vs_simsimd_f32(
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
        let d1 = vector_f32_distance_l2_rust(v1.as_f32_slice(), v2.as_f32_slice());
        let d2 = vector_f32_distance_l2_simsimd(v1.as_f32_slice(), v2.as_f32_slice());
        (d1.is_nan() && d2.is_nan()) || (d1 - d2).abs() < 1e-4
    }

    #[quickcheck]
    fn prop_vector_distance_l2_rust_vs_simsimd_f64(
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
        let d1 = vector_f64_distance_l2_rust(v1.as_f64_slice(), v2.as_f64_slice());
        let d2 = vector_f64_distance_l2_simsimd(v1.as_f64_slice(), v2.as_f64_slice());
        (d1.is_nan() && d2.is_nan()) || (d1 - d2).abs() < 1e-6
    }

    /// Float8 L2 distance matches dequantized Float32 L2 distance.
    #[quickcheck]
    fn prop_vector_distance_l2_f8_vs_dequantized(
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
        let d_f8 = vector_distance_l2(&v1_f8, &v2_f8).unwrap();
        let v1_deq = vector_convert(v1_f8, VectorType::Float32Dense).unwrap();
        let v2_deq = vector_convert(v2_f8, VectorType::Float32Dense).unwrap();
        let d_deq = vector_distance_l2(&v1_deq, &v2_deq).unwrap();
        (d_f8.is_nan() && d_deq.is_nan()) || (d_f8 - d_deq).abs() < 1e-4
    }

    /// Float1Bit L2 distance returns an error.
    #[test]
    fn test_vector_distance_l2_1bit_error() {
        let v1 = Vector::from_1bit(4, crate::alloc::vec![0b1010]);
        let v2 = Vector::from_1bit(4, crate::alloc::vec![0b0101]);
        assert!(vector_distance_l2(&v1, &v2).is_err());
    }

    #[test]
    fn test_vector_distance_l2_f8_edge_cases_and_symmetry() {
        let empty = super::super::make_f8_vector(&[], 1.0, 0.0);
        assert_eq!(vector_distance_l2(&empty, &empty).unwrap(), 0.0);

        // Identical non-trivial vectors with large shift must give exact 0.0.
        let q1: Vec<u8> = (0..1536).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
        let same = super::super::make_f8_vector(&q1, 0.0125, 1_000_000.0);
        assert_eq!(vector_distance_l2(&same, &same).unwrap(), 0.0);

        // Near-equal vectors with large shift and 1-ULP alpha difference:
        // tests cancellation resistance and bit-exact symmetry.
        let mut q2 = q1.clone();
        q2[777] = q2[777].wrapping_add(1);
        let a1 = 0.0125f32;
        let a2 = f32::from_bits(a1.to_bits() + 1);
        let v1 = super::super::make_f8_vector(&q1, a1, 1_000_000.0);
        let v2 = super::super::make_f8_vector(&q2, a2, 1_000_000.0);
        let d12 = vector_distance_l2(&v1, &v2).unwrap();
        let d21 = vector_distance_l2(&v2, &v1).unwrap();
        let expected = reference_f8_l2(&v1, &v2);
        assert_eq!(
            d12.to_bits(),
            d21.to_bits(),
            "L2 must be bit-exact symmetric"
        );
        assert!(
            (d12 - expected).abs() <= 1e-10 * expected.max(1.0),
            "L2 cancellation drift: got {d12}, expected {expected}"
        );

        // NaN parameter must propagate NaN rather than clamping to 0.0.
        let nan_vec = super::super::make_f8_vector(&[1, 2, 3, 4], f32::NAN, 0.0);
        let ok_vec = super::super::make_f8_vector(&[1, 2, 3, 4], 1.0, 0.0);
        assert!(vector_distance_l2(&nan_vec, &ok_vec).unwrap().is_nan());
    }

    #[test]
    fn test_vector_distance_l2_f8_wide_i128_fallback() {
        // Exercises the dims > (1 << 22) i128 fallback directly:
        // v1 has half 0s and half 1s with alpha=1, shift=0; v2 is all 0s with alpha=2, shift=0.
        // Sum of squared differences = (dims / 2) * 1^2.
        let dims = (1usize << 22) + 2;
        let half = (dims / 2) as u64;
        let stats = (half, 0, half, 0, 0);
        let dist = f8_l2_from_stats(dims, 1.0, 0.0, 2.0, 0.0, stats);
        let expected = (half as f64).sqrt();
        assert!(
            (dist - expected).abs() <= 1e-9 * expected,
            "wide i128 fallback drift: got {dist}, expected {expected}"
        );

        // Also test non-zero cov in i128 fallback: v1 = q, v2 = 2*q (alpha2 = 2, alpha1 = 1)
        // for half 1s, half 0s => diff = (1 - 2)^2 on `half` entries => same sqrt(half).
        let stats_same_q = (half, half, half, half, half);
        let dist_cov = f8_l2_from_stats(dims, 1.0, 0.0, 2.0, 0.0, stats_same_q);
        assert!(
            (dist_cov - expected).abs() <= 1e-9 * expected,
            "wide i128 cov fallback drift: got {dist_cov}, expected {expected}"
        );
    }

    fn reference_f8_l2(v1: &Vector, v2: &Vector) -> f64 {
        let (d1, a1, s1) = v1.as_f8_data();
        let (d2, a2, s2) = v2.as_f8_data();
        let mut sum = 0.0f64;
        for (&q1, &q2) in d1.iter().zip(d2.iter()) {
            let diff = (a1 as f64 * q1 as f64 + s1 as f64) - (a2 as f64 * q2 as f64 + s2 as f64);
            sum += diff * diff;
        }
        sum.sqrt()
    }
}
