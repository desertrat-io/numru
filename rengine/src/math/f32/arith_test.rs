#[cfg(test)]
mod tests {
    use crate::data::array::SignedF32Array;
    use crate::math;
    use crate::matrix::ops::Mode;

    fn get_fixture() -> (SignedF32Array, SignedF32Array) {
        (
            SignedF32Array::new(vec![1.0, 2.0, 3.0]),
            SignedF32Array::new(vec![4.0, 5.0, 6.0]),
        )
    }

    fn get_fixture_3() -> (SignedF32Array, SignedF32Array, SignedF32Array) {
        let left = SignedF32Array::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let middle = SignedF32Array::new(vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
        let right = SignedF32Array::new(vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        (left, middle, right)
    }

    // experimental assertion for accuracy of floating points
    // that have had unary operations done on them
    fn assert_close_slice(actual: &[f32], expected: &[f32]) {
        const EPSILON: f32 = 0.000_001;

        assert_eq!(actual.len(), expected.len());
        for i in 0..actual.len() {
            assert!(
                (actual[i] - expected[i]).abs() <= EPSILON,
                "expected index {i} to be close to {}, got {}",
                expected[i],
                actual[i],
            );
        }
    }

    fn get_fixture_unary() -> SignedF32Array {
        SignedF32Array::new(vec![-4.0, -1.0, 0.0, 1.0, 4.0, 9.0])
    }

    #[cfg(target_arch = "aarch64")]
    fn assert_round_32_simd(mode: Mode, cases: &[(f32, f32)]) {
        use crate::math::f32::arith::round;

        let inputs: Vec<_> = cases.iter().map(|&(x, _)| x).collect();
        let accelerated = round(SignedF32Array::new(inputs.clone()), mode);
        let normal = round(SignedF32Array::new(inputs), Mode::Normal);
        assert_eq!(accelerated.slice().len(), cases.len());
        assert_eq!(normal.slice().len(), cases.len());
        for (i, &(input, expected)) in cases.iter().enumerate() {
            let actual = accelerated.slice()[i];
            let scalar = normal.slice()[i];
            if expected.is_nan() {
                assert!(actual.is_nan() && scalar.is_nan(), "NaN at index {i}");
            } else {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "round({input:?}) at {i}"
                );
                assert_eq!(actual.to_bits(), scalar.to_bits(), "mode mismatch at {i}");
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_neon_nearest() {
        check_round_32_nearest(|cases| assert_round_32_simd(Mode::Neon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_par_neon_nearest() {
        check_round_32_nearest(|cases| assert_round_32_simd(Mode::ParNeon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    fn check_round_32_nearest(check: impl Fn(&[(f32, f32)])) {
        check(&[
            (1.2, 1.0),
            (-1.2, -1.0),
            (1.8, 2.0),
            (-1.8, -2.0),
            (3.0, 3.0),
            (-3.0, -3.0),
            (0.25, 0.0),
            (-0.25, -0.0),
        ]);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_neon_ties_to_even() {
        check_round_32_ties_to_even(|cases| assert_round_32_simd(Mode::Neon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_par_neon_ties_to_even() {
        check_round_32_ties_to_even(|cases| assert_round_32_simd(Mode::ParNeon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    fn check_round_32_ties_to_even(check: impl Fn(&[(f32, f32)])) {
        check(&[
            (0.5, 0.0),
            (-0.5, -0.0),
            (1.5, 2.0),
            (-1.5, -2.0),
            (2.5, 2.0),
            (-2.5, -2.0),
            (3.5, 4.0),
            (-3.5, -4.0),
        ]);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_neon_adjacent_to_ties() {
        check_round_32_adjacent_to_ties(|cases| assert_round_32_simd(Mode::Neon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_par_neon_adjacent_to_ties() {
        check_round_32_adjacent_to_ties(|cases| assert_round_32_simd(Mode::ParNeon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    fn check_round_32_adjacent_to_ties(check: impl Fn(&[(f32, f32)])) {
        for (tie, lower, upper) in [(0.5_f32, 0.0, 1.0), (1.5, 1.0, 2.0)] {
            let below = f32::from_bits(tie.to_bits() - 1);
            let above = f32::from_bits(tie.to_bits() + 1);
            check(&[
                (below, lower),
                (-below, -lower),
                (above, upper),
                (-above, -upper),
            ]);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_neon_signed_zeros_and_tiny_values() {
        check_round_32_signed_zeros_and_tiny_values(|cases| assert_round_32_simd(Mode::Neon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_par_neon_signed_zeros_and_tiny_values() {
        check_round_32_signed_zeros_and_tiny_values(|cases| assert_round_32_simd(Mode::ParNeon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    fn check_round_32_signed_zeros_and_tiny_values(check: impl Fn(&[(f32, f32)])) {
        let smallest = f32::from_bits(1);
        let largest = f32::from_bits(f32::MIN_POSITIVE.to_bits() - 1);
        check(&[
            (0.0, 0.0),
            (-0.0, -0.0),
            (smallest, 0.0),
            (-smallest, -0.0),
            (largest, 0.0),
            (-largest, -0.0),
            (f32::MIN_POSITIVE, 0.0),
            (-f32::MIN_POSITIVE, -0.0),
            (f32::EPSILON, 0.0),
            (-f32::EPSILON, -0.0),
            (0.49, 0.0),
            (-0.49, -0.0),
        ]);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_neon_large_values() {
        check_round_32_large_values(|cases| assert_round_32_simd(Mode::Neon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_par_neon_large_values() {
        check_round_32_large_values(|cases| assert_round_32_simd(Mode::ParNeon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    fn check_round_32_large_values(check: impl Fn(&[(f32, f32)])) {
        let mut cases = Vec::new();
        for (x, expected) in [
            (8_388_606.5, 8_388_606.0),
            (8_388_607.5, 8_388_608.0),
            (8_388_608.0, 8_388_608.0),
            (8_388_609.0, 8_388_609.0),
            (16_777_216.0, 16_777_216.0),
            (f32::MAX, f32::MAX),
        ] {
            cases.extend([(x, expected), (-x, -expected)]);
        }
        check(&cases);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_neon_non_finite() {
        check_round_32_non_finite(|cases| assert_round_32_simd(Mode::Neon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_par_neon_non_finite() {
        check_round_32_non_finite(|cases| assert_round_32_simd(Mode::ParNeon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    fn check_round_32_non_finite(check: impl Fn(&[(f32, f32)])) {
        check(&[
            (f32::INFINITY, f32::INFINITY),
            (-1.5, -2.0),
            (f32::NEG_INFINITY, f32::NEG_INFINITY),
            (f32::NAN, f32::NAN),
        ]);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_neon_nan_variants() {
        check_round_32_nan_variants(|cases| assert_round_32_simd(Mode::Neon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_par_neon_nan_variants() {
        check_round_32_nan_variants(|cases| assert_round_32_simd(Mode::ParNeon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    fn check_round_32_nan_variants(check: impl Fn(&[(f32, f32)])) {
        let bits = [0x7fc0_0001, 0xffc0_0001, 0x7f80_0001, 0xff80_0001];
        check(&bits.map(|b| (f32::from_bits(b), f32::NAN)));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_neon_short_inputs_and_tails() {
        check_round_32_short_inputs_and_tails(|cases| assert_round_32_simd(Mode::Neon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_par_neon_short_inputs_and_tails() {
        check_round_32_short_inputs_and_tails(|cases| assert_round_32_simd(Mode::ParNeon, cases));
    }

    #[cfg(target_arch = "aarch64")]
    fn check_round_32_short_inputs_and_tails(check: impl Fn(&[(f32, f32)])) {
        let cases = [
            (-0.5, -0.0),
            (2.5, 2.0),
            (-2.5, -2.0),
            (1.75, 2.0),
            (0.5, 0.0),
            (-0.25, -0.0),
            (4.5, 4.0),
            (-1.8, -2.0),
            (-2.5, -2.0),
            (f32::NAN, f32::NAN),
            (-0.5, -0.0),
        ];
        for len in 1..=cases.len() {
            check(&cases[..len]);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_round_32_par_neon_large_input_with_tail() {
        let pattern = [
            (-0.5, -0.0),
            (2.5, 2.0),
            (1.75, 2.0),
            (-3.5, -4.0),
            (f32::INFINITY, f32::INFINITY),
            (f32::NAN, f32::NAN),
            (-0.25, -0.0),
        ];
        let cases: Vec<_> = pattern.into_iter().cycle().take(65_539).collect();
        assert_round_32_simd(Mode::ParNeon, &cases);
    }

    #[cfg(target_arch = "aarch64")]
    mod floor_modes {
        use super::{Mode, SignedF32Array};
        use crate::math::f32::arith::floor;

        fn check(cases: &[(f32, f32)], mode: Mode, name: &str) {
            let inputs = cases.iter().map(|&(x, _)| x).collect();
            let result = floor(SignedF32Array::new(inputs), mode);
            let values = result.slice();
            assert_eq!(values.len(), cases.len(), "{name}");
            for (i, (&actual, &(input, expected))) in values.iter().zip(cases).enumerate() {
                if expected.is_nan() {
                    assert!(
                        actual.is_nan(),
                        "{name} index {i}: expected NaN, got {actual}"
                    );
                } else {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{name} len {} index {i}: floor({input:?}) = {actual:?}, expected {expected:?}",
                        cases.len()
                    );
                }
            }
        }

        fn check_all(cases: &[(f32, f32)]) {
            check(cases, Mode::Normal, "Normal");
            check(cases, Mode::Neon, "Neon");
            check(cases, Mode::ParNeon, "ParNeon");
        }

        #[test]
        fn test_floor_32_modes_fractions_and_halves() {
            check_all(&[(1.2, 1.0), (-1.2, -2.0)]);
            check_all(&[
                (1.2, 1.0),
                (-1.2, -2.0),
                (1.9, 1.0),
                (-1.9, -2.0),
                (0.5, 0.0),
                (-0.5, -1.0),
                (1.5, 1.0),
                (-1.5, -2.0),
                (2.5, 2.0),
                (-2.5, -3.0),
                (3.5, 3.0),
                (-3.5, -4.0),
            ]);
        }

        #[test]
        fn test_floor_32_modes_integer_boundaries() {
            let below = f32::from_bits(1.0_f32.to_bits() - 1);
            let above = f32::from_bits(1.0_f32.to_bits() + 1);
            check_all(&[
                (below, 0.0),
                (1.0, 1.0),
                (above, 1.0),
                (2.0, 2.0),
                (-below, -1.0),
                (-1.0, -1.0),
                (-above, -2.0),
                (-2.0, -2.0),
            ]);
        }

        #[test]
        fn test_floor_32_modes_signed_zero_and_tiny_values() {
            for x in [
                f32::from_bits(1),
                f32::from_bits(f32::MIN_POSITIVE.to_bits() - 1),
                f32::MIN_POSITIVE,
                f32::EPSILON,
            ] {
                check_all(&[(0.0, 0.0), (-0.0, -0.0), (x, 0.0), (-x, -1.0)]);
            }
        }

        #[test]
        fn test_floor_32_modes_precision_boundaries() {
            check_all(&[
                (8_388_607.5, 8_388_607.0),
                (-8_388_607.5, -8_388_608.0),
                (8_388_608.0, 8_388_608.0),
                (-8_388_608.0, -8_388_608.0),
            ]);
            for x in [8_388_609.0, 16_777_215.0, 16_777_216.0, 16_777_218.0] {
                check_all(&[(x, x), (-x, -x), (f32::MAX, f32::MAX), (f32::MIN, f32::MIN)]);
            }
        }

        #[test]
        fn test_floor_32_modes_non_finite() {
            check_all(&[
                (f32::INFINITY, f32::INFINITY),
                (-1.25, -2.0),
                (f32::NEG_INFINITY, f32::NEG_INFINITY),
                (f32::NAN, f32::NAN),
            ]);
            let bits = [0x7fc0_0001, 0xffc0_0001, 0x7f80_0001, 0xff80_0001];
            check_all(&bits.map(|b| (f32::from_bits(b), f32::NAN)));
        }

        #[test]
        fn test_floor_32_modes_short_vectors_and_tails() {
            let cases = [
                (-0.25, -1.0),
                (-0.0, -0.0),
                (2.75, 2.0),
                (-3.5, -4.0),
                (-1.25, -2.0),
                (f32::NAN, f32::NAN),
                (-0.0, -0.0),
                (7.5, 7.0),
                (-8.75, -9.0),
                (f32::INFINITY, f32::INFINITY),
                (-0.5, -1.0),
            ];
            for len in 1..=cases.len() {
                check_all(&cases[..len]);
            }
        }

        #[test]
        fn test_floor_32_par_neon_order_and_tails() {
            // Unique integer parts expose skipped, duplicated, or reordered chunks.
            let cases: Vec<_> = (0..65_539)
                .map(|i| {
                    let base = (i - 32_768) as f32;
                    (base + 0.75, base)
                })
                .collect();
            for len in 65_535..=65_539 {
                check_all(&cases[..len]);
            }
        }
    }

    fn assert_floor_32_normal(cases: &[(f32, f32)]) {
        let input = SignedF32Array::new(cases.iter().map(|&(x, _)| x).collect());
        let result = crate::math::f32::arith::floor(input, Mode::Normal);
        let values = result.slice();
        assert_eq!(values.len(), cases.len());
        for (&actual, &(x, expected)) in values.iter().zip(cases) {
            if expected.is_nan() {
                assert!(actual.is_nan(), "floor({x:?}) returned {actual:?}");
            } else {
                // Distinguish positive and negative zero.
                assert_eq!(actual.to_bits(), expected.to_bits(), "floor({x:?})");
            }
        }
    }

    #[test]
    fn test_floor_32_normal_fractions() {
        assert_floor_32_normal(&[(1.2, 1.0), (-1.2, -2.0)]);
        assert_floor_32_normal(&[
            (0.5, 0.0),
            (-0.5, -1.0),
            (1.5, 1.0),
            (-1.5, -2.0),
            (2.5, 2.0),
            (-2.5, -3.0),
            (1.9, 1.0),
            (-1.9, -2.0),
        ]);
    }

    #[test]
    fn test_floor_32_normal_integer_boundaries() {
        let below = f32::from_bits(1.0_f32.to_bits() - 1);
        let above = f32::from_bits(1.0_f32.to_bits() + 1);
        assert_floor_32_normal(&[
            (below, 0.0),
            (1.0, 1.0),
            (above, 1.0),
            (-above, -2.0),
            (-1.0, -1.0),
            (-below, -1.0),
        ]);
    }

    #[test]
    fn test_floor_32_normal_signed_zeros_and_tiny_values() {
        assert_floor_32_normal(&[(0.0, 0.0), (-0.0, -0.0)]);
        for x in [
            f32::from_bits(1),
            f32::from_bits(f32::MIN_POSITIVE.to_bits() - 1),
            f32::MIN_POSITIVE,
            f32::EPSILON,
        ] {
            assert_floor_32_normal(&[(x, 0.0), (-x, -1.0)]);
        }
    }

    #[test]
    fn test_floor_32_normal_large_values() {
        assert_floor_32_normal(&[
            (8_388_607.5, 8_388_607.0),
            (-8_388_607.5, -8_388_608.0),
            (8_388_608.0, 8_388_608.0),
            (-8_388_608.0, -8_388_608.0),
            (f32::MAX, f32::MAX),
            (f32::MIN, f32::MIN),
        ]);
    }

    #[test]
    fn test_floor_32_normal_non_finite() {
        assert_floor_32_normal(&[
            (f32::INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::NEG_INFINITY),
            (f32::NAN, f32::NAN),
            (-f32::NAN, f32::NAN),
            (f32::from_bits(0x7f80_0001), f32::NAN),
            (f32::from_bits(0xff80_0001), f32::NAN),
        ]);
    }

    #[test]
    fn test_round_32_normal_nearest() {
        let input = SignedF32Array::new(vec![1.2, -1.2, 1.8, -1.8, 3.0]);
        let result = crate::math::f32::arith::round(input, Mode::Normal);
        assert_eq!(result.slice(), &[1.0, -1.0, 2.0, -2.0, 3.0]);
    }

    #[test]
    fn test_round_32_normal_ties_to_even() {
        let input = SignedF32Array::new(vec![0.5, -0.5, 1.5, -1.5, 2.5, -2.5]);
        let result = crate::math::f32::arith::round(input, Mode::Normal);
        let values = result.slice();
        assert_eq!(values, &[0.0, -0.0, 2.0, -2.0, 2.0, -2.0]);
        assert!(values[0].is_sign_positive());
        assert!(values[1].is_sign_negative());
    }

    fn assert_round_32_normal_both_signs(cases: &[(f32, f32)]) {
        let inputs: Vec<_> = cases.iter().flat_map(|&(x, _)| [x, -x]).collect();
        let result = crate::math::f32::arith::round(SignedF32Array::new(inputs), Mode::Normal);
        let values = result.slice();
        assert_eq!(values.len(), 2 * cases.len());
        for (&(input, expected), pair) in cases.iter().zip(values.chunks_exact(2)) {
            // Compare bits so a lost negative zero fails the test.
            assert_eq!(pair[0].to_bits(), expected.to_bits(), "round({input:?})");
            assert_eq!(pair[1].to_bits(), (-expected).to_bits(), "round(-{input:?})");
        }
    }

    #[test]
    fn test_round_32_normal_signed_zeros_and_tiny_values() {
        assert_round_32_normal_both_signs(&[
            (0.0, 0.0),
            (f32::from_bits(1), 0.0),
            (f32::from_bits(f32::MIN_POSITIVE.to_bits() - 1), 0.0),
            (f32::MIN_POSITIVE, 0.0),
            (f32::EPSILON, 0.0),
        ]);
    }

    #[test]
    fn test_round_32_normal_adjacent_to_ties() {
        for (tie, lower, even, upper) in [(0.5_f32, 0.0, 0.0, 1.0), (1.5, 1.0, 2.0, 2.0)] {
            assert_round_32_normal_both_signs(&[
                (f32::from_bits(tie.to_bits() - 1), lower),
                (tie, even),
                (f32::from_bits(tie.to_bits() + 1), upper),
            ]);
        }
    }

    #[test]
    fn test_round_32_normal_large_values() {
        // At 2^23 the spacing between successive positive f32 values reaches one.
        assert_round_32_normal_both_signs(&[
            (8_388_606.5, 8_388_606.0),
            (8_388_607.5, 8_388_608.0),
            (8_388_608.0, 8_388_608.0),
            (8_388_609.0, 8_388_609.0),
            (16_777_216.0, 16_777_216.0),
            (f32::MAX, f32::MAX),
        ]);
    }

    #[test]
    fn test_round_32_normal_nan_variants() {
        // Both signs of quiet and signaling NaNs. Payload preservation is unspecified.
        let inputs = [0x7fc0_0001, 0xffc0_0001, 0x7f80_0001, 0xff80_0001];
        let input = SignedF32Array::new(inputs.into_iter().map(f32::from_bits).collect());
        let result = crate::math::f32::arith::round(input, Mode::Normal);
        assert_eq!(result.slice().len(), inputs.len());
        assert!(result.slice().iter().all(|value| value.is_nan()));
    }

    #[test]
    fn test_round_32_normal_non_finite() {
        let input = SignedF32Array::new(vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        let result = crate::math::f32::arith::round(input, Mode::Normal);
        let values = result.slice();
        assert!(values[0].is_nan());
        assert_eq!(&values[1..], &[f32::INFINITY, f32::NEG_INFINITY]);
    }

    #[test]
    fn test_abs_32() {
        let result = math::f32::arith::abs(get_fixture_unary(), Mode::Normal);
        assert_eq!(result.slice(), [4.0, 1.0, 0.0, 1.0, 4.0, 9.0]);
    }

    #[test]
    fn test_abs_32_neon() {
        let result = math::f32::arith::abs(get_fixture_unary(), Mode::Neon);
        assert_eq!(result.slice(), [4.0, 1.0, 0.0, 1.0, 4.0, 9.0]);
    }

    #[test]
    fn test_abs_32_par_neon() {
        let result = math::f32::arith::abs(get_fixture_unary(), Mode::ParNeon);
        assert_eq!(result.slice(), [4.0, 1.0, 0.0, 1.0, 4.0, 9.0]);
    }

    #[test]
    fn test_neg_32() {
        let result = math::f32::arith::neg(get_fixture_unary(), Mode::Normal);
        assert_eq!(result.slice(), [4.0, 1.0, -0.0, -1.0, -4.0, -9.0]);
    }

    #[test]
    fn test_neg_32_neon() {
        let result = math::f32::arith::neg(get_fixture_unary(), Mode::Neon);
        assert_eq!(result.slice(), [4.0, 1.0, -0.0, -1.0, -4.0, -9.0]);
    }

    #[test]
    fn test_neg_32_par_neon() {
        let result = math::f32::arith::neg(get_fixture_unary(), Mode::ParNeon);
        assert_eq!(result.slice(), [4.0, 1.0, -0.0, -1.0, -4.0, -9.0]);
    }

    #[test]
    fn test_sqrt_32() {
        let input = SignedF32Array::new(vec![0.0, 1.0, 2.0, 4.0, 9.0, 16.0]);
        let result = math::f32::arith::sqrt(input, Mode::Normal);
        assert_close_slice(result.slice(), &[0.0, 1.0, 2.0_f32.sqrt(), 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_sqrt_32_neon() {
        let input = SignedF32Array::new(vec![0.0, 1.0, 2.0, 4.0, 9.0, 16.0]);
        let result = math::f32::arith::sqrt(input, Mode::Neon);
        assert_close_slice(result.slice(), &[0.0, 1.0, 2.0_f32.sqrt(), 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_sqrt_32_par_neon() {
        let input = SignedF32Array::new(vec![0.0, 1.0, 2.0, 4.0, 9.0, 16.0]);
        let result = math::f32::arith::sqrt(input, Mode::ParNeon);
        assert_close_slice(result.slice(), &[0.0, 1.0, 2.0_f32.sqrt(), 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_sqrt_32_negative_is_nan() {
        let input = SignedF32Array::new(vec![-1.0]);
        let result = math::f32::arith::sqrt(input, Mode::Normal);
        assert!(result.slice()[0].is_nan());
    }

    #[test]
    fn test_log_32() {
        let input = SignedF32Array::new(vec![1.0, 10.0, 100.0, 1000.0]);
        let result = math::f32::arith::log(input, Mode::Normal);
        assert_close_slice(result.slice(), &[0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_log_32_zero_is_negative_infinity() {
        let input = SignedF32Array::new(vec![0.0]);
        let result = math::f32::arith::log(input, Mode::Normal);
        assert_eq!(result.slice()[0], f32::NEG_INFINITY);
    }

    #[test]
    fn test_log_32_negative_is_nan() {
        let input = SignedF32Array::new(vec![-1.0]);
        let result = math::f32::arith::log(input, Mode::Normal);
        assert!(result.slice()[0].is_nan());
    }

    #[test]
    fn test_exp_32() {
        let input = SignedF32Array::new(vec![0.0, 1.0, 2.0]);
        let result = math::f32::arith::exp(input, Mode::Normal);
        assert_close_slice(result.slice(), &[1.0, 1.0_f32.exp(), 2.0_f32.exp()]);
    }

    // TODO: remove when this is actually working

    #[test]
    #[should_panic(expected = "exp only supported in scalar mode for now")]
    fn test_exp_32_neon_panics() {
        let input = SignedF32Array::new(vec![1.0]);
        math::f32::arith::exp(input, Mode::Neon);
    }

    #[test]
    #[should_panic(expected = "exp only supported in scalar mode for now")]
    fn test_exp_32_par_neon_panics() {
        let input = SignedF32Array::new(vec![1.0]);
        math::f32::arith::exp(input, Mode::ParNeon);
    }

    #[test]
    fn test_add_32() {
        let (left, right) = get_fixture();
        let result = math::f32::arith::add(left, right, Mode::Normal);
        assert_eq!(result.slice(), [5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_add_32_neon() {
        let (left, right) = get_fixture();
        let result = math::f32::arith::add(left, right, Mode::Neon);
        assert_eq!(result.slice(), [5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_add_32_neon_par() {
        let (left, right) = get_fixture();
        let result = math::f32::arith::add(left, right, Mode::ParNeon);
        assert_eq!(result.slice(), [5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_sub_32() {
        let (left, right) = get_fixture();
        let result = math::f32::arith::sub(left, right, Mode::Normal);
        assert_eq!(result.slice(), [-3.0, -3.0, -3.0]);
    }

    #[test]
    fn test_sub_32_neon() {
        let (left, right) = get_fixture();
        let result = math::f32::arith::sub(left, right, Mode::Neon);
        assert_eq!(result.slice(), [-3.0, -3.0, -3.0]);
    }

    #[test]
    fn test_sub_32_par_neon() {
        let (left, right) = get_fixture();
        let result = math::f32::arith::sub(left, right, Mode::ParNeon);
        assert_eq!(result.slice(), [-3.0, -3.0, -3.0]);
    }

    #[test]
    fn test_mul_32() {
        let (left, right) = get_fixture();
        let result = math::f32::arith::mul(left, right, Mode::Normal);
        assert_eq!(result.slice(), [4.0, 10.0, 18.0]);
    }

    #[test]
    fn test_mul_32_neon() {
        let (left, right) = get_fixture();
        let result = math::f32::arith::mul(left, right, Mode::Neon);
        assert_eq!(result.slice(), [4.0, 10.0, 18.0]);
    }

    #[test]
    fn test_mul_32_par_neon() {
        let (left, right) = get_fixture();
        let result = math::f32::arith::mul(left, right, Mode::ParNeon);
        assert_eq!(result.slice(), [4.0, 10.0, 18.0]);
    }

    #[test]
    fn test_div_32() {
        let (left, right) = get_fixture();
        let result = math::f32::arith::div(left, right, Mode::Normal);
        assert_eq!(result.slice(), [0.25, 0.4, 0.5]);
    }

    #[test]
    fn test_div_32_neon() {
        let (left, right) = get_fixture();
        let result = math::f32::arith::div(left, right, Mode::Neon);
        assert_eq!(result.slice(), [0.25, 0.4, 0.5]);
    }

    #[test]
    fn test_div_32_par_neon() {
        let (left, right) = get_fixture();
        let result = math::f32::arith::div(left, right, Mode::ParNeon);
        assert_eq!(result.slice(), [0.25, 0.4, 0.5]);
    }

    #[test]
    #[should_panic]
    fn test_div_32_by_zero() {
        let left = SignedF32Array::new(vec![1.0, 2.0, 3.0]);
        let right = SignedF32Array::new(vec![0.0, 0.0, 0.0]);
        math::f32::arith::div(left, right, Mode::Normal);
    }

    // allow simple and par neon ONLY
    #[test]
    fn test_add_mul_32() {
        let (left, middle, right) = get_fixture_3();
        let result = math::f32::arith::add_mul(left, middle, right, Mode::Normal);
        assert_eq!(result.slice(), [41.0, 57.0, 75.0, 95.0, 117.0, 141.0]);
    }

    #[test]
    fn test_add_mul_32_neon() {
        let (left, middle, right) = get_fixture_3();
        let result = math::f32::arith::add_mul(left, middle, right, Mode::Neon);
        assert_eq!(result.slice(), [41.0, 57.0, 75.0, 95.0, 117.0, 141.0]);
    }

    #[test]
    fn test_add_mul_32_par_neon() {
        let (left, middle, right) = get_fixture_3();
        let result = math::f32::arith::add_mul(left, middle, right, Mode::ParNeon);
        assert_eq!(result.slice(), [41.0, 57.0, 75.0, 95.0, 117.0, 141.0]);
    }
}
// repetitive tests for repetitive operations, but will
// detect any variance in the arithmetic algorithm
