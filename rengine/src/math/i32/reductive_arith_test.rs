// TODO: Codex experimental test code, evaluate for usefulness and correctness
#[cfg(test)]
mod tests {
    use crate::data::array::SignedInt32Array;
    use crate::math::i32::reductive_arg::argmin;
    use crate::math::i32::reductive_arith::{elem_max, elem_min, l2_norm, max, mean, min, sum};
    use crate::matrix::ops::Mode;

    const EMPTY: &[i32] = &[];
    const THREE_ASC: &[i32] = &[1, 2, 3];

    const FOUR_ASC: &[i32] = &[1, 2, 3, 4];
    const FOUR_NEG: &[i32] = &[-1, -2, -3, -4];

    const FIVE_ASC: &[i32] = &[1, 2, 3, 4, 5];
    const FIVE_WITH_MAX: &[i32] = &[1, 2, 10, 3, 4];

    const SIX_WITH_MIN: &[i32] = &[1, 2, 3, 0, 4, 5];
    const SIX_WITH_MAX: &[i32] = &[1, 2, 10, 3, 4, 5];

    const SEVEN_ASC: &[i32] = &[1, 2, 3, 4, 5, 6, 7];

    const EIGHT_WITH_MIN: &[i32] = &[1, 2, 3, 0, 4, 5, 1, 10];
    const EIGHT_WITH_MAX: &[i32] = &[1, 2, 10, 3, 4, 5, 6, 7];

    const SINGLE_I32_MAX: &[i32] = &[i32::MAX];
    const I32_MAX_WITH_SMALLER_VALUE: &[i32] = &[i32::MAX, 0];
    const I32_MIN_AT_MIDDLE: &[i32] = &[7, i32::MIN, -9, 0];
    const DUPLICATE_MIN: &[i32] = &[5, -3, 2, -3];

    const PAR_CHUNK_SIZE: usize = 4096;

    fn range_vector(len: usize) -> SignedInt32Array {
        SignedInt32Array::new((0..len as i32).collect())
    }
    fn signed_int_vector(values: &[i32]) -> SignedInt32Array {
        SignedInt32Array::new(values.to_vec())
    }

    fn assert_elem_max(left: &[i32], right: &[i32], expected: &[i32]) {
        let result = elem_max(signed_int_vector(left), signed_int_vector(right));
        assert_eq!(result.slice(), expected);
    }

    #[test]
    fn elem_max_selects_each_position_independently() {
        assert_elem_max(&[1, 5], &[2, 3], &[2, 5]);
        assert_elem_max(&[2, 3], &[1, 5], &[2, 5]);
    }

    #[test]
    fn elem_max_handles_empty_and_singleton_inputs() {
        assert_elem_max(EMPTY, EMPTY, EMPTY);
        assert_elem_max(&[-2], &[-7], &[-2]);
        assert_elem_max(&[-7], &[-2], &[-2]);
    }

    #[test]
    fn elem_max_handles_signed_extremes_zeros_and_ties() {
        // The NaN cases in issue #19 do not apply to i32.
        assert_elem_max(
            &[i32::MIN, i32::MAX, -4, -8, 0, -1, i32::MIN],
            &[i32::MAX, i32::MIN, -9, -8, -1, 0, i32::MIN],
            &[i32::MAX, i32::MAX, -4, -8, 0, 0, i32::MIN],
        );
    }

    #[test]
    fn elem_max_matches_scalar_max_across_vector_and_chunk_boundaries() {
        for boundary in [4, PAR_CHUNK_SIZE, 2 * PAR_CHUNK_SIZE] {
            for len in boundary - 1..=boundary + 1 {
                let left: Vec<_> = (0..len as i32).map(|i| i % 17 - 8).collect();
                let right: Vec<_> = (0..len as i32).map(|i| 6 - i % 13).collect();
                let expected: Vec<_> = left.iter().zip(&right).map(|(&a, &b)| a.max(b)).collect();
                assert_elem_max(&left, &right, &expected);
            }
        }
    }

    #[test]
    #[should_panic]
    fn elem_max_rejects_shorter_left_input_without_broadcasting() {
        elem_max(signed_int_vector(&[1]), signed_int_vector(THREE_ASC));
    }

    #[test]
    #[should_panic]
    fn elem_max_rejects_shorter_right_input_without_truncating() {
        elem_max(signed_int_vector(FIVE_ASC), signed_int_vector(FOUR_ASC));
    }

    #[test]
    #[should_panic]
    fn elem_max_rejects_one_empty_input() {
        elem_max(signed_int_vector(EMPTY), signed_int_vector(FOUR_ASC));
    }

    fn assert_elem_min(left: &[i32], right: &[i32], expected: &[i32]) {
        let result = elem_min(signed_int_vector(left), signed_int_vector(right));
        assert_eq!(result.slice(), expected);
    }

    #[test]
    fn elem_min_selects_each_position_independently() {
        assert_elem_min(&[1, 5], &[2, 3], &[1, 3]);
        assert_elem_min(&[2, 3], &[1, 5], &[1, 3]);
    }

    #[test]
    fn elem_min_handles_empty_and_singleton_inputs() {
        assert_elem_min(EMPTY, EMPTY, EMPTY);
        assert_elem_min(&[-2], &[-7], &[-7]);
        assert_elem_min(&[-7], &[-2], &[-7]);
    }

    #[test]
    fn elem_min_handles_signed_extremes_zeros_and_ties() {
        // The NaN cases in issue #19 do not apply to i32.
        assert_elem_min(
            &[i32::MIN, i32::MAX, -4, -8, 0, -1, i32::MIN],
            &[i32::MAX, i32::MIN, -9, -8, -1, 0, i32::MIN],
            &[i32::MIN, i32::MIN, -9, -8, -1, -1, i32::MIN],
        );
    }

    #[test]
    fn elem_min_matches_scalar_min_across_vector_and_chunk_boundaries() {
        for boundary in [4, PAR_CHUNK_SIZE, 2 * PAR_CHUNK_SIZE] {
            for len in boundary - 1..=boundary + 1 {
                let left: Vec<_> = (0..len as i32).map(|i| i % 17 - 8).collect();
                let right: Vec<_> = (0..len as i32).map(|i| 6 - i % 13).collect();
                let expected: Vec<_> = left.iter().zip(&right).map(|(&a, &b)| a.min(b)).collect();
                assert_elem_min(&left, &right, &expected);
            }
        }
    }

    #[test]
    #[should_panic]
    fn elem_min_rejects_shorter_left_input_without_broadcasting() {
        elem_min(signed_int_vector(&[1]), signed_int_vector(THREE_ASC));
    }

    #[test]
    #[should_panic]
    fn elem_min_rejects_shorter_right_input_without_truncating() {
        elem_min(signed_int_vector(FIVE_ASC), signed_int_vector(FOUR_ASC));
    }

    #[test]
    #[should_panic]
    fn elem_min_rejects_one_empty_input() {
        elem_min(signed_int_vector(EMPTY), signed_int_vector(FOUR_ASC));
    }

    #[test]
    fn reductive_scalar_sum_32() {
        let vector = signed_int_vector(THREE_ASC);
        let result = sum(&vector, Mode::Normal);
        assert_eq!(result, 6);
        let vector = signed_int_vector(EMPTY);
        let result = sum(&vector, Mode::Normal);
        assert_eq!(result, 0);
        let vector = signed_int_vector(FOUR_NEG);
        let result = sum(&vector, Mode::Normal);
        assert_eq!(result, -10);
    }

    #[test]
    fn signed_int_neon_1_sums_full_vector() {
        let vector = signed_int_vector(FOUR_ASC);
        let result = sum(&vector, Mode::Neon);
        assert_eq!(result, 10);
    }

    #[test]
    fn signed_int_neon_1_sums_full_vector_with_negative() {
        let vector = signed_int_vector(FOUR_NEG);
        let result = sum(&vector, Mode::Neon);
        assert_eq!(result, -10);
    }

    #[test]
    fn signed_int_neon_1_sums_remainder() {
        let vector = signed_int_vector(FIVE_ASC);
        let result = sum(&vector, Mode::Neon);
        assert_eq!(result, 15);
    }

    #[test]
    fn signed_int_par_1_sums_full_vector() {
        let vector = signed_int_vector(FOUR_ASC);
        let result = sum(&vector, Mode::ParNeon);
        assert_eq!(result, 10);
    }

    #[test]
    fn signed_int_par_1_sums_empty_vector() {
        let vector = signed_int_vector(EMPTY);
        let result = sum(&vector, Mode::ParNeon);
        assert_eq!(result, 0);
    }

    #[test]
    fn signed_int_par_1_sums_remainder() {
        let vector = signed_int_vector(SEVEN_ASC);
        let result = sum(&vector, Mode::ParNeon);
        assert_eq!(result, 28);
    }

    #[test]
    fn signed_int_par_1_sums_exact_parallel_chunk() {
        let vector = range_vector(PAR_CHUNK_SIZE);
        let result = sum(&vector, Mode::ParNeon);
        assert_eq!(result, (0..PAR_CHUNK_SIZE as i32).sum::<i32>());
    }

    #[test]
    fn signed_int_par_1_sums_parallel_chunk_with_remainder() {
        let vector = range_vector(PAR_CHUNK_SIZE + 1);
        let result = sum(&vector, Mode::ParNeon);
        assert_eq!(result, (0..=PAR_CHUNK_SIZE as i32).sum::<i32>());
    }

    #[test]
    fn signed_int_par_1_sums_multiple_parallel_chunks() {
        let vector = range_vector(PAR_CHUNK_SIZE * 2 + 3);
        let result = sum(&vector, Mode::ParNeon);
        assert_eq!(result, (0..(PAR_CHUNK_SIZE * 2 + 3) as i32).sum::<i32>());
    }

    #[test]
    fn reductive_scalar_min() {
        let vector = signed_int_vector(THREE_ASC);
        let result = min(vector, Mode::Normal);
        assert_eq!(result, 1);
    }

    #[test]
    #[should_panic]
    fn reductive_scalar_min_empty_vec_panics() {
        let vector = signed_int_vector(EMPTY);
        min(vector, Mode::Normal);
    }

    #[test]
    #[should_panic]
    fn reductive_neon_min_empty_vec_panics() {
        let vector = signed_int_vector(EMPTY);
        min(vector, Mode::Neon);
    }

    #[test]
    fn reductive_par_neon_min_empty_vec_returns_identity() {
        let vector = signed_int_vector(EMPTY);
        assert_eq!(min(vector, Mode::ParNeon), i32::MAX);
    }

    #[test]
    fn reductive_neon_par_min_across_parallel_chunks() {
        let mut values: Vec<i32> = (0..(PAR_CHUNK_SIZE * 2 + 1) as i32).collect();
        values[PAR_CHUNK_SIZE + 7] = -99;

        let vector = signed_int_vector(&values);
        assert_eq!(min(vector, Mode::ParNeon), -99);
    }

    #[test]
    fn reductive_scalar_argmin() {
        let vector = signed_int_vector(SIX_WITH_MIN);
        let result = argmin(vector, Mode::Normal);
        assert_eq!(result, 3);
    }

    #[test]
    fn reductive_scalar_argmin_single_i32_max() {
        let vector = signed_int_vector(SINGLE_I32_MAX);
        let result = argmin(vector, Mode::Normal);
        assert_eq!(result, 0);
    }

    #[test]
    fn reductive_scalar_argmin_i32_max_with_smaller_value() {
        let vector = signed_int_vector(I32_MAX_WITH_SMALLER_VALUE);
        let result = argmin(vector, Mode::Normal);
        assert_eq!(result, 1);
    }

    #[test]
    fn reductive_scalar_argmin_i32_min() {
        let vector = signed_int_vector(I32_MIN_AT_MIDDLE);
        let result = argmin(vector, Mode::Normal);
        assert_eq!(result, 1);
    }

    #[test]
    fn reductive_scalar_argmin_returns_first_duplicate_min() {
        let vector = signed_int_vector(DUPLICATE_MIN);
        let result = argmin(vector, Mode::Normal);
        assert_eq!(result, 1);
    }

    #[test]
    fn reductive_neon_min() {
        let vector = signed_int_vector(FOUR_ASC);
        let result = min(vector, Mode::Neon);
        assert_eq!(result, 1);
    }

    #[test]
    fn reductive_neon_min_with_remainder() {
        let vector = signed_int_vector(SIX_WITH_MIN);
        let result = min(vector, Mode::Neon);
        assert_eq!(result, 0);
    }

    #[test]
    fn reductive_neon_par_min() {
        let vector = signed_int_vector(SIX_WITH_MIN);
        let result = min(vector, Mode::ParNeon);
        assert_eq!(result, 0);
    }

    #[test]
    fn reductive_neon_par_min_with_remainder() {
        let vector = signed_int_vector(EIGHT_WITH_MIN);
        let result = min(vector, Mode::ParNeon);
        assert_eq!(result, 0);
    }

    #[test]
    fn reductive_neon_par_min_in_final_parallel_remainder() {
        let mut values: Vec<i32> = (0..(PAR_CHUNK_SIZE * 2 + 3) as i32).collect();
        values[PAR_CHUNK_SIZE * 2 + 2] = -99;

        let vector = signed_int_vector(&values);
        assert_eq!(min(vector, Mode::ParNeon), -99);
    }

    #[test]
    fn reductive_scalar_max() {
        let vector = signed_int_vector(THREE_ASC);
        let result = max(vector, Mode::Normal);
        assert_eq!(result, 3);
    }

    #[test]
    #[should_panic]
    fn reductive_scalar_max_empty_vec_panics() {
        let vector = signed_int_vector(EMPTY);
        max(vector, Mode::Normal);
    }

    #[test]
    fn reduction_neon_max() {
        let vector = signed_int_vector(FIVE_WITH_MAX);
        let result = max(vector, Mode::Neon);
        assert_eq!(result, 10);
    }

    #[test]
    #[should_panic]
    fn reductive_neon_max_empty_vec_panics() {
        let vector = signed_int_vector(EMPTY);
        max(vector, Mode::Neon);
    }

    #[test]
    fn reduction_neon_max_with_remainder() {
        let vector = signed_int_vector(EIGHT_WITH_MAX);
        let result = max(vector, Mode::Neon);
        assert_eq!(result, 10);
    }

    #[test]
    fn reduction_neon_par_max() {
        let vector = signed_int_vector(SIX_WITH_MAX);
        let result = max(vector, Mode::ParNeon);
        assert_eq!(result, 10);
    }

    #[test]
    fn reduction_neon_par_max_with_remainder() {
        let vector = signed_int_vector(EIGHT_WITH_MAX);
        let result = max(vector, Mode::ParNeon);
        assert_eq!(result, 10);
    }

    #[test]
    fn reductive_par_neon_max_empty_vec_returns_identity() {
        let vector = signed_int_vector(EMPTY);
        assert_eq!(max(vector, Mode::ParNeon), i32::MIN);
    }

    #[test]
    fn reduction_neon_par_max_across_parallel_chunks() {
        let mut values: Vec<i32> = vec![0; PAR_CHUNK_SIZE * 2 + 1];
        values[PAR_CHUNK_SIZE + 7] = 99;

        let vector = signed_int_vector(&values);
        assert_eq!(max(vector, Mode::ParNeon), 99);
    }

    #[test]
    fn reduction_neon_par_max_in_final_parallel_remainder() {
        let mut values: Vec<i32> = vec![0; PAR_CHUNK_SIZE * 2 + 3];
        values[PAR_CHUNK_SIZE * 2 + 2] = 99;

        let vector = signed_int_vector(&values);
        assert_eq!(max(vector, Mode::ParNeon), 99);
    }

    #[test]
    fn reductive_scalar_mean() {
        let vector = signed_int_vector(THREE_ASC);
        let result = mean(vector, Mode::Normal);
        assert_eq!(result, 2);
    }

    #[test]
    fn reductive_scalar_l2_norm() {
        let vector = signed_int_vector(&[3, 4]);
        assert_eq!(l2_norm(vector, Mode::Normal), 5);
    }

    #[test]
    fn reductive_scalar_l2_norm_handles_negative_values() {
        let vector = signed_int_vector(&[-3, 4]);
        assert_eq!(l2_norm(vector, Mode::Normal), 5);
    }

    #[test]
    fn reductive_scalar_l2_norm_empty_vec_returns_zero() {
        let vector = signed_int_vector(EMPTY);
        assert_eq!(l2_norm(vector, Mode::Normal), 0);
    }

    #[test]
    fn reductive_scalar_l2_norm_zero_vector_returns_zero() {
        let vector = signed_int_vector(&[0, 0, 0]);
        assert_eq!(l2_norm(vector, Mode::Normal), 0);
    }

    #[test]
    fn reductive_scalar_l2_norm_singleton_returns_absolute_value() {
        assert_eq!(l2_norm(signed_int_vector(&[7]), Mode::Normal), 7);
        assert_eq!(l2_norm(signed_int_vector(&[-7]), Mode::Normal), 7);
    }

    #[test]
    fn reductive_scalar_l2_norm_truncates_non_integer_square_root() {
        let vector = signed_int_vector(&[1, 1]);
        assert_eq!(l2_norm(vector, Mode::Normal), 1);
    }

    #[test]
    fn reductive_neon_l2_norm_empty_vec_returns_zero() {
        assert_eq!(l2_norm(signed_int_vector(EMPTY), Mode::Neon), 0);
    }

    #[test]
    fn reductive_neon_l2_norm_singleton_returns_absolute_value() {
        assert_eq!(l2_norm(signed_int_vector(&[7]), Mode::Neon), 7);
        assert_eq!(l2_norm(signed_int_vector(&[-7]), Mode::Neon), 7);
    }

    #[test]
    fn reductive_neon_l2_norm_handles_exact_neon_chunk() {
        let vector = signed_int_vector(&[-3, 4, 12, -5]);

        // floor(sqrt(9 + 16 + 144 + 25)) = floor(sqrt(194)) = 13.
        assert_eq!(l2_norm(vector, Mode::Neon), 13);
    }

    #[test]
    fn reductive_neon_l2_norm_handles_tail_after_one_chunk() {
        let vector = signed_int_vector(&[3, 4, 12, 5, -4]);

        // sqrt(9 + 16 + 144 + 25 + 16) = sqrt(210), truncated to 14.
        assert_eq!(l2_norm(vector, Mode::Neon), 14);
    }

    #[test]
    fn reductive_neon_l2_norm_handles_tail_shorter_than_one_chunk() {
        let vector = signed_int_vector(&[-6, 8, 0]);

        // sqrt(36 + 64) = 10; the final zero is processed by the scalar tail.
        assert_eq!(l2_norm(vector, Mode::Neon), 10);
    }

    #[test]
    fn reductive_neon_l2_norm_handles_multiple_chunks_and_tail() {
        let vector = signed_int_vector(&[1, 2, 2, 4, -2, -4, 1, 2, 2]);

        // floor(sqrt(1 + 4 + 4 + 16 + 4 + 16 + 1 + 4 + 4)) = floor(sqrt(54)) = 7.
        assert_eq!(l2_norm(vector, Mode::Neon), 7);
    }

    #[test]
    fn reductive_neon_l2_norm_truncates_non_integer_square_root() {
        assert_eq!(l2_norm(signed_int_vector(&[1, 1]), Mode::Neon), 1);
    }

    #[test]
    fn reductive_neon_l2_norm_handles_zero_vector() {
        assert_eq!(l2_norm(signed_int_vector(&[0, 0, 0, 0, 0]), Mode::Neon), 0);
    }

    #[test]
    fn reductive_l2_norm_accepts_i32_max_in_all_modes() {
        for mode in [Mode::Normal, Mode::Neon, Mode::ParNeon] {
            assert_eq!(
                l2_norm(signed_int_vector(&[i32::MAX]), mode),
                i32::MAX
            );
        }
    }

    #[test]
    #[should_panic]
    fn reductive_scalar_l2_norm_rejects_i32_min() {
        l2_norm(signed_int_vector(&[i32::MIN]), Mode::Normal);
    }

    #[test]
    #[should_panic]
    fn reductive_neon_l2_norm_rejects_i32_min() {
        l2_norm(signed_int_vector(&[i32::MIN]), Mode::Neon);
    }

    #[test]
    #[should_panic]
    fn reductive_parallel_neon_l2_norm_rejects_i32_min() {
        l2_norm(signed_int_vector(&[i32::MIN]), Mode::ParNeon);
    }

    #[test]
    #[should_panic]
    fn reductive_scalar_l2_norm_panics_when_result_exceeds_i32() {
        l2_norm(signed_int_vector(&[i32::MAX, i32::MAX]), Mode::Normal);
    }

    #[test]
    #[should_panic]
    fn reductive_neon_l2_norm_panics_when_result_exceeds_i32() {
        l2_norm(signed_int_vector(&[i32::MAX, i32::MAX]), Mode::Neon);
    }

    #[test]
    #[should_panic]
    fn reductive_parallel_neon_l2_norm_panics_when_result_exceeds_i32() {
        l2_norm(
            signed_int_vector(&[i32::MAX, i32::MAX]),
            Mode::ParNeon,
        );
    }

    #[test]
    fn reductive_parallel_neon_l2_norm_handles_huge_values_across_chunks() {
        let values = vec![1_000_000; PAR_CHUNK_SIZE * 4];
        let vector = signed_int_vector(&values);

        // sqrt(16_384 * 1_000_000²) = 128 * 1_000_000.
        assert_eq!(l2_norm(vector, Mode::ParNeon), 128_000_000);
    }

    #[test]
    #[should_panic(expected = "Divide by zero risk: vector length is 0")]
    fn reductive_scalar_mean_empty_vec() {
        let vector = signed_int_vector(EMPTY);
        let result = mean(vector, Mode::Normal);
        assert_eq!(result, 0);
    }

    #[test]
    fn reductive_neon_mean_with_remainder() {
        let vector = signed_int_vector(FIVE_ASC);
        let result = mean(vector, Mode::Neon);
        assert_eq!(result, 3);
    }

    #[test]
    fn reductive_par_neon_mean_with_remainder() {
        let vector = signed_int_vector(SEVEN_ASC);
        let result = mean(vector, Mode::ParNeon);
        assert_eq!(result, 4);
    }

    #[test]
    #[should_panic(expected = "Divide by zero risk: vector length is 0")]
    fn reductive_mean_neon_mean_empty_vec() {
        let vector = signed_int_vector(EMPTY);
        let result = mean(vector, Mode::Neon);
        assert_eq!(result, 0);
    }

    #[test]
    #[should_panic(expected = "Divide by zero risk: vector length is 0")]
    fn reductive_mean_par_neon_mean_empty_vec() {
        let vector = signed_int_vector(EMPTY);
        let result = mean(vector, Mode::ParNeon);
        assert_eq!(result, 0);
    }

    #[test]
    fn reductive_par_neon_mean_across_parallel_chunks() {
        let vector = range_vector(PAR_CHUNK_SIZE * 2 + 3);
        let result = mean(vector, Mode::ParNeon);

        let len = (PAR_CHUNK_SIZE * 2 + 3) as i32;
        let expected = (0..len).sum::<i32>() / len;
        assert_eq!(result, expected);
    }
}
