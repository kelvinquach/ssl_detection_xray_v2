import unittest

from src.utils.ssl_non_vlm_refinement_policy import (
    adaptive_class_threshold,
)


class TestSSLNonVLMRefinementSupportWeight(unittest.TestCase):

    def test_short_history_uses_global_threshold(self):
        result = adaptive_class_threshold(
            [0.80] * 31,
            labeled_positive_image_support=429,
        )

        self.assertAlmostEqual(
            result,
            0.90,
            places=12,
        )

    def test_labeled_support_controls_shrinkage_weight(self):
        low_support = adaptive_class_threshold(
            [0.80] * 32,
            labeled_positive_image_support=1,
        )

        high_support = adaptive_class_threshold(
            [0.80] * 32,
            labeled_positive_image_support=100,
        )

        expected_low = (
            (1 / 31) * 0.80
            + (30 / 31) * 0.90
        )

        expected_high = (
            (100 / 130) * 0.80
            + (30 / 130) * 0.90
        )

        self.assertAlmostEqual(
            low_support,
            expected_low,
            places=12,
        )

        self.assertAlmostEqual(
            high_support,
            expected_high,
            places=12,
        )

        self.assertLess(
            high_support,
            low_support,
        )

    def test_fifo_length_does_not_replace_labeled_support(self):
        threshold_32 = adaptive_class_threshold(
            [0.80] * 32,
            labeled_positive_image_support=21,
        )

        threshold_256 = adaptive_class_threshold(
            [0.80] * 256,
            labeled_positive_image_support=21,
        )

        self.assertAlmostEqual(
            threshold_32,
            threshold_256,
            places=12,
        )

    def test_support_is_required(self):
        with self.assertRaises(TypeError):
            adaptive_class_threshold(
                [0.80] * 32,
            )

    def test_invalid_support_fails_closed(self):
        for invalid in (-1, True, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    adaptive_class_threshold(
                        [0.80] * 32,
                        labeled_positive_image_support=invalid,
                    )


if __name__ == "__main__":
    unittest.main()
