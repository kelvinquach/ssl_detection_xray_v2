import unittest

from src.utils.ssl_non_vlm_refinement_selection import (
    RefinementCandidate,
    select_refined_classification_candidates,
)

# SSL_REF_LABELED_SUPPORT_TEST_FIXTURE_V1
#
# These selection tests exercise ranking, quota, fallback and cap logic.
# Their committed histories are below the minimum history size, so the
# adaptive threshold remains the locked global threshold 0.90.
#
# The fixture supplies the newly required 14-class labeled-support input
# without changing the scientific intent of the existing tests.
_selection_impl = select_refined_classification_candidates

_TEST_LABELED_POSITIVE_IMAGE_SUPPORT = [
    1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1,
]


def select_refined_classification_candidates(
    candidates,
    committed_history,
):
    return _selection_impl(
        candidates,
        committed_history,
        _TEST_LABELED_POSITIVE_IMAGE_SUPPORT,
    )



def C(idx, cls, score, image=1, reg_unc=0.01):
    return RefinementCandidate(
        run_id="RUN",
        logical_batch_id=7,
        image_id=image,
        native_candidate_index=idx,
        class_id=cls,
        score=score,
        reg_unc=reg_unc,
    )


class TestSSLNonVLMRefinementSelection(unittest.TestCase):

    def test_high_candidates_are_selected(self):
        result = select_refined_classification_candidates(
            [C(0, 0, 0.95), C(1, 0, 0.80)],
            {0: ()},
        )

        self.assertTrue(result[0].selected)
        self.assertEqual(result[0].branch, "H")
        self.assertEqual(
            result[0].classification_weight_multiplier,
            1.0,
        )
        self.assertFalse(result[1].selected)

    def test_k_zero_means_no_mining_and_no_fallback(self):
        result = select_refined_classification_candidates(
            [
                C(0, 0, 0.95),
                C(1, 0, 0.89),
                C(2, 0, 0.88),
            ],
            {0: ()},
        )

        selected = [x for x in result if x.selected]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].candidate.native_candidate_index, 0)

    def test_mining_uses_top_u_and_weight_half(self):
        candidates = [
            C(0, 0, 0.99, image=1),
            C(1, 0, 0.98, image=2),
            C(2, 0, 0.97, image=3),
            C(3, 0, 0.96, image=4),
            C(4, 0, 0.89, image=5),
            C(5, 0, 0.88, image=6),
        ]

        result = select_refined_classification_candidates(
            candidates,
            {0: ()},
        )

        mined = [x for x in result if x.is_mined]
        self.assertEqual(len(mined), 2)
        self.assertEqual(
            [
                x.candidate.native_candidate_index
                for x in mined
            ],
            [4, 5],
        )
        self.assertTrue(
            all(
                x.classification_weight_multiplier == 0.5
                for x in mined
            )
        )

    def test_fallback_when_no_high_candidate(self):
        result = select_refined_classification_candidates(
            [
                C(0, 0, 0.87, reg_unc=0.01),
                C(1, 0, 0.86, reg_unc=0.01),
            ],
            {0: ()},
        )

        mined = [x for x in result if x.is_mined]
        self.assertEqual(len(mined), 1)
        self.assertEqual(mined[0].candidate.native_candidate_index, 0)

    def test_fallback_rejects_bad_reg_unc(self):
        result = select_refined_classification_candidates(
            [C(0, 0, 0.88, reg_unc=0.03)],
            {0: ()},
        )

        self.assertFalse(result[0].selected)

    def test_global_cap_max_two(self):
        candidates = [
            C(0, 0, 0.88, image=1),
            C(1, 1, 0.87, image=2),
            C(2, 2, 0.86, image=3),
        ]

        result = select_refined_classification_candidates(
            candidates,
            {0: (), 1: (), 2: ()},
        )

        mined = [x for x in result if x.is_mined]
        self.assertEqual(len(mined), 2)

    def test_global_cap_max_one_per_image(self):
        candidates = [
            C(0, 0, 0.88, image=1),
            C(1, 1, 0.87, image=1),
            C(2, 2, 0.86, image=2),
        ]

        result = select_refined_classification_candidates(
            candidates,
            {0: (), 1: (), 2: ()},
        )

        mined = [x for x in result if x.is_mined]

        self.assertEqual(len(mined), 2)
        self.assertEqual(
            len({x.candidate.image_id for x in mined}),
            2,
        )

    def test_tie_break_uses_stable_identity(self):
        candidates = [
            C(5, 0, 0.88, image=2),
            C(3, 0, 0.88, image=1),
        ]

        result = select_refined_classification_candidates(
            candidates,
            {0: ()},
        )

        mined = [x for x in result if x.is_mined]
        self.assertEqual(len(mined), 1)
        self.assertEqual(mined[0].candidate.image_id, 1)


if __name__ == "__main__":
    unittest.main()
