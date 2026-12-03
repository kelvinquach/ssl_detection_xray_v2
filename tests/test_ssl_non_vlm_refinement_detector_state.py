import unittest

from src.detectors.ssl_non_vlm_refinement_soft_teacher import (
    SSLNonVLMRefinementSoftTeacher,
)
from src.utils.ssl_non_vlm_refinement_history import (
    ClassConfidenceHistory,
)


class TestSSLNonVLMRefinementDetectorState(unittest.TestCase):

    def make_model_state_only(self):
        model = object.__new__(SSLNonVLMRefinementSoftTeacher)
        model._non_vlm_refinement_history = ClassConfidenceHistory(
            number_of_classes=14,
            maximum_scores_per_class=256,
        )
        model._non_vlm_refinement_run_id = None
        model._non_vlm_refinement_logical_batch_id = None
        return model

    def test_runtime_identity(self):
        model = self.make_model_state_only()

        model.set_non_vlm_refinement_run_id("RUN_001")
        model.set_non_vlm_refinement_logical_batch_id(17)

        self.assertEqual(
            model.get_non_vlm_refinement_runtime_identity(),
            ("RUN_001", 17),
        )

    def test_history_commit_and_restore(self):
        model = self.make_model_state_only()

        model.stage_non_vlm_refinement_history({
            0: [0.91, 0.95],
            3: [0.88],
        })
        model.commit_non_vlm_refinement_history()

        state = model.get_non_vlm_refinement_history_state()

        restored = self.make_model_state_only()
        restored.restore_non_vlm_refinement_history_state(state)

        self.assertEqual(
            restored.get_non_vlm_refinement_history_state(),
            state,
        )

    def test_history_discard(self):
        model = self.make_model_state_only()

        before = model.get_non_vlm_refinement_history_state()

        model.stage_non_vlm_refinement_history({
            0: [0.91],
        })
        model.discard_non_vlm_refinement_history()

        self.assertEqual(
            model.get_non_vlm_refinement_history_state(),
            before,
        )


if __name__ == "__main__":
    unittest.main()
