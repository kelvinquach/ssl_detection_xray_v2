import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.hooks.ssl_non_vlm_refinement_history_hook import (
    SSLNonVLMRefinementHistoryHook,
)
from src.utils.optimizer_update_counter import (
    ActualOptimizerUpdateCounter,
)
from src.utils.resume_checkpoint_hook import RUNNER_COUNTER_ATTR


class FakeModel:
    def __init__(self):
        self.run_id = None
        self.logical_batch_id = None
        self.commits = 0
        self.discards = 0
        self.pending_audit = None
        self.history = {
            class_id: ()
            for class_id in range(14)
        }

    def set_non_vlm_refinement_run_id(self, value):
        self.run_id = value

    def set_non_vlm_refinement_logical_batch_id(self, value):
        self.logical_batch_id = value

        # Simulate the selection audit that the real detector stages
        # during get_pseudo_instances() before after_train_iter().
        self.pending_audit = {
            "schema_version": "1.0.0",
            "run_id": self.run_id,
            "logical_batch_id": int(value),
            "n_initial_candidates": 0,
            "n_H": 0,
            "n_U": 0,
            "K_c": {
                str(class_id): 0
                for class_id in range(14)
            },
            "q_c": {
                str(class_id): 0
                for class_id in range(14)
            },
            "n_M2_pre_global_cap": 0,
            "n_M2_final": 0,
            "n_Z2": 0,
            "n_active_classification_pseudo_labels": 0,
            "n_mined_positive_pseudo_labels": 0,
            "image_cap_hits": 0,
            "global_cap_hits": 0,
            "class_cap_hits": 0,
            "fifo_size_before": {
                str(class_id): 0
                for class_id in range(14)
            },
            "fifo_hash_before": "TEST_FIFO_BEFORE",
            "n_sampled_rois": 0,
            "n_positive_rois": 0,
            "n_negative_rois": 0,
            "n_positive_rois_assigned_to_mined": 0,
            "reference_weight_sum": 0.0,
            "weighted_positive_weight_sum": 0.0,
            "F_ref": 0.0,
            "classification_loss_before_method_weighting": 0.0,
            "classification_loss_after_method_weighting": 0.0,
        }

    def commit_non_vlm_refinement_history(self):
        self.commits += 1

    def discard_non_vlm_refinement_history(self):
        self.discards += 1

    def pop_non_vlm_refinement_batch_audit(self):
        if self.pending_audit is None:
            raise RuntimeError("TEST_BATCH_AUDIT_NOT_STAGED")

        payload = self.pending_audit
        self.pending_audit = None
        return payload

    def get_non_vlm_refinement_committed_history(self):
        return dict(self.history)


class TestSSLNonVLMRefinementHistoryHook(unittest.TestCase):

    def make_runner(self):
        td = Path(tempfile.mkdtemp())
        run_root = td / "RUN"
        attempt = run_root / "attempt_001"
        attempt.mkdir(parents=True)

        (run_root / "run_root_manifest.json").write_text(
            json.dumps({"run_id": "RUN_001"}),
            encoding="utf-8",
        )

        runner = SimpleNamespace(
            model=FakeModel(),
            work_dir=str(attempt),
        )

        counter = ActualOptimizerUpdateCounter()
        setattr(runner, RUNNER_COUNTER_ATTR, counter)

        return runner, counter

    def test_successful_update_commits(self):
        runner, counter = self.make_runner()
        hook = SSLNonVLMRefinementHistoryHook()

        hook.before_train(runner)
        hook.before_train_iter(runner, 7)

        counter.load_state_dict({
            "actual_optimizer_updates": 1
        })
        hook.after_train_iter(runner, 7)

        self.assertEqual(runner.model.run_id, "RUN_001")
        self.assertEqual(runner.model.logical_batch_id, 7)
        self.assertEqual(runner.model.commits, 1)
        self.assertEqual(runner.model.discards, 0)

    def test_skipped_update_discards(self):
        runner, _ = self.make_runner()
        hook = SSLNonVLMRefinementHistoryHook()

        hook.before_train(runner)
        hook.before_train_iter(runner, 3)
        hook.after_train_iter(runner, 3)

        self.assertEqual(runner.model.commits, 0)
        self.assertEqual(runner.model.discards, 1)


if __name__ == "__main__":
    unittest.main()
