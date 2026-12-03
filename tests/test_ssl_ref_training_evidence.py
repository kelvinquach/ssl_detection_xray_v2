import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import src.utils.s9_active_backup as backup_module
from src.utils.s9_active_backup import (
    ActiveBackupManager,
)

from src.utils.ssl_ref_training_evidence import (
    require_clean_git_worktree,
    validate_online_training_evidence,
)


RUN_ID = "SSLREF_TEST_R50_B01_S01"


def write_json(
    path: Path,
    payload: dict,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            payload,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def make_online_evidence(
    root: Path,
):
    evidence = (
        root
        / "method_evidence"
    )

    transactions = (
        evidence
        / "b2_batch_transactions"
    )

    transactions.mkdir(
        parents=True,
    )

    audits = [
        {
            "run_id": RUN_ID,
            "logical_batch_id": 0,
            "optimizer_update_committed":
                True,
            "amp_step_skipped":
                False,
            "optimizer_update_before":
                0,
            "optimizer_update_after":
                1,
        },
        {
            "run_id": RUN_ID,
            "logical_batch_id": 1,
            "optimizer_update_committed":
                False,
            "amp_step_skipped":
                True,
            "optimizer_update_before":
                1,
            "optimizer_update_after":
                1,
        },
    ]

    candidate = {
        "run_id": RUN_ID,
        "logical_batch_id": 0,
        "candidate_id":
            '["SSLREF_TEST_R50_B01_S01",0,42,0]',
        "optimizer_update_committed":
            True,
        "amp_step_skipped":
            False,
    }

    transaction_rows = [
        {
            "schema_version":
                "1.0.0",
            "run_id":
                RUN_ID,
            "logical_batch_id":
                0,
            "batch_audit":
                audits[0],
            "candidate_records":
                [candidate],
        },
        {
            "schema_version":
                "1.0.0",
            "run_id":
                RUN_ID,
            "logical_batch_id":
                1,
            "batch_audit":
                audits[1],
            "candidate_records":
                [],
        },
    ]

    for batch_id, payload in enumerate(
        transaction_rows
    ):
        write_json(
            transactions
            / f"batch_{batch_id:08d}.json",
            payload,
        )

    audit_path = (
        evidence
        / "b2_training_batch_audit.jsonl"
    )

    audit_path.write_text(
        "".join(
            json.dumps(
                row,
                sort_keys=True,
            )
            + "\n"
            for row in audits
        ),
        encoding="utf-8",
    )

    candidate_path = (
        evidence
        / "b2_online_candidate_evidence.jsonl"
    )

    candidate_path.write_text(
        json.dumps(
            candidate,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    write_json(
        evidence
        / "b2_final_training_fifo.json",
        {
            "schema_version":
                "1.0.0",
            "artifact_role":
                "FINAL_TRAINING_FIFO_EVIDENCE",
            "logical_iterations_completed":
                2,
            "fifo_state":
                {
                    "scores_by_class":
                        {}
                },
        },
    )


class TestSSLRefTrainingEvidence(
    unittest.TestCase
):

    def test_online_evidence_passes(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            make_online_evidence(
                root
            )

            report = (
                validate_online_training_evidence(
                    attempt_dir=root,
                    run_id=RUN_ID,
                    expected_optimizer_updates=1,
                )
            )

            self.assertEqual(
                report["status"],
                "PASS",
            )

            self.assertEqual(
                report[
                    "logical_batch_count"
                ],
                2,
            )

            self.assertEqual(
                report[
                    "optimizer_update_count"
                ],
                1,
            )

            self.assertEqual(
                report[
                    "candidate_record_count"
                ],
                1,
            )

            self.assertTrue(
                (
                    root
                    / "method_evidence"
                    / "online_training_evidence_closure.json"
                ).is_file()
            )

    def test_missing_candidate_evidence_fails(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            make_online_evidence(
                root
            )

            (
                root
                / "method_evidence"
                / "b2_online_candidate_evidence.jsonl"
            ).unlink()

            with self.assertRaises(
                RuntimeError
            ):
                validate_online_training_evidence(
                    attempt_dir=root,
                    run_id=RUN_ID,
                    expected_optimizer_updates=1,
                )

    def test_git_clean_gate(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)

            subprocess.run(
                ["git", "init"],
                cwd=repo,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            subprocess.run(
                [
                    "git",
                    "config",
                    "user.email",
                    "ssl-ref-test@example.invalid",
                ],
                cwd=repo,
                check=True,
            )

            subprocess.run(
                [
                    "git",
                    "config",
                    "user.name",
                    "SSL REF Test",
                ],
                cwd=repo,
                check=True,
            )

            source = repo / "source.txt"

            source.write_text(
                "locked\n",
                encoding="utf-8",
            )

            subprocess.run(
                [
                    "git",
                    "add",
                    "source.txt",
                ],
                cwd=repo,
                check=True,
            )

            subprocess.run(
                [
                    "git",
                    "commit",
                    "-m",
                    "fixture",
                ],
                cwd=repo,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            # Clean committed repository must pass.
            commit = (
                require_clean_git_worktree(
                    repo
                )
            )

            self.assertEqual(
                len(commit),
                40,
            )

            # Runtime artifacts are intentionally allowed.
            runtime_artifact = (
                repo
                / "artifacts"
                / "runs"
                / "ssl_ref"
                / "RUN"
                / "attempt_001"
                / "train.jsonl"
            )

            runtime_artifact.parent.mkdir(
                parents=True,
            )

            runtime_artifact.write_text(
                "{}\n",
                encoding="utf-8",
            )

            commit_with_artifacts = (
                require_clean_git_worktree(
                    repo
                )
            )

            self.assertEqual(
                commit_with_artifacts,
                commit,
            )

            # Untracked source-like content outside artifacts must fail.
            untracked_source = (
                repo
                / "untracked.py"
            )

            untracked_source.write_text(
                "print('dirty')\n",
                encoding="utf-8",
            )

            with self.assertRaises(
                RuntimeError
            ):
                require_clean_git_worktree(
                    repo
                )

            untracked_source.unlink()

            # Any modification to a tracked file must fail.
            source.write_text(
                "modified\n",
                encoding="utf-8",
            )

            with self.assertRaises(
                RuntimeError
            ):
                require_clean_git_worktree(
                    repo
                )

    def test_ssl_ref_backup_discovers_method_evidence_only_for_ssl_ref(
        self,
    ):
        fake_runtime = {
            "rclone":
                "/fake/rclone",
            "rclone_conf":
                "/fake/rclone.conf",
            "backup_root":
                "gdrive:SSOD_Backup/test",
        }

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)

            ssl_ref_attempt = (
                repo
                / "artifacts"
                / "runs"
                / "ssl_ref"
                / RUN_ID
                / "attempt_001"
            )

            method_dir = (
                ssl_ref_attempt
                / "method_evidence"
            )

            transaction_dir = (
                method_dir
                / "b2_batch_transactions"
            )

            transaction_dir.mkdir(
                parents=True,
            )

            (
                method_dir
                / "b2_training_batch_audit.jsonl"
            ).write_text(
                "{}\n",
                encoding="utf-8",
            )

            write_json(
                transaction_dir
                / "batch_00000000.json",
                {},
            )

            with patch.object(
                backup_module,
                "validate_backup_runtime",
                return_value=fake_runtime,
            ):
                manager = (
                    ActiveBackupManager(
                        repo,
                        ssl_ref_attempt,
                        namespace="ssl_ref",
                    )
                )

            ssl_ref_paths = {
                relative
                for relative, _
                in manager._existing_files()
            }

            self.assertIn(
                "method_evidence/"
                "b2_training_batch_audit.jsonl",
                ssl_ref_paths,
            )

            self.assertNotIn(
                "method_evidence/"
                "b2_batch_transactions/"
                "batch_00000000.json",
                ssl_ref_paths,
            )

            official_attempt = (
                repo
                / "artifacts"
                / "runs"
                / "official"
                / "OFF_SSL_R50_B01_S01"
                / "attempt_001"
            )

            official_method = (
                official_attempt
                / "method_evidence"
            )

            official_method.mkdir(
                parents=True,
            )

            (
                official_method
                / "b2_training_batch_audit.jsonl"
            ).write_text(
                "{}\n",
                encoding="utf-8",
            )

            with patch.object(
                backup_module,
                "validate_backup_runtime",
                return_value=fake_runtime,
            ):
                official_manager = (
                    ActiveBackupManager(
                        repo,
                        official_attempt,
                    )
                )

            official_paths = {
                relative
                for relative, _
                in official_manager._existing_files()
            }

            self.assertNotIn(
                "method_evidence/"
                "b2_training_batch_audit.jsonl",
                official_paths,
            )

    def test_run_manifest_git_state_uses_clean_source_policy(
        self,
    ):
        from src.utils.ssl_ref_run_manifest import (
            _git_state,
        )

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)

            subprocess.run(
                ["git", "init"],
                cwd=repo,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            subprocess.run(
                [
                    "git",
                    "config",
                    "user.email",
                    "ssl-ref-test@example.invalid",
                ],
                cwd=repo,
                check=True,
            )

            subprocess.run(
                [
                    "git",
                    "config",
                    "user.name",
                    "SSL REF Test",
                ],
                cwd=repo,
                check=True,
            )

            tracked = repo / "tracked.py"

            tracked.write_text(
                "x = 1\n",
                encoding="utf-8",
            )

            subprocess.run(
                [
                    "git",
                    "add",
                    "tracked.py",
                ],
                cwd=repo,
                check=True,
            )

            subprocess.run(
                [
                    "git",
                    "commit",
                    "-m",
                    "fixture",
                ],
                cwd=repo,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            # Simulate artifacts created before run_manifest materialization.
            runtime_artifact = (
                repo
                / "artifacts"
                / "runs"
                / "ssl_ref"
                / "RUN"
                / "attempt_001"
                / "pre_run_assertions.json"
            )

            runtime_artifact.parent.mkdir(
                parents=True,
            )

            runtime_artifact.write_text(
                "{}\n",
                encoding="utf-8",
            )

            commit, clean = _git_state(
                repo
            )

            self.assertEqual(
                len(commit),
                40,
            )

            self.assertTrue(
                clean
            )

            # Untracked source outside artifacts remains forbidden.
            dirty_source = repo / "dirty.py"

            dirty_source.write_text(
                "x = 2\n",
                encoding="utf-8",
            )

            with self.assertRaises(
                RuntimeError
            ):
                _git_state(
                    repo
                )


if __name__ == "__main__":
    unittest.main()
