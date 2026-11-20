from pathlib import Path
import inspect
import tempfile
import unittest
from unittest.mock import patch

import src.utils.s9_active_backup as backup_module
from src.utils.s9_active_backup import (
    ActiveBackupManager,
    BackupRuntimeError,
    recover_official_attempt,
)


def fake_runtime():
    return {
        "rclone": "/fake/rclone",
        "rclone_conf": "/fake/rclone.conf",
        "backup_root": "gdrive:SSOD_Backup/vast_test",
    }


class TestS9ActiveBackupNamespaceRegression(unittest.TestCase):

    def test_active_backup_default_namespace_remains_official(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            attempt = (
                repo
                / "artifacts"
                / "runs"
                / "official"
                / "OFF_SSL_R50_B01_S01"
                / "attempt_001"
            )
            attempt.mkdir(parents=True)

            with patch.object(
                backup_module,
                "validate_backup_runtime",
                return_value=fake_runtime(),
            ):
                manager = ActiveBackupManager(
                    repo,
                    attempt,
                )

            self.assertEqual(
                manager.namespace,
                "official",
            )

            self.assertTrue(
                manager.remote_root.endswith(
                    "/artifacts/runs/official/"
                    "OFF_SSL_R50_B01_S01/attempt_001"
                )
            )

    def test_active_backup_ssl_ref_namespace_is_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            attempt = (
                repo
                / "artifacts"
                / "runs"
                / "ssl_ref"
                / "SSLREF_R50_B01_S01"
                / "attempt_001"
            )
            attempt.mkdir(parents=True)

            with patch.object(
                backup_module,
                "validate_backup_runtime",
                return_value=fake_runtime(),
            ):
                manager = ActiveBackupManager(
                    repo,
                    attempt,
                    namespace="ssl_ref",
                )

            self.assertEqual(
                manager.namespace,
                "ssl_ref",
            )

            self.assertTrue(
                manager.remote_root.endswith(
                    "/artifacts/runs/ssl_ref/"
                    "SSLREF_R50_B01_S01/attempt_001"
                )
            )

    def test_namespace_cannot_cross_attempt_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            attempt = (
                repo
                / "artifacts"
                / "runs"
                / "official"
                / "OFF_SSL_R50_B01_S01"
                / "attempt_001"
            )
            attempt.mkdir(parents=True)

            with patch.object(
                backup_module,
                "validate_backup_runtime",
                return_value=fake_runtime(),
            ):
                with self.assertRaises(BackupRuntimeError):
                    ActiveBackupManager(
                        repo,
                        attempt,
                        namespace="ssl_ref",
                    )

    def test_public_defaults_preserve_official_semantics(self):
        manager_signature = inspect.signature(
            ActiveBackupManager.__init__
        )

        recovery_signature = inspect.signature(
            recover_official_attempt
        )

        self.assertEqual(
            manager_signature.parameters[
                "namespace"
            ].default,
            "official",
        )

        self.assertEqual(
            recovery_signature.parameters[
                "namespace"
            ].default,
            "official",
        )


if __name__ == "__main__":
    unittest.main()