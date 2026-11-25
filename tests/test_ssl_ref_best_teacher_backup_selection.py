from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import src.utils.s9_active_backup as backup_module
from src.utils.s9_active_backup import ActiveBackupManager


class TestBestTeacherBackupSelection(unittest.TestCase):

    def check_selection(self, namespace):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            run_id = (
                "SSLREF_R50_B20_S01"
                if namespace == "ssl_ref"
                else "OFF_SSL_R50_B20_S01"
            )
            attempt = (
                repo / "artifacts" / "runs"
                / namespace / run_id / "attempt_001"
            )

            paths = (
                "evaluation/validation/best_teacher_predictions.json",
                "evaluation/validation/operating_point_metrics.json",
            )

            for relative in paths:
                path = attempt / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}", encoding="utf-8")

            with patch.object(
                backup_module,
                "validate_backup_runtime",
                return_value={
                    "rclone": "/fake/rclone",
                    "rclone_conf": "/fake/rclone.conf",
                    "backup_root": "gdrive:SSOD_Backup/vast_test",
                },
            ):
                manager = ActiveBackupManager(
                    repo, attempt, namespace=namespace
                )

            selected = {
                relative for relative, _ in manager._existing_files()
            }
            return {relative: relative in selected for relative in paths}

    def test_ssl_ref_selects_best_teacher_artifacts(self):
        result = self.check_selection("ssl_ref")
        self.assertEqual(len(result), 2)
        self.assertTrue(all(result.values()), result)

    def test_official_does_not_inherit_ssl_ref_artifacts(self):
        result = self.check_selection("official")
        self.assertEqual(len(result), 2)
        self.assertFalse(any(result.values()), result)


if __name__ == "__main__":
    unittest.main()
