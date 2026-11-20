import inspect
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from src.utils.s9_active_backup import (
    ActiveBackupManager,
    BackupRuntimeError,
    SSL_REF_TRANSACTION_ARCHIVE,
    _build_ssl_ref_transaction_archive,
    _restore_ssl_ref_transaction_archive,
    recover_official_attempt,
)


class SSLRefBackupArchiveRegression(unittest.TestCase):

    def _write_transactions(
        self,
        root: Path,
        count: int,
    ) -> None:
        root.mkdir(
            parents=True,
            exist_ok=True,
        )

        for index in range(count):
            path = (
                root
                / f"batch_{index:08d}.json"
            )

            path.write_text(
                json.dumps(
                    {
                        "logical_batch_id": index,
                        "value": index * 10,
                    },
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

    def test_archive_is_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "source"

            self._write_transactions(
                source,
                5,
            )

            first = root / "first.tar"
            second = root / "second.tar"

            self.assertEqual(
                _build_ssl_ref_transaction_archive(
                    source,
                    first,
                ),
                5,
            )

            self.assertEqual(
                _build_ssl_ref_transaction_archive(
                    source,
                    second,
                ),
                5,
            )

            self.assertEqual(
                first.read_bytes(),
                second.read_bytes(),
            )

    def test_archive_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "source"

            self._write_transactions(
                source,
                5,
            )

            archive = root / "transactions.tar"

            self.assertEqual(
                _build_ssl_ref_transaction_archive(
                    source,
                    archive,
                ),
                5,
            )

            restored = root / "restored"

            self.assertEqual(
                _restore_ssl_ref_transaction_archive(
                    archive,
                    restored,
                ),
                5,
            )

            original = sorted(
                p.relative_to(source).as_posix()
                for p in source.rglob("*.json")
            )

            recovered = sorted(
                p.relative_to(restored).as_posix()
                for p in restored.rglob("*.json")
            )

            self.assertEqual(
                original,
                recovered,
            )

            for relative in original:
                self.assertEqual(
                    (source / relative).read_bytes(),
                    (restored / relative).read_bytes(),
                )

    def test_archive_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            archive = root / "unsafe.tar"

            payload = b'{"unsafe": true}\n'

            with tarfile.open(
                archive,
                mode="w",
            ) as handle:

                info = tarfile.TarInfo(
                    "../escape.json"
                )

                info.size = len(payload)

                handle.addfile(
                    info,
                    io.BytesIO(payload),
                )

            with self.assertRaises(
                BackupRuntimeError
            ):
                _restore_ssl_ref_transaction_archive(
                    archive,
                    root / "restored",
                )

            self.assertFalse(
                (root / "escape.json").exists()
            )

    def test_individual_transaction_discovery_disabled(self):
        source = inspect.getsource(
            ActiveBackupManager._existing_files
        )

        self.assertNotIn(
            "transaction_dir.rglob",
            source,
        )

        self.assertIn(
            "method_evidence/b2_batch_transactions/",
            source,
        )

    def test_sync_uses_single_transaction_archive(self):
        source = inspect.getsource(
            ActiveBackupManager.sync
        )

        self.assertIn(
            "_sync_ssl_ref_transaction_archive()",
            source,
        )

        self.assertEqual(
            SSL_REF_TRANSACTION_ARCHIVE,
            "method_evidence/b2_batch_transactions.tar",
        )

    def test_recovery_restores_transaction_archive(self):
        source = inspect.getsource(
            recover_official_attempt
        )

        self.assertIn(
            "_restore_ssl_ref_transaction_archive",
            source,
        )

        self.assertIn(
            'namespace == "ssl_ref"',
            source,
        )

    def test_official_namespace_does_not_gain_transactions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            transaction_dir = (
                root
                / "method_evidence"
                / "b2_batch_transactions"
            )

            self._write_transactions(
                transaction_dir,
                3,
            )

            manager = object.__new__(
                ActiveBackupManager
            )

            manager.attempt_dir = root
            manager.namespace = "official"

            paths = {
                relative
                for relative, _
                in manager._existing_files()
            }

            self.assertFalse(
                any(
                    path.startswith(
                        "method_evidence/"
                        "b2_batch_transactions/"
                    )
                    for path in paths
                )
            )

    def test_closure_order_and_failure_rollback(self):
        repo_root = (
            Path(__file__)
            .resolve()
            .parents[1]
        )

        launcher = (
            repo_root
            / "scripts"
            / "run_ssl_ref.py"
        ).read_text(
            encoding="utf-8"
        )

        finalize_position = launcher.index(
            "        backup.finalize()"
        )

        close_position = launcher.index(
            "        close_ssl_ref_run_manifest(",
            finalize_position,
        )

        closed_position = launcher.index(
            '            "CLOSED_VERIFIED",',
            close_position,
        )

        metadata_position = launcher.index(
            '"run_completion_closed_verified"',
            closed_position,
        )

        self.assertLess(
            finalize_position,
            close_position,
        )

        self.assertLess(
            close_position,
            closed_position,
        )

        self.assertLess(
            closed_position,
            metadata_position,
        )

        normalized_launcher = " ".join(
            launcher.split()
        )

        self.assertIn(
            'attempt_manifest[ "training_status" ] '
            '= "TECHNICAL_FAILURE"',
            normalized_launcher,
        )

        self.assertIn(
            "attempt_manifest.pop(",
            normalized_launcher,
        )

        self.assertIn(
            '"closure", None,',
            normalized_launcher,
        )

        self.assertIn(
            "backup is not None "
            "and failure_manifest_ready",
            normalized_launcher,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
