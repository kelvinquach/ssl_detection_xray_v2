"""Runtime context and transactional history hook for SSL + REF."""

import json
import os
from pathlib import Path

from src.utils.ssl_non_vlm_refinement_batch_audit import (
    finalize_b2_batch_audit,
)

from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmdet.registry import HOOKS

from src.utils.optimizer_update_counter import ActualOptimizerUpdateCounter
from src.utils.resume_checkpoint_hook import RUNNER_COUNTER_ATTR


@HOOKS.register_module()
class SSLNonVLMRefinementHistoryHook(Hook):
    priority = "BELOW_NORMAL"

    def __init__(self):
        self._last_updates = None
        self._audit_path = None
        self._candidate_audit_path = None
        self._run_id = None

    @staticmethod
    def _model(runner):
        model = runner.model
        if is_model_wrapper(model):
            model = model.module
        return model

    @staticmethod
    def _counter(runner):
        counter = getattr(runner, RUNNER_COUNTER_ATTR, None)
        if not isinstance(counter, ActualOptimizerUpdateCounter):
            raise RuntimeError(
                "SSL_REF_REQUIRES_ACTUAL_OPTIMIZER_UPDATE_COUNTER"
            )
        return counter

    @staticmethod
    def _write_jsonl_atomic_append(
        path: Path,
        payload: dict,
    ) -> None:
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        line = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ) + "\n"

        with path.open(
            "a",
            encoding="utf-8",
        ) as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    @staticmethod
    def _reconcile_audit_for_resume(
        path: Path,
        resume_logical_batch_id: int,
    ) -> None:
        """Keep only rows strictly before resumed raw loop iteration."""

        if not path.is_file():
            return

        kept = []
        seen = set()

        with path.open(
            "r",
            encoding="utf-8",
        ) as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue

                try:
                    row = json.loads(line)
                except Exception as exc:
                    raise RuntimeError(
                        "SSL_REF_BATCH_AUDIT_INVALID_JSONL:"
                        f"{line_number}"
                    ) from exc

                logical_batch_id = row.get(
                    "logical_batch_id"
                )

                if (
                    isinstance(logical_batch_id, bool)
                    or not isinstance(
                        logical_batch_id,
                        int,
                    )
                    or logical_batch_id < 0
                ):
                    raise RuntimeError(
                        "SSL_REF_BATCH_AUDIT_INVALID_LOGICAL_BATCH_ID:"
                        f"{line_number}"
                    )

                if logical_batch_id in seen:
                    raise RuntimeError(
                        "SSL_REF_BATCH_AUDIT_DUPLICATE_LOGICAL_BATCH_ID:"
                        f"{logical_batch_id}"
                    )

                seen.add(logical_batch_id)

                if logical_batch_id < resume_logical_batch_id:
                    kept.append(row)

        tmp = path.with_name(
            path.name + ".resume_tmp"
        )

        with tmp.open(
            "w",
            encoding="utf-8",
        ) as f:
            for row in kept:
                f.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            f.flush()
            os.fsync(f.fileno())

        tmp.replace(path)

    @staticmethod
    def _reconcile_candidate_evidence_for_resume(
        path: Path,
        resume_logical_batch_id: int,
    ) -> None:
        if not path.is_file():
            return

        kept = []
        seen = set()

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                row = json.loads(line)
                identity = row["candidate_id"]

                if identity in seen:
                    raise RuntimeError(
                        "SSL_REF_DUPLICATE_CANDIDATE_ID"
                    )
                seen.add(identity)

                if int(row["logical_batch_id"]) < resume_logical_batch_id:
                    kept.append(row)

        temporary = path.with_name(path.name + ".resume_tmp")

        with temporary.open("w", encoding="utf-8") as file:
            for row in kept:
                file.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ) + "\n"
                )
            file.flush()
            os.fsync(file.fileno())

        temporary.replace(path)

    @staticmethod
    def _reconcile_transactions_for_resume(
        work_dir: Path,
        run_id: str,
        resume_logical_batch_id: int,
    ) -> None:
        """Restore consistent evidence from complete batch transactions."""
        evidence_dir = work_dir / "method_evidence"
        transaction_dir = evidence_dir / "b2_batch_transactions"
        audit_path = evidence_dir / "b2_training_batch_audit.jsonl"

        if resume_logical_batch_id < 0:
            raise RuntimeError("SSL_REF_INVALID_RESUME_BATCH_ID")

        transactions = {}
        stale_paths = []

        if transaction_dir.is_dir():
            for transaction_path in sorted(
                transaction_dir.glob("batch_*.json")
            ):
                transaction = json.loads(
                    transaction_path.read_text(encoding="utf-8")
                )

                batch_id = transaction.get("logical_batch_id")

                if type(batch_id) is not int or batch_id < 0:
                    raise RuntimeError(
                        "SSL_REF_INVALID_TRANSACTION_BATCH_ID"
                    )

                expected_name = f"batch_{batch_id:08d}.json"

                if transaction_path.name != expected_name:
                    raise RuntimeError(
                        "SSL_REF_TRANSACTION_FILENAME_MISMATCH"
                    )

                if transaction.get("run_id") != run_id:
                    raise RuntimeError(
                        "SSL_REF_TRANSACTION_RUN_ID_MISMATCH"
                    )

                batch_audit = transaction.get("batch_audit")
                candidates = transaction.get("candidate_records")

                if not isinstance(batch_audit, dict):
                    raise RuntimeError(
                        "SSL_REF_TRANSACTION_BATCH_AUDIT_INVALID"
                    )

                if not isinstance(candidates, list):
                    raise RuntimeError(
                        "SSL_REF_TRANSACTION_CANDIDATES_INVALID"
                    )

                if (
                    batch_audit.get("run_id") != run_id
                    or batch_audit.get("logical_batch_id") != batch_id
                ):
                    raise RuntimeError(
                        "SSL_REF_TRANSACTION_AUDIT_IDENTITY_MISMATCH"
                    )

                seen_candidates = set()

                for record in candidates:
                    if not isinstance(record, dict):
                        raise RuntimeError(
                            "SSL_REF_TRANSACTION_CANDIDATE_INVALID"
                        )

                    if (
                        record.get("run_id") != run_id
                        or record.get("logical_batch_id") != batch_id
                    ):
                        raise RuntimeError(
                            "SSL_REF_TRANSACTION_CANDIDATE_IDENTITY_MISMATCH"
                        )

                    identity = [
                        record.get("run_id"),
                        record.get("logical_batch_id"),
                        record.get("image_id"),
                        record.get("native_candidate_index"),
                    ]

                    if (
                        type(identity[2]) is not int
                        or type(identity[3]) is not int
                        or identity[3] < 0
                    ):
                        raise RuntimeError(
                            "SSL_REF_INVALID_CANDIDATE_IDENTITY_TYPES"
                        )

                    expected_id = json.dumps(
                        identity,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )

                    if record.get("candidate_id") != expected_id:
                        raise RuntimeError(
                            "SSL_REF_CANDIDATE_IDENTITY_MISMATCH"
                        )

                    if expected_id in seen_candidates:
                        raise RuntimeError(
                            "SSL_REF_DUPLICATE_CANDIDATE_ID"
                        )

                    seen_candidates.add(expected_id)

                    for key in ("fifo_hash_before", "fifo_hash_after"):
                        if record.get(key) != batch_audit.get(key):
                            raise RuntimeError(
                                "SSL_REF_CANDIDATE_FIFO_HASH_MISMATCH"
                            )

                    for key in (
                        "optimizer_update_committed",
                        "amp_step_skipped",
                    ):
                        if record.get(key) != batch_audit.get(key):
                            raise RuntimeError(
                                "SSL_REF_CANDIDATE_TRANSACTION_MISMATCH"
                            )

                if batch_id in transactions:
                    raise RuntimeError(
                        "SSL_REF_DUPLICATE_TRANSACTION_BATCH_ID"
                    )

                if batch_id < resume_logical_batch_id:
                    transactions[batch_id] = batch_audit
                else:
                    stale_paths.append(transaction_path)

        expected_ids = set(range(resume_logical_batch_id))

        if set(transactions) != expected_ids:
            missing = sorted(expected_ids - set(transactions))
            raise RuntimeError(
                "SSL_REF_MISSING_COMMITTED_TRANSACTIONS:"
                + str(missing[:20])
            )

        # Keep transactions outside the resumed checkpoint as
        # archived evidence rather than silently deleting them.
        if stale_paths:
            import hashlib

            archive_dir = transaction_dir / "resume_discarded"
            archive_dir.mkdir(parents=True, exist_ok=True)

            for stale_path in stale_paths:
                contents = stale_path.read_bytes()
                digest = hashlib.sha256(contents).hexdigest()
                archived = (
                    archive_dir
                    / f"{stale_path.stem}_{digest}.json"
                )

                if archived.exists():
                    if archived.read_bytes() != contents:
                        raise RuntimeError(
                            "SSL_REF_ARCHIVE_CONTENT_CONFLICT"
                        )
                    stale_path.unlink()
                else:
                    os.replace(stale_path, archived)

        evidence_dir.mkdir(parents=True, exist_ok=True)

        temporary = audit_path.with_name(
            audit_path.name + ".rebuild_tmp"
        )

        with temporary.open("w", encoding="utf-8") as file:
            for batch_id in range(resume_logical_batch_id):
                file.write(
                    json.dumps(
                        transactions[batch_id],
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ) + "\n"
                )

            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary, audit_path)

    def before_train(self, runner):
        manifest_path = (
            Path(runner.work_dir).parent / "run_root_manifest.json"
        )

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"SSL_REF_RUN_ROOT_MANIFEST_MISSING: {manifest_path}"
            )

        payload = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        run_id = payload.get("run_id")

        if not isinstance(run_id, str) or not run_id:
            raise RuntimeError(
                "SSL_REF_RUN_ID_MISSING_OR_INVALID"
            )

        model = self._model(runner)
        model.set_non_vlm_refinement_run_id(run_id)

        self._run_id = run_id
        self._audit_path = (
            Path(runner.work_dir)
            / "method_evidence"
            / "b2_training_batch_audit.jsonl"
        )
        self._candidate_audit_path = (
            Path(runner.work_dir)
            / "method_evidence"
            / "b2_online_candidate_evidence.jsonl"
        )

        resume_logical_batch_id = int(
            getattr(runner, "iter", 0)
        )

        self._reconcile_transactions_for_resume(
            Path(runner.work_dir),
            run_id,
            resume_logical_batch_id,
        )

        self._last_updates = self._counter(runner).count

    def before_train_iter(
        self,
        runner,
        batch_idx,
        data_batch=None,
    ):
        self._model(
            runner
        ).set_non_vlm_refinement_logical_batch_id(
            int(batch_idx)
        )

    def after_train_iter(
        self,
        runner,
        batch_idx,
        data_batch=None,
        outputs=None,
    ):
        if self._last_updates is None:
            raise RuntimeError(
                "SSL_REF_HISTORY_HOOK_NOT_INITIALIZED"
            )

        current = self._counter(runner).count
        delta = current - self._last_updates

        if delta not in (0, 1):
            raise RuntimeError(
                f"SSL_REF_INVALID_ACTUAL_UPDATE_DELTA: {delta}"
            )

        model = self._model(runner)

        if delta == 1:
            model.commit_non_vlm_refinement_history()
        else:
            model.discard_non_vlm_refinement_history()

        staged_audit = (
            model.pop_non_vlm_refinement_batch_audit()
        )

        required_loss_audit_fields = {
            "n_sampled_rois",
            "n_positive_rois",
            "n_negative_rois",
            "n_positive_rois_assigned_to_mined",
            "reference_weight_sum",
            "weighted_positive_weight_sum",
            "F_ref",
            "classification_loss_before_method_weighting",
            "classification_loss_after_method_weighting",
        }

        missing_loss_fields = sorted(
            required_loss_audit_fields
            - set(staged_audit)
        )

        if missing_loss_fields:
            raise RuntimeError(
                "SSL_REF_BATCH_AUDIT_MISSING_LOSS_FIELDS:"
                + ",".join(missing_loss_fields)
            )

        if staged_audit.get("run_id") != self._run_id:
            raise RuntimeError(
                "SSL_REF_BATCH_AUDIT_RUN_ID_MISMATCH"
            )

        if (
            staged_audit.get("logical_batch_id")
            != int(batch_idx)
        ):
            raise RuntimeError(
                "SSL_REF_BATCH_AUDIT_LOGICAL_BATCH_ID_MISMATCH"
            )

        committed_history_after = (
            model.get_non_vlm_refinement_committed_history()
        )

        finalized_audit = finalize_b2_batch_audit(
            staged=staged_audit,
            committed_history_after=(
                committed_history_after
            ),
            optimizer_update_committed=(
                delta == 1
            ),
        )

        finalized_audit[
            "optimizer_update_before"
        ] = int(self._last_updates)

        finalized_audit[
            "optimizer_update_after"
        ] = int(current)

        finalized_audit[
            "audit_role"
        ] = "ONLINE_TRAINING_TRANSACTION"

        if self._audit_path is None:
            raise RuntimeError(
                "SSL_REF_BATCH_AUDIT_PATH_NOT_INITIALIZED"
            )

        candidate_records = (
            model.pop_non_vlm_refinement_candidate_records()
        )

        if self._candidate_audit_path is None:
            raise RuntimeError(
                "SSL_REF_CANDIDATE_AUDIT_PATH_NOT_INITIALIZED"
            )

        for record in candidate_records:
            if record["run_id"] != self._run_id:
                raise RuntimeError(
                    "SSL_REF_CANDIDATE_RUN_ID_MISMATCH"
                )
            if record["logical_batch_id"] != int(batch_idx):
                raise RuntimeError(
                    "SSL_REF_CANDIDATE_BATCH_ID_MISMATCH"
                )

            record["fifo_hash_after"] = (
                finalized_audit["fifo_hash_after"]
            )
            record["optimizer_update_committed"] = bool(
                delta == 1
            )
            record["amp_step_skipped"] = bool(
                delta == 0
            )

        # One authoritative evidence transaction per logical batch.
        # Both the batch audit and its candidates are stored together.
        transaction_dir = (
            Path(runner.work_dir)
            / "method_evidence"
            / "b2_batch_transactions"
        )
        transaction_dir.mkdir(parents=True, exist_ok=True)

        transaction_path = (
            transaction_dir
            / f"batch_{int(batch_idx):08d}.json"
        )
        temporary_path = transaction_path.with_suffix(".json.tmp")

        transaction = {
            "schema_version": "1.0.0",
            "run_id": self._run_id,
            "logical_batch_id": int(batch_idx),
            "batch_audit": finalized_audit,
            "candidate_records": candidate_records,
        }

        if transaction_path.exists():
            raise RuntimeError(
                "SSL_REF_DUPLICATE_BATCH_TRANSACTION:"
                + str(batch_idx)
            )

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                transaction,
                file,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, transaction_path)

        # Preserve the existing batch-audit output format.
        self._write_jsonl_atomic_append(
            self._audit_path,
            finalized_audit,
        )

        self._last_updates = current


    def after_train(self, runner):
        """Materialize online candidate evidence from saved transactions."""
        work_dir = Path(runner.work_dir)
        transaction_dir = (
            work_dir / "method_evidence" / "b2_batch_transactions"
        )
        output_path = (
            work_dir / "method_evidence"
            / "b2_online_candidate_evidence.jsonl"
        )

        expected_batches = int(runner.iter)
        transaction_paths = sorted(
            transaction_dir.glob("batch_*.json")
        )

        if len(transaction_paths) != expected_batches:
            raise RuntimeError(
                "SSL_REF_TRANSACTION_COUNT_MISMATCH:"
                f"expected={expected_batches},"
                f"actual={len(transaction_paths)}"
            )

        temporary = output_path.with_name(
            output_path.name + ".tmp"
        )
        candidate_count = 0
        seen = set()

        with temporary.open("w", encoding="utf-8") as output:
            for batch_id, transaction_path in enumerate(
                transaction_paths
            ):
                expected_name = f"batch_{batch_id:08d}.json"

                if transaction_path.name != expected_name:
                    raise RuntimeError(
                        "SSL_REF_TRANSACTION_SEQUENCE_MISMATCH"
                    )

                transaction = json.loads(
                    transaction_path.read_text(encoding="utf-8")
                )

                if (
                    transaction["run_id"] != self._run_id
                    or transaction["logical_batch_id"] != batch_id
                ):
                    raise RuntimeError(
                        "SSL_REF_TRANSACTION_IDENTITY_MISMATCH"
                    )

                for record in transaction["candidate_records"]:
                    identity = record["candidate_id"]

                    if identity in seen:
                        raise RuntimeError(
                            "SSL_REF_DUPLICATE_CANDIDATE_ID"
                        )

                    seen.add(identity)
                    output.write(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                            allow_nan=False,
                        ) + "\n"
                    )
                    candidate_count += 1

            output.flush()
            os.fsync(output.fileno())

        os.replace(temporary, output_path)

        print(
            "SSL_REF_ONLINE_CANDIDATE_EVIDENCE=PASS "
            f"batches={expected_batches} "
            f"candidates={candidate_count}"
        )


__all__ = ["SSLNonVLMRefinementHistoryHook"]
