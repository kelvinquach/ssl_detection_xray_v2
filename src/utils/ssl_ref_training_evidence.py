"""Fail-closed provenance and online-training evidence checks for SSL + REF."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _write_json_atomic(
    path: Path,
    payload: dict,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_name(
        path.name + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            payload,
            handle,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())

    os.replace(
        temporary,
        path,
    )


def _read_jsonl(
    path: Path,
    *,
    allow_empty: bool,
) -> list[dict]:
    if not path.is_file():
        raise RuntimeError(
            "SSL_REF_REQUIRED_JSONL_MISSING:"
            + str(path)
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for line_number, line in enumerate(
            handle,
            start=1,
        ):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except Exception as exc:
                raise RuntimeError(
                    "SSL_REF_INVALID_JSONL:"
                    f"{path}:{line_number}"
                ) from exc

            if not isinstance(row, dict):
                raise RuntimeError(
                    "SSL_REF_JSONL_ROW_NOT_OBJECT:"
                    f"{path}:{line_number}"
                )

            rows.append(row)

    if not allow_empty and not rows:
        raise RuntimeError(
            "SSL_REF_REQUIRED_JSONL_EMPTY:"
            + str(path)
        )

    return rows


def require_clean_git_worktree(
    repo_root: Path,
) -> str:
    """Require committed source while allowing runtime artifacts.

    Every Git-tracked file must exactly match HEAD.

    Untracked files are allowed only below ``artifacts/`` because that
    tree contains run outputs, backup/recovery state and other runtime
    evidence. Untracked source, configuration, documentation or test
    files outside ``artifacts/`` fail closed.
    """

    repo_root = Path(
        repo_root
    ).resolve()

    commit = subprocess.check_output(
        [
            "git",
            "rev-parse",
            "HEAD",
        ],
        cwd=repo_root,
        text=True,
    ).strip()

    tracked_diff = subprocess.run(
        [
            "git",
            "diff",
            "--quiet",
            "HEAD",
            "--",
        ],
        cwd=repo_root,
    )

    if tracked_diff.returncode not in (
        0,
        1,
    ):
        raise RuntimeError(
            "SSL_REF_GIT_TRACKED_DIFF_CHECK_FAILED"
        )

    if tracked_diff.returncode == 1:
        raise RuntimeError(
            "SSL_REF_TRACKED_WORKTREE_MUST_MATCH_HEAD"
        )

    untracked_raw = subprocess.check_output(
        [
            "git",
            "ls-files",
            "--others",
            "--exclude-standard",
            "-z",
        ],
        cwd=repo_root,
    )

    untracked = [
        item.decode(
            "utf-8",
            errors="strict",
        ).replace("\\", "/")
        for item in untracked_raw.split(b"\0")
        if item
    ]

    forbidden_untracked = [
        path
        for path in untracked
        if not path.startswith(
            "artifacts/"
        )
    ]

    if forbidden_untracked:
        raise RuntimeError(
            "SSL_REF_UNTRACKED_NON_ARTIFACT_FILES:"
            + "|".join(
                forbidden_untracked[:20]
            )
        )

    return commit


def validate_online_training_evidence(
    *,
    attempt_dir: Path,
    run_id: str,
    expected_optimizer_updates: int,
) -> dict:
    """Validate evidence generated during Student training.

    This is intentionally separate from the full post-training
    Metric/Output Contract validator. It validates only evidence that
    must exist before training may close successfully.
    """

    attempt_dir = Path(
        attempt_dir
    ).resolve()

    if (
        not isinstance(run_id, str)
        or not run_id
    ):
        raise ValueError(
            "run_id must be a non-empty string"
        )

    if (
        isinstance(
            expected_optimizer_updates,
            bool,
        )
        or not isinstance(
            expected_optimizer_updates,
            int,
        )
        or expected_optimizer_updates <= 0
    ):
        raise ValueError(
            "expected_optimizer_updates "
            "must be a positive integer"
        )

    evidence_dir = (
        attempt_dir
        / "method_evidence"
    )

    audit_path = (
        evidence_dir
        / "b2_training_batch_audit.jsonl"
    )

    candidate_path = (
        evidence_dir
        / "b2_online_candidate_evidence.jsonl"
    )

    transaction_dir = (
        evidence_dir
        / "b2_batch_transactions"
    )

    fifo_path = (
        evidence_dir
        / "b2_final_training_fifo.json"
    )

    audit_rows = _read_jsonl(
        audit_path,
        allow_empty=False,
    )

    if not transaction_dir.is_dir():
        raise RuntimeError(
            "SSL_REF_TRANSACTION_DIRECTORY_MISSING:"
            + str(transaction_dir)
        )

    transaction_paths = sorted(
        transaction_dir.glob(
            "batch_*.json"
        )
    )

    if (
        len(transaction_paths)
        != len(audit_rows)
    ):
        raise RuntimeError(
            "SSL_REF_TRANSACTION_AUDIT_COUNT_MISMATCH:"
            f"transactions={len(transaction_paths)}:"
            f"audit_rows={len(audit_rows)}"
        )

    committed_update_count = 0
    candidate_records = []
    candidate_ids = set()
    previous_optimizer_after = 0

    for logical_batch_id, (
        audit_row,
        transaction_path,
    ) in enumerate(
        zip(
            audit_rows,
            transaction_paths,
        )
    ):
        expected_name = (
            f"batch_{logical_batch_id:08d}.json"
        )

        if (
            transaction_path.name
            != expected_name
        ):
            raise RuntimeError(
                "SSL_REF_TRANSACTION_SEQUENCE_MISMATCH:"
                f"expected={expected_name}:"
                f"observed={transaction_path.name}"
            )

        if (
            audit_row.get("run_id")
            != run_id
        ):
            raise RuntimeError(
                "SSL_REF_AUDIT_RUN_ID_MISMATCH:"
                f"batch={logical_batch_id}"
            )

        if (
            audit_row.get(
                "logical_batch_id"
            )
            != logical_batch_id
        ):
            raise RuntimeError(
                "SSL_REF_AUDIT_BATCH_ID_MISMATCH:"
                f"batch={logical_batch_id}"
            )

        committed = audit_row.get(
            "optimizer_update_committed"
        )

        skipped = audit_row.get(
            "amp_step_skipped"
        )

        if type(committed) is not bool:
            raise RuntimeError(
                "SSL_REF_INVALID_COMMITTED_FLAG:"
                f"batch={logical_batch_id}"
            )

        if type(skipped) is not bool:
            raise RuntimeError(
                "SSL_REF_INVALID_AMP_SKIP_FLAG:"
                f"batch={logical_batch_id}"
            )

        if skipped == committed:
            raise RuntimeError(
                "SSL_REF_COMMIT_SKIP_SEMANTICS_MISMATCH:"
                f"batch={logical_batch_id}"
            )

        optimizer_before = audit_row.get(
            "optimizer_update_before"
        )

        optimizer_after = audit_row.get(
            "optimizer_update_after"
        )

        if (
            type(optimizer_before) is not int
            or type(optimizer_after) is not int
        ):
            raise RuntimeError(
                "SSL_REF_INVALID_OPTIMIZER_COUNTER:"
                f"batch={logical_batch_id}"
            )

        if (
            optimizer_before
            != previous_optimizer_after
        ):
            raise RuntimeError(
                "SSL_REF_OPTIMIZER_COUNTER_CHAIN_BROKEN:"
                f"batch={logical_batch_id}:"
                f"before={optimizer_before}:"
                f"expected={previous_optimizer_after}"
            )

        expected_after = (
            optimizer_before
            + (
                1
                if committed
                else 0
            )
        )

        if (
            optimizer_after
            != expected_after
        ):
            raise RuntimeError(
                "SSL_REF_OPTIMIZER_COUNTER_DELTA_MISMATCH:"
                f"batch={logical_batch_id}"
            )

        previous_optimizer_after = (
            optimizer_after
        )

        if committed:
            committed_update_count += 1

        try:
            transaction = json.loads(
                transaction_path.read_text(
                    encoding="utf-8"
                )
            )
        except Exception as exc:
            raise RuntimeError(
                "SSL_REF_INVALID_TRANSACTION_JSON:"
                + str(transaction_path)
            ) from exc

        if not isinstance(
            transaction,
            dict,
        ):
            raise RuntimeError(
                "SSL_REF_TRANSACTION_NOT_OBJECT:"
                + str(transaction_path)
            )

        if (
            transaction.get("run_id")
            != run_id
            or transaction.get(
                "logical_batch_id"
            )
            != logical_batch_id
        ):
            raise RuntimeError(
                "SSL_REF_TRANSACTION_IDENTITY_MISMATCH:"
                f"batch={logical_batch_id}"
            )

        transaction_audit = (
            transaction.get(
                "batch_audit"
            )
        )

        if (
            transaction_audit
            != audit_row
        ):
            raise RuntimeError(
                "SSL_REF_TRANSACTION_AUDIT_CONTENT_MISMATCH:"
                f"batch={logical_batch_id}"
            )

        current_candidates = (
            transaction.get(
                "candidate_records"
            )
        )

        if not isinstance(
            current_candidates,
            list,
        ):
            raise RuntimeError(
                "SSL_REF_TRANSACTION_CANDIDATES_INVALID:"
                f"batch={logical_batch_id}"
            )

        for record in current_candidates:
            if not isinstance(
                record,
                dict,
            ):
                raise RuntimeError(
                    "SSL_REF_CANDIDATE_RECORD_NOT_OBJECT:"
                    f"batch={logical_batch_id}"
                )

            if (
                record.get("run_id")
                != run_id
                or record.get(
                    "logical_batch_id"
                )
                != logical_batch_id
            ):
                raise RuntimeError(
                    "SSL_REF_CANDIDATE_RECORD_IDENTITY_MISMATCH:"
                    f"batch={logical_batch_id}"
                )

            candidate_id = (
                record.get(
                    "candidate_id"
                )
            )

            if (
                not isinstance(
                    candidate_id,
                    str,
                )
                or not candidate_id
            ):
                raise RuntimeError(
                    "SSL_REF_CANDIDATE_ID_INVALID:"
                    f"batch={logical_batch_id}"
                )

            if candidate_id in candidate_ids:
                raise RuntimeError(
                    "SSL_REF_DUPLICATE_CANDIDATE_ID:"
                    + candidate_id
                )

            candidate_ids.add(
                candidate_id
            )

            if (
                record.get(
                    "optimizer_update_committed"
                )
                is not committed
            ):
                raise RuntimeError(
                    "SSL_REF_CANDIDATE_COMMIT_FLAG_MISMATCH:"
                    f"batch={logical_batch_id}"
                )

            if (
                record.get(
                    "amp_step_skipped"
                )
                is not skipped
            ):
                raise RuntimeError(
                    "SSL_REF_CANDIDATE_SKIP_FLAG_MISMATCH:"
                    f"batch={logical_batch_id}"
                )

            candidate_records.append(
                record
            )

    if (
        committed_update_count
        != expected_optimizer_updates
    ):
        raise RuntimeError(
            "SSL_REF_COMMITTED_UPDATE_COUNT_MISMATCH:"
            f"expected={expected_optimizer_updates}:"
            f"observed={committed_update_count}"
        )

    if (
        previous_optimizer_after
        != expected_optimizer_updates
    ):
        raise RuntimeError(
            "SSL_REF_FINAL_OPTIMIZER_COUNTER_MISMATCH:"
            f"expected={expected_optimizer_updates}:"
            f"observed={previous_optimizer_after}"
        )

    materialized_candidates = (
        _read_jsonl(
            candidate_path,
            allow_empty=True,
        )
    )

    if (
        materialized_candidates
        != candidate_records
    ):
        raise RuntimeError(
            "SSL_REF_CANDIDATE_EVIDENCE_CONTENT_MISMATCH:"
            f"materialized={len(materialized_candidates)}:"
            f"transactions={len(candidate_records)}"
        )

    if not fifo_path.is_file():
        raise RuntimeError(
            "SSL_REF_FINAL_FIFO_EVIDENCE_MISSING:"
            + str(fifo_path)
        )

    try:
        fifo = json.loads(
            fifo_path.read_text(
                encoding="utf-8"
            )
        )
    except Exception as exc:
        raise RuntimeError(
            "SSL_REF_FINAL_FIFO_INVALID_JSON"
        ) from exc

    if (
        not isinstance(fifo, dict)
        or fifo.get("artifact_role")
        != "FINAL_TRAINING_FIFO_EVIDENCE"
    ):
        raise RuntimeError(
            "SSL_REF_FINAL_FIFO_ROLE_INVALID"
        )

    if (
        fifo.get(
            "logical_iterations_completed"
        )
        != len(audit_rows)
    ):
        raise RuntimeError(
            "SSL_REF_FINAL_FIFO_ITERATION_COUNT_MISMATCH:"
            f"fifo={fifo.get('logical_iterations_completed')}:"
            f"audit={len(audit_rows)}"
        )

    if not isinstance(
        fifo.get("fifo_state"),
        dict,
    ):
        raise RuntimeError(
            "SSL_REF_FINAL_FIFO_STATE_INVALID"
        )

    report = {
        "schema_version": "1.0.0",
        "artifact_type":
            "SSL_REF_ONLINE_TRAINING_EVIDENCE_CLOSURE",
        "status": "PASS",
        "run_id": run_id,
        "logical_batch_count":
            len(audit_rows),
        "optimizer_update_count":
            committed_update_count,
        "amp_skipped_batch_count":
            sum(
                1
                for row in audit_rows
                if row[
                    "amp_step_skipped"
                ]
            ),
        "candidate_record_count":
            len(candidate_records),
        "batch_audit_sha256":
            _sha256(audit_path),
        "candidate_evidence_sha256":
            _sha256(candidate_path),
        "final_fifo_sha256":
            _sha256(fifo_path),
        "full_metric_output_contract_status":
            "POST_TRAINING_PENDING",
    }

    closure_path = (
        evidence_dir
        / "online_training_evidence_closure.json"
    )

    _write_json_atomic(
        closure_path,
        report,
    )

    return report


__all__ = [
    "require_clean_git_worktree",
    "validate_online_training_evidence",
]
