"""Attempt-level provenance manifest for SSL + REF."""

import hashlib
import json
import subprocess
from pathlib import Path


SCHEMA_VERSION = "1.0.0"
CONTRACT = Path(
    "docs/contracts/SSOD_VLM_METRIC_OUTPUT_CONTRACT_V1_0_LOCKED_VI.md"
)


def sha256_file(path) -> str:
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _git_state(
    repo_root: Path,
) -> tuple[str, bool]:
    """Return the exact committed source identity.

    Runtime files below artifacts/ are permitted because they are
    generated evidence. Any tracked modification or any untracked file
    outside artifacts/ fails closed.
    """
    from src.utils.ssl_ref_training_evidence import (
        require_clean_git_worktree,
    )

    commit = require_clean_git_worktree(
        repo_root
    )

    return commit, True


def _file_identity(path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)

    return {
        "path": str(p),
        "sha256": sha256_file(p),
        "size_bytes": p.stat().st_size,
    }


def materialize_ssl_ref_run_manifest(
    *,
    repo_root: Path,
    target: dict,
    attempt_id: str,
    attempt_dir: Path,
    cfg,
    technical_canary: bool,
) -> Path:
    repo_root = Path(repo_root).resolve()
    attempt_dir = Path(attempt_dir).resolve()

    git_commit, git_worktree_clean = _git_state(repo_root)

    resolved = attempt_dir / "resolved_config.yaml"
    config_sha_path = attempt_dir / "config.sha256"

    declared_config_sha = config_sha_path.read_text(
        encoding="utf-8"
    ).strip()

    observed_config_sha = sha256_file(resolved)

    if declared_config_sha != observed_config_sha:
        raise RuntimeError(
            "SSL_REF_RESOLVED_CONFIG_SHA256_MISMATCH"
        )

    labeled_ann = Path(cfg.labeled_dataset.ann_file)
    unlabeled_ann = Path(cfg.unlabeled_dataset.ann_file)
    val_ann = Path(cfg.val_dataloader.dataset.ann_file)

    source_paths = [
        Path("scripts/run_ssl_ref.py"),
        Path(
            "src/utils/"
            "ssl_ref_training_evidence.py"
        ),
        Path(
            "src/utils/"
            "s9_active_backup.py"
        ),
        Path(
            "src/detectors/"
            "ssl_non_vlm_refinement_soft_teacher.py"
        ),
        Path(
            "src/hooks/"
            "ssl_non_vlm_refinement_history_hook.py"
        ),
        Path(
            "src/utils/"
            "ssl_non_vlm_refinement_selection.py"
        ),
        Path(
            "src/utils/"
            "ssl_non_vlm_refinement_history.py"
        ),
        Path(
            "src/utils/"
            "ssl_non_vlm_refinement_policy.py"
        ),
    ]

    source_identity = {}
    for rel in source_paths:
        p = repo_root / rel
        if not p.is_file():
            raise FileNotFoundError(p)
        source_identity[str(rel)] = {
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
        }

    environment = json.loads(
        (
            attempt_dir / "environment_reference.json"
        ).read_text(encoding="utf-8")
    )

    summary_hooks = [
        hook
        for hook in cfg.get("custom_hooks", [])
        if hook.get("type") == "SSLTrainingSummaryHook"
    ]

    if len(summary_hooks) != 1:
        raise RuntimeError(
            "SSL_REF_EXPECT_EXACTLY_ONE_SSL_TRAINING_SUMMARY_HOOK:"
            f" observed={len(summary_hooks)}"
        )

    summary_hook = summary_hooks[0]

    for key in (
        "effective_labeled_batch",
        "effective_unlabeled_batch",
    ):
        if key not in summary_hook:
            raise RuntimeError(
                "SSL_REF_TRAINING_SUMMARY_HOOK_FIELD_MISSING:"
                + key
            )

    effective_labeled_batch = int(
        summary_hook["effective_labeled_batch"]
    )
    effective_unlabeled_batch = int(
        summary_hook["effective_unlabeled_batch"]
    )

    if (
        effective_labeled_batch <= 0
        or effective_unlabeled_batch <= 0
    ):
        raise RuntimeError(
            "SSL_REF_EFFECTIVE_BATCH_MUST_BE_POSITIVE"
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "SSL_REF_RUN_MANIFEST",

        "run_id": target["run_id"],
        "attempt_id": attempt_id,
        "run_type": (
            "TECHNICAL_CANARY"
            if technical_canary
            else "SSL_REF"
        ),
        "condition_role": target["condition_role"],
        "method": "SSL_REF",
        "architecture": target["architecture"],
        "budget": target["budget"],
        "seed_index": int(target["seed_index"]),
        "training_seed": int(target["training_seed"]),
        "partition_seed": 42,

        "entrypoint_id": "scripts/run_ssl_ref.py",
        "git_commit": git_commit,
        "git_worktree_clean": git_worktree_clean,

        "executable_config_path": str(
            target["config"].relative_to(repo_root)
        ),
        "executable_config_sha256":
            sha256_file(target["config"]),
        "resolved_config_sha256": observed_config_sha,

        "metric_output_contract": {
            "path": str(CONTRACT),
            "sha256": sha256_file(repo_root / CONTRACT),
        },

        "source_identity": source_identity,

        "data_identity": {
            "labeled_annotations":
                _file_identity(labeled_ann),
            "unlabeled_annotations":
                _file_identity(unlabeled_ann),
            "validation_annotations":
                _file_identity(val_ann),
        },

        "environment_evidence":
            environment["source_evidence"],

        "training_protocol": {
            "expected_optimizer_updates":
                int(cfg.train_cfg.max_iters),
            "validation_interval_updates":
                int(cfg.train_cfg.val_interval),
            "effective_labeled_batch":
                effective_labeled_batch,
            "effective_unlabeled_batch":
                effective_unlabeled_batch,
            "l_u_ratio": "1:1",
        },

        "checkpoint_policy": {
            "selection_split": "validation",
            "selection_model": "EMA_TEACHER",
            "selection_metric": "bbox_mAP_50_95",
            "selection_rule":
                "ARGMAX_VALIDATION_TEACHER_BBOX_MAP_50_95",
            "qpseudo_checkpoint_role":
                "LAST_EMA_TEACHER",
        },

        "firewall": {
            "validation_only": True,
            "final_test_eligible": False,
            "test_access_authorized": False,
            "final_test_accessed": False,
        },

        "training_status": "RUNNING",
    }

    output = attempt_dir / "run_manifest.json"
    _write_json_atomic(output, payload)
    return output


def close_ssl_ref_run_manifest(
    *,
    attempt_dir: Path,
    report: dict,
) -> Path:
    """Close scientific SSL+REF or non-scientific technical-canary manifest."""

    attempt_dir = Path(attempt_dir)
    path = attempt_dir / "run_manifest.json"

    if not path.is_file():
        raise FileNotFoundError(
            f"SSL_REF_RUN_MANIFEST_MISSING: {path}"
        )

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    run_type = payload.get("run_type")
    is_technical_canary = (
        run_type == "TECHNICAL_CANARY"
    )

    report_artifact_type = report.get("artifact_type")

    if is_technical_canary:
        expected_report_type = (
            "SSL_REF_TECHNICAL_CANARY_COMPLETION_REPORT"
        )
    else:
        expected_report_type = (
            "SSL_REF_TRAINING_COMPLETION_REPORT"
        )

    if report_artifact_type != expected_report_type:
        raise RuntimeError(
            "SSL_REF_CLOSURE_REPORT_TYPE_MISMATCH: "
            f"run_type={run_type!r} "
            f"report_type={report_artifact_type!r} "
            f"expected={expected_report_type!r}"
        )

    if report.get("run_id") != payload.get("run_id"):
        raise RuntimeError(
            "SSL_REF_CLOSURE_RUN_ID_MISMATCH"
        )

    if report.get("attempt_id") != payload.get("attempt_id"):
        raise RuntimeError(
            "SSL_REF_CLOSURE_ATTEMPT_ID_MISMATCH"
        )

    summary_path = (
        attempt_dir
        / "metrics"
        / "validation"
        / "training_summary.json"
    )

    if not summary_path.is_file():
        raise FileNotFoundError(
            "SSL_REF_TRAINING_SUMMARY_MISSING: "
            f"{summary_path}"
        )

    summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    for key in (
        "amp_skipped_step_count",
        "ema_update_count",
    ):
        if key not in summary:
            raise RuntimeError(
                "SSL_REF_TRAINING_SUMMARY_FIELD_MISSING:"
                + key
            )

    last = (
        attempt_dir
        / "checkpoints"
        / "last_ema_teacher.pth"
    )
    checkpoint_index = (
        attempt_dir
        / "checkpoints"
        / "checkpoint_index.json"
    )

    if not last.is_file():
        raise FileNotFoundError(
            f"SSL_REF_LAST_EMA_TEACHER_MISSING: {last}"
        )

    if not checkpoint_index.is_file():
        raise FileNotFoundError(
            "SSL_REF_CHECKPOINT_INDEX_MISSING: "
            f"{checkpoint_index}"
        )

    closure = {
        "expected_optimizer_updates":
            int(report["expected_optimizer_updates"]),
        "observed_optimizer_updates":
            int(report["observed_optimizer_updates"]),
        "amp_skipped_step_count":
            int(summary["amp_skipped_step_count"]),
        "ema_update_count":
            int(summary["ema_update_count"]),
        "last_ema_teacher": {
            "path":
                "checkpoints/last_ema_teacher.pth",
            "sha256":
                sha256_file(last),
        },
        "checkpoint_index_sha256":
            sha256_file(checkpoint_index),
    }

    if is_technical_canary:
        # Canary deliberately performs no validation and must
        # never materialize scientific BEST-selection evidence.
        if report.get("training_status") != "TECHNICAL_CANARY_PASS":
            raise RuntimeError(
                "SSL_REF_CANARY_REPORT_NOT_PASS"
            )

        if report.get("scientific_result") is not False:
            raise RuntimeError(
                "SSL_REF_CANARY_SCIENTIFIC_RESULT_MUST_BE_FALSE"
            )

        if report.get("validation_executed") is not False:
            raise RuntimeError(
                "SSL_REF_CANARY_VALIDATION_MUST_BE_FALSE"
            )

        if report.get("best_checkpoint_expected") is not False:
            raise RuntimeError(
                "SSL_REF_CANARY_BEST_EXPECTATION_MUST_BE_FALSE"
            )

        forbidden = [
            attempt_dir
            / "checkpoints"
            / "best_ema_teacher.pth",

            attempt_dir
            / "metrics"
            / "validation"
            / "validation_best_teacher.json",

            attempt_dir
            / "metrics"
            / "validation"
            / "validation_history.csv",

            attempt_dir
            / "metrics"
            / "validation"
            / "classwise_validation_ap.csv",
        ]

        unexpected = [
            str(p.relative_to(attempt_dir))
            for p in forbidden
            if p.exists()
        ]

        if unexpected:
            raise RuntimeError(
                "SSL_REF_CANARY_FORBIDDEN_SCIENTIFIC_ARTIFACTS:"
                + ",".join(unexpected)
            )

        closure.update({
            "scientific_result": False,
            "validation_executed": False,
            "best_checkpoint_expected": False,
        })

        payload["training_status"] = (
            "TECHNICAL_CANARY_PASS"
        )

    else:
        if report.get("training_status") != "CLOSED_VERIFIED":
            raise RuntimeError(
                "SSL_REF_SCIENTIFIC_REPORT_NOT_CLOSED_VERIFIED"
            )

        best_path = (
            attempt_dir
            / "metrics"
            / "validation"
            / "validation_best_teacher.json"
        )
        best_checkpoint = (
            attempt_dir
            / "checkpoints"
            / "best_ema_teacher.pth"
        )

        if not best_path.is_file():
            raise FileNotFoundError(
                "SSL_REF_VALIDATION_BEST_MISSING: "
                f"{best_path}"
            )

        if not best_checkpoint.is_file():
            raise FileNotFoundError(
                "SSL_REF_BEST_EMA_TEACHER_MISSING: "
                f"{best_checkpoint}"
            )

        best = json.loads(
            best_path.read_text(encoding="utf-8")
        )

        for key in (
            "checkpoint_path",
            "checkpoint_sha256",
            "selected_update",
            "selected_metric_value",
        ):
            if key not in best:
                raise RuntimeError(
                    "SSL_REF_VALIDATION_BEST_FIELD_MISSING:"
                    + key
                )

        if (
            best["checkpoint_sha256"]
            != sha256_file(best_checkpoint)
        ):
            raise RuntimeError(
                "SSL_REF_BEST_CHECKPOINT_SHA256_MISMATCH"
            )

        closure["best_ema_teacher"] = {
            "path":
                best["checkpoint_path"],
            "sha256":
                best["checkpoint_sha256"],
            "selected_update":
                int(best["selected_update"]),
            "selected_metric_value":
                float(best["selected_metric_value"]),
        }

        payload["training_status"] = (
            "CLOSED_VERIFIED"
        )

    payload["closure"] = closure

    _write_json_atomic(
        path,
        payload,
    )

    return path


__all__ = [
    "materialize_ssl_ref_run_manifest",
    "close_ssl_ref_run_manifest",
]
