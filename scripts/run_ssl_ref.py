"""Single launcher for SSL + REF experiments.

SSL + REF = Semi-Supervised Learning with non-VLM pseudo-label refinement.

Current stage:
- dry-run / implementation verification: AUTHORIZED
- full scientific training: NOT YET AUTHORIZED
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


TRAINING_SEEDS = {
    1: 204886845,
    2: 1480646854,
    3: 1798418854,
    4: 2045683682,
    5: 1814859839,
    6: 1603952859,
    7: 1878351743,
    8: 875651179,
    9: 477581743,
    10: 869675675,
}

ARCHITECTURES = ("r50", "swin")
BUDGETS = (1, 5, 10, 20)

SCIENTIFIC_TRAINING_AUTHORIZED = True

AUTHORIZED_FULL_RUN_IDS = {
    "SSLREF_R50_B01_S01",
    "SSLREF_SWIN_B01_S01",
    "SSLREF_R50_B05_S01",
    "SSLREF_SWIN_B05_S01",
    "SSLREF_R50_B10_S01",
    "SSLREF_SWIN_B10_S01",
    "SSLREF_R50_B20_S01",
    "SSLREF_SWIN_B20_S01",
}

AUTHORIZED_SCIENTIFIC_RUN_IDS = {
    "SSLREF_R50_B01_S01",
    "SSLREF_SWIN_B01_S01",
    "SSLREF_R50_B05_S01",
    "SSLREF_SWIN_B05_S01",
    "SSLREF_R50_B10_S01",
    "SSLREF_SWIN_B10_S01",
    "SSLREF_R50_B20_S01",
    "SSLREF_SWIN_B20_S01",
}


RUN_ROOT = ROOT / "artifacts" / "runs" / "ssl_ref"
INITIAL_ATTEMPT_ID = "attempt_001"


def config_path(arch: str, budget: int) -> Path:
    if arch == "r50":
        name = (
            f"ssl_non_vlm_refinement_r50_fpn_{budget}pct.py"
        )
    elif arch == "swin":
        name = (
            f"ssl_non_vlm_refinement_swin_t_fpn_{budget}pct.py"
        )
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    return ROOT / "configs" / "ssl" / name


def run_id(arch: str, budget: int, seed_index: int) -> str:
    arch_id = "R50" if arch == "r50" else "SWIN"
    return (
        f"SSLREF_{arch_id}_B{budget:02d}_S{seed_index:02d}"
    )


def build_target(
    arch: str,
    budget: int,
    seed_index: int,
) -> dict:
    if arch not in ARCHITECTURES:
        raise ValueError(f"Invalid architecture: {arch}")

    if budget not in BUDGETS:
        raise ValueError(f"Invalid budget: {budget}")

    if seed_index not in TRAINING_SEEDS:
        raise ValueError(f"Invalid seed index: {seed_index}")

    cfg = config_path(arch, budget)

    return {
        "run_id": run_id(
            arch,
            budget,
            seed_index,
        ),
        "architecture": arch,
        "budget": budget,
        "seed_index": seed_index,
        "training_seed": TRAINING_SEEDS[seed_index],
        "condition_role": "MAIN_LOW_LABEL",
        "config": cfg,
        "config_exists": cfg.is_file(),
    }



def build_technical_canary_target(
    target: dict,
    updates: int,
) -> dict:
    """Create an isolated technical-only run identity."""
    expected = ("r50", 10, 1)

    observed = (
        target["architecture"],
        target["budget"],
        target["seed_index"],
    )

    if observed != expected:
        raise RuntimeError(
            "Technical canary is locked to R50-10%-S01; "
            f"observed={observed!r}"
        )

    if (
        isinstance(updates, bool)
        or not isinstance(updates, int)
        or updates <= 0
    ):
        raise RuntimeError(
            "Technical canary updates must be a positive integer"
        )

    canary = dict(target)
    canary["run_id"] = (
        f"CANARY{updates}_"
        + target["run_id"]
    )
    canary["technical_canary"] = True
    canary["technical_canary_updates"] = updates
    canary["condition_role"] = "TECHNICAL_CANARY"
    return canary


def configure_technical_canary_cfg(cfg, updates: int):
    """Reduce the locked scientific config to a technical update budget."""
    if cfg.train_cfg.get("type") != "ActualUpdateValidationIterBasedTrainLoop":
        raise RuntimeError(
            "Unexpected train loop for technical canary"
        )

    cfg.train_cfg["max_iters"] = updates

    # Technical canary must not invoke scientific validation/BEST selection.
    cfg.train_cfg["val_interval"] = 1_000_000_000

    budget_hooks = 0
    summary_hooks = 0

    for hook in cfg.get("custom_hooks", []):
        hook_type = hook.get("type")

        if hook_type == "ActualUpdateBudgetSchedulerHook":
            hook["target_updates"] = updates
            budget_hooks += 1

        elif hook_type == "SSLTrainingSummaryHook":
            hook["expected_optimizer_updates"] = updates
            summary_hooks += 1

    if budget_hooks != 1:
        raise RuntimeError(
            "Technical canary expected exactly one "
            "ActualUpdateBudgetSchedulerHook"
        )

    if summary_hooks != 1:
        raise RuntimeError(
            "Technical canary expected exactly one "
            "SSLTrainingSummaryHook"
        )

    return cfg


def verify_technical_canary_completion(
    *,
    target: dict,
    attempt_id: str,
    attempt_dir: Path,
    cfg,
) -> dict:
    """Verify a one-update technical run without scientific validation."""
    import json

    required = [
        attempt_dir / "train.jsonl",
        attempt_dir / "checkpoints" / "checkpoint_index.json",
        attempt_dir / "checkpoints" / "latest_resume.pth",
        attempt_dir / "checkpoints" / "last_ema_teacher.pth",
    ]

    missing = [
        str(path.relative_to(attempt_dir))
        for path in required
        if not path.is_file()
    ]

    if missing:
        raise RuntimeError(
            "Technical canary artifacts missing: "
            + ", ".join(missing)
        )

    # BEST must not exist because technical canary performs no validation.
    forbidden = [
        attempt_dir / "checkpoints" / "best_ema_teacher.pth",
        attempt_dir / "metrics" / "validation" / "validation_best_teacher.json",
        attempt_dir / "metrics" / "validation" / "validation_history.csv",
    ]

    unexpected = [
        str(path.relative_to(attempt_dir))
        for path in forbidden
        if path.exists()
    ]

    if unexpected:
        raise RuntimeError(
            "Technical canary unexpectedly produced scientific "
            "validation/BEST artifacts: "
            + ", ".join(unexpected)
        )

    records = []
    with (attempt_dir / "train.jsonl").open(
        encoding="utf-8"
    ) as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        raise RuntimeError(
            "Technical canary train.jsonl is empty"
        )

    expected_updates = expected_optimizer_updates(cfg)

    observed_updates = int(
        records[-1]["optimizer_update"]
    )

    if observed_updates != expected_updates:
        raise RuntimeError(
            "Technical canary optimizer closure mismatch: "
            f"expected={expected_updates} "
            f"observed={observed_updates}"
        )

    index = json.loads(
        (
            attempt_dir
            / "checkpoints"
            / "checkpoint_index.json"
        ).read_text(encoding="utf-8")
    )

    entries = index.get("entries")
    if not isinstance(entries, list):
        raise RuntimeError(
            "Technical canary checkpoint index is invalid"
        )

    by_role = {
        entry.get("role"): entry
        for entry in entries
        if isinstance(entry, dict)
    }

    latest = by_role.get("LATEST_RESUME")
    last = by_role.get("LAST")

    if not isinstance(latest, dict):
        raise RuntimeError(
            "Technical canary LATEST_RESUME entry missing"
        )

    if not isinstance(last, dict):
        raise RuntimeError(
            "Technical canary LAST entry missing"
        )

    if int(latest.get("optimizer_update", -1)) != 0:
        raise RuntimeError(
            "Technical canary LATEST_RESUME must be update 0"
        )

    if int(last.get("optimizer_update", -1)) != expected_updates:
        raise RuntimeError(
            "Technical canary LAST update mismatch"
        )

    if "BEST" in by_role:
        raise RuntimeError(
            "Technical canary must not create BEST checkpoint entry"
        )

    # SSL_REF_ONLINE_EVIDENCE_GATE_V1_CANARY
    from src.utils.ssl_ref_training_evidence import (
        validate_online_training_evidence,
    )

    validate_online_training_evidence(
        attempt_dir=attempt_dir,
        run_id=target["run_id"],
        expected_optimizer_updates=expected_updates,
    )
    report = {
        "schema_version": "1.0",
        "artifact_type":
            "SSL_REF_TECHNICAL_CANARY_COMPLETION_REPORT",
        "run_id": target["run_id"],
        "attempt_id": attempt_id,
        "training_status": "TECHNICAL_CANARY_PASS",
        "scientific_result": False,
        "expected_optimizer_updates": expected_updates,
        "observed_optimizer_updates": observed_updates,
        "validation_executed": False,
        "best_checkpoint_expected": False,
        "final_test_eligible": False,
        "test_access_authorized": False,
        "final_test_accessed": False,
    }

    _write_json_atomic(
        attempt_dir / "training_completion_report.json",
        report,
    )

    return report


def all_targets() -> list[dict]:
    return [
        build_target(arch, budget, seed)
        for arch in ARCHITECTURES
        for budget in BUDGETS
        for seed in TRAINING_SEEDS
    ]


def attempt_number(attempt_id: str) -> int:
    prefix = "attempt_"
    if not attempt_id.startswith(prefix):
        raise ValueError(f"Invalid attempt_id: {attempt_id}")

    suffix = attempt_id[len(prefix):]
    if not suffix.isdigit():
        raise ValueError(f"Invalid attempt_id: {attempt_id}")

    number = int(suffix)

    if number < 1 or attempt_id != f"attempt_{number:03d}":
        raise ValueError(f"Invalid attempt_id: {attempt_id}")

    return number


def logical_status_path(target: dict) -> Path:
    return RUN_ROOT / target["run_id"] / "logical_run_status.json"


def classify_state(target: dict) -> dict:
    import json

    path = logical_status_path(target)

    if not path.exists():
        return {
            "state": "FRESH",
            "attempt_id": None,
        }

    payload = json.loads(path.read_text(encoding="utf-8"))

    if payload.get("run_id") != target["run_id"]:
        raise RuntimeError("logical_run_status run_id mismatch")

    if payload.get("training_seed") != target["training_seed"]:
        raise RuntimeError("logical_run_status training_seed mismatch")

    if payload.get("final_test_accessed") is not False:
        raise RuntimeError("Final-test firewall violated")

    state = payload.get("training_status")

    if state not in {
        "IN_PROGRESS",
        "TECHNICAL_FAILURE",
        "CLOSED_VERIFIED",
    }:
        raise RuntimeError(
            f"Invalid logical run state: {state!r}"
        )

    return {
        "state": state,
        "attempt_id": payload.get("attempt_id"),
    }


def validate_attempt(
    target: dict,
    attempt_id: str,
) -> dict:
    number = attempt_number(attempt_id)
    state = classify_state(target)

    if number == 1:
        if state["state"] not in {
            "FRESH",
            "CLOSED_VERIFIED",
        }:
            raise RuntimeError(
                f"{target['run_id']}: attempt_001 blocked by "
                f"state={state['state']}"
            )

        return state

    expected_previous = f"attempt_{number - 1:03d}"

    if (
        state["state"] != "TECHNICAL_FAILURE"
        or state["attempt_id"] != expected_previous
    ):
        raise RuntimeError(
            f"{target['run_id']}: {attempt_id} requires "
            f"{expected_previous} TECHNICAL_FAILURE"
        )

    return state




def expected_identity(target: dict) -> dict:
    technical_canary = bool(
        target.get("technical_canary", False)
    )

    expected_run_type = (
        "TECHNICAL_CANARY"
        if technical_canary
        else "SSL_REF"
    )

    expected_condition_role = (
        "TECHNICAL_CANARY"
        if technical_canary
        else "MAIN_LOW_LABEL"
    )

    if target.get("condition_role") != expected_condition_role:
        raise RuntimeError(
            "SSL_REF_TARGET_CONDITION_ROLE_MISMATCH:"
            f" expected={expected_condition_role!r}"
            f" observed={target.get('condition_role')!r}"
        )

    return {
        "schema_version": "1.0",
        "run_type": expected_run_type,
        "condition_role": expected_condition_role,
        "method": "SSL_REF",
        "architecture": target["architecture"],
        "budget": f"{target['budget']}pct",
        "seed_index": target["seed_index"],
        "training_seed": target["training_seed"],
        "partition_seed": 42,
        "executable_config_path": str(
            target["config"].relative_to(ROOT)
        ),
        "validation_only": True,
        "final_test_eligible": False,
        "test_access_authorized": False,
        "final_test_accessed": False,
    }


def build_run_root_manifest(target: dict) -> dict:
    identity = expected_identity(target)

    return {
        "schema_version": "1.0",
        "run_id": target["run_id"],
        "run_type": identity["run_type"],
        "condition_role": identity["condition_role"],
        "method": identity["method"],
        "architecture": identity["architecture"],
        "budget": identity["budget"],
        "seed_index": identity["seed_index"],
        "training_seed": identity["training_seed"],
        "partition_seed": identity["partition_seed"],
    }


def build_pre_run_assertions(
    target: dict,
    attempt_id: str,
    environment_evidence: dict,
) -> dict:
    identity = expected_identity(target)

    checks = {
        "config_exists": target["config"].is_file(),
        "run_type_matches_target_role":
            identity["run_type"] == (
                "TECHNICAL_CANARY"
                if target.get("technical_canary", False)
                else "SSL_REF"
            ),
        "condition_role_matches_target_role":
            identity["condition_role"] == (
                "TECHNICAL_CANARY"
                if target.get("technical_canary", False)
                else "MAIN_LOW_LABEL"
            ),
        "method_ssl_ref": identity["method"] == "SSL_REF",
        "partition_seed_42": identity["partition_seed"] == 42,
        "validation_only": identity["validation_only"] is True,
        "final_test_eligible_false":
            identity["final_test_eligible"] is False,
        "test_access_authorized_false":
            identity["test_access_authorized"] is False,
        "final_test_accessed_false":
            identity["final_test_accessed"] is False,
        "environment_evidence_pass":
            len(environment_evidence) == 3,
    }

    return {
        "schema_version": "1.0",
        "artifact_type": "SSL_REF_PRE_RUN_ASSERTIONS",
        "run_id": target["run_id"],
        "attempt_id": attempt_id,
        "launch_status":
            "PASS" if all(checks.values()) else "FAIL",
        "all_checks_pass": all(checks.values()),
        "expected_identity": identity,
        "checks": checks,
        "environment_evidence": environment_evidence,
    }


def validate_environment_evidence() -> dict:
    import json
    import hashlib

    # Canonical Vast runtime evidence lives outside the git repo:
    # /workspace/ssod/artifacts/preflight/environment
    evidence_dir = ROOT.parent / "artifacts" / "preflight" / "environment"

    required = {
        "vast_environment.json": "VAST_RUNTIME_ENVIRONMENT",
        "docker_image_identity.json": "DOCKER_IMAGE_IDENTITY",
        "storage_environment.json": "STORAGE_ENVIRONMENT",
    }

    result = {}

    for name, artifact_type in required.items():
        path = evidence_dir / name

        if not path.is_file():
            raise RuntimeError(
                f"Runtime evidence missing: {path}"
            )

        payload = json.loads(
            path.read_text(encoding="utf-8-sig")
        )

        if payload.get("artifact_type") != artifact_type:
            raise RuntimeError(
                f"{name}: artifact_type mismatch"
            )

        if payload.get("status") != "PASS":
            raise RuntimeError(
                f"{name}: status is not PASS"
            )

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        result[name] = {
            "path": str(path.relative_to(ROOT.parent)),
            "sha256": digest,
            "artifact_type": artifact_type,
            "status": "PASS",
        }

    docker = json.loads(
        (evidence_dir / "docker_image_identity.json").read_text(
            encoding="utf-8-sig"
        )
    )

    checks = docker.get("checks", {})

    if checks.get("vast_image_uuid_match") is not True:
        raise RuntimeError(
            "Vast image UUID verification is not PASS"
        )

    if checks.get("registry_digest_match") is not True:
        raise RuntimeError(
            "Docker registry digest verification is not PASS"
        )

    return result


def print_target(target: dict) -> None:
    print("RUN_ID=" + target["run_id"])
    print("ARCHITECTURE=" + target["architecture"])
    print("BUDGET=" + str(target["budget"]))
    print("SEED_INDEX=" + str(target["seed_index"]))
    print("TRAINING_SEED=" + str(target["training_seed"]))
    print(
        "CONFIG="
        + str(target["config"].relative_to(ROOT))
    )
    print(
        "CONFIG_EXISTS="
        + str(target["config_exists"])
    )



def _write_json_atomic(path, payload) -> None:
    import json

    path = Path(path)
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


def build_environment_reference(
    environment_evidence: dict,
) -> dict:
    return {
        "schema_version": "1.0",
        "artifact_type": "SSL_REF_ENVIRONMENT_REFERENCE",
        "status": "PASS",
        "source_evidence": environment_evidence,
    }


def build_training_config(
    target: dict,
    attempt_dir: Path,
):
    from mmengine.config import Config

    cfg = Config.fromfile(str(target["config"]))
    cfg.default_scope = "mmdet"

    if cfg.get("test_dataloader", None) is not None:
        raise RuntimeError(
            "SSL_REF training config must not expose test_dataloader"
        )

    if cfg.get("test_evaluator", None) is not None:
        raise RuntimeError(
            "SSL_REF training config must not expose test_evaluator"
        )

    cfg.work_dir = str(attempt_dir)

    cfg.randomness = {
        "seed": target["training_seed"],
        "diff_rank_seed": False,
        "deterministic": True,
    }

    return cfg


def materialize_ssl_ref_pre_run(
    *,
    target: dict,
    attempt_id: str,
    run_root: Path,
    attempt_dir: Path,
) -> dict:
    from src.utils.official_resolved_config import (
        materialize_official_resolved_config,
    )

    run_root = Path(run_root)
    attempt_dir = Path(attempt_dir)

    env = validate_environment_evidence()

    manifest = build_run_root_manifest(target)
    pre_run = build_pre_run_assertions(
        target,
        attempt_id,
        env,
    )

    if (
        pre_run["launch_status"] != "PASS"
        or pre_run["all_checks_pass"] is not True
    ):
        raise RuntimeError(
            "SSL_REF pre-run assertions did not PASS"
        )

    manifest_path = run_root / "run_root_manifest.json"

    if manifest_path.is_file():
        import json

        existing = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        if existing != manifest:
            raise RuntimeError(
                "SSL_REF run_root_manifest identity mismatch"
            )
    elif manifest_path.exists():
        raise RuntimeError(
            "SSL_REF run_root_manifest path is not a file"
        )
    else:
        _write_json_atomic(
            manifest_path,
            manifest,
        )

    attempt_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    _write_json_atomic(
        attempt_dir / "pre_run_assertions.json",
        pre_run,
    )

    environment_reference = build_environment_reference(
        env
    )

    _write_json_atomic(
        attempt_dir / "environment_reference.json",
        environment_reference,
    )

    cfg = build_training_config(
        target,
        attempt_dir,
    )

    config_path, hash_path = (
        materialize_official_resolved_config(
            attempt_dir=attempt_dir,
            cfg=cfg,
        )
    )

    return {
        "manifest": manifest_path,
        "pre_run": attempt_dir / "pre_run_assertions.json",
        "environment": attempt_dir / "environment_reference.json",
        "resolved_config": config_path,
        "config_sha256": hash_path,
        "cfg": cfg,
    }



def set_logical_status(
    target: dict,
    attempt_id: str,
    status: str,
) -> None:
    if status not in {
        "IN_PROGRESS",
        "TECHNICAL_FAILURE",
        "CLOSED_VERIFIED",
    }:
        raise ValueError(f"Invalid training status: {status}")

    completed = status == "CLOSED_VERIFIED"

    payload = {
        "schema_version": "1.0",
        "run_id": target["run_id"],
        "run_type": expected_identity(target)["run_type"],
        "training_seed": target["training_seed"],
        "training_status": status,
        "attempt_id": attempt_id,
        "training_completed": completed,
        "training_valid": completed,
        "validation_only": True,
        "final_test_eligible": False,
        "test_access_authorized": False,
        "final_test_accessed": False,
    }

    path = (
        RUN_ROOT
        / target["run_id"]
        / "logical_run_status.json"
    )

    _write_json_atomic(path, payload)


def expected_optimizer_updates(cfg) -> int:
    hooks = list(cfg.get("custom_hooks", []))

    matches = [
        hook
        for hook in hooks
        if hook.get("type")
        == "ActualUpdateBudgetSchedulerHook"
    ]

    if len(matches) != 1:
        raise RuntimeError(
            "Expected exactly one "
            "ActualUpdateBudgetSchedulerHook"
        )

    value = matches[0].get("target_updates")

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise RuntimeError(
            "Invalid target optimizer update budget"
        )

    return value


def verify_training_completion(
    *,
    target: dict,
    attempt_id: str,
    attempt_dir: Path,
    cfg,
) -> dict:
    import json

    required = [
        attempt_dir / "train.jsonl",
        attempt_dir / "checkpoints" / "checkpoint_index.json",
        attempt_dir / "checkpoints" / "last_ema_teacher.pth",
        attempt_dir / "checkpoints" / "best_ema_teacher.pth",
    ]

    missing = [
        str(path.relative_to(attempt_dir))
        for path in required
        if not path.is_file()
    ]

    if missing:
        raise RuntimeError(
            "Training completion artifacts missing: "
            + ", ".join(missing)
        )

    records = []

    with (attempt_dir / "train.jsonl").open(
        encoding="utf-8"
    ) as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        raise RuntimeError("train.jsonl is empty")

    expected_updates = expected_optimizer_updates(cfg)

    observed_updates = int(
        records[-1]["optimizer_update"]
    )

    if observed_updates != expected_updates:
        raise RuntimeError(
            "Optimizer update closure mismatch: "
            f"expected={expected_updates} "
            f"observed={observed_updates}"
        )

    # SSL_REF_ONLINE_EVIDENCE_GATE_V1_SCIENTIFIC
    from src.utils.ssl_ref_training_evidence import (
        validate_online_training_evidence,
    )

    validate_online_training_evidence(
        attempt_dir=attempt_dir,
        run_id=target["run_id"],
        expected_optimizer_updates=expected_updates,
    )
    report = {
        "schema_version": "1.0",
        "artifact_type":
            "SSL_REF_TRAINING_COMPLETION_REPORT",
        "run_id": target["run_id"],
        "attempt_id": attempt_id,
        "training_status": "CLOSED_VERIFIED",
        "expected_optimizer_updates": expected_updates,
        "observed_optimizer_updates": observed_updates,
        "validation_only": True,
        "final_test_eligible": False,
        "test_access_authorized": False,
        "final_test_accessed": False,
    }

    _write_json_atomic(
        attempt_dir / "training_completion_report.json",
        report,
    )

    return report



def ensure_ssl_ref_run_root_manifest(
    target: dict,
    run_root: Path,
) -> Path:
    import json

    run_root = Path(run_root)
    path = run_root / "run_root_manifest.json"
    expected = build_run_root_manifest(target)

    if path.is_file():
        observed = json.loads(
            path.read_text(encoding="utf-8")
        )
        if observed != expected:
            raise RuntimeError(
                "SSL_REF run_root_manifest identity mismatch"
            )
        return path

    if path.exists():
        raise RuntimeError(
            "SSL_REF run_root_manifest path is not a file"
        )

    _write_json_atomic(path, expected)
    return path


def execute_ssl_ref_run(
    target: dict,
    attempt_id: str,
    *,
    recover: bool = False,
    technical_canary: bool = False,
    technical_canary_updates: int = 1,
) -> None:
    import json
    import os

    from src.utils.s9_active_backup import (
        ActiveBackupManager,
        recover_official_attempt,
    )

    # SSL_REF_CLEAN_WORKTREE_GATE_V1
    from src.utils.ssl_ref_training_evidence import (
        require_clean_git_worktree,
    )

    require_clean_git_worktree(
        ROOT
    )
    run_root = RUN_ROOT / target["run_id"]
    attempt_dir = run_root / attempt_id

    backup = None

    if technical_canary and recover:
        raise RuntimeError(
            "Technical canary recovery is intentionally disabled"
        )

    if recover:
        attempt_number(attempt_id)

        # Immutable logical-run identity must exist before recovery,
        # matching the original B1 recovery semantics.
        ensure_ssl_ref_run_root_manifest(
            target,
            run_root,
        )

        recovery = recover_official_attempt(
            ROOT,
            target["run_id"],
            attempt_id,
            namespace="ssl_ref",
        )

        attempt_dir = Path(
            recovery["attempt_dir"]
        )

        latest_resume = Path(
            recovery["latest_resume_path"]
        )

        if not latest_resume.is_file():
            raise RuntimeError(
                "Recovered latest_resume.pth missing"
            )

        # Require core recovered provenance.
        for name in (
            "pre_run_assertions.json",
            "environment_reference.json",
            "resolved_config.yaml",
            "config.sha256",
            "run_manifest.json",
        ):
            if not (attempt_dir / name).is_file():
                raise RuntimeError(
                    f"Recovered artifact missing: {name}"
                )

        pre_run = json.loads(
            (
                attempt_dir
                / "pre_run_assertions.json"
            ).read_text(encoding="utf-8")
        )

        if (
            pre_run.get("run_id") != target["run_id"]
            or pre_run.get("attempt_id") != attempt_id
            or pre_run.get("all_checks_pass") is not True
        ):
            raise RuntimeError(
                "Recovered pre-run identity mismatch"
            )

        # Current execution environment must also PASS.
        validate_environment_evidence()

        cfg = build_training_config(
            target,
            attempt_dir,
        )

        cfg.resume = True
        cfg.load_from = str(latest_resume)

        print(
            "RECOVERED_OPTIMIZER_UPDATE="
            + str(recovery["optimizer_update"])
        )

    else:
        validate_attempt(
            target,
            attempt_id,
        )

        artifacts = materialize_ssl_ref_pre_run(
            target=target,
            attempt_id=attempt_id,
            run_root=run_root,
            attempt_dir=attempt_dir,
        )

        cfg = artifacts["cfg"]
        cfg.resume = False
        cfg.load_from = None

        if technical_canary:
            cfg = configure_technical_canary_cfg(
                cfg,
                technical_canary_updates,
            )

        from src.utils.ssl_ref_run_manifest import (
            materialize_ssl_ref_run_manifest,
        )

        materialize_ssl_ref_run_manifest(
            repo_root=ROOT,
            target=target,
            attempt_id=attempt_id,
            attempt_dir=attempt_dir,
            cfg=cfg,
            technical_canary=technical_canary,
        )

    set_logical_status(
        target,
        attempt_id,
        "IN_PROGRESS",
    )

    try:
        backup = ActiveBackupManager(
            ROOT,
            attempt_dir,
            namespace="ssl_ref",
        )

        backup.start()

        backup.sync(
            "ssl_ref_logical_run_status_in_progress",
            raise_on_error=True,
        )

        os.environ.setdefault(
            "CUBLAS_WORKSPACE_CONFIG",
            ":4096:8",
        )

        from mmengine.utils import (
            import_modules_from_strings,
        )

        custom_imports = cfg.get(
            "custom_imports",
            {},
        )

        import_modules_from_strings(
            custom_imports.get("imports", []),
            allow_failed_imports=custom_imports.get(
                "allow_failed_imports",
                False,
            ),
        )

        for key in (
            "annotations",
            "Path",
            "SSOD_ROOT",
            "COCO_ROOT",
            "MMDET_IMAGE_ROOT",
        ):
            if key in cfg:
                cfg.pop(key)

        from mmengine.runner import Runner

        runner = Runner.from_cfg(cfg)
        runner.train()

        # Preserve the actual final training FIFO state.
        # This artifact is evidence, not authorization to use
        # frozen FIFO as the Q_pseudo evaluation protocol.
        import hashlib as _fifo_hashlib
        import json as _fifo_json
        import os as _fifo_os

        model_for_fifo = runner.model
        if hasattr(model_for_fifo, "module"):
            model_for_fifo = model_for_fifo.module

        fifo_getter = getattr(
            model_for_fifo,
            "get_non_vlm_refinement_history_state",
            None,
        )

        if not callable(fifo_getter):
            raise RuntimeError(
                "SSL_REF_FINAL_FIFO_GETTER_MISSING"
            )

        fifo_state = fifo_getter()
        if not isinstance(fifo_state, dict):
            raise RuntimeError(
                "SSL_REF_FINAL_FIFO_STATE_INVALID"
            )

        evidence_dir = (
            Path(runner.work_dir) / "method_evidence"
        )
        evidence_dir.mkdir(parents=True, exist_ok=True)

        snapshot_path = (
            evidence_dir / "b2_final_training_fifo.json"
        )
        temporary_path = snapshot_path.with_name(
            snapshot_path.name + ".tmp"
        )

        if snapshot_path.exists():
            raise RuntimeError(
                "SSL_REF_FINAL_FIFO_SNAPSHOT_ALREADY_EXISTS"
            )

        snapshot = {
            "schema_version": "1.0.0",
            "artifact_role": "FINAL_TRAINING_FIFO_EVIDENCE",
            "training_seed": int(runner.seed),
            "logical_iterations_completed": int(runner.iter),
            "fifo_state": fifo_state,
            "qpseudo_evaluation_protocol_authorized": False,
        }

        serialized = _fifo_json.dumps(
            snapshot,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        with temporary_path.open("wb") as file:
            file.write(serialized)
            file.write(b"\n")
            file.flush()
            _fifo_os.fsync(file.fileno())

        _fifo_os.replace(temporary_path, snapshot_path)

        print(
            "SSL_REF_FINAL_FIFO_SNAPSHOT=PASS "
            f"sha256={_fifo_hashlib.sha256(serialized).hexdigest()}"
        )

        if technical_canary:
            report = verify_technical_canary_completion(
                target=target,
                attempt_id=attempt_id,
                attempt_dir=attempt_dir,
                cfg=cfg,
            )
        else:
            report = verify_training_completion(
                target=target,
                attempt_id=attempt_id,
                attempt_dir=attempt_dir,
                cfg=cfg,
            )

        from src.utils.ssl_ref_run_manifest import (
            close_ssl_ref_run_manifest,
        )

        backup.finalize()

        close_ssl_ref_run_manifest(
            attempt_dir=attempt_dir,
            report=report,
        )

        set_logical_status(
            target,
            attempt_id,
            "CLOSED_VERIFIED",
        )

        if not technical_canary:
            posthoc_command = [
                sys.executable,
                str(
                    ROOT
                    / "scripts"
                    / "run_b2_posthoc_evaluation.py"
                ),
                "--run-id",
                target["run_id"],
                "--attempt-id",
                attempt_id,
                "--execute",
            ]

            print(
                "B2_POSTHOC_INTEGRATION=START "
                f"run_id={target['run_id']}"
            )

            subprocess.run(
                posthoc_command,
                cwd=ROOT,
                check=True,
            )

            print(
                "B2_POSTHOC_INTEGRATION=PASS "
                f"run_id={target['run_id']}"
            )

        backup.sync(
            "run_completion_closed_verified",
            raise_on_error=True,
        )

        print(
            "EXPECTED_OPTIMIZER_UPDATES="
            + str(report["expected_optimizer_updates"])
        )
        print(
            "OBSERVED_OPTIMIZER_UPDATES="
            + str(report["observed_optimizer_updates"])
        )
        print("BACKUP_FINALIZE=PASS")

        if technical_canary:
            print("SCIENTIFIC_RESULT=FALSE")
            print("SSL_REF_TECHNICAL_CANARY=PASS")
        else:
            print("SSL_REF_RUN=CLOSED_VERIFIED")

    except Exception:
        set_logical_status(
            target,
            attempt_id,
            "TECHNICAL_FAILURE",
        )

        failure_manifest_ready = True

        attempt_manifest_path = (
            attempt_dir
            / "run_manifest.json"
        )

        if attempt_manifest_path.is_file():
            try:
                attempt_manifest = json.loads(
                    attempt_manifest_path.read_text(
                        encoding="utf-8"
                    )
                )

                if (
                    attempt_manifest.get(
                        "training_status"
                    )
                    == "CLOSED_VERIFIED"
                ):
                    attempt_manifest[
                        "training_status"
                    ] = "TECHNICAL_FAILURE"

                    attempt_manifest.pop(
                        "closure",
                        None,
                    )

                    _write_json_atomic(
                        attempt_manifest_path,
                        attempt_manifest,
                    )

            except Exception:
                failure_manifest_ready = False

        if (
            backup is not None
            and failure_manifest_ready
        ):
            try:
                backup.record_failure_state()
            except Exception:
                pass

        raise

    finally:
        if backup is not None:
            backup.stop()


def parse_args():
    parser = argparse.ArgumentParser(
        description="SSL + REF single experiment launcher."
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Select the complete 80-run SSL + REF matrix.",
    )

    parser.add_argument(
        "--arch",
        choices=ARCHITECTURES,
    )

    parser.add_argument(
        "--budget",
        type=int,
        choices=BUDGETS,
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=tuple(TRAINING_SEEDS),
    )

    parser.add_argument(
        "--attempt-id",
        default=INITIAL_ATTEMPT_ID,
        help="attempt_001 for initial execution; later attempts are technical retries only.",
    )

    parser.add_argument(
        "--recover",
        action="store_true",
        help="Recover the exact same attempt after infrastructure interruption.",
    )

    parser.add_argument(
        "--technical-canary-updates",
        type=int,
        default=1,
        help=(
            "Actual optimizer updates for technical canary only; "
            "does not authorize scientific training."
        ),
    )

    parser.add_argument(
        "--technical-canary",
        action="store_true",
        help=(
            "Run the locked R50-10%-S01 technical canary "
            "for exactly one actual optimizer update."
        ),
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute scientific training when separately authorized.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.technical_canary and args.all:
        raise RuntimeError(
            "--technical-canary cannot be combined with --all"
        )

    if args.technical_canary and args.recover:
        raise RuntimeError(
            "--technical-canary recovery is intentionally disabled"
        )

    if (
        args.technical_canary
        and args.attempt_id != INITIAL_ATTEMPT_ID
    ):
        raise RuntimeError(
            "--technical-canary is locked to attempt_001"
        )

    if args.all:
        if any(
            value is not None
            for value in (
                args.arch,
                args.budget,
                args.seed,
            )
        ):
            raise RuntimeError(
                "--all cannot be combined with "
                "--arch/--budget/--seed"
            )

        targets = all_targets()

        ready = [
            target
            for target in targets
            if target["config_exists"]
        ]

        missing = [
            target
            for target in targets
            if not target["config_exists"]
        ]

        print("SCOPE=ALL")
        print("EXPECTED_RUNS=80")
        print("READY_RUNS=" + str(len(ready)))
        print("MISSING_CONFIG_RUNS=" + str(len(missing)))

        for target in sorted(
            {
                (
                    item["architecture"],
                    item["budget"],
                    str(item["config"].relative_to(ROOT)),
                )
                for item in missing
            }
        ):
            print(
                "MISSING_CONFIG="
                + target[0]
                + ":"
                + str(target[1])
                + ":"
                + target[2]
            )

        if missing:
            print("LAUNCH_STATUS=BLOCKED")
            print("REASON=INCOMPLETE_SSL_REF_CONFIG_MATRIX")
            return 2

    else:
        if (
            args.arch is None
            or args.budget is None
            or args.seed is None
        ):
            raise RuntimeError(
                "Single run requires "
                "--arch --budget --seed"
            )

        target = build_target(
            args.arch,
            args.budget,
            args.seed,
        )

        if args.technical_canary:
            target = build_technical_canary_target(
                target,
                args.technical_canary_updates,
            )

        print("SCOPE=SINGLE")
        print_target(target)

        print(
            "TECHNICAL_CANARY="
            + ("TRUE" if args.technical_canary else "FALSE")
        )

        state = validate_attempt(
            target,
            args.attempt_id,
        )

        print("ATTEMPT_ID=" + args.attempt_id)
        print("RUNTIME_STATE=" + state["state"])
        print("VALIDATION_ONLY=TRUE")
        print("FINAL_TEST_ELIGIBLE=FALSE")
        print("FINAL_TEST_ACCESS_AUTHORIZED=FALSE")
        print("FINAL_TEST_ACCESSED=FALSE")

        env = validate_environment_evidence()
        print("ENVIRONMENT_EVIDENCE_FILES=" + str(len(env)))
        print("ENVIRONMENT_EVIDENCE=PASS")

        manifest = build_run_root_manifest(target)
        pre_run = build_pre_run_assertions(
            target,
            args.attempt_id,
            env,
        )

        expected_manifest_identity = expected_identity(
            target
        )

        if (
            manifest["run_type"]
            != expected_manifest_identity["run_type"]
            or manifest["condition_role"]
            != expected_manifest_identity["condition_role"]
        ):
            raise RuntimeError(
                "SSL_REF manifest identity failure"
            )

        if (
            pre_run["launch_status"] != "PASS"
            or pre_run["all_checks_pass"] is not True
        ):
            raise RuntimeError("SSL_REF pre-run assertions failed")

        print("RUN_ROOT_MANIFEST_SCHEMA=PASS")
        print("PRE_RUN_ASSERTIONS=PASS")

        if state["state"] == "CLOSED_VERIFIED":
            print("LAUNCH_STATUS=ALREADY_CLOSED_VERIFIED")
            return 0

        if not target["config_exists"]:
            print("LAUNCH_STATUS=BLOCKED")
            print("REASON=SSL_REF_CONFIG_MISSING")
            return 2

    if args.recover and not args.execute:
        raise RuntimeError("--recover requires --execute")

    if args.recover and args.all:
        raise RuntimeError("--recover requires one exact run")

    if args.execute:
        if args.technical_canary:
            execute_ssl_ref_run(
                target,
                args.attempt_id,
                recover=False,
                technical_canary=True,
                technical_canary_updates=args.technical_canary_updates,
            )
            return 0

        if not SCIENTIFIC_TRAINING_AUTHORIZED:
            if (
                args.all
                or target["run_id"] not in AUTHORIZED_SCIENTIFIC_RUN_IDS
            ):
                print("LAUNCH_STATUS=BLOCKED")
                print("SCIENTIFIC_TRAINING_AUTHORIZED=FALSE")
                print("MMDETECTION_TRAINING_CALLED=FALSE")
                return 2

            print("FULL_RUN_TEST_AUTHORIZED=TRUE")

        if args.all:
            if args.recover:
                raise RuntimeError(
                    "--recover cannot be used with --all"
                )

            for target in targets:
                state = classify_state(target)

                if state["state"] == "CLOSED_VERIFIED":
                    print(
                        "SKIP_CLOSED_VERIFIED="
                        + target["run_id"]
                    )
                    continue

                if state["state"] != "FRESH":
                    raise RuntimeError(
                        f"{target['run_id']} unresolved "
                        f"state={state['state']}"
                    )

                print(
                    "EXECUTING="
                    + target["run_id"]
                )

                execute_ssl_ref_run(
                    target,
                    INITIAL_ATTEMPT_ID,
                    recover=False,
                )

            print("SSL_REF_SCOPE_ALL_COMPLETED=TRUE")

        else:
            execute_ssl_ref_run(
                target,
                args.attempt_id,
                recover=args.recover,
            )

        return 0

    print("EXECUTION_REQUESTED=FALSE")
    print("SCIENTIFIC_TRAINING_AUTHORIZED=FALSE")
    print("MMDETECTION_TRAINING_CALLED=FALSE")
    print("SSL_REF_LAUNCHER_DRY_RUN=PASS")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
