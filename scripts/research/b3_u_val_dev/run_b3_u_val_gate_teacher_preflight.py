"""Extract Teacher boxes and freeze U-only eligibility on the approved internal validation roster."""

from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
WORK = STAGE / "u_val_gate_internal_preflight_v1"
ROSTER_SHA = "525fe5f8e425c2510fd150b8429de9a298fcc0cf66699609ed8cfa3869cac832"
IMAGES_SHA = "5468a195ce500289620cda2fc358b7013c71da7c260bf4e9eece64ba9a404dc8"
DEV_CANDIDATES_SHA = "f4a256a7bb2dadcb11d8413d96f2d4eecea7cb1c8405e587e515298bdc6f3eaf"
HELPERS = {
    "extract_b3_u_restart_val_dev.py": "05be9697dd227c838041956e7b2500f5038894c957e433b00083dacfbde22a11",
    "replay_b3_u_restart_val_dev.py": "3f3400aa1beea24d1974f33034d26db7836c59d6dabc8f12b8dbb2b034f26466",
    "audit_b3_u_expanded_coverage.py": "a5d49b13d7bb33b29e1287e4dac36db9a2d6395d25560f9ef8293ed5bef7b07a",
    "freeze_b3_u_oracle_val_dev.py": "5aabf3154f16383b326052fd08e28aaf554837f7b86aedbf8176713cb235cb79",
    "freeze_b3_explore_panel_dev.py": "5b75ca78a4b4012ed359f9d8a5a95d8381927bd6d062307135129a5cce9e6875",
}
ROLE = "VAL_GATE_CANDIDATE_PREFLIGHT"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def locked(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"SHA256_MISMATCH {path}")
    return json.loads(raw)


def resolve_images(roster, manifest, file_sha):
    local = WORK / "jpg_inputs"
    staging = Path("/workspace/ssod/val_dev_input_package/images").resolve()
    require(roster["role"] == manifest["role"] == ROLE and roster["gt_read"] is False
            and roster["val_gate"] == roster["final_test_firewall"] == "CLOSED"
            and manifest["roster_sha256"] == ROSTER_SHA and len(roster["batches"]) == 138,
            "INPUT_AUTHORITY_MISMATCH")
    rows = {str(row["image_id"]): row for row in manifest["images"]}
    required = [str(image["image_id"]) for batch in roster["batches"] for image in batch["images"]]
    require(len(rows) == len(manifest["images"]) == len(required) == len(set(required)) == 552
            and set(required) == set(rows), "IMAGE_POPULATION_MISMATCH")
    result = {}
    for ident, row in rows.items():
        require(ident.isascii() and ident.isdigit() and str(int(ident)) == ident, "NON_CANONICAL_IMAGE_ID")
        if row["mode"] == "reuse":
            path = Path(row["path"]).resolve(strict=True)
            require(path.is_relative_to(staging), "REUSE_PATH_OUTSIDE_STAGING")
        else:
            name = f"images/{ident}.jpg"
            require(row["mode"] == "upload" and row["path"] == name, "INVALID_STAGED_IMAGE_PATH")
            path = (local / name).resolve(strict=True)
            require(path.is_relative_to((local / "images").resolve()), "IMAGE_PATH_OUTSIDE_PREFLIGHT")
        require(file_sha(path) == row["sha256"], f"IMAGE_SHA256_MISMATCH {ident}")
        result[ident] = {"image_id": int(ident), "sha256": row["sha256"], "path": str(path)}
    return result


def extract_run(api, run_id, images, anchor, work):
    import torch
    from mmengine.config import Config
    from mmengine.dataset import Compose
    from mmdet.registry import MODELS
    from src.evaluation.b2_offline_candidate_extraction import extract_b2_teacher_candidates
    from src.evaluation.b2_rng_isolation import isolated_b2_torch_rng
    from extract_b3_u_restart_val_dev import CHECKPOINT, META_FIELDS, file_sha, json_bytes, view

    attempt_name = anchor["source_attempt"]
    require(anchor["role"] == "VAL_DEV" and anchor["run_id"] == run_id
            and attempt_name in ("attempt_001", "attempt_002"), "CHECKPOINT_ANCHOR_MISMATCH")
    attempt = STAGE / "b1" / run_id / attempt_name
    run, hashes, roles = api.read_checkpoint_identity(attempt, anchor["input_sha256"][CHECKPOINT])
    require(run["run_id"] == run_id and hashes == anchor["input_sha256"]
            and run["training_seed"] == anchor["training_seed"], "CHECKPOINT_AUTHORITY_MISMATCH")
    expected = {"role": ROLE, "run_id": run_id, "roster_sha256": ROSTER_SHA, "image_manifest_sha256": IMAGES_SHA,
                "source_attempt": attempt_name, "input_sha256": hashes,
                "training_seed": run["training_seed"], "images": images, "gt_read": False}
    directory = work / run_id
    if directory.exists():
        proof = json.loads((directory / "manifest.json").read_bytes())
        pool = directory / "teacher_candidates.jsonl"
        require(all(proof[field] == value for field, value in expected.items())
                and file_sha(pool) == proof["pool_sha256"], "EXISTING_TEACHER_POOL_MISMATCH")
        return pool, proof["pool_sha256"], "REUSED"

    config = Config.fromfile(str(attempt / "resolved_config.yaml"))
    pipeline = Compose(api.image_only_steps(config.val_dataloader.dataset.pipeline))
    payload = torch.load(attempt / CHECKPOINT, map_location="cpu", weights_only=True)
    require(tuple(payload["meta"].get(field) for field in META_FIELDS) == roles, "CHECKPOINT_ROLE_MISMATCH")
    model = MODELS.build(config.model)
    model.teacher.load_state_dict(payload["state_dict"], strict=True)
    model.cuda().eval()
    del payload
    with TemporaryDirectory(dir=work, prefix=".extract-") as tmp:
        pending = Path(tmp) / run_id
        pending.mkdir()
        pool = pending / "teacher_candidates.jsonl"
        with pool.open("w", encoding="utf-8", newline="\n") as stream, isolated_b2_torch_rng(
            seed=run["training_seed"], cuda_devices=[torch.cuda.current_device()],
        ):
            for image in images:
                item = pipeline({"img_path": image["path"], "img_id": image["image_id"]})
                batch = model.data_preprocessor({"inputs": [item["inputs"]],
                                                "data_samples": [item["data_samples"]]}, training=False)
                result, = extract_b2_teacher_candidates(model=model, batch_inputs=batch["inputs"],
                                                        batch_data_samples=batch["data_samples"])
                require(result["image_id"] == image["image_id"], "EXTRACT_IMAGE_ID_MISMATCH")
                for record in result["candidates"]:
                    stream.write(json.dumps(view(record), ensure_ascii=False, allow_nan=False) + "\n")
        torch.cuda.synchronize()
        digest = file_sha(pool)
        (pending / "manifest.json").write_bytes(json_bytes({**expected, "pool_sha256": digest}))
        pending.rename(directory)
    return directory / "teacher_candidates.jsonl", digest, "FRESH"


def main():
    from extract_b3_u_restart_val_dev import EXTRACTOR_SHA, ROSTER_SHA as DEV_ROSTER_SHA, file_sha
    from replay_b3_u_restart_val_dev import RUN_PATTERN, SOURCE, SOURCE_FILES, class_support, read_locked
    from freeze_b3_u_oracle_val_dev import freeze_batch, index_geometry, publish_once
    from freeze_b3_explore_panel_dev import strongest_pair

    input_root = WORK / "jpg_inputs"
    roster = locked(input_root / "roster.json", ROSTER_SHA)
    image_manifest = locked(input_root / "image_manifest.json", IMAGES_SHA)
    images = resolve_images(roster, image_manifest, file_sha)
    groups = defaultdict(list)
    for batch in roster["batches"]:
        groups[batch["run_id"]].append(batch)
    require(len(groups) == 12 and len(Counter(batch["cell"] for batch in roster["batches"])) == 6
            and all(len(rows) in (11, 12) for rows in groups.values()), "RUN_BUDGET_SCOPE_MISMATCH")
    dev_work = STAGE / "dev_u_restart_v1"
    dev = locked(dev_work / "candidate_restart_manifest.json", DEV_CANDIDATES_SHA)
    require(dev["role"] == "VAL_DEV" and dev["roster_sha256"] == DEV_ROSTER_SHA, "DEV_REFERENCE_MISMATCH")
    anchors = {row["run_id"]: row["manifest_sha256"] for row in dev["runs"]}

    for name, digest in SOURCE_FILES.items():
        read_locked(SOURCE / name, digest)
    extractor = STAGE / "extract_b3_dev_candidates.py"
    require(file_sha(extractor) == EXTRACTOR_SHA, "EXTRACTOR_SHA256_MISMATCH")
    sys.path.insert(0, str(SOURCE))
    spec = importlib.util.spec_from_file_location("b3_existing_extractor_api", extractor)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)

    import torch
    from mmdet.utils import register_all_modules
    from scripts.run_ssl_vlm import replay_batches
    from src.utils.ssl_vlm_u_selection import apply_pairs

    require(torch.cuda.is_available(), "CUDA_REQUIRED")
    register_all_modules()
    output, run_results = [], []
    work = WORK / "teacher_pools"
    work.mkdir(exist_ok=True)
    for run_id, assigned in sorted(groups.items()):
        match = RUN_PATTERN.fullmatch(run_id)
        require(match is not None and run_id in anchors, "UNAPPROVED_TEACHER_RUN")
        arch, budget, _seed = match.groups()
        require(budget in ("05", "10", "20"), "UNAPPROVED_BUDGET")
        anchor = locked(dev_work / "candidates" / run_id / "candidate_extract_manifest.json", anchors[run_id])
        run_images = [images[str(image["image_id"])] for batch in assigned for image in batch["images"]]
        pool, pool_sha, status = extract_run(api, run_id, run_images, anchor, work)
        geometry = index_geometry(pool)
        replay = {"run_id": run_id, "images": run_images, "logical_batch_size": 4,
                  "labeled_positive_image_support": class_support(arch, int(budget))}
        n, eligible = 0, 0
        for n, (_, _, reference, _, _, _) in enumerate(replay_batches(replay, pool), 1):
            batch = assigned[n - 1]
            restored, swaps = apply_pairs(reference, (), {}, mode="all_off")
            require(restored == reference and not swaps, "B2_ALL_OFF_MISMATCH")
            selected, available = freeze_batch(reference, geometry)
            ids = [int(image["image_id"]) for image in batch["images"]]
            require(all(row["image_id"] in ids for row in selected + available), "REPLAY_BATCH_MISMATCH")
            pair = strongest_pair(available)
            eligible += pair is not None
            output.append({"cell": batch["cell"], "run_id": run_id, "batch_ordinal": batch["batch_ordinal"],
                           "run_batch_ordinal": n, "image_ids": ids, "b2_selected": selected,
                           "u_pair_teacher_order": pair})
        require(n == len(assigned), "REPLAY_BATCH_COUNT_MISMATCH")
        run_results.append({"run_id": run_id, "teacher_pool_sha256": pool_sha, "batches": n,
                            "eligible_u_pairs": eligible, "all_off_parity": True})
        print(f"B3_U_GATE_TEACHER_PREFLIGHT_RUN=PASS RUN={run_id} MODE={status} "
              f"BATCHES={n} U_PAIR={eligible}", flush=True)

    per_cell = {cell: {"eligible_u_pairs": sum(row["u_pair_teacher_order"] is not None
                                              for row in output if row["cell"] == cell),
                       "batches": sum(row["cell"] == cell for row in output)}
                for cell in sorted({row["cell"] for row in output})}
    require(len(output) == 138 and len(per_cell) == 6 and all(v["batches"] == 23 for v in per_cell.values()),
            "FINAL_PREFLIGHT_POPULATION_MISMATCH")
    count = sum(item["eligible_u_pairs"] for item in per_cell.values())
    report = {"schema": "b3-u-internal-val-teacher-preflight/1", "role": ROLE,
              "roster_sha256": ROSTER_SHA, "image_manifest_sha256": IMAGES_SHA,
              "h_vlm_enabled": False, "teacher_runs": run_results, "cells": per_cell,
              "batches": output, "eligible_u_pairs": count, "original_request_upper_bound": 2 * count,
              "gt_read": False, "new_vlm_calls": 0, "val_gate": "CLOSED", "final_test_firewall": "CLOSED"}
    blob = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path = WORK / "teacher_preflight_plan.json"
    publish_once(path, blob)
    print(f"B3_U_GATE_TEACHER_PREFLIGHT=PASS TEACHER_RUNS=12 BATCHES=138 U_PAIR={count} "
          f"ORIGINAL_CALLS_UPPER={2*count} SHA256={sha256(blob).hexdigest()} GT_READ=0 "
          f"NEW_VLM_CALLS=0 VAL_GATE=CLOSED FINAL_TEST=CLOSED PATH={path}", flush=True)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for name, expected in HELPERS.items():
        require(sha256((here / name).read_bytes()).hexdigest() == expected, f"HELPER_SHA256_MISMATCH {name}")
    with (WORK / ".teacher_preflight.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
