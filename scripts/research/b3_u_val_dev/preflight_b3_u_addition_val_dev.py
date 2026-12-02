"""Check frozen U-addition inputs, paired mask geometry, and request bounds without VLM."""

from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from math import ceil, floor, isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
PACKAGE = Path("/workspace/ssod/val_dev_input_package")
OUTPUT = STAGE / "dev_u_addition_amendment_v1"
ORACLE_PLAN = STAGE / "dev_u_oracle_v1" / "oracle_candidate_plan.json"
PLAN_SHA = "fe25801c5f9399afdba23f4e20b839ebe5f37543f205c86d47600056fdf87116"
ROSTER_SHA = "0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5"
AMENDMENT_SHA = "121fd20049a28dcceff7f5594b7103697460a3a944ea4daefa945cd738f07f30"
REVISION = "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"
MODEL_ROOT = Path("/workspace/ssod/vlm_models")
BUDGET = {"max_dev_configurations": 3, "max_new_calls": 6000, "max_gpu_hours": 3, "max_usd": 10}
RUNTIME = {"torch": "2.6.0+cu118", "transformers": "4.57.3", "pillow": "12.3.0"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def locked(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"SHA256_MISMATCH: {path}")
    return data


def read_amendment():
    # Deployment flattens the two committed files into the same audited directory.
    pattern = "B3_Methodology_Workflow_DEV_v0_3_Amendment_Them_Box_VI.md"
    locked(Path(__file__).resolve().with_name(pattern), AMENDMENT_SHA)


def dimensions(row):
    path = Path(row["path"])
    if not path.is_absolute():
        path = (PACKAGE / "images" if len(path.parts) == 1 else PACKAGE) / path
    path = path.resolve(strict=True)
    roots = ((PACKAGE / "images").resolve(), Path("/workspace/ssod/data/images").resolve())
    require(any(path.is_relative_to(root) for root in roots), "IMAGE_OUTSIDE_DEV_ROOTS")
    with Image.open(BytesIO(locked(path, row["sha256"]))) as image:
        require(image.getexif().get(274, 1) == 1, "UNEXPECTED_IMAGE_ORIENTATION")
        return image.size


def mask_pair(bbox, size):
    require(len(bbox) == 4 and all(isfinite(v) for v in bbox), "INVALID_TEACHER_BOX")
    width, height = size
    left, top, right, bottom = bbox
    require(0 <= left < right <= width and 0 <= top < bottom <= height, "BOX_OUTSIDE_IMAGE")
    x1, y1, x2, y2 = floor(left), floor(top), ceil(right), ceil(bottom)
    w, h = x2 - x1, y2 - y1
    alternatives = (
        (x1 - w, y1, x1, y2), (x2, y1, x2 + w, y2),
        (x1, y1 - h, x2, y1), (x1, y2, x2, y2 + h),
    )
    valid = [box for box in alternatives if 0 <= box[0] < box[2] <= width
             and 0 <= box[1] < box[3] <= height]
    if not valid:
        return (x1, y1, x2, y2), None
    # Closest equal-area non-overlapping region. Direction order breaks ties.
    control = min(valid, key=lambda box: abs(box[0] - x1) + abs(box[1] - y1))
    return (x1, y1, x2, y2), control


def build_plan(oracle, roster):
    require(oracle["role"] == roster["validation_role"] == "VAL_DEV"
            and oracle["val_gt_read"] is False and oracle["roster_sha256"] == ROSTER_SHA,
            "VAL_DEV_FIREWALL_OR_ROSTER_MISMATCH")
    rules = oracle["rules"]
    require(rules["review_candidate_cap"] == 4 and rules["score_strict_gt"] == .50
            and rules["max_additions_per_batch"] == 1 and rules["h_vlm_enabled"] is False
            and rules["final_test_firewall"] == "CLOSED", "AMENDMENT_RULE_MISMATCH")
    images = {row["image_id"]: row for row in roster["initial_images"] + roster["reserve_images"]}
    require(len(images) == 180, "DEV_ROSTER_SIZE_MISMATCH")
    batches = [batch for batch in oracle["batches"] if batch["decision_scope"] == "main"]
    descriptive = [batch for batch in oracle["batches"] if batch["decision_scope"] == "descriptive"]
    require(len(batches) == 540 and len(descriptive) == 180, "SCOPE_SIZE_MISMATCH")
    expected_cells = {f"{arch}_B{budget}" for arch in ("R50", "SWIN") for budget in ("05", "10", "20")}
    require(Counter(b["cell"] for b in batches) == {cell: 90 for cell in expected_cells},
            "CELL_SCOPE_MISMATCH")
    require(len({(b["run_id"], b["batch_ordinal"]) for b in batches}) == len(batches),
            "DUPLICATE_BATCH_ID")
    sizes = {}
    requests = []
    cells = defaultdict(Counter)
    class_counts = defaultdict(Counter)
    seen = set()
    for batch in batches:
        candidates = sorted(batch["eligible"], key=lambda row: (-row["score"], tuple(row["candidate_id"])))[:4]
        require([row["candidate_id"] for row in candidates] == batch["review_candidate_ids"],
                "FROZEN_SHORTLIST_MISMATCH")
        chosen = {tuple(row["candidate_id"]) for row in batch["b2_selected"]}
        cells[batch["cell"]]["batches"] += 1
        for row in candidates:
            candidate = tuple(row["candidate_id"])
            image_id = row["image_id"]
            require(candidate not in seen and candidate not in chosen and row["score"] > .50
                    and candidate[0] == batch["run_id"] and candidate[2] == image_id
                    and image_id in batch["image_ids"] and image_id in images
                    and 0 <= row["class_id"] < 14, "AMENDMENT_CANDIDATE_SCOPE_MISMATCH")
            seen.add(candidate)
            if image_id not in sizes:
                sizes[image_id] = dimensions(images[image_id])
            target, control = mask_pair(row["bbox_xyxy"], sizes[image_id])
            paired = control is not None
            for group in (cells[batch["cell"]], class_counts[row["class_id"]]):
                group.update({"review_candidates": 1, "paired_controls": int(paired)})
            requests.append({"id": row["candidate_id"], "cell": batch["cell"], "image_id": image_id,
                             "class_id": row["class_id"], "image_sha256": images[image_id]["sha256"],
                             "image_size": sizes[image_id], "target_xyxy": target,
                             "off_target_xyxy": control,
                             "control_status": "PAIR_OK" if paired else "NO_DISJOINT_EQUAL_AREA_CONTROL"})
    primary = len(requests)
    pairs = sum(r["off_target_xyxy"] is not None for r in requests)
    return {"role": "VAL_DEV", "oracle_plan_sha256": PLAN_SHA, "roster_sha256": ROSTER_SHA,
            "amendment_sha256": AMENDMENT_SHA, "revision": REVISION,
            "limits": BUDGET, "gt_read": False, "vlm_calls": 0, "h_vlm_enabled": False,
            "final_test_firewall": "CLOSED", "descriptive_1pct_batches": 180,
            "normalized_bbox_geometry": "floor_top_left_ceil_bottom_right_integer_pixels",
            "mask_pair_policy": "closest_disjoint_equal_size_adjacent_mask_fixed_tie_order",
            "cells": dict(cells), "classes": dict(class_counts), "candidates": requests,
            "primary_logical_requests": primary, "paired_controls": pairs,
            "unpaired_controls": primary - pairs,
            "c1_logical_upper_bound": primary + 2 * pairs,
            "prompt_renderer_and_decode_frozen": False, "gpu_cost_projection_verified": False}


def main():
    read_amendment()
    actual = {package: version(package) for package in RUNTIME}
    require(actual == RUNTIME, f"RUNTIME_MISMATCH: {actual}")
    snapshot = MODEL_ROOT / "hub/models--google--medgemma-1.5-4b-it/snapshots" / REVISION
    integrity = json.loads((MODEL_ROOT / "medgemma_snapshot_integrity_manifest.json").read_bytes())
    require(integrity["revision"] == REVISION and integrity["model_id"] == "google/medgemma-1.5-4b-it"
            and len(integrity["files"]) == integrity["file_count"] == 15, "MEDGEMMA_MANIFEST_MISMATCH")
    for row in integrity["files"]:
        file = snapshot / row["filename"]
        require(Path(row["filename"]).name == row["filename"] and row["verification"] == "PASS"
                and file.stat().st_size == row["size_bytes"], "MEDGEMMA_SNAPSHOT_FILE_MISMATCH")
    report = build_plan(json.loads(locked(ORACLE_PLAN, PLAN_SHA)),
                        json.loads(locked(STAGE / "val_dev_roster_v0_3.json", ROSTER_SHA)))
    report["schema"] = "b3-u-addition-dev-no-vlm-preflight/1"
    report["runtime"] = actual
    report["model_inventory_and_sizes_match"] = True
    path = OUTPUT / "geometry_budget_preflight.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with NamedTemporaryFile(dir=OUTPUT) as temporary:
        temporary.write(payload)
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            require(path.read_bytes() == payload, "PREFLIGHT_OUTPUT_DIFFERS")
    for cell, counts in sorted(report["cells"].items()):
        print(f"B3_ADD_PREFLIGHT_CELL={cell} REVIEW={counts['review_candidates']} "
              f"PAIRED={counts['paired_controls']}")
    upper = report["c1_logical_upper_bound"]
    state = ("REVIEW_PAYLOAD_AND_COST" if report["paired_controls"] and upper <= BUDGET["max_new_calls"]
             else "HOLD_GEOMETRY_OR_CALL_BUDGET")
    print(f"B3_ADD_PREFLIGHT=PASS NEXT={state} PRIMARY={report['primary_logical_requests']} "
          f"PAIRED={report['paired_controls']} C1_LOGICAL_MAX={upper}/6000 "
          f"GT_READ=0 VLM_CALLS=0 SHA256={sha256(payload).hexdigest()} PATH={path}", flush=True)


if __name__ == "__main__":
    main()
