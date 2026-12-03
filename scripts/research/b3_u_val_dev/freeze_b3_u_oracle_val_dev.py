"""Freeze a label-blind plan for the approved VAL_DEV box-addition oracle audit."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from audit_b3_u_expanded_coverage import checked_pool
from replay_b3_u_restart_val_dev import (
    CANDIDATES_SHA, CONFIG_SHAS, OUTPUT, ROSTER_SHA, RUN_PATTERN, SOURCE,
    SOURCE_FILES, STAGE, class_support, read_locked, require,
)

PARITY_SHA = "26e92e0df756bff773f4d7e1c2f5696bf2937209c0cbb5fbfb1350c4c9deaae2"
EXPANDED_SHA = "7af22899f9a915a0299ef4f23684b52d0fff133a98180e2094cce17056ea5dc7"
PLAN_PATH = STAGE / "dev_u_oracle_v1" / "oracle_candidate_plan.json"
RULES = {
    "score_strict_gt": .50, "max_additions_per_batch": 1, "review_candidate_cap": 4,
    "review_order": "teacher_score_desc_then_candidate_id_asc",
    "preserve_all_b2_selected": True, "requires_m2": False, "include_all_b2_unselected_branches": True,
    "main_budgets_pct": [5, 10, 20], "descriptive_budgets_pct": [1],
    "b2_match_order": "teacher_score_desc_then_candidate_id_asc",
    "match": "same_image_class_one_to_one_keep_b2_claims_ignore_crowd_separate",
    "iou_min": .50,
    "oracle": "choose_only_new_tp_prefer_advantage_over_matched_teacher_then_score_then_id",
    "teacher": "highest_teacher_score_same_batch_class_and_pool_as_oracle",
    "main_tp_productive_batches_min": 27, "cell_tp_productive_batches_min": 2,
    "additional_tp_vs_teacher_per_100_additions_min": 5,
    "final_test_firewall": "CLOSED", "h_vlm_enabled": False,
}


def index_geometry(pool):
    geometry = {}
    for line in pool.read_bytes().splitlines():
        row = json.loads(line)
        key = row["image_id"], row["native_candidate_index"]
        box = row["bbox_original_xyxy"]
        require(key not in geometry and len(box) == 4 and all(isfinite(v) for v in box)
                and box[0] < box[2] and box[1] < box[3], f"INVALID_CANDIDATE_GEOMETRY: {pool} {key}")
        geometry[key] = box
    return geometry


def freeze_batch(reference, geometry):
    selected, unselected = [], []
    seen = set()
    for item in reference:
        c = item.candidate
        identity = tuple(c.stable_id)
        require(len(identity) == 4 and identity not in seen and identity[2] == c.image_id,
                f"INVALID_CANDIDATE_ID: {identity}")
        seen.add(identity)
        require(isfinite(c.score) and isinstance(c.class_id, int) and 0 <= c.class_id < 14,
                f"INVALID_CANDIDATE_SCORE_OR_CLASS: {identity}")
        if not item.selected and c.score <= RULES["score_strict_gt"]:
            continue
        row = {"candidate_id": list(identity), "image_id": c.image_id, "class_id": c.class_id,
               "score": c.score, "bbox_xyxy": geometry[identity[2], identity[3]],
               "b2_branch": item.branch, "b2_selection_source": item.selection_source}
        (selected if item.selected else unselected).append(row)
    key = lambda row: (-row["score"], tuple(row["candidate_id"]))
    selected.sort(key=key)
    unselected.sort(key=key)
    return selected, unselected


def publish_once(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(payload)
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            require(path.read_bytes() == payload, "FROZEN_ORACLE_PLAN_DIFFERS")


def main():
    for name, expected in SOURCE_FILES.items():
        read_locked(SOURCE / name, expected)
    sys.path.insert(0, str(SOURCE))
    from scripts.run_ssl_vlm import replay_batches
    from src.utils.ssl_vlm_u_selection import apply_pairs

    manifest = json.loads(read_locked(OUTPUT / "candidate_restart_manifest.json", CANDIDATES_SHA))
    roster = json.loads(read_locked(STAGE / "val_dev_roster_v0_3.json", ROSTER_SHA))
    parity = json.loads(read_locked(OUTPUT / "u_restart_replay_coverage.json", PARITY_SHA))
    expanded = json.loads(read_locked(STAGE / "dev_u_expanded_v1/expanded_review_plan.json", EXPANDED_SHA))
    require(roster["validation_role"] == manifest["role"] == parity["role"] == expanded["role"] == "VAL_DEV"
            and manifest["roster_sha256"] == parity["roster_sha256"] == ROSTER_SHA
            and parity["candidate_manifest_sha256"] == expanded["candidate_manifest_sha256"] == CANDIDATES_SHA
            and manifest["preexisting_candidate_rows_used"] == 0
            and parity["val_gt_read"] is False and expanded["val_gt_read"] is False,
            "VAL_DEV_AUTHORITY_MISMATCH")
    rows = roster["initial_images"] + roster["reserve_images"]
    require(len(rows) == len({row["image_id"] for row in rows}) == 180, "ROSTER_SIZE_MISMATCH")
    expected_runs = {f"OFF_SSL_{arch}_B{budget:02d}_S{seed}"
                     for arch, budget in CONFIG_SHAS for seed in ("01", "02")}
    parent_runs = {row["run_id"]: row for row in parity["runs"]}
    require(len(manifest["runs"]) == len(parity["runs"]) == 16
            and {row["run_id"] for row in manifest["runs"]} == set(parent_runs) == expected_runs,
            "RUN_SCOPE_MISMATCH")

    batches = []
    cells = defaultdict(Counter)
    for row in manifest["runs"]:
        run = row["run_id"]
        arch, budget, seed = RUN_PATTERN.fullmatch(run).groups()
        cell = f"{arch}_B{budget}"
        parent = parent_runs[run]
        require(parent["batches"] == 45 and parent["all_off_parity"] is True
                and parent["candidate_pool_sha256"] == row["candidate_pool_sha256"], f"PARENT_PARITY_MISMATCH: {run}")
        pool = checked_pool(row, rows)
        geometry = index_geometry(pool)
        plan = {"run_id": run, "images": rows, "logical_batch_size": 4,
                "labeled_positive_image_support": class_support(arch, int(budget))}
        count = 0
        for count, (_, _, reference, _, _, _) in enumerate(replay_batches(plan, pool), 1):
            restored, swaps = apply_pairs(reference, (), {}, mode="all_off")
            require(restored == reference and not swaps, f"ALL_OFF_MISMATCH: {run}/{count}")
            selected, eligible = freeze_batch(reference, geometry)
            ids = [r["image_id"] for r in rows[(count - 1) * 4:count * 4]]
            require(all(r["candidate_id"][0] == run and r["image_id"] in ids
                        for r in selected + eligible), f"BATCH_MEMBERSHIP_MISMATCH: {run}/{count}")
            shortlist = eligible[:RULES["review_candidate_cap"]]
            has_m2 = any(r["b2_selection_source"] == "M2" for r in selected)
            batches.append({"run_id": run, "cell": cell, "seed": seed,
                            "decision_scope": "descriptive" if budget == "01" else "main",
                            "batch_ordinal": count, "image_ids": ids, "b2_has_m2": has_m2,
                            "b2_selected": selected, "eligible": eligible,
                            "review_candidate_ids": [r["candidate_id"] for r in shortlist]})
            cells[cell].update({"batches": 1, "option_batches": bool(eligible), "no_m2_batches": not has_m2,
                                "option_batches_without_m2": bool(eligible) and not has_m2,
                                "eligible_boxes": len(eligible), "shortlist_boxes": len(shortlist)})
        require(count == 45, f"RUN_BATCH_COUNT_MISMATCH: {run}")

    require(len(cells) == 8 and all(c["batches"] == 90 for c in cells.values())
            and len(batches) == 720, "TOTAL_BATCH_COUNT_MISMATCH")
    main_cells = {name: row for name, row in sorted(cells.items()) if not name.endswith("_B01")}
    upper = sum(row["option_batches"] for row in main_cells.values())
    possible = (upper >= RULES["main_tp_productive_batches_min"]
                and all(row["option_batches"] >= RULES["cell_tp_productive_batches_min"]
                        for row in main_cells.values()))
    report = {"schema": "b3-u-oracle-candidate-plan/1", "role": "VAL_DEV", "rules": RULES,
              "roster_sha256": ROSTER_SHA, "candidate_manifest_sha256": CANDIDATES_SHA,
              "all_off_parent_sha256": PARITY_SHA, "u_expanded_parent_sha256": EXPANDED_SHA,
              "code_sources_sha256": SOURCE_FILES, "val_gt_read": False, "new_vlm_calls": 0,
              "cells": dict(cells), "batches": batches}
    payload = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    publish_once(PLAN_PATH, payload)
    for name, cell in sorted(cells.items()):
        print(f"B3_ORACLE_FREEZE_CELL={name} SCOPE={'DESCRIPTIVE' if name.endswith('_B01') else 'MAIN'} "
              f"UPPER={cell['option_batches']}/90 WITHOUT_M2={cell['option_batches_without_m2']} "
              f"ELIGIBLE={cell['eligible_boxes']} SHORTLIST={cell['shortlist_boxes']}", flush=True)
    print(f"B3_ORACLE_FREEZE=PASS ALL_OFF=PASS MAIN_UPPER={upper}/540 DESCRIPTIVE_BATCHES=180 "
          f"NEXT={'GT_SCORING' if possible else 'STRUCTURAL_HOLD'} GT_READ=0 VLM_CALLS=0 "
          f"SHA256={sha256(payload).hexdigest()} PATH={PLAN_PATH}", flush=True)


if __name__ == "__main__":
    main()
