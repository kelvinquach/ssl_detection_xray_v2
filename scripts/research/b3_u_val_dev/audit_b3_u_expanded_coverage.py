"""Freeze broadened U review candidates and audit six-cell VAL_DEV coverage."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from replay_b3_u_restart_val_dev import (
    CANDIDATES_SHA, EXTRACTOR_SHA, OUTPUT, ROSTER_SHA, RUN_PATTERN, SOURCE,
    SOURCE_FILES, STAGE, class_support, read_locked, require,
)

REQUIRED_TOTAL = 27
REQUIRED_PER_CELL = 2
MAX_CANDIDATES = 4
MAX_CLASSES = 2
PLAN_ROOT = STAGE / "dev_u_expanded_v1"


def allocate_expanded(reference, fits_image_cap):
    """No score-gap ceiling. Keep the incumbent/quota and expand within four reviews."""
    incumbents = sorted(
        (r.candidate for r in reference
         if r.selected and r.is_mined and r.selection_source == "M2"),
        key=lambda c: (c.class_id, c.stable_id),
    )
    challengers = sorted(
        (r.candidate for r in reference if r.branch == "U" and not r.selected),
        key=lambda c: (-c.score, c.stable_id),
    )
    eligible = defaultdict(list)
    for old in incumbents:
        for new in challengers:
            if (old.class_id == new.class_id and new.score > .50
                    and fits_image_cap(old.stable_id, new.stable_id, reference)):
                eligible[old.class_id].append((old, new))

    groups = []
    for cls in sorted(eligible)[:MAX_CLASSES]:
        old, first = eligible[cls][0]
        # One incumbent per reviewed class. Review the best-score challenger first.
        options = [new for candidate, new in eligible[cls] if candidate.stable_id == old.stable_id]
        groups.append((cls, old, [first], options))
    used = 2 * len(groups)
    for _, _, reviewed, options in groups:
        for candidate in options[1:]:
            if used >= MAX_CANDIDATES:
                break
            reviewed.append(candidate)
            used += 1
    require(used <= MAX_CANDIDATES, "REVIEW_CAP_EXCEEDED")
    return [
        {"class_id": cls, "incumbent": list(old.stable_id),
         "challengers": [{"id": list(new.stable_id), "teacher_score": new.score,
                          "score_gap": max(old.score - new.score, 0.0)} for new in reviewed]}
        for cls, old, reviewed, _ in groups
    ], sum(map(len, eligible.values()))


def checked_pool(row, roster):
    run = row["run_id"]
    folder = OUTPUT / "candidates" / run
    proof = json.loads(read_locked(folder / "candidate_extract_manifest.json", row["manifest_sha256"]))
    require(proof["role"] == "VAL_DEV" and proof["run_id"] == run
            and proof["roster_sha256"] == ROSTER_SHA and proof["extractor_sha256"] == EXTRACTOR_SHA
            and proof["preexisting_candidate_rows_used"] == 0
            and proof["candidate_pool_sha256"] == row["candidate_pool_sha256"]
            and [(r["image_id"], r["image_sha256"]) for r in proof["images"]]
            == [(r["image_id"], r["sha256"]) for r in roster], f"CANDIDATE_PROOF_MISMATCH: {run}")
    pool = folder / "teacher_candidates.jsonl"
    require(len(read_locked(pool, row["candidate_pool_sha256"]).splitlines())
            == row["candidate_count"] == proof["candidate_count"], f"CANDIDATE_COUNT_MISMATCH: {run}")
    return pool


def main():
    for name, digest in SOURCE_FILES.items():
        read_locked(SOURCE / name, digest)
    sys.path.insert(0, str(SOURCE))
    from scripts.run_ssl_vlm import replay_batches
    from src.utils.ssl_vlm_u_selection import _fits_image_cap

    manifest = json.loads(read_locked(OUTPUT / "candidate_restart_manifest.json", CANDIDATES_SHA))
    roster = json.loads(read_locked(STAGE / "val_dev_roster_v0_3.json", ROSTER_SHA))
    require(manifest["role"] == roster["validation_role"] == "VAL_DEV"
            and manifest["roster_sha256"] == ROSTER_SHA
            and manifest["preexisting_candidate_rows_used"] == 0, "VAL_DEV_AUTHORITY_MISMATCH")
    images = roster["initial_images"] + roster["reserve_images"]
    require(len(images) == len({r["image_id"] for r in images}) == 180, "ROSTER_SIZE_MISMATCH")
    selected = []
    for row in manifest["runs"]:
        match = RUN_PATTERN.fullmatch(row["run_id"])
        require(match is not None, "INVALID_RUN_ID")
        arch, budget, seed = match.groups()
        if budget != "01":
            selected.append((arch, budget, seed, row))
    require(len(selected) == len({(arch, budget, seed) for arch, budget, seed, _ in selected}) == 12,
            "SIX_CELL_SCOPE_MISMATCH")

    batch_rows = []
    cells = defaultdict(Counter)
    for arch, budget, _, row in selected:
        run = row["run_id"]
        cell = f"{arch}_B{budget}"
        pool = checked_pool(row, images)
        plan = {"run_id": run, "images": images, "logical_batch_size": 4,
                "labeled_positive_image_support": class_support(arch, int(budget))}
        count = 0
        for count, (_, _, reference, _, _, _) in enumerate(replay_batches(plan, pool), 1):
            groups, all_pairs = allocate_expanded(reference, _fits_image_cap)
            m2_slots = sum(r.selected and r.is_mined and r.selection_source == "M2" for r in reference)
            calls = sum(1 + len(group["challengers"]) for group in groups)
            choices = sum(len(group["challengers"]) > 1 for group in groups)
            require(calls <= MAX_CANDIDATES and len(groups) <= min(m2_slots, MAX_CLASSES),
                    f"U_ALLOCATION_LIMIT_MISMATCH: {run}/{count}")
            cells[cell].update({"batches": 1, "m2_slots": m2_slots, "eligible_pairs": all_pairs,
                                "opportunity_batches": int(bool(groups)), "review_candidates": calls,
                                "ranking_choice_batches": int(choices > 0),
                                "ranking_choice_groups": choices})
            batch_rows.append({"run_id": run, "cell": cell, "batch_ordinal": count,
                               "pool_sha256": row["candidate_pool_sha256"], "review_groups": groups})
        require(count == 45, f"BATCH_COUNT_MISMATCH: {run}")

    require(len(cells) == 6 and all(c["batches"] == 90 for c in cells.values()), "CELL_SIZE_MISMATCH")
    total = sum(c["opportunity_batches"] for c in cells.values())
    passes = total >= REQUIRED_TOTAL and all(c["opportunity_batches"] >= REQUIRED_PER_CELL for c in cells.values())
    decisions = "REVIEW_ORACLE" if passes else "HOLD"
    report = {"schema": "b3-u-expanded-six-cell-review-plan/1", "role": "VAL_DEV",
              "candidate_manifest_sha256": CANDIDATES_SHA, "val_gt_read": False, "new_vlm_calls": 0,
              "h_vlm_enabled": False, "mining_floor_strict_gt": .50, "score_gap_ceiling": None,
              "max_review_candidates": MAX_CANDIDATES, "max_review_classes": MAX_CLASSES,
              "teacher_choice": "highest_score_challenger_for_frozen_incumbent",
              "decision": decisions, "required_total": REQUIRED_TOTAL,
              "required_per_cell": REQUIRED_PER_CELL, "cells": dict(cells), "batches": batch_rows}
    payload = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    PLAN_ROOT.mkdir(parents=True, exist_ok=True)
    path = PLAN_ROOT / "expanded_review_plan.json"
    with TemporaryDirectory(dir=PLAN_ROOT) as temp:
        pending = Path(temp) / path.name
        pending.write_bytes(payload)
        try:
            import os
            os.link(pending, path)
        except FileExistsError:
            require(path.read_bytes() == payload, "EXISTING_EXPANDED_PLAN_DIFFERS")

    for cell, counts in sorted(cells.items()):
        print(f"U_EXPAND_CELL={cell} UPPER={counts['opportunity_batches']}/90 "
              f"M2={counts['m2_slots']} RANKING_CHOICES={counts['ranking_choice_batches']} "
              f"REVIEW_CANDIDATES={counts['review_candidates']}", flush=True)
    print(f"U_EXPAND_COVERAGE=PASS DECISION={decisions} UPPER={total}/540 "
          f"REQUIRED=27/540 CELL_REQUIRED=2/90 CALCULATED_GT=0 VLM_CALLS=0 "
          f"SHA256={sha256(payload).hexdigest()} PATH={path}", flush=True)


if __name__ == "__main__":
    main()
