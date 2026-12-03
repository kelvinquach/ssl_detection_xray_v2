"""Freeze the shared exploratory U/H VAL_DEV panel without GT or inference."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path("/workspace/ssod/staging/b3_ssl_vlm")
SOURCE = ROOT / "dev_u_oracle_v1/oracle_candidate_plan.json"
SOURCE_SHA = "fe25801c5f9399afdba23f4e20b839ebe5f37543f205c86d47600056fdf87116"
OUTPUT = ROOT / "dev_uh_explore_v1/panel.json"
CELLS = ("R50_B05", "R50_B10", "R50_B20", "SWIN_B05", "SWIN_B10", "SWIN_B20")
EXPECTED_JOINT = dict(zip(CELLS, (24, 24, 27, 52, 51, 47)))
PER_CELL = 20
U_VIEWS = ("original_ab", "original_ba", "target_occluded_ab", "off_target_occluded_ab")
H_VIEWS = ("original", "target_occluded", "off_target_occluded")
LIMITS = {"new_calls": 1200, "gpu_seconds": 7200, "usd": 5}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def identity(row):
    return tuple(row["candidate_id"])


def strongest_pair(rows):
    """Find the two highest-scored candidates in the strongest eligible class."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["class_id"]].append(row)
    pairs = [sorted(group, key=lambda row: (-row["score"], identity(row)))[:2]
             for group in groups.values() if len(group) >= 2]
    return min(pairs, key=lambda pair: (-pair[0]["score"], identity(pair[0]))) if pairs else None


def build_panel(batches):
    main = [batch for batch in batches if batch["decision_scope"] == "main"]
    require(Counter(batch["cell"] for batch in main) == {cell: 90 for cell in CELLS},
            "MAIN_SCOPE_MISMATCH")
    candidates = defaultdict(list)
    for batch in main:
        pair = strongest_pair(batch["eligible"])
        h = [row for row in batch["b2_selected"] if row["b2_branch"] == "H"]
        if pair is None or not h:
            continue
        target = min(h, key=lambda row: (row["score"], identity(row)))
        key = (batch["cell"], batch["run_id"], batch["batch_ordinal"])
        priority = sha256(encode(["b3-uh-explore-panel-v1", *key])).hexdigest()
        require(len({identity(row) for row in (*pair, target)}) == 3
                and all(row["image_id"] in batch["image_ids"] for row in (*pair, target))
                and all(row["score"] > 0.50 for row in pair), f"CANDIDATE_SCOPE_MISMATCH {key}")
        candidates[batch["cell"]].append((priority, key, {
            "cell": key[0], "run_id": key[1], "batch_ordinal": key[2],
            "image_ids": batch["image_ids"],
            "u_pair_teacher_order": pair, "h_target": target,
        }))
    require({cell: len(rows) for cell, rows in candidates.items()} == EXPECTED_JOINT,
            "JOINT_PREFLIGHT_COUNTS_MISMATCH")
    return [row for cell in CELLS for _, _, row in sorted(candidates[cell])[:PER_CELL]]


def publish(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(blob)
        tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            require(path.read_bytes() == blob, "EXISTING_PANEL_DIFFERS")


def main():
    raw = SOURCE.read_bytes()
    require(sha256(raw).hexdigest() == SOURCE_SHA, "ORACLE_SHA256_MISMATCH")
    source = json.loads(raw)
    require(source["role"] == "VAL_DEV" and source["val_gt_read"] is False
            and source["new_vlm_calls"] == 0, "ORACLE_SCOPE_MISMATCH")
    panel = build_panel(source["batches"])
    calls = {"U": len(panel) * len(U_VIEWS), "H": len(panel) * len(H_VIEWS)}
    require(len(panel) == len(CELLS) * PER_CELL and sum(calls.values()) <= LIMITS["new_calls"],
            "PANEL_BUDGET_MISMATCH")
    manifest = {
        "schema": "b3-uh-explore-dev-panel/1", "role": "VAL_DEV",
        "comparison_scope": "JOINT_ELIGIBLE_DIAGNOSTIC_ONLY", "final_test_firewall": "CLOSED",
        "source_sha256": SOURCE_SHA, "roster_sha256": source["roster_sha256"],
        "b2_all_off_parent_sha256": source["all_off_parent_sha256"],
        "selection": {"batches_per_cell": PER_CELL, "batch_order": "sha256_no_gt",
                      "u_pair": "top_two_teacher_candidates_in_highest_scored_eligible_class",
                      "h_target": "lowest_teacher_score_among_b2_selected_h"},
        "joint_eligible_by_cell": EXPECTED_JOINT, "panel": panel,
        "planned_views": {"U": U_VIEWS, "H": H_VIEWS},
        "planned_logical_requests": calls, "budget_limits": LIMITS,
        "gt_read": False, "new_vlm_calls": 0, "inference_authorized_by_this_file": False,
    }
    blob = encode(manifest)
    publish(OUTPUT, blob)
    print(f"B3_EXPLORE_PANEL=PASS BATCHES={len(panel)} U_CALLS={calls['U']} H_CALLS={calls['H']} "
          f"LOGICAL_CALLS={sum(calls.values())} SHA256={sha256(blob).hexdigest()} "
          f"GT_READ=0 NEW_VLM_CALLS=0 FINAL_TEST=CLOSED PATH={OUTPUT}")


if __name__ == "__main__":
    main()
