"""Prepare scoped GT or score the frozen U-only VAL_GATE confirmation."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean

ROOT = Path("/workspace/ssod/staging/b3_ssl_vlm/u_val_gate_internal_preflight_v1")
OUT = ROOT / "val_gate_u_only_v1"
PREFLIGHT_SHA = "9ed1b03e2bcd74198699f0df3ad405d4d717d94486ac8a42a539172e07a8ed0e"
REQUEST_SHA = "6b8de979975357e61d359f4a985a6489662ac3765245a8413cf4672746fd7b42"
LOGITS_SHA = "71c41acd3dee253ad4751828af59a17a1ed1a4a0bd3be96866934f0516604175"
MATCHER_SHA = "24b9314fde1ac6b500f9f011054ce58ef4063aeae204c9e9b9bcb53c3a09d5fa"
COUNTS = {"R50_B05": 21, "R50_B10": 17, "R50_B20": 20, "SWIN_B05": 21, "SWIN_B10": 21, "SWIN_B20": 23}
SEED = 45111726
REPLICATES = 10000
LABELS = {"support", "reject", "uncertain"}
FPS = {"FP", "FP_DUPLICATE"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(blob):
    return sha256(blob).hexdigest()


def key(row):
    return row["cell"], row["run_id"], row["batch_ordinal"]


def margin(logits):
    require(set(logits) == LABELS and all(isfinite(value) for value in logits.values()), "INVALID_LOGITS")
    return logits["support"] - max(logits["reject"], logits["uncertain"])


def bootstrap(values):
    """Resample paired batch deltas within the six fixed design cells."""
    groups = [rows for _, rows in sorted(values.items()) if rows]
    n = sum(len(rows) for rows in groups)
    if not n:
        return None, None
    rng = Random(SEED)
    draws = []
    for _ in range(REPLICATES):
        draws.append(100 * sum(rng.choice(rows) for rows in groups for _ in rows) / n)
    draws.sort()
    # Empirical percentile interval with fixed zero-based order-statistic indices.
    return draws[249], draws[9749]


def eligible(plan):
    rows = [row for row in plan["batches"] if row["u_pair_teacher_order"] is not None]
    images = [image for row in rows for image in row["image_ids"]]
    require(plan["role"] == "VAL_GATE_CANDIDATE_PREFLIGHT" and plan["gt_read"] is False
            and plan["val_gate"] == plan["final_test_firewall"] == "CLOSED"
            and plan["h_vlm_enabled"] is False and plan["eligible_u_pairs"] == 123
            and len(rows) == len({key(row) for row in rows}) == 123
            and Counter(row["cell"] for row in rows) == COUNTS
            and len(images) == len(set(images)) == 492, "ELIGIBLE_ROSTER_MISMATCH")
    return rows, set(images)


def prepare(args, canonical):
    plan = canonical.locked(args.preflight, PREFLIGHT_SHA)
    _, selected = eligible(plan)
    raw = args.validation.read_bytes()
    if sha(raw) != canonical.VAL_SHA:
        raw = raw.replace(b"\r\n", b"\n")
    require(sha(raw) == canonical.VAL_SHA, "CANONICAL_VAL_HASH_MISMATCH")
    val = json.loads(raw)
    all_ids = {row["id"] for row in val["images"]}
    require(len(val["images"]) == len(all_ids) == 734 and selected <= all_ids
            and sha("\n".join(sorted(map(str, all_ids))).encode()) == canonical.VAL_MEMBERSHIP_SHA,
            "CANONICAL_VAL_MEMBERSHIP_MISMATCH")
    categories = {row["name"].casefold(): row["id"] for row in val["categories"]}
    label_map = {categories[name.casefold()]: idx for idx, name in enumerate(canonical.CLASSES)}
    require(len(label_map) == 14, "CANONICAL_CLASS_MAP_MISMATCH")
    annotations = []
    for ann in val["annotations"]:
        image_id, category = ann["image_id"], ann["category_id"]
        if image_id not in selected or category not in label_map:
            continue
        x, y, width, height = ann["bbox"]
        require(width > 0 and height > 0 and all(isfinite(v) for v in (x, y, width, height)),
                "INVALID_GT_GEOMETRY")
        annotations.append({"id": ann["id"], "image_id": image_id, "class_id": label_map[category],
                            "box": [x, y, x + width, y + height],
                            "ignore": bool(ann.get("ignore") or ann.get("iscrowd"))})
    require(len({row["id"] for row in annotations}) == len(annotations), "DUPLICATE_GT_ID")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema": "b3-u-val-gate-gt/1", "role": "VAL_GATE", "preflight_sha256": PREFLIGHT_SHA,
              "validation_sha256": canonical.VAL_SHA, "classes": list(canonical.CLASSES),
              "image_ids": sorted(selected), "annotations": annotations, "final_test_firewall": "CLOSED"}
    digest = canonical.publish(args.output, report)
    print(f"B3_U_VAL_GATE_GT=PASS IMAGES={len(selected)} GT_BOXES={len(annotations)} "
          f"SHA256={digest} FINAL_TEST=CLOSED PATH={args.output}")


def score(args, canonical):
    preflight = canonical.locked(ROOT / "teacher_preflight_plan.json", PREFLIGHT_SHA)
    requests = canonical.locked(OUT / "request_plan.json", REQUEST_SHA)
    logits = canonical.locked(OUT / "phase_a_frozen_logits.json", LOGITS_SHA)
    batch_rows, selected = eligible(preflight)
    require(requests["role"] == logits["role"] == "VAL_GATE"
            and requests["final_test_firewall"] == logits["final_test_firewall"] == "CLOSED"
            and requests["gt_read"] is logits["gt_read"] is False
            and requests["h_vlm_enabled"] is False and requests["preflight_plan_sha256"] == PREFLIGHT_SHA
            and logits["plan_sha256"] == REQUEST_SHA and logits["forwards"] == 378
            and logits["original_valid"] == 246, "LOGIT_AUTHORITY_MISMATCH")
    order = {key(row): row for row in requests["records"]}
    points = {row["request_sha256"]: row for row in logits["records"]}
    require(len(order) == len(requests["records"]) == 123 and set(order) == {key(row) for row in batch_rows}
            and len(points) == len(logits["records"]) == len(requests["requests"]) == 378
            and set(points) == set(requests["requests"]), "PHASE_A_POPULATION_MISMATCH")

    scored_inputs = []
    for batch in batch_rows:
        candidates = batch["u_pair_teacher_order"]
        row = order[key(batch)]
        expected = [item["candidate_id"] for item in candidates]
        require([item["candidate_id"] for item in row["candidates"]] == expected
                and candidates == sorted(candidates, key=canonical.rank)
                and candidates[0]["class_id"] == candidates[1]["class_id"], "PAIR_MISMATCH")
        scores = []
        for item in row["candidates"]:
            original = points[item["requests"]["original"]]
            require(original["status"] == "valid" and original["original"] is True, "PRIMARY_POINT_MISSING")
            scores.append(margin(original["logits"]))
        pick = None if scores[0] == scores[1] else 0 if scores[0] > scores[1] else 1
        scored_inputs.append((batch, row, scores, pick))

    # Selection and matched comparison are fixed before loading scoped GT.
    truth = canonical.locked(args.gt, args.gt_sha256)
    require(truth["role"] == "VAL_GATE" and truth["preflight_sha256"] == PREFLIGHT_SHA
            and truth["validation_sha256"] == canonical.VAL_SHA and truth["final_test_firewall"] == "CLOSED"
            and truth["classes"] == list(canonical.CLASSES)
            and len(truth["image_ids"]) == 492 and set(truth["image_ids"]) == selected, "GT_SCOPE_MISMATCH")
    gt = defaultdict(list)
    positives = set()
    for ann in truth["annotations"]:
        require(ann["image_id"] in selected and 0 <= ann["class_id"] < 14, "GT_OUTSIDE_PANEL")
        gt[ann["image_id"], ann["class_id"]].append(ann)
        positives.add(ann["image_id"])
    negatives = selected - positives

    paired, visual, summaries = defaultdict(list), defaultdict(list), defaultdict(Counter)
    details = []
    for batch, row, scores, pick in scored_inputs:
        candidates, cell = batch["u_pair_teacher_order"], batch["cell"]
        claims = set()
        for box in sorted(batch["b2_selected"], key=canonical.rank):
            _, gt_id = canonical.examine(box, gt, claims)
            if gt_id is not None:
                claims.add(gt_id)
        outcomes = [canonical.examine(candidate, gt, claims)[0] for candidate in candidates]
        counter = summaries[cell]
        if pick is None:
            counter["ties_abstained"] += 1
        else:
            counter["adds_per_arm"] += 1
            counter["different_candidate"] += pick == 1
            for arm, idx in (("vlm", pick), ("teacher", 0)):
                outcome = outcomes[idx]
                counter[f"{arm}_TP"] += outcome == "TP"
                counter[f"{arm}_FP"] += outcome in FPS
                counter[f"{arm}_IGNORED"] += outcome == "IGNORED"
                counter[f"{arm}_NO_FINDING_FP"] += outcome in FPS and candidates[idx]["image_id"] in negatives
            paired[cell].append(int(outcomes[pick] == "TP") - int(outcomes[0] == "TP"))
        if row["visual_complete"]:
            for item, outcome in zip(row["candidates"], outcomes):
                target = points[item["requests"]["target_occluded"]]
                off_target = points[item["requests"]["off_target_occluded"]]
                if target["status"] == off_target["status"] == "valid":
                    visual[outcome].append(margin(off_target["logits"]) - margin(target["logits"]))
        details.append({"cell": cell, "run_id": row["run_id"], "batch_ordinal": row["batch_ordinal"],
                        "scores": scores, "pick": pick, "teacher_index": 0, "outcomes": outcomes})

    totals = Counter()
    for count in summaries.values():
        totals.update(count)
    n = totals["adds_per_arm"]
    observed = 100 * (totals["vlm_TP"] - totals["teacher_TP"]) / n if n else None
    low, high = bootstrap(paired)
    decision = "CONFIRMED_FOR_PILOT_REVIEW" if low is not None and low > 0 else "HOLD"
    contrasts = {name: totals[f"vlm_{name}"] - totals[f"teacher_{name}"]
                 for name in ("TP", "FP", "NO_FINDING_FP", "IGNORED")}
    controls = {label: {"pairs": len(values), "mean_off_minus_target": mean(values),
                        "positive": sum(value > 0 for value in values)}
                for label, values in sorted(visual.items())}
    score_report = {"schema": "b3-u-only-val-gate-score/1", "role": "VAL_GATE", "decision": decision,
                    "logits_sha256": LOGITS_SHA, "request_plan_sha256": REQUEST_SHA, "gt_sha256": args.gt_sha256,
                    "preflight_sha256": PREFLIGHT_SHA, "batches": 123, "unique_no_finding_images": len(negatives),
                    "totals": dict(totals), "vs_matched_teacher": contrasts, "cells": dict(summaries),
                    "tp_gain_per_100_adds": observed, "paired_ci95": [low, high], "bootstrap_seed": SEED,
                    "bootstrap_replicates": REPLICATES, "bootstrap_strata": "six_design_cells",
                    "visual": controls, "details": details, "new_vlm_calls": 0,
                    "training_authorized": False, "final_test_firewall": "CLOSED"}
    path = OUT / "phase_b_confirmation_report.json"
    digest = canonical.publish(path, score_report)
    print(f"B3_U_VAL_GATE_SCORE_TOTAL={dict(totals)} DELTA_VS_TEACHER={contrasts} NO_FINDING_UNIQUE={len(negatives)}")
    for cell, values in sorted(summaries.items()):
        print(f"B3_U_VAL_GATE_SCORE_CELL CELL={cell} COUNTS={dict(values)}")
    print(f"B3_U_VAL_GATE_SCORE_VISUAL={controls}")
    print(f"B3_U_VAL_GATE_PHASE_B=PASS DECISION={decision} TP_GAIN_PER_100={observed} CI95={[low,high]} "
          f"SHA256={digest} NEW_VLM_CALLS=0 TRAINING_AUTHORIZED=FALSE FINAL_TEST=CLOSED PATH={path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    p = commands.add_parser("prepare-gt")
    p.add_argument("--preflight", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    s = commands.add_parser("score")
    s.add_argument("--gt", type=Path, required=True)
    s.add_argument("--gt-sha256", required=True)
    args = parser.parse_args()
    module = Path(__file__).resolve().with_name("score_b3_u_addition_oracle.py")
    require(sha(module.read_bytes()) == MATCHER_SHA, "MATCHER_SHA_MISMATCH")
    import score_b3_u_addition_oracle as canonical

    if args.mode == "prepare-gt":
        prepare(args, canonical)
    else:
        score(args, canonical)


if __name__ == "__main__":
    main()
