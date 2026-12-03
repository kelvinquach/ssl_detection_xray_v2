"""Prepare only frozen VAL_DEV truth and score the two approved box-addition ceilings."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path("/workspace/ssod/staging/b3_ssl_vlm/dev_u_oracle_v1")
PLAN_SHA = "fe25801c5f9399afdba23f4e20b839ebe5f37543f205c86d47600056fdf87116"
ROSTER_SHA = "0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5"
VAL_SHA = "33064f47ba690be13e9d418d8ec5d4a6a2bec8482c24ea3eadf83fb33d01762a"
VAL_MEMBERSHIP_SHA = "87c23ebed4d1e6965731fc0b31245859f49e777119813c6152efde3531ba58c6"
CLASSES = ("Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
           "Consolidation", "ILD", "Infiltration", "Lung Opacity", "Nodule/Mass",
           "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
           "Pulmonary fibrosis")
CUTOFF = .50
REQUIRED_TOTAL = 27
REQUIRED_CELL = 2
GAIN_PER_100 = 5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def locked(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, f"SHA256_MISMATCH: {path}")
    return json.loads(data)


def publish(path, obj):
    payload = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        name = Path(temporary.name)
        temporary.write(payload)
        temporary.flush()
        os.fsync(temporary.fileno())
    try:
        try:
            os.link(name, path)
        except FileExistsError:
            require(path.read_bytes() == payload, f"EXISTING_OUTPUT_DIFFERS: {path}")
    finally:
        name.unlink()
    return digest(payload)


def prepare_gt(args):
    roster = locked(args.roster, ROSTER_SHA)
    require(roster["validation_role"] == "VAL_DEV", "ROSTER_ROLE_MISMATCH")
    ids = [row["image_id"] for row in roster["initial_images"] + roster["reserve_images"]]
    dev = set(ids)
    require(len(ids) == len(dev) == 180, "DEV_ROSTER_SIZE_MISMATCH")
    data = args.validation.read_bytes()
    if digest(data) != VAL_SHA:
        data = data.replace(b"\r\n", b"\n")
    require(digest(data) == VAL_SHA, "CANONICAL_VALIDATION_SHA256_MISMATCH")
    val = json.loads(data)
    all_ids = {row["id"] for row in val["images"]}
    require(len(val["images"]) == len(all_ids) == 734 and dev <= all_ids
            and digest("\n".join(sorted(map(str, all_ids))).encode()) == VAL_MEMBERSHIP_SHA,
            "CANONICAL_VALIDATION_MEMBERSHIP_MISMATCH")
    category = {row["name"].casefold(): row["id"] for row in val["categories"]}
    require(all(name.casefold() in category for name in CLASSES), "CANONICAL_CATEGORY_NAME_MISMATCH")
    to_class = {category[name.casefold()]: index for index, name in enumerate(CLASSES)}
    require(len(to_class) == 14, "CANONICAL_CATEGORY_ID_MISMATCH")
    annotations = []
    for row in val["annotations"]:
        if row["image_id"] not in dev or row["category_id"] not in to_class:
            continue
        x, y, w, h = row["bbox"]
        require(all(isfinite(v) for v in (x, y, w, h)) and w > 0 and h > 0,
                f"INVALID_GT_BOX: {row['id']}")
        annotations.append({"id": row["id"], "image_id": row["image_id"],
                            "class_id": to_class[row["category_id"]], "box": [x, y, x + w, y + h],
                            "ignore": bool(row.get("ignore", False) or row.get("iscrowd", False))})
    require(len({r["id"] for r in annotations}) == len(annotations), "DEV_GT_DUPLICATE_ID")
    result = {"schema": "b3-u-oracle-dev-gt/1", "role": "VAL_DEV", "roster_sha256": ROSTER_SHA,
              "validation_sha256": VAL_SHA, "image_ids": ids, "classes": list(CLASSES),
              "coco_to_detector_class": to_class, "annotations": annotations}
    sha = publish(args.output, result)
    print(f"B3_ORACLE_GT_PREPARED=PASS IMAGES=180 CLASSES=14 GT_BOXES={len(annotations)} "
          f"SHA256={sha} PATH={args.output}", flush=True)


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return intersection / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection)


def rank(row):
    return -row["score"], tuple(row["candidate_id"])


def examine(row, gt, taken):
    regular = []
    ignored = False
    for ann in gt[row["image_id"], row["class_id"]]:
        overlap = iou(row["bbox_xyxy"], ann["box"])
        if overlap >= CUTOFF:
            if ann["ignore"]:
                ignored = True
            else:
                regular.append((overlap, ann["id"]))
    unmatched = [pair for pair in regular if pair[1] not in taken]
    if unmatched:
        return "TP", max(unmatched, key=lambda pair: (pair[0], -pair[1]))[1]
    if regular:
        return "FP_DUPLICATE", None
    if ignored:
        return "IGNORED", None
    return "FP", None


def measure_batch(batch, gt):
    taken = set()
    b2 = Counter()
    for row in sorted(batch["b2_selected"], key=rank):
        status, gt_id = examine(row, gt, taken)
        b2[status] += 1
        if gt_id is not None:
            taken.add(gt_id)
    candidates = sorted(batch["eligible"], key=rank)
    declared = batch["review_candidate_ids"]
    require([r["candidate_id"] for r in candidates[:4]] == declared, "SHORTLIST_BINDING_MISMATCH")
    scored = [(row, *examine(row, gt, taken)) for row in candidates]
    result = {"b2": dict(b2), "matched_b2_gt_ids": sorted(taken)}
    for name, items in (("full_pool", scored), ("top4", scored[:4])):
        teacher_by_class = {}
        for item in items:
            teacher_by_class.setdefault(item[0]["class_id"], item)
        possible = [item for item in items if item[1] == "TP"]
        choice = None
        if possible:
            oracle = min(possible, key=lambda item: (
                teacher_by_class[item[0]["class_id"]][1] == "TP", rank(item[0]),
            ))
            teacher = teacher_by_class[oracle[0]["class_id"]]
            choice = {"gain": int(teacher[1] != "TP"), "class_id": oracle[0]["class_id"],
                      "oracle_id": oracle[0]["candidate_id"], "oracle_gt_id": oracle[2],
                      "oracle_image_id": oracle[0]["image_id"],
                      "teacher_id": teacher[0]["candidate_id"], "teacher_outcome": teacher[1],
                      "teacher_gt_id": teacher[2], "teacher_image_id": teacher[0]["image_id"]}
        result[name] = {"eligible": len(items), "outcomes_if_added": dict(Counter(i[1] for i in items)),
                        "choice": choice}
    return result


def choose_witness(main, pool):
    # Adding all gain batches and only the zero-gain batches needed for coverage
    # maximizes matched gain rate under the approved batch and cell minima.
    options = [(r, r["score"][pool]["choice"]) for r in main if r["score"][pool]["choice"]]
    gains = [(r, choice) for r, choice in options if choice["gain"]]
    zeros = [(r, choice) for r, choice in options if not choice["gain"]]
    chosen = gains.copy()
    counts = Counter(r["cell"] for r, _ in gains)
    for cell in sorted({r["cell"] for r in main}):
        deficit = max(0, REQUIRED_CELL - counts[cell])
        chosen.extend([(r, c) for r, c in zeros if r["cell"] == cell][:deficit])
    selected = {(r["run_id"], r["batch_ordinal"]) for r, _ in chosen}
    deficit = max(0, REQUIRED_TOTAL - len(chosen))
    remaining = [(r, c) for r, c in zeros if (r["run_id"], r["batch_ordinal"]) not in selected]
    return chosen + remaining[:deficit]


def summarize(chosen):
    choices = [choice for _, choice in chosen]
    teacher = Counter(choice["teacher_outcome"] for choice in choices)
    adds = len(choices)
    gain = adds - teacher["TP"]
    return {"added_each": adds, "oracle_new_tp": adds, "oracle_fp": 0,
            "teacher_new_tp": teacher["TP"], "teacher_fp": teacher["FP"] + teacher["FP_DUPLICATE"],
            "teacher_duplicate_fp": teacher["FP_DUPLICATE"], "teacher_ignored": teacher["IGNORED"],
            "delta_tp": gain, "delta_tp_per_100_added": 100 * gain / adds if adds else None,
            "oracle_unique_tp_images": len({c["oracle_image_id"] for c in choices}),
            "teacher_unique_tp_images": len({c["teacher_image_id"] for c in choices if c["teacher_outcome"] == "TP"}),
            "oracle_gain_unique_images": len({c["oracle_image_id"] for c in choices if c["gain"]}),
            "added_without_m2": sum(not row["b2_has_m2"] for row, _ in chosen),
            "by_cell": dict(Counter(row["cell"] for row, _ in chosen))}


def score(args):
    plan = locked(ROOT / "oracle_candidate_plan.json", PLAN_SHA)
    rules = plan["rules"]
    require(plan["role"] == "VAL_DEV" and plan["val_gt_read"] is False
            and plan["roster_sha256"] == ROSTER_SHA and len(plan["batches"]) == 720
            and rules["iou_min"] == CUTOFF and rules["max_additions_per_batch"] == 1
            and rules["review_candidate_cap"] == 4 and rules["requires_m2"] is False
            and rules["main_tp_productive_batches_min"] == REQUIRED_TOTAL
            and rules["cell_tp_productive_batches_min"] == REQUIRED_CELL
            and rules["additional_tp_vs_teacher_per_100_additions_min"] == GAIN_PER_100,
            "FROZEN_ORACLE_PLAN_MISMATCH")
    truth = locked(args.gt, args.gt_sha256)
    require(truth["schema"] == "b3-u-oracle-dev-gt/1" and truth["role"] == "VAL_DEV"
            and truth["roster_sha256"] == ROSTER_SHA and truth["validation_sha256"] == VAL_SHA
            and truth["classes"] == list(CLASSES), "GT_AUTHORITY_MISMATCH")
    ids = set(truth["image_ids"])
    require(len(ids) == 180 and len(truth["image_ids"]) == 180
            and ids == {i for batch in plan["batches"] for i in batch["image_ids"]},
            "GT_ROSTER_MISMATCH")
    gt = defaultdict(list)
    for row in truth["annotations"]:
        require(row["image_id"] in ids and 0 <= row["class_id"] < 14, "GT_OUTSIDE_VAL_DEV")
        gt[row["image_id"], row["class_id"]].append(row)

    rows = [{**{key: batch[key] for key in ("run_id", "cell", "batch_ordinal", "decision_scope",
                                           "b2_has_m2")}, "score": measure_batch(batch, gt)}
            for batch in plan["batches"]]
    main = [r for r in rows if r["decision_scope"] == "main"]
    descriptive = [r for r in rows if r["decision_scope"] == "descriptive"]
    cells = sorted({r["cell"] for r in main})
    require(len(main) == 540 and len(descriptive) == 180 and len(cells) == 6
            and all(c == 90 for c in Counter(r["cell"] for r in rows).values()), "AUDIT_SCOPE_MISMATCH")
    panels = {}
    for pool in ("full_pool", "top4"):
        maximum = summarize([(r, r["score"][pool]["choice"]) for r in main if r["score"][pool]["choice"]])
        witness = choose_witness(main, pool)
        point = summarize(witness)
        passed = (point["added_each"] >= REQUIRED_TOTAL
                  and all(point["by_cell"].get(cell, 0) >= REQUIRED_CELL for cell in cells)
                  and 100 * point["delta_tp"] >= GAIN_PER_100 * point["added_each"])
        descriptive_results = {}
        for cell in sorted({r["cell"] for r in descriptive}):
            descriptive_results[cell] = summarize([(r, r["score"][pool]["choice"]) for r in descriptive
                                                   if r["cell"] == cell and r["score"][pool]["choice"]])
        panels[pool] = {"maximum_coverage_point": maximum, "joint_gate_witness": point, "pass": passed,
                        "witness_batch_ids": [[r["run_id"], r["batch_ordinal"]] for r, _ in witness],
                        "descriptive_1pct": descriptive_results}
        for cell in cells:
            print(f"B3_ORACLE_CELL={cell} POOL={pool} MAX_TP_BATCHES={maximum['by_cell'].get(cell, 0)}/90 "
                  f"WITNESS_TP_BATCHES={point['by_cell'].get(cell, 0)}/90")
        for cell, item in descriptive_results.items():
            print(f"B3_ORACLE_DESCRIPTIVE={cell} POOL={pool} TP_BATCHES={item['added_each']}/90")
        print(f"B3_ORACLE_PANEL={pool} MAX_TP_BATCHES={maximum['added_each']}/540 "
              f"WITNESS_ADDS={point['added_each']} ORACLE_TP={point['oracle_new_tp']} "
              f"TEACHER_TP={point['teacher_new_tp']} TEACHER_FP={point['teacher_fp']} "
              f"TEACHER_IGNORED={point['teacher_ignored']} DELTA_TP={point['delta_tp']} "
              f"DELTA_PER_100={point['delta_tp_per_100_added']} UNIQUE_GAIN_IMAGES={point['oracle_gain_unique_images']} "
              f"WITHOUT_M2={point['added_without_m2']} PASS={passed}", flush=True)
    if not panels["full_pool"]["pass"]:
        decision = "STOP_CURRENT_POOL_DIRECTION"
    elif not panels["top4"]["pass"]:
        decision = "HOLD_TOP4_BUDGET"
    else:
        decision = "REVIEW_AMENDMENT"

    report = {"schema": "b3-u-oracle-score/1", "role": "VAL_DEV", "plan_sha256": PLAN_SHA,
              "gt_sha256": args.gt_sha256, "new_vlm_calls": 0, "final_test_firewall": "CLOSED",
              "main_batches": 540, "descriptive_batches": 180, "decision": decision,
              "results": panels, "batches": rows}
    out = ROOT / "oracle_score_report.json"
    sha = publish(out, report)
    print(f"B3_ORACLE_SCORE=PASS DECISION={decision} VLM_CALLS=0 SHA256={sha} PATH={out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare = modes.add_parser("prepare-gt")
    for option in ("roster", "validation", "output"):
        prepare.add_argument("--" + option, required=True, type=Path)
    scoring = modes.add_parser("score")
    scoring.add_argument("--gt", type=Path, required=True)
    scoring.add_argument("--gt-sha256", required=True)
    args = parser.parse_args()
    (prepare_gt if args.mode == "prepare-gt" else score)(args)


if __name__ == "__main__":
    main()
