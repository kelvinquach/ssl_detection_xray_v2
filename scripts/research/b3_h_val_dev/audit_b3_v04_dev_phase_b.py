"""Join frozen B3 v0.4 DEV verdicts with canonical validation GT for diagnosis."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
ROSTER_SHA = "0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5"
VAL_SHA = "33064f47ba690be13e9d418d8ec5d4a6a2bec8482c24ea3eadf83fb33d01762a"
VAL_MEMBERSHIP_SHA = "87c23ebed4d1e6965731fc0b31245859f49e777119813c6152efde3531ba58c6"
RESPONSES_SHA = "8fa533e5df35daa7f7862bfd2ad47f96273a1ecb70a72931125d866ab8dc9757"
OCCLUSION_SHA = "0ab477f426a446be94f0de37ee37244c85ff0249e0e10ad4dde9a9e6f743d8e6"
INVENTORY_SHA = "55274f033791b66e8d2bab9ca5335f47ac3a96c1e2a8c63727139f9067a7e4e4"
COVERAGE_SHA = "af6c5c244b93142d45f6f7770bf72f5fbefcb413969d8b5f5b676e83e8a98f23"
CLASSES = {0: "Aortic enlargement", 3: "Cardiomegaly"}
CONDITIONS = ("original", "target_occluded", "off_target_occluded")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def locked(path, sha):
    raw = path.read_bytes()
    if digest(raw) != sha:
        raise ValueError(f"SHA256_MISMATCH: {path}")
    return json.loads(raw)


def write_once(path, data):
    raw = (json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"EXISTING_OUTPUT_DIFFERS: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(raw)


def roster_ids(roster):
    assert roster["validation_role"] == "VAL_DEV"
    ids = [row["image_id"] for row in roster["initial_images"] + roster["reserve_images"]]
    assert len(set(ids)) == len(ids) == 180
    return ids


def prepare(args):
    ids = roster_ids(locked(args.roster, ROSTER_SHA))
    raw = args.validation.read_bytes()
    if digest(raw) != VAL_SHA:
        raw = raw.replace(b"\r\n", b"\n")
    if digest(raw) != VAL_SHA:
        raise ValueError("CANONICAL_VALIDATION_SHA256_MISMATCH")
    val = json.loads(raw)
    labels = {entry["name"]: entry["id"] for entry in val["categories"]}
    to_class = {labels[name]: class_id for class_id, name in CLASSES.items()}
    assert len(to_class) == 2
    val_ids = [row["id"] for row in val["images"]]
    assert len(set(val_ids)) == len(val_ids) == 734
    assert digest("\n".join(sorted(map(str, val_ids))).encode()) == VAL_MEMBERSHIP_SHA
    assert set(ids) <= set(val_ids)
    ids_set = set(ids)
    annotations = []
    for entry in val["annotations"]:
        if entry["image_id"] not in ids_set or entry["category_id"] not in to_class:
            continue
        x, y, w, h = entry["bbox"]
        assert w > 0 and h > 0
        annotations.append({
            "id": entry["id"], "image_id": entry["image_id"],
            "class_id": to_class[entry["category_id"]], "box": [x, y, x + w, y + h],
            "ignore": bool(entry.get("ignore", 0) or entry.get("iscrowd", 0)),
        })
    write_once(args.output, {"role": "VAL_DEV", "roster_sha256": ROSTER_SHA,
                             "validation_sha256": VAL_SHA, "image_ids": ids, "annotations": annotations})
    print(f"DEV_GT_PREPARED=PASS IMAGES={len(ids)} SHA256={digest(args.output.read_bytes())}")


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / ((a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - inter)


def match(labels, candidates, boxes):
    """Assign canonical GT to all selected H per snapshot, image and class."""
    result = {}
    by_group = defaultdict(list)
    for candidate in candidates:
        by_group[candidate["run_id"], candidate["image_id"], candidate["class_id"]].append(candidate)
    for (_, image_id, class_id), group in by_group.items():
        gt = labels[image_id, class_id]
        used = set()
        for row in sorted(group, key=lambda r: (-r["score"], tuple(r["candidate_id"]))):
            identity = tuple(row["candidate_id"])
            overlap = [(iou(boxes[identity], a["box"]), a["id"], a["ignore"]) for a in gt]
            found = [p for p in overlap if p[0] >= .50 and p[1] not in used and not p[2]]
            if found:
                used.add(max(found, key=lambda p: (p[0], -p[1]))[1])
                result[identity] = "TP"
            elif any(p[0] >= .50 and p[2] for p in overlap):
                result[identity] = "IGNORED"
            else:
                result[identity] = "FP"
    return result


def score(args):
    responses = locked(STAGE / "dev_v0_4_phase_a/phase_a_frozen_responses.json", RESPONSES_SHA)
    occlusion = locked(STAGE / "dev180_v04_occlusion_plan.json", OCCLUSION_SHA)
    inventory = locked(STAGE / "dev180_b2_selected_inventory_v0_4.json", INVENTORY_SHA)
    prior = locked(STAGE / "dev_s01_s02_reserve180_coverage_v0_3.json", COVERAGE_SHA)
    assert responses["role"] == occlusion["role"] == inventory["role"] == "VAL_DEV"
    assert responses["actionable_reject_batches"] == 0 and len(responses["records"]) == 1077
    assert all(r["status"] == "valid" and not r["actionable_rejection"] for r in responses["records"])
    roster = locked(STAGE / "val_dev_roster_v0_3.json", ROSTER_SHA)
    gt = locked(args.gt, args.gt_sha256)
    assert gt["role"] == "VAL_DEV" and gt["image_ids"] == roster_ids(roster)
    assert gt["validation_sha256"] == VAL_SHA and gt["roster_sha256"] == ROSTER_SHA
    labels = defaultdict(list)
    for row in gt["annotations"]:
        assert row["image_id"] in gt["image_ids"] and row["class_id"] in CLASSES
        labels[row["image_id"], row["class_id"]].append(row)

    reviewed = {tuple(row["id"]): row for row in occlusion["rows"]}
    assert len(reviewed) == 359 and all(row["status"] == "PAIR_OK" for row in reviewed.values())
    runs = {row["run"] for row in reviewed.values()}
    selected = [row for row in inventory["selected"] if row["source"] == "H" and row["run_id"] in runs]
    assert len(runs) == 12 and len(selected) == 440
    by_candidate = {(r["run_id"], r["image_id"], r["candidate_id"][3]): tuple(r["candidate_id"])
                    for r in selected}
    boxes = {}
    for run in sorted(runs):
        entry, = [row for row in prior["runs"] if row["run"] == run]
        _, _, arch, budget, seed = run.split("_")
        pool = STAGE / f"dev_{arch.lower()}_{budget.lower()}_{seed.lower()}_candidates_180/teacher_candidates.jsonl"
        raw = pool.read_bytes()
        assert digest(raw) == entry["candidate_sha256"]
        for line in raw.splitlines():
            row = json.loads(line)
            identity = by_candidate.get((run, row["image_id"], row["native_candidate_index"]))
            if identity is not None:
                boxes[identity] = row["bbox_original_xyxy"]
    assert len(boxes) == 440
    assigned = match(labels, selected, boxes)

    verdicts = {}
    for row in responses["records"]:
        key = tuple(row["candidate_id"]), row["condition"]
        assert key not in verdicts and key[0] in reviewed and key[1] in CONDITIONS
        verdicts[key] = row["verdict"]

    summary = {}
    for name, identities in [("pooled", list(reviewed))] + [
        (str(c), [key for key, row in reviewed.items() if row["class_id"] == c]) for c in CLASSES
    ]:
        counts = Counter(assigned[key] for key in identities)
        by_condition = {}
        for condition in CONDITIONS:
            correct_tp = sum(assigned[key] == "TP" and verdicts[key, condition] == ["support", "yes"] for key in identities)
            correct_fp = sum(assigned[key] == "FP" and verdicts[key, condition] == ["reject", "yes"] for key in identities)
            fp_supported = sum(assigned[key] == "FP" and verdicts[key, condition] == ["support", "yes"] for key in identities)
            accuracy = ((correct_tp / counts["TP"] + correct_fp / counts["FP"]) / 2
                        if counts["TP"] and counts["FP"] else None)
            by_condition[condition] = {"correct_tp": correct_tp, "correct_fp": correct_fp,
                                       "fp_supported": fp_supported, "balanced_accuracy": accuracy}
        target = by_condition["target_occluded"]["balanced_accuracy"]
        off = by_condition["off_target_occluded"]["balanced_accuracy"]
        gap = 100 * (off - target) if off is not None else None
        summary[name] = {"gt": dict(counts), "by_condition": by_condition, "visual_gap_pp": gap}
        print(f"DEV_V04_GT={name} TP={counts['TP']} FP={counts['FP']} IGNORED={counts['IGNORED']} "
              f"FP_SUPPORTED_ORIGINAL={by_condition['original']['fp_supported']} "
              f"VISUAL_GAP_PP={round(gap, 2) if gap is not None else 'NA'}")

    report = {
        "role": "VAL_DEV", "purpose": "descriptive_zero_action_diagnostic", "iou": 0.50,
        "decision": "HOLD", "reason": "zero_actionable_rejection_coverage",
        "sham_matching_rate": None,
        "response_sha256": RESPONSES_SHA, "gt_sha256": args.gt_sha256, "results": summary,
    }
    write_once(args.output, report)
    print(f"DEV_V04_PHASE_B_DIAGNOSTIC=PASS DECISION=HOLD SHA256={digest(args.output.read_bytes())}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    pre = commands.add_parser("prepare")
    for name in ("roster", "validation", "output"):
        pre.add_argument("--" + name, required=True, type=Path)
    analysis = commands.add_parser("score")
    for name in ("gt", "output"):
        analysis.add_argument("--" + name, required=True, type=Path)
    analysis.add_argument("--gt-sha256", required=True)
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else score)(args)


if __name__ == "__main__":
    main()
