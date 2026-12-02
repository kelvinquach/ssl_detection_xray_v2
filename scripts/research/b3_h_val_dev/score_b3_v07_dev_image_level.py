"""Score the frozen B3 v0.7 image-level DEV screen against the canonical DEV labels."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
ROSTER_SHA = "0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5"
OCCLUSION_SHA = "0ab477f426a446be94f0de37ee37244c85ff0249e0e10ad4dde9a9e6f743d8e6"
INVENTORY_SHA = "55274f033791b66e8d2bab9ca5335f47ac3a96c1e2a8c63727139f9067a7e4e4"
COVERAGE_SHA = "af6c5c244b93142d45f6f7770bf72f5fbefcb413969d8b5f5b676e83e8a98f23"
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


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def locked(path, sha):
    raw = path.read_bytes()
    if digest(raw) != sha:
        raise ValueError(f"SHA256_MISMATCH: {path}")
    return json.loads(raw)


ROOT = STAGE / "dev_v0_7_image_level"
PLAN_SHA = "003ac8a188bf5d1baaaafd570623f0feeb0c790094fa49248f77d21f19fe7013"
PHASE_SHA = "a5926f3f5f423cf429fc284ac49c3ddb0c435b142b7d19e0b3535f4a3ff3b49a"
REPARSE_SHA = "af4f8d9208a1214ec9f90ef8b84c81d9ffd576247508ad12dd4898ea5c6fc881"
GT_SHA = "091f64357c75118b4440c10cb274bce1e1d4a14c26b2e4ad8ac2ae6c2146fca8"
TERMS = {0: "aortic_enlargement", 3: "cardiomegaly"}
CONDITIONS = ("original", "target_occluded", "off_target_occluded")


def load_population(plan):
    placement = locked(STAGE / "dev180_v04_occlusion_plan.json", OCCLUSION_SHA)
    inventory = locked(STAGE / "dev180_b2_selected_inventory_v0_4.json", INVENTORY_SHA)
    previous = locked(STAGE / "dev_s01_s02_reserve180_coverage_v0_3.json", COVERAGE_SHA)
    assert placement["role"] == inventory["role"] == "VAL_DEV"
    reviewed = {tuple(row["id"]): row for row in placement["rows"]}
    assert len(reviewed) == len(placement["rows"]) == 359
    planned = {tuple(row["candidate_id"]): row for row in plan["candidates"]}
    assert len(planned) == len(plan["candidates"]) == 359 and set(planned) == set(reviewed)
    for key, row in reviewed.items():
        assert row["status"] == "PAIR_OK"
        assert all(row[field] == planned[key][field] for field in ("image_id", "class_id", "cell", "run"))
    runs = {row["run"] for row in reviewed.values()}
    selected = [r for r in inventory["selected"] if r["source"] == "H" and r["run_id"] in runs]
    selected_by_id = {tuple(r["candidate_id"]): r for r in selected}
    assert len(runs) == 12 and len(selected) == len(selected_by_id) == 440
    assert set(reviewed) <= set(selected_by_id)
    native = {(r["run_id"], r["image_id"], r["candidate_id"][3]): tuple(r["candidate_id"])
              for r in selected}
    assert len(native) == 440
    boxes = {}
    for run in sorted(runs):
        entry, = [row for row in previous["runs"] if row["run"] == run]
        _, _, arch, budget, seed = run.lower().split("_")
        pool = STAGE / f"dev_{arch}_{budget}_{seed}_candidates_180/teacher_candidates.jsonl"
        raw = pool.read_bytes()
        assert digest(raw) == entry["candidate_sha256"]
        for line in raw.splitlines():
            row = json.loads(line)
            key = native.get((run, row["image_id"], row["native_candidate_index"]))
            if key is not None:
                assert key not in boxes
                boxes[key] = row["bbox_original_xyxy"]
    assert set(boxes) == set(selected_by_id)
    return reviewed, selected, selected_by_id, boxes


def annotate(plan, phase, reparsed):
    assert plan["role"] == phase["role"] == reparsed["role"] == "VAL_DEV"
    assert phase["validation_labels_read"] is False
    assert plan["occlusion_plan_sha256"] == OCCLUSION_SHA and plan["roster_sha256"] == ROSTER_SHA
    assert phase["request_manifest_sha256"] == reparsed["plan_sha256"] == PLAN_SHA
    assert reparsed["phase_a_sha256"] == PHASE_SHA
    records = reparsed["records"]
    assert len(records) == len(phase["records"]) == len(plan["requests"]) == 306
    assert set(records) == set(plan["requests"]) == {r["request_sha256"] for r in phase["records"]}
    for row in phase["records"]:
        parsed = records[row["request_sha256"]]
        assert row["receipt_sha256"] == parsed["receipt_sha256"]
        assert set(parsed["verdict"]) == set(TERMS.values())
        assert set(parsed["verdict"].values()) <= {"present", "absent", "uncertain"}
        if row["status"] == "valid":
            assert row["verdict"] == parsed["verdict"]
    probes = {}
    for row in plan["visual_probes"]:
        image_id, cls = key = (row["image_id"], row["class_id"])
        assert key not in probes and set(row["requests"]) == set(CONDITIONS)
        assert all(plan["requests"][request]["image_id"] == image_id for request in row["requests"].values())
        assert plan["requests"][row["requests"]["original"]]["mask_xyxy"] is None
        probes[key] = {condition: records[row["requests"][condition]]["verdict"][TERMS[cls]]
                       for condition in CONDITIONS}
    assert Counter(cls for _, cls in probes) == {0: 69, 3: 42}
    return probes


def action_summary(rows, action):
    return {status: {
        "total": sum(r["truth"] == status for r in rows),
        "acted": sum(r["truth"] == status and r[action] for r in rows),
        "acted_unique_images": len({r["image_id"] for r in rows if r["truth"] == status and r[action]}),
    } for status in ("TP", "FP", "IGNORED")}


def assign_teacher_control(rows):
    # Select the lowest scores within each snapshot and class at the VLM action count.
    groups = defaultdict(list)
    for row in rows:
        groups[row["run"], row["class_id"]].append(row)
    for group in groups.values():
        count = sum(r["vlm_action"] for r in group)
        for index, row in enumerate(sorted(group, key=lambda r: (r["score"], tuple(r["candidate_id"])))):
            row["teacher_action"] = index < count


def visual_summary(probes, labels, scope):
    pairs = []
    for (image_id, cls), verdicts in probes.items():
        if scope != "pooled" and cls != scope:
            continue
        gt = labels[image_id, cls]
        if gt and all(r["ignore"] for r in gt):
            continue
        expected = "present" if any(not r["ignore"] for r in gt) else "absent"
        pairs.append((expected, verdicts))
    support = Counter(expected for expected, _ in pairs)
    conditions = {}
    for condition in CONDITIONS:
        correct = Counter(expected for expected, row in pairs if row[condition] == expected)
        balanced = (sum(correct[label] / support[label] for label in ("present", "absent")) / 2
                    if support["present"] and support["absent"] else None)
        conditions[condition] = {"correct": dict(correct), "balanced_accuracy": balanced,
                                 "verdicts": dict(Counter(row[condition] for _, row in pairs))}
    target = conditions["target_occluded"]["balanced_accuracy"]
    control = conditions["off_target_occluded"]["balanced_accuracy"]
    return {"evaluated_image_class_pairs": len(pairs), "gt_support": dict(support),
            "conditions": conditions, "gap_pp_off_minus_target":
            round(100 * (control - target), 3) if target is not None and control is not None else None,
            "off_only_correct": sum(row["off_target_occluded"] == expected != row["target_occluded"]
                                    for expected, row in pairs),
            "target_only_correct": sum(row["target_occluded"] == expected != row["off_target_occluded"]
                                       for expected, row in pairs)}


def publish_report(result):
    payload = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path = ROOT / "phase_b_v07_image_level_score.json"
    with NamedTemporaryFile(dir=ROOT) as temporary:
        temporary.write(payload)
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            assert path.read_bytes() == payload, "FROZEN_SCORE_DIFFERS"
    return path, digest(payload)


def main():
    plan = locked(ROOT / "request_manifest.json", PLAN_SHA)
    phase = locked(ROOT / "phase_a_frozen_responses.json", PHASE_SHA)
    reparsed = locked(ROOT / "phase_a_format_reparse_v1.json", REPARSE_SHA)
    probes = annotate(plan, phase, reparsed)
    reviewed, selected, selected_by_id, boxes = load_population(plan)
    roster = locked(STAGE / "val_dev_roster_v0_3.json", ROSTER_SHA)
    gt = locked(STAGE / "dev_v0_4_phase_b/dev180_gt.json", GT_SHA)
    assert roster["validation_role"] == gt["role"] == "VAL_DEV" and gt["roster_sha256"] == ROSTER_SHA
    assert gt["image_ids"] == [r["image_id"] for r in roster["initial_images"] + roster["reserve_images"]]
    labels = defaultdict(list)
    for row in gt["annotations"]:
        assert row["image_id"] in gt["image_ids"] and row["class_id"] in TERMS
        labels[row["image_id"], row["class_id"]].append(row)
    truth = match(labels, selected, boxes)

    rows = []
    for key, candidate in sorted(reviewed.items()):
        image_id, cls = candidate["image_id"], candidate["class_id"]
        verdict = probes[image_id, cls]["original"]
        fp_type = None
        if truth[key] == "FP":
            same_class = [r["box"] for r in labels[image_id, cls] if not r["ignore"]]
            overlap = max((iou(boxes[key], box) for box in same_class), default=0)
            if not same_class:
                fp_type = "no_same_class_gt"
            elif 0 < overlap < .50:
                fp_type = "partial_overlap_below_050"
            else:
                fp_type = "other"
        rows.append({"candidate_id": list(key), "image_id": image_id, "class_id": cls,
                     "run": candidate["run"], "cell": candidate["cell"], "truth": truth[key],
                     "score": selected_by_id[key]["score"], "fp_type": fp_type,
                     "verdict": verdict, "vlm_action": verdict == "absent"})

    assert Counter((r["class_id"], r["truth"]) for r in rows) == {
        (0, "TP"): 216, (0, "FP"): 20, (3, "TP"): 119, (3, "FP"): 4,
    }, "HISTORICAL_GT_COUNTS_DIFFER"
    assert Counter(r["fp_type"] for r in rows if r["truth"] == "FP") == {
        "no_same_class_gt": 17, "partial_overlap_below_050": 7,
    }, "HISTORICAL_FP_TAXONOMY_DIFFERS"
    assign_teacher_control(rows)
    results = {}
    for scope in ("pooled", 0, 3):
        subset = [r for r in rows if scope == "pooled" or r["class_id"] == scope]
        vlm = action_summary(subset, "vlm_action")
        teacher = action_summary(subset, "teacher_action")
        visual = visual_summary(probes, labels, scope)
        results[str(scope)] = {"vlm": vlm, "teacher": teacher, "visual": visual,
                               "original_verdicts_by_candidate": dict(Counter(r["verdict"] for r in subset))}
        print(f"DEV_V07_SCORE={scope} FP_ACTED={vlm['FP']['acted']}/{vlm['FP']['total']} "
              f"TP_ACTED={vlm['TP']['acted']}/{vlm['TP']['total']} "
              f"TEACHER_FP={teacher['FP']['acted']} TEACHER_TP={teacher['TP']['acted']} "
              f"VISUAL_GAP_PP={visual['gap_pp_off_minus_target']}", flush=True)

    fp_types = {}
    for name in ("no_same_class_gt", "partial_overlap_below_050"):
        subset = [r for r in rows if r["fp_type"] == name]
        acted = [r for r in subset if r["vlm_action"]]
        fp_types[name] = {"total": len(subset), "acted": len(acted),
                          "unique_images": len({r["image_id"] for r in subset}),
                          "acted_unique_images": len({r["image_id"] for r in acted})}
        print(f"DEV_V07_FP_TYPE={name} ACTED={len(acted)}/{len(subset)}", flush=True)

    checks = {"fp_acted_at_least_8_of_24": results["pooled"]["vlm"]["FP"]["acted"] >= 8}
    for cls in TERMS:
        tp = results[str(cls)]["vlm"]["TP"]
        checks[f"tp_harm_max_10_pct_class_{cls}"] = 10 * tp["acted"] <= tp["total"]
    decision = "REVIEW_FOR_CONFIRMATION" if all(checks.values()) else "HOLD"
    coverage = len({(r["run"], r["candidate_id"][1]) for r in rows if r["vlm_action"]})
    report = {"schema": "b3-v0.7-dev-score/1", "role": "VAL_DEV", "decision": decision,
              "reparse_sha256": REPARSE_SHA, "phase_a_sha256": PHASE_SHA, "plan_sha256": PLAN_SHA,
              "gt_sha256": GT_SHA, "matching_iou": .50, "checks": checks,
              "acted_logical_batches": coverage, "logical_batches": 540,
              "score_control": "lowest_teacher_score_equal_actions_within_snapshot_and_class",
              "results": results, "fp_types": fp_types, "rows": rows}
    path, sha = publish_report(report)
    print(f"DEV_V07_PHASE_B=PASS DECISION={decision} CHECKS={checks} "
          f"SHA256={sha} GENERATIONS=0 PATH={path}", flush=True)


if __name__ == "__main__":
    main()
