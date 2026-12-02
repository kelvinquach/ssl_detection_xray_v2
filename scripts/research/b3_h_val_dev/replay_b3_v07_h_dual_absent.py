"""Run the approved full-panel H replay using only frozen VAL_DEV evidence."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
ROOT = STAGE / "dev_v0_7_image_level"
PLAN_SHA = "003ac8a188bf5d1baaaafd570623f0feeb0c790094fa49248f77d21f19fe7013"
RESPONSES_SHA = "af4f8d9208a1214ec9f90ef8b84c81d9ffd576247508ad12dd4898ea5c6fc881"
SOURCE_SHA = "d0aacbd309b62a13ef13e415ac8440dae0266b43949b8518df222a1ade0575c4"
PLACEMENT_SHA = "0ab477f426a446be94f0de37ee37244c85ff0249e0e10ad4dde9a9e6f743d8e6"
CLASSES = {0: "aortic_enlargement", 3: "cardiomegaly"}
EXPECTED = {(0, "TP"): 216, (0, "FP"): 20, (3, "TP"): 119, (3, "FP"): 4}


def locked(path, expected):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == expected, f"SHA256_MISMATCH: {path}"
    result = json.loads(raw)
    assert result["role"] == "VAL_DEV", f"ROLE_MISMATCH: {path}"
    return result


def overlaps(first, second):
    return (max(first[0], second[0]) < min(first[2], second[2])
            and max(first[1], second[1]) < min(first[3], second[3]))


def bind_probes(plan, responses, placement):
    probes = {}
    for probe in plan["visual_probes"]:
        image_id, cls = group = (probe["image_id"], probe["class_id"])
        assert group not in probes
        original = probe["requests"]["original"]
        off = probe["requests"]["off_target_occluded"]
        rep = tuple(probe["representative_candidate_id"])
        candidate = placement[rep]
        mask = plan["requests"][off]["mask_xyxy"]
        assert (candidate["image_id"], candidate["class_id"]) == group
        assert plan["requests"][original]["image_id"] == plan["requests"][off]["image_id"] == image_id
        assert plan["requests"][original]["mask_xyxy"] is None and mask == candidate["control_xyxy"]
        assert not overlaps(mask, candidate["target_xyxy"])
        label = CLASSES[cls]
        pair = (responses[original]["verdict"][label], responses[off]["verdict"][label])
        assert set(pair) <= {"present", "absent", "uncertain"}
        probes[group] = (pair, mask, rep, original, off)
    return probes


def replay(source, probes, placement):
    groups = defaultdict(list)
    for candidate in source:
        key = tuple(candidate["candidate_id"])
        pair, mask, representative, original, off = probes[candidate["image_id"], candidate["class_id"]]
        assert candidate["verdict"] == pair[0] and isfinite(candidate["score"])
        action = pair == ("absent", "absent")
        row = {**candidate, "off_target_verdict": pair[1],
               "dual_absent_action": action, "positive_roi_cls_weight": 0.5 if action else 1.0,
               "representative_candidate_id": representative, "original_request_sha256": original,
               "off_target_request_sha256": off,
               "mask_overlaps_candidate_target": overlaps(mask, placement[key]["target_xyxy"])}
        groups[row["run"], row["class_id"]].append(row)

    output = []
    for _, group in sorted(groups.items()):
        count = sum(row["dual_absent_action"] for row in group)
        ranked = sorted(group, key=lambda row: (row["score"], tuple(row["candidate_id"])))
        for order, row in enumerate(ranked):
            row["matched_teacher_action"] = order < count
            output.append(row)
    return output


def acted_counts(rows, key):
    return {label: sum(row[key] and row["truth"] == label for row in rows) for label in ("FP", "TP")}


def main():
    plan = locked(ROOT / "request_manifest.json", PLAN_SHA)
    reparsed = locked(ROOT / "phase_a_format_reparse_v1.json", RESPONSES_SHA)
    prior = locked(ROOT / "phase_b_v07_image_level_score.json", SOURCE_SHA)
    raw_placements = locked(STAGE / "dev180_v04_occlusion_plan.json", PLACEMENT_SHA)
    assert prior["plan_sha256"] == reparsed["plan_sha256"] == PLAN_SHA
    assert prior["reparse_sha256"] == RESPONSES_SHA and plan["occlusion_plan_sha256"] == PLACEMENT_SHA
    assert len(reparsed["records"]) == 306 and set(reparsed["records"]) == set(plan["requests"])
    placement = {tuple(row["id"]): row for row in raw_placements["rows"]}
    source = prior["rows"]
    assert len({tuple(row["candidate_id"]) for row in source}) == len(source) == len(placement) == 359
    assert {tuple(row["candidate_id"]) for row in source} == set(placement)
    assert Counter((row["class_id"], row["truth"]) for row in source) == EXPECTED
    probes = bind_probes(plan, reparsed["records"], placement)
    assert len(probes) == 111

    rows = replay(source, probes, placement)
    metrics = {}
    for scope in ("pooled", 0, 3):
        subset = [row for row in rows if scope == "pooled" or row["class_id"] == scope]
        total = dict(Counter(row["truth"] for row in subset))
        h = acted_counts(subset, "dual_absent_action")
        teacher = acted_counts(subset, "matched_teacher_action")
        assert sum(h.values()) == sum(teacher.values())
        metrics[str(scope)] = {"total": total, "h": h, "teacher": teacher}
        print(f"DEV_H_DUAL={scope} H_FP={h['FP']}/{total['FP']} H_TP={h['TP']}/{total['TP']} "
              f"TEACHER_FP={teacher['FP']}/{total['FP']} TEACHER_TP={teacher['TP']}/{total['TP']}",
              flush=True)
    checks = {
        "fp_acted_at_least_8_of_24": metrics["pooled"]["h"]["FP"] >= 8,
        "tp_harm_max_10_pct_class_0": 10 * metrics["0"]["h"]["TP"] <= EXPECTED[0, "TP"],
        "tp_harm_max_10_pct_class_3": 10 * metrics["3"]["h"]["TP"] <= EXPECTED[3, "TP"],
        "more_fp_than_matched_teacher": metrics["pooled"]["h"]["FP"] > metrics["pooled"]["teacher"]["FP"],
    }
    overlap = sum(row["mask_overlaps_candidate_target"] for row in rows)
    overlap_acted = sum(row["mask_overlaps_candidate_target"] and row["dual_absent_action"] for row in rows)
    print(f"DEV_H_DUAL_MASK_AUDIT=REPRESENTATIVE_IMAGE_CLASS PAIRS=111 "
          f"OVERLAP_BOXES={overlap}/359 OVERLAP_ACTED={overlap_acted}", flush=True)

    decision = "REVIEW_FOR_CONFIRMATION" if all(checks.values()) else "HOLD"
    report = {
        "schema": "b3-v0.7-h-dual-absent-dev-replay/1", "role": "VAL_DEV",
        "plan_sha256": PLAN_SHA, "reparse_sha256": RESPONSES_SHA, "parent_score_sha256": SOURCE_SHA,
        "placement_sha256": PLACEMENT_SHA, "new_vlm_calls": 0,
        "rule": "original_and_representative_off_target_both_absent",
        "teacher_control": "lowest_score_candidate_id_tiebreak_same_actions_per_run_and_class",
        "checks": checks, "decision": decision, "metrics": metrics,
        "mask_overlap_boxes": overlap, "mask_overlap_acted": overlap_acted, "rows": rows,
    }
    payload = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    output = ROOT / "phase_b_v07_h_dual_absent_score.json"
    with NamedTemporaryFile(dir=ROOT) as temp:
        temp.write(payload)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, output)
        except FileExistsError:
            assert output.read_bytes() == payload, "FROZEN_SCORE_DIFFERS"
    print(f"DEV_H_DUAL_RESULT=PASS DECISION={decision} CHECKS={checks} GENERATIONS=0 "
          f"SHA256={sha256(payload).hexdigest()} PATH={output}", flush=True)


if __name__ == "__main__":
    main()
