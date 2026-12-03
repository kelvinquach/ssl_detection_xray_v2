"""Calibrate one shared threshold per class using the frozen VAL_DEV evidence."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite, nextafter, inf
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path("/workspace/ssod/staging/b3_ssl_vlm")
EXPERIMENT = ROOT / "dev_h_exact_box"
OUTPUT = EXPERIMENT / "restricted_labels_v1"
PLAN_SHA = "b04cc9fbcff3bd9f19e56e59d8588d1570d09a229d69fe441cb7c9db4cb83870"
PHASE_SHA = "90a33606706dc9f3fb7840019c319ce82d68aa274cb9cf4eb1a92ae4c72abf07"
TRUTH_SHA = "d0aacbd309b62a13ef13e415ac8440dae0266b43949b8518df222a1ade0575c4"
FRONTIER_SHA = "4d577524cac4f65048487d59bc2cd575eda1ea3d13e13d8b755d44c3e73459f8"
CAPS = {0: 21, 3: 11}
TOTALS = {(0, "FP"): 20, (0, "TP"): 216, (3, "FP"): 4, (3, "TP"): 119}


def locked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA256_MISMATCH: {path}")
    data = json.loads(raw)
    assert data["role"] == "VAL_DEV", path
    return data


def collect_rows(plan, phase, prior):
    assert phase["request_manifest_sha256"] == PLAN_SHA and not phase["validation_labels_read"]
    responses = {r["request_sha256"]: r for r in phase["records"]}
    truth = {tuple(r["candidate_id"]): r for r in prior["rows"]}
    pairs = plan["candidate_pairs"]
    assert len(responses) == len(phase["records"]) == 718 and set(responses) == set(plan["requests"])
    assert len(truth) == len(prior["rows"]) == len(pairs) == 359
    assert set(truth) == {tuple(p["candidate_id"]) for p in pairs}
    assert Counter((r["class_id"], r["truth"]) for r in truth.values()) == TOTALS
    rows = []
    for pair in pairs:
        row = truth[tuple(pair["candidate_id"])]
        assert all(row[k] == pair[k] for k in ("image_id", "run", "class_id", "cell"))
        request = responses[pair["requests"]["unmarked"]]
        assert request["condition"] == "unmarked" and request["status"] == "valid"
        logits = request["label_logits"]
        assert set(logits) == {"REJECT", "SUPPORT", "UNCERTAIN"}
        assert all(isfinite(v) for v in logits.values())
        assert isfinite(row["score"]) and row["score"] > .50
        rows.append({**row, "margin": logits["REJECT"] - max(logits["SUPPORT"], logits["UNCERTAIN"])})
    return rows


def class_grid(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["run"]].append(row)
    teacher = {
        run: sorted(group, key=lambda row: (row["score"], tuple(row["candidate_id"])))
        for run, group in sorted(groups.items())
    }
    values = sorted({row["margin"] for row in rows})
    # With strict > this includes both the no-action and the all-action endpoints.
    cutoffs = [nextafter(values[0], -inf), *values]
    points = []
    for threshold in cutoffs:
        h_fp = h_tp = teacher_fp = 0
        actions_by_run = {}
        for run, ranked in teacher.items():
            selected = [row for row in ranked if row["margin"] > threshold]
            count = len(selected)
            actions_by_run[run] = count
            h_fp += sum(row["truth"] == "FP" for row in selected)
            h_tp += sum(row["truth"] == "TP" for row in selected)
            teacher_fp += sum(row["truth"] == "FP" for row in ranked[:count])
        points.append({"threshold": threshold, "h_fp": h_fp, "h_tp": h_tp,
                       "teacher_fp": teacher_fp, "teacher_tp": h_fp + h_tp - teacher_fp,
                       "actions_by_run": actions_by_run})
    return points


def evaluate_pair(c0, c3):
    h_fp = c0["h_fp"] + c3["h_fp"]
    teacher_fp = c0["teacher_fp"] + c3["teacher_fp"]
    return {"class_0": c0, "class_3": c3, "h_fp": h_fp, "teacher_fp": teacher_fp,
            "h_tp": c0["h_tp"] + c3["h_tp"], "teacher_tp": c0["teacher_tp"] + c3["teacher_tp"],
            "delta_fp": h_fp - teacher_fp}


def choose(grids):
    bounded = {cls: [point for point in grid if point["h_tp"] <= CAPS[cls]]
               for cls, grid in grids.items()}
    points = [evaluate_pair(c0, c3) for c0 in bounded[0] for c3 in bounded[3]]
    eligible = [p for p in points if p["h_fp"] >= 8 and p["delta_fp"] > 0]
    # Maximize extra FP found, then minimize harmed TP, then maximize total FP.
    best = max(eligible or points, key=lambda p: (
        p["delta_fp"] if eligible else p["h_fp"],
        -p["h_tp"], p["h_fp"] if eligible else p["delta_fp"],
        p["class_0"]["threshold"], p["class_3"]["threshold"],
    ))
    return bounded, points, eligible, best


def publish(report):
    path = OUTPUT / "calibrate_h_unmarked_class_thresholds.json"
    raw = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with NamedTemporaryFile(dir=OUTPUT) as temporary:
        temporary.write(raw)
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            assert path.read_bytes() == raw, "CALIBRATION_OUTPUT_DIFFERS"
    return path, sha256(raw).hexdigest()


def main():
    plan = locked(EXPERIMENT / "request_manifest.json", PLAN_SHA)
    phase = locked(OUTPUT / "phase_a_frozen_responses.json", PHASE_SHA)
    prior = locked(ROOT / "dev_v0_7_image_level/phase_b_v07_image_level_score.json", TRUTH_SHA)
    frontier = locked(OUTPUT / "audit_h_unmarked_margin_frontier.json", FRONTIER_SHA)
    assert (frontier["plan_sha256"], frontier["phase_sha256"], frontier["truth_sha256"]) == (
        PLAN_SHA, PHASE_SHA, TRUTH_SHA)
    rows = collect_rows(plan, phase, prior)
    grids = {cls: class_grid([row for row in rows if row["class_id"] == cls]) for cls in CAPS}
    bounded, points, eligible, best = choose(grids)
    checks = {"fp_min_8": best["h_fp"] >= 8,
              "tp_class_0_max_21": best["class_0"]["h_tp"] <= CAPS[0],
              "tp_class_3_max_11": best["class_3"]["h_tp"] <= CAPS[3],
              "more_fp_than_matched_teacher": best["delta_fp"] > 0}
    assert all(checks.values()) == bool(eligible)
    decision = "REVIEW_FOR_CONFIRMATION" if eligible else "HOLD"
    report = {"schema": "b3-h-unmarked-dev-class-threshold-calibration/1", "role": "VAL_DEV",
              "plan_sha256": PLAN_SHA, "phase_sha256": PHASE_SHA, "truth_sha256": TRUTH_SHA,
              "frontier_sha256": FRONTIER_SHA, "tp_caps": CAPS, "new_vlm_calls": 0,
              "rule": "unmarked_reject_minus_max_support_uncertain_strictly_above_class_threshold",
              "positive_roi_cls_weight": .5,
              "teacher": "lowest_score_same_action_count_per_run_class_candidate_id_tiebreak",
              "selection": "maximize_delta_fp_then_minimize_h_tp_then_maximize_h_fp",
              "class_grids": grids, "cap_eligible_pair_count": len(points),
              "passing_pair_count": len(eligible), "best": best, "checks": checks, "decision": decision}
    path, digest = publish(report)
    for cls in CAPS:
        point = best[f"class_{cls}"]
        print(f"DEV_H_THRESHOLD_CLASS={cls} THRESHOLD={point['threshold']!r} "
              f"H_FP={point['h_fp']}/{TOTALS[cls, 'FP']} H_TP={point['h_tp']}/{TOTALS[cls, 'TP']} "
              f"TEACHER_FP={point['teacher_fp']} TEACHER_TP={point['teacher_tp']} "
              f"MAX_H_FP_UNDER_CAP={max(p['h_fp'] for p in bounded[cls])}", flush=True)
    print(f"DEV_H_THRESHOLD_POOLED H_FP={best['h_fp']}/24 H_TP={best['h_tp']}/335 "
          f"TEACHER_FP={best['teacher_fp']}/24 TEACHER_TP={best['teacher_tp']}/335 "
          f"DELTA_FP={best['delta_fp']}", flush=True)
    print(f"DEV_H_THRESHOLD_AUDIT=PASS DECISION={decision} PASSING_PAIRS={len(eligible)} "
          f"CHECKS={checks} GENERATIONS=0 SHA256={digest} PATH={path}", flush=True)


if __name__ == "__main__":
    main()
