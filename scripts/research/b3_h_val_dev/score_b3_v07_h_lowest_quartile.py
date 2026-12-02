"""Score one approved H intervention from the frozen v0.7 DEV report."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path("/workspace/ssod/staging/b3_ssl_vlm/dev_v0_7_image_level")
SOURCE_SHA = "d0aacbd309b62a13ef13e415ac8440dae0266b43949b8518df222a1ade0575c4"
EXPECTED = {(0, "TP"): 216, (0, "FP"): 20, (3, "TP"): 119, (3, "FP"): 4}


def evaluate(rows):
    """Pick by score and verdict. Only use GT to evaluate the resulting decisions."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["run"], row["class_id"]].append(row)

    decisions = []
    group_sizes = []
    for (run, class_id), group in sorted(groups.items()):
        ranked = sorted(group, key=lambda row: (row["score"], tuple(row["candidate_id"])))
        cutoff = len(ranked) // 4
        actions = sum(row["verdict"] == "absent" for row in ranked[:cutoff])
        group_sizes.append({"run": run, "class_id": class_id, "reviewed": len(group),
                            "eligible": cutoff, "actions_per_arm": actions})
        for index, row in enumerate(ranked):
            decisions.append({**row, "quartile_eligible": index < cutoff,
                              "quartile_vlm_action": index < cutoff and row["verdict"] == "absent",
                              "matched_teacher_action": index < actions})
    return decisions, group_sizes


def measure(rows, flag):
    acted = [row for row in rows if row[flag]]
    return {
        "actions": len(acted),
        "fp": sum(row["truth"] == "FP" for row in acted),
        "tp": sum(row["truth"] == "TP" for row in acted),
        "images": len({row["image_id"] for row in acted}),
    }


def main():
    source = (ROOT / "phase_b_v07_image_level_score.json").read_bytes()
    assert sha256(source).hexdigest() == SOURCE_SHA, "SOURCE_SHA256_MISMATCH"
    prior = json.loads(source)
    assert prior["schema"] == "b3-v0.7-dev-score/1" and prior["role"] == "VAL_DEV"
    rows = prior["rows"]
    assert len(rows) == len({tuple(row["candidate_id"]) for row in rows}) == 359
    assert Counter((r["class_id"], r["truth"]) for r in rows) == EXPECTED
    assert all(isfinite(r["score"]) and r["verdict"] in {"present", "absent", "uncertain"}
               and r["vlm_action"] == (r["verdict"] == "absent") for r in rows)
    decisions, groups = evaluate(rows)
    results = {}
    for scope in ("pooled", 0, 3):
        subset = [r for r in decisions if scope == "pooled" or r["class_id"] == scope]
        exposure = measure(subset, "quartile_eligible")
        vlm = measure(subset, "quartile_vlm_action")
        control = measure(subset, "matched_teacher_action")
        assert vlm["actions"] == control["actions"]
        total = Counter(r["truth"] for r in subset)
        results[str(scope)] = {"total": dict(total), "quartile": exposure,
                               "vlm": vlm, "teacher": control}
        print(f"DEV_H_QUARTILE={scope} ELIGIBLE={exposure['actions']} FP_IN_POOL={exposure['fp']} "
              f"FP_ACTED={vlm['fp']}/{total['FP']} TP_ACTED={vlm['tp']}/{total['TP']} "
              f"TEACHER_FP={control['fp']} TEACHER_TP={control['tp']}", flush=True)
    checks = {
        "fp_acted_at_least_8_of_24": results["pooled"]["vlm"]["fp"] >= 8,
        "tp_harm_max_10_pct_class_0": 10 * results["0"]["vlm"]["tp"] <= EXPECTED[0, "TP"],
        "tp_harm_max_10_pct_class_3": 10 * results["3"]["vlm"]["tp"] <= EXPECTED[3, "TP"],
    }
    incremental = results["pooled"]["vlm"]["fp"] > results["pooled"]["teacher"]["fp"]
    decision = "REVIEW_FOR_CONFIRMATION" if all(checks.values()) and incremental else "HOLD"
    report = {
        "schema": "b3-v0.7-h-lowest-quartile-dev-score/1", "role": "VAL_DEV",
        "parent_score_sha256": SOURCE_SHA, "new_vlm_calls": 0, "decision": decision,
        "selection": "absent_intersect_lowest_floor_n_div_4_by_score_within_run_and_class",
        "score_tie_break": "candidate_id_ascending", "positive_roi_cls_weight": 0.50,
        "control": "lowest_teacher_score_at_same_action_count_within_run_and_class",
        "numeric_checks": checks, "more_fp_than_matched_teacher": incremental,
        "groups": groups, "results": results, "rows": decisions,
    }
    output = ROOT / "phase_b_v07_h_lowest_quartile_score.json"
    payload = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with NamedTemporaryFile(dir=ROOT) as temp:
        temp.write(payload)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, output)
        except FileExistsError:
            assert output.read_bytes() == payload, "FROZEN_SCORE_DIFFERS"
    print(f"DEV_H_QUARTILE_RESULT=PASS DECISION={decision} CHECKS={checks} "
          f"MORE_FP_THAN_TEACHER={incremental} GENERATIONS=0 "
          f"SHA256={sha256(payload).hexdigest()} PATH={output}", flush=True)


if __name__ == "__main__":
    main()
