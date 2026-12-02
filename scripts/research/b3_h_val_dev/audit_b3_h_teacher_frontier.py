"""Build the score-only Teacher FP–TP frontier from the frozen v0.7 DEV panel."""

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
TP_CAP = {0: 21, 3: 11}


def score_prefix(group):
    ranked = sorted(group, key=lambda row: (row["score"], tuple(row["candidate_id"])))
    counts = [0]
    for row in ranked:
        counts.append(counts[-1] + (row["truth"] == "FP"))
    return counts


def class_frontier(prefixes):
    # states[k] gives maximal FP at k actions and a witness of prefix lengths.
    states = {0: (0, ())}
    for prefix in prefixes.values():
        next_states = {}
        for previous_k, (previous_fp, lengths) in states.items():
            for k, fp in enumerate(prefix):
                n = previous_k + k
                candidate = (previous_fp + fp, lengths + (k,))
                previous = next_states.get(n)
                if previous is None or (-candidate[0], candidate[1]) < (-previous[0], previous[1]):
                    next_states[n] = candidate
        states = next_states
    return {
        n: {"actions": n, "fp": fp, "tp": n - fp,
            "actions_by_run": dict(zip(prefixes, lengths, strict=True))}
        for n, (fp, lengths) in sorted(states.items())
    }


def pooled_frontier(first, second, caps=None):
    merged = {}
    for class0 in first.values():
        for class3 in second.values():
            if caps and (class0["tp"] > caps[0] or class3["tp"] > caps[3]):
                continue
            n = class0["actions"] + class3["actions"]
            fp = class0["fp"] + class3["fp"]
            point = {"actions": n, "fp": fp, "tp": n - fp,
                     "class0_actions": class0["actions"], "class3_actions": class3["actions"],
                     "class0_tp": class0["tp"], "class3_tp": class3["tp"]}
            previous = merged.get(n)
            if previous is None or (-fp, point["class0_actions"]) < (
                    -previous["fp"], previous["class0_actions"]):
                merged[n] = point
    return dict(sorted(merged.items()))


def best_under_cap(frontier, cap=None):
    eligible = [point for point in frontier.values() if cap is None or point["tp"] <= cap]
    return min(eligible, key=lambda point: (-point["fp"], point["tp"], point["actions"]))


def main():
    source = (ROOT / "phase_b_v07_image_level_score.json").read_bytes()
    assert sha256(source).hexdigest() == SOURCE_SHA, "SOURCE_SHA256_MISMATCH"
    prior = json.loads(source)
    assert prior["role"] == "VAL_DEV" and prior["schema"] == "b3-v0.7-dev-score/1"
    rows = prior["rows"]
    assert len(rows) == len({tuple(row["candidate_id"]) for row in rows}) == 359
    assert Counter((row["class_id"], row["truth"]) for row in rows) == EXPECTED
    assert all(isfinite(row["score"]) and row["score"] > .50 for row in rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["class_id"], row["run"]].append(row)
    assert len({row["run"] for row in rows}) == 12

    prefixes = {cls: {run: score_prefix(group) for (label, run), group in sorted(groups.items())
                      if label == cls} for cls in TP_CAP}
    frontiers = {cls: class_frontier(prefixes[cls]) for cls in TP_CAP}
    constrained = pooled_frontier(frontiers[0], frontiers[3], TP_CAP)
    unrestricted = pooled_frontier(frontiers[0], frontiers[3])
    best = {cls: best_under_cap(frontiers[cls], TP_CAP[cls]) for cls in TP_CAP}
    pooled = best_under_cap(constrained)
    assert pooled["fp"] == sum(point["fp"] for point in best.values())

    for cls, point in best.items():
        print(f"DEV_H_TEACHER_CLASS={cls} FP_MAX={point['fp']}/{EXPECTED[cls, 'FP']} "
              f"TP_ACTED={point['tp']}/{TP_CAP[cls]} ACTIONS={point['actions']} "
              f"RUN_GROUPS={len(prefixes[cls])}")
    print(f"DEV_H_TEACHER_POOLED FP_MAX={pooled['fp']}/24 ACTIONS={pooled['actions']} "
          f"TP_C0={pooled['class0_tp']}/21 TP_C3={pooled['class3_tp']}/11 "
          f"POINTS_ALL={len(unrestricted)} POINTS_UNDER_CAPS={len(constrained)}")
    report = {
        "schema": "b3-h-teacher-score-frontier/1", "role": "VAL_DEV",
        "source_sha256": SOURCE_SHA, "new_vlm_calls": 0, "tp_caps": TP_CAP,
        "interpretation": "descriptive_dev_oracle_over_score_prefix_lengths",
        "teacher_order": "score_ascending_then_candidate_id_ascending_within_run_and_class",
        "prefix_fp_by_action_count": prefixes, "class_frontiers": frontiers,
        "pooled_frontier": unrestricted, "pooled_frontier_under_caps": constrained,
        "best_class_under_cap": best, "best_pooled_under_caps": pooled,
    }
    output = ROOT / "audit_h_teacher_score_frontier.json"
    payload = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with NamedTemporaryFile(dir=ROOT) as temp:
        temp.write(payload)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, output)
        except FileExistsError:
            assert output.read_bytes() == payload, "FROZEN_AUDIT_DIFFERS"
    print(f"DEV_H_TEACHER_AUDIT=PASS BOXES=359 GENERATIONS=0 "
          f"SHA256={sha256(payload).hexdigest()} PATH={output}")


if __name__ == "__main__":
    main()
