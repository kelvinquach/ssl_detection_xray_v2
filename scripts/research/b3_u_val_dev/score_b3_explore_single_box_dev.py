"""Score exploratory single-box VAL_DEV logits against matched Teacher controls."""

from collections import Counter, defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean

PLAN_SHA = "452d5aeca24809a4c125988013a446349e1fb0fdf315e179d45ecacf448687fc"
LOGITS_SHA = "360d42a408434592fb8b3a46610f80bb3d3f7717c2e67ca80fe452879427edb3"
HELPERS = {
    "score_b3_explore_dev.py": "ba95921e98f2bc0d34afbe92826688eef0bd9a0b52d28370d120c51c37dec44f",
    "score_b3_u_addition_oracle.py": "24b9314fde1ac6b500f9f011054ce58ef4063aeae204c9e9b9bcb53c3a09d5fa",
}
LABELS = {"support", "reject", "uncertain"}
CONDITIONS = {"original", "target_occluded", "off_target_occluded"}
H_REMOVALS_PER_CELL = 2
ARMS = ("B2", "U_VLM", "U_TEACHER", "H_VLM", "H_TEACHER", "UH_VLM", "UH_TEACHER")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def margin(logits):
    require(set(logits) == LABELS and all(isfinite(v) for v in logits.values()), "INVALID_LABEL_LOGITS")
    return logits["support"] - max(logits["reject"], logits["uncertain"])


def u_index(scores):
    if scores[0] == scores[1]:
        return None
    return 0 if scores[0] > scores[1] else 1


def bottom_h(items, score_field):
    return {item["batch_key"] for item in sorted(
        items, key=lambda item: (item[score_field], item["batch_key"])
    )[:H_REMOVALS_PER_CELL]}


def sample_margins(candidate, logits):
    refs = candidate["requests"]
    require(set(refs) == CONDITIONS, "MISSING_CONTROL_REF")
    return {condition: margin(logits[ref]["logits"]) for condition, ref in refs.items()}


def summarize_visual(effects):
    return {arm: {"boxes": len(values), "off_minus_target_mean": mean(values),
                  "positive": sum(value > 0 for value in values),
                  "zero": sum(value == 0 for value in values),
                  "negative": sum(value < 0 for value in values)}
            for arm, values in sorted(effects.items())}


def main():
    here = Path(__file__).resolve().parent
    for name, digest in HELPERS.items():
        require(sha256((here / name).read_bytes()).hexdigest() == digest, f"HELPER_SHA_MISMATCH {name}")

    from score_b3_explore_dev import GT_SHA, ORACLE_SHA, PANEL_SHA, WORK, describe, key
    from score_b3_u_addition_oracle import CLASSES, ROOT, ROSTER_SHA, VAL_SHA, locked, publish, rank

    plan = locked(WORK / "single_box_logit_request_plan.json", PLAN_SHA)
    phase = locked(WORK / "single_box_logit_v1/phase_a_frozen_logits.json", LOGITS_SHA)
    panel = locked(WORK / "panel.json", PANEL_SHA)
    oracle = locked(ROOT / "oracle_candidate_plan.json", ORACLE_SHA)
    require(all(obj["role"] == "VAL_DEV" for obj in (plan, phase, panel, oracle))
            and all(obj["gt_read"] is False and obj["final_test_firewall"] == "CLOSED"
                    for obj in (plan, phase, panel))
            # The logit report binds the request plan, which binds the panel.
            and phase["plan_sha256"] == PLAN_SHA and plan["panel_sha256"] == PANEL_SHA
            and panel["source_sha256"] == ORACLE_SHA
            and panel["roster_sha256"] == oracle["roster_sha256"] == plan["roster_sha256"] == ROSTER_SHA
            and panel["b2_all_off_parent_sha256"] == oracle["all_off_parent_sha256"]
            and phase["prior_attempts"] == 836 and phase["total_attempts"] == 324,
            "ARTIFACT_BINDING_MISMATCH")
    logits = {row["request_sha256"]: row for row in phase["records"]}
    require(len(logits) == len(phase["records"]) == len(plan["requests"]) == 324
            and set(logits) == set(plan["requests"])
            and all(row["status"] == "valid" and row["plan_sha256"] == PLAN_SHA for row in logits.values()),
            "LOGIT_POPULATION_MISMATCH")
    original = {key(row): row for row in oracle["batches"] if row["decision_scope"] == "main"}
    eligible = {key(row): row for row in panel["panel"]}
    cells, effects = defaultdict(list), defaultdict(list)
    seen = set()
    for row in plan["records"]:
        batch_key = key(row)
        require(batch_key not in seen and batch_key in eligible and batch_key in original, "BATCH_SCOPE_MISMATCH")
        seen.add(batch_key)
        batch = eligible[batch_key]
        pair, h = batch["u_pair_teacher_order"], batch["h_target"]
        base = original[batch_key]
        require(len(pair) == 2 and pair == sorted(pair, key=rank)
                and len({item["class_id"] for item in pair}) == 1
                and all(item in base["eligible"] for item in pair)
                and h in base["b2_selected"] and h["b2_branch"] == "H", "CANDIDATE_BINDING_MISMATCH")
        candidates = row["candidates"]
        require([item["arm"] for item in candidates] == ["U", "U", "H"]
                and [item["candidate_id"] for item in candidates] == [item["candidate_id"] for item in pair + [h]],
                "REQUEST_CANDIDATE_MISMATCH")
        margins = [sample_margins(item, logits) for item in candidates]
        for item, values in zip(candidates, margins):
            effects[item["arm"]].append(values["off_target_occluded"] - values["target_occluded"])
        cells[row["cell"]].append({"batch_key": batch_key, "pair": pair, "h": h,
                                   "u_choice": u_index([value["original"] for value in margins[:2]]),
                                   "h_vlm": margins[2]["original"], "h_teacher": h["score"]})
    require(len(seen) == len(plan["records"]) == 36 and len(cells) == 6
            and all(len(items) == 6 for items in cells.values()), "SAMPLE_SIZE_MISMATCH")
    h_actions = {field: set().union(*(bottom_h(items, field) for items in cells.values()))
                 for field in ("h_vlm", "h_teacher")}

    # All treatment choices are determined above, before opening ground truth.
    truth = locked(ROOT / "dev180_gt_14_classes.json", GT_SHA)
    require(truth["role"] == "VAL_DEV" and truth["roster_sha256"] == ROSTER_SHA
            and truth["validation_sha256"] == VAL_SHA and truth["classes"] == list(CLASSES),
            "GT_AUTHORITY_MISMATCH")
    gt = defaultdict(list)
    for ann in truth["annotations"]:
        gt[ann["image_id"], ann["class_id"]].append(ann)
    negatives = set(truth["image_ids"]) - {image for image, _ in gt}
    require(len(negatives) == 22, "NO_FINDING_MISMATCH")

    totals = {arm: Counter() for arm in ARMS}
    actions = Counter()
    cell_deltas = {}
    for cell, items in sorted(cells.items()):
        sub = {arm: Counter() for arm in ARMS}
        for item in items:
            batch_key = item["batch_key"]
            base = original[batch_key]["b2_selected"]
            h = item["h"]
            pair = item["pair"]
            index = item["u_choice"]
            u_vlm, u_teacher = (None, None) if index is None else (pair[index], pair[0])
            h_vlm = [box for box in base if box != h] if batch_key in h_actions["h_vlm"] else base
            h_teacher = [box for box in base if box != h] if batch_key in h_actions["h_teacher"] else base
            actions["U_adds_per_arm"] += index is not None
            actions["U_different_candidate"] += index == 1
            actions["H_vlm_removes"] += batch_key in h_actions["h_vlm"]
            actions["H_teacher_removes"] += batch_key in h_actions["h_teacher"]
            actions["H_same_removed_candidate"] += all(batch_key in keys for keys in h_actions.values())
            inputs = ((base, None), (base, u_vlm), (base, u_teacher),
                      (h_vlm, None), (h_teacher, None), (h_vlm, u_vlm), (h_teacher, u_teacher))
            for arm, (selected, extra) in zip(ARMS, inputs):
                counts = describe(selected, extra, gt, negatives)
                totals[arm].update(counts)
                sub[arm].update(counts)
        cell_deltas[cell] = {arm: {metric: sub[arm][metric] - sub["B2"][metric] for metric in sub["B2"]}
                             for arm in ARMS[1:]}

    deltas = {arm: {metric: totals[arm][metric] - totals["B2"][metric] for metric in totals["B2"]}
              for arm in ARMS[1:]}
    matched = {arm: {metric: totals[arm][metric] - totals[control][metric] for metric in totals["B2"]}
               for arm, control in (("U_VLM", "U_TEACHER"), ("H_VLM", "H_TEACHER"), ("UH_VLM", "UH_TEACHER"))}
    visual = summarize_visual(effects)
    report = {"schema": "b3-single-box-explore-dev-score/1", "role": "VAL_DEV",
              "decision_scope": "DIAGNOSTIC_ONLY", "decision": "HOLD",
              "request_plan_sha256": PLAN_SHA, "logits_sha256": LOGITS_SHA, "gt_sha256": GT_SHA,
              "score": "original_support_minus_max_reject_uncertain",
              "h_removals_per_cell_per_arm": H_REMOVALS_PER_CELL, "batches": len(seen),
              "actions": dict(actions), "totals": totals, "delta_vs_b2": deltas,
              "delta_vs_matched_teacher": matched, "cell_delta_vs_b2": cell_deltas, "visual": visual,
              "gt_read": True, "new_vlm_calls": 0, "final_test_firewall": "CLOSED"}
    path = WORK / "single_box_logit_v1/phase_b_diagnostic_report.json"
    checksum = publish(path, report)
    print(f"B3_SINGLE_BOX_SCORE_ACTIONS={dict(actions)}")
    print(f"B3_SINGLE_BOX_SCORE_VS_B2={deltas}")
    print(f"B3_SINGLE_BOX_SCORE_VS_TEACHER={matched}")
    print(f"B3_SINGLE_BOX_SCORE_VISUAL={visual}")
    print(f"B3_SINGLE_BOX_PHASE_B=PASS DECISION=HOLD SHA256={checksum} "
          f"NEW_VLM_CALLS=0 FINAL_TEST=CLOSED PATH={path}")


if __name__ == "__main__":
    main()
