"""Score the frozen exploratory U/H actions on VAL_DEV without calling a VLM."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from score_b3_u_addition_oracle import (
    CLASSES, ROOT, ROSTER_SHA, VAL_SHA, examine, locked, publish, rank, require,
)

WORK = ROOT.parent / "dev_uh_explore_v1"
ORACLE_SHA = "fe25801c5f9399afdba23f4e20b839ebe5f37543f205c86d47600056fdf87116"
PANEL_SHA = "fd92bf1ea2d5cae00b7fde1078cff222bf80fb38699c02eaae3380078e808dd5"
PLAN_SHA = "af81d45d1d28964af273b71745fdc2eeb3ec25468fc2a55bf8852f315a5938e2"
RECOVERY_SHA = "bc5087ebe642ed13a552b596c3b4e2dc4d66ec4fe58a390fe53d51988698d778"
GT_SHA = "62e1a8086f446c3a135407ee6ca86982f5ec3ae65880150d533b9e37371a70ec"
MATCHER_SHA = "24b9314fde1ac6b500f9f011054ce58ef4063aeae204c9e9b9bcb53c3a09d5fa"
FP = {"FP", "FP_DUPLICATE"}


def key(batch):
    return batch["cell"], batch["run_id"], batch["batch_ordinal"]


def choice(ref, records, slots, arm, request_plan):
    require(ref["slot_candidate_ids"] == slots, "CHOICE_SLOT_MISMATCH")
    request_id = ref["request_sha256"]
    row = records[request_id]
    require(row["arm"] == request_plan[request_id]["arm"] == arm, "RESPONSE_ARM_MISMATCH")
    if row["status"] == "invalid_schema":
        require(row["choice"] is None, "INVALID_RESPONSE_HAS_CHOICE")
        return None
    require(row["status"] == "valid" and row["choice"] in
            ({"A", "B", "abstain"} if arm == "U" else {"keep", "remove", "abstain"}),
            "BAD_RESPONSE_CHOICE")
    return row["choice"]


def stable_u(ab, ba, pair):
    if (ab, ba) == ("A", "B"):
        return pair[0]
    if (ab, ba) == ("B", "A"):
        return pair[1]
    return None


def describe(selected, added, gt, negatives):
    # Match B2-selected boxes first. A newly added box cannot take their GT claims.
    taken, counts = set(), Counter()
    for row in sorted(selected, key=rank) + ([added] if added is not None else []):
        status, gt_id = examine(row, gt, taken)
        counts[status] += 1
        if gt_id is not None:
            taken.add(gt_id)
        if row["image_id"] in negatives and status in FP:
            counts["NO_FINDING_FP"] += 1
    return {"TP": counts["TP"], "FP": sum(counts[state] for state in FP),
            "FP_DUPLICATE": counts["FP_DUPLICATE"], "IGNORED": counts["IGNORED"],
            "NO_FINDING_FP": counts["NO_FINDING_FP"]}


def main():
    matcher = Path(__file__).resolve().with_name("score_b3_u_addition_oracle.py")
    require(sha256(matcher.read_bytes()).hexdigest() == MATCHER_SHA, "MATCHER_SHA_MISMATCH")
    panel = locked(WORK / "panel.json", PANEL_SHA)
    plan = locked(WORK / "request_plan.json", PLAN_SHA)
    responses = locked(WORK / "phase_a_recovered_responses.json", RECOVERY_SHA)
    oracle = locked(ROOT / "oracle_candidate_plan.json", ORACLE_SHA)
    truth = locked(ROOT / "dev180_gt_14_classes.json", GT_SHA)
    require(all(item["role"] == "VAL_DEV" for item in (panel, plan, responses, oracle, truth))
            and all(item["final_test_firewall"] == "CLOSED" and item["gt_read"] is False
                    for item in (panel, plan, responses))
            and panel["source_sha256"] == ORACLE_SHA and plan["panel_sha256"] == PANEL_SHA
            and responses["plan_sha256"] == PLAN_SHA and responses["new_vlm_calls"] == 0
            and panel["b2_all_off_parent_sha256"] == oracle["all_off_parent_sha256"]
            and panel["roster_sha256"] == oracle["roster_sha256"] == truth["roster_sha256"] == ROSTER_SHA
            and truth["validation_sha256"] == VAL_SHA and truth["classes"] == list(CLASSES),
            "AUTHORITY_MISMATCH")
    ref = {key(row): row for row in oracle["batches"] if row["decision_scope"] == "main"}
    views = {key(row): row for row in plan["records"]}
    requests = plan["requests"]
    records = {row["request_sha256"]: row for row in responses["records"]}
    require(len(views) == len(plan["records"]) == len(panel["panel"]) == 120
            and len(ref) == 540 and set(views) == {key(row) for row in panel["panel"]}
            and len(records) == len(responses["records"]) == 836 and set(records) == set(requests),
            "POPULATION_MISMATCH")
    gt = defaultdict(list)
    for ann in truth["annotations"]:
        gt[ann["image_id"], ann["class_id"]].append(ann)
    negatives = set(truth["image_ids"]) - {image for image, _ in gt}
    require(len(negatives) == 22, "NO_FINDING_AUTHORITY_MISMATCH")

    totals, arms_actions, chosen_details = defaultdict(Counter), Counter(), []
    visual = defaultdict(Counter)
    for row in panel["panel"]:
        batch, variants = ref[key(row)], views[key(row)]
        base = batch["b2_selected"]
        pair, target = row["u_pair_teacher_order"], row["h_target"]
        pair_ids = [item["candidate_id"] for item in pair]
        same_class = len({item["class_id"] for item in pair}) == 1
        require(same_class and pair == sorted(pair, key=rank) and all(item in batch["eligible"] for item in pair)
                and target in base and target["b2_branch"] == "H", "CANDIDATE_BINDING_MISMATCH")
        ab = choice(variants["U"]["original_ab"], records, pair_ids, "U", requests)
        ba = choice(variants["U"]["original_ba"], records, pair_ids[::-1], "U", requests)
        added = stable_u(ab, ba, pair)
        h_id = [target["candidate_id"]]
        h_choice = choice(variants["H"]["original"], records, h_id, "H", requests)
        kept = [item for item in base if item != target] if h_choice == "remove" else base
        arms_actions.update({"U_ADD": added is not None, "H_REMOVE": h_choice == "remove"})

        arms = {"B2": (base, None), "U_ONLY": (base, added), "H_ONLY": (kept, None),
                "U_H": (kept, added), "TEACHER_MATCHED_U": (base, pair[0] if added is not None else None)}
        scores = {arm: describe(boxes, extra, gt, negatives) for arm, (boxes, extra) in arms.items()}
        for arm, counts in scores.items():
            totals[arm].update(counts)
        if added is not None:
            detail = {"batch": key(row), "u_candidate_id": added["candidate_id"],
                      "teacher_candidate_id": pair[0]["candidate_id"],
                      "same_box_as_teacher": added == pair[0],
                      "against_b2": {arm: {metric: scores[arm][metric] - scores["B2"][metric]
                                           for metric in ("TP", "FP")}
                                     for arm in ("U_ONLY", "TEACHER_MATCHED_U")}}
            chosen_details.append(detail)
            print(f"B3_EXPLORE_SCORE_U_CASE={detail}")

        for arm, slots, target_name, off_name in (
            ("U", pair_ids, "target_occluded_ab", "off_target_occluded_ab"),
            ("H", h_id, "target_occluded", "off_target_occluded"),
        ):
            if target_name not in variants[arm]:
                require(off_name not in variants[arm], "UNPAIRED_VISUAL_CONTROL")
                continue
            target_choice = choice(variants[arm][target_name], records, slots, arm, requests)
            off_choice = choice(variants[arm][off_name], records, slots, arm, requests)
            visual[arm][f"target={target_choice}|off_target={off_choice}"] += 1

    require(dict(arms_actions) == {"U_ADD": 2, "H_REMOVE": 0}, "PRIOR_ACTION_AUDIT_MISMATCH")
    deltas = {arm: {metric: count - totals["B2"][metric] for metric, count in counts.items()}
              for arm, counts in totals.items() if arm != "B2"}
    report = {"schema": "b3-uh-explore-dev-score/1", "role": "VAL_DEV",
              "decision_scope": "JOINT_ELIGIBLE_DIAGNOSTIC_ONLY", "decision": "HOLD",
              "panel_sha256": PANEL_SHA, "request_plan_sha256": PLAN_SHA,
              "recovery_sha256": RECOVERY_SHA, "gt_sha256": GT_SHA, "batches": len(views),
              "actions": dict(arms_actions), "totals": dict(totals), "delta_vs_b2": deltas,
              "u_cases": chosen_details, "visual_choice_controls": dict(visual),
              "new_vlm_calls": 0, "final_test_firewall": "CLOSED"}
    out = WORK / "phase_b_diagnostic_report.json"
    checksum = publish(out, report)
    print(f"B3_EXPLORE_SCORE_DELTA={deltas}")
    print(f"B3_EXPLORE_SCORE_VISUAL={dict(visual)}")
    print(f"B3_EXPLORE_PHASE_B=PASS DECISION=HOLD ACTIONS={dict(arms_actions)} SHA256={checksum} "
          f"NEW_VLM_CALLS=0 FINAL_TEST=CLOSED PATH={out}")


if __name__ == "__main__":
    main()
