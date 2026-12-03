"""Score frozen C1 responses on VAL_DEV against B2 and the matched Teacher."""

from collections import Counter, defaultdict
from pathlib import Path

from score_b3_u_addition_oracle import (
    CLASSES, PLAN_SHA, ROOT, ROSTER_SHA, VAL_SHA, examine, locked, publish, rank, require,
)
from hashlib import sha256
import json

OUTPUT = ROOT.parent / "dev_u_addition_amendment_v1"
C1_PLAN_SHA = "bb8db8cda9dd76ad22f45ab8ccc5ee422818fba926b82db52d9e346a0cb10160"
PHASE_A_SHA = "86fbef16c2431c12753e37794047a352711ea2a01a66105c6f43eefd19d57e64"
GT_SHA = "62e1a8086f446c3a135407ee6ca86982f5ec3ae65880150d533b9e37371a70ec"
MATCHER_SHA = "24b9314fde1ac6b500f9f011054ce58ef4063aeae204c9e9b9bcb53c3a09d5fa"
CONDITIONS = ("original", "target_occluded", "off_target_occluded")
FP = {"FP", "FP_DUPLICATE"}


def supported(verdict):
    return verdict == ["support", "yes"]


def outcome(row, gt, claimed):
    status, gt_id = examine(row, gt, claimed)
    return {"candidate_id": row["candidate_id"], "class_id": row["class_id"],
            "image_id": row["image_id"], "status": status, "matched_gt_id": gt_id}


def score_batch(batch, gt, payloads, responses, negatives):
    claimed = set()
    b2 = Counter()
    by_class = {c: Counter() for c in range(14)}
    b2_nf = 0
    images = set(batch["image_ids"])
    for row in sorted(batch["b2_selected"], key=rank):
        require(row["image_id"] in images, "B2_OUTSIDE_BATCH")
        count = outcome(row, gt, claimed)
        b2[count["status"]] += 1
        by_class[row["class_id"]]["b2_" + count["status"]] += 1
        if count["matched_gt_id"] is not None:
            claimed.add(count["matched_gt_id"])
        if row["image_id"] in negatives:
            require(count["status"] in FP, "NO_FINDING_B2_MATCHED_GT")
            b2_nf += 1

    shortlist = sorted(batch["eligible"], key=rank)[:4]
    require([row["candidate_id"] for row in shortlist] == batch["review_candidate_ids"],
            "C1_SHORTLIST_MISMATCH")
    evidence = []
    for row in shortlist:
        require(row["image_id"] in images, "C1_CANDIDATE_OUTSIDE_BATCH")
        key = tuple(row["candidate_id"])
        request = payloads[key]
        require(row["image_id"] == request["image_id"] and row["class_id"] == request["class_id"]
                and request["cell"] == batch["cell"]
                and set(request["requests"]) == set(CONDITIONS), "C1_CANDIDATE_PAYLOAD_MISMATCH")
        responses_for_candidate = {condition: responses[request["requests"][condition]]
                                   for condition in CONDITIONS}
        evidence.append({**outcome(row, gt, claimed),
                         "supported": {condition: supported(resp["verdict"])
                                       for condition, resp in responses_for_candidate.items()},
                         "request_status": {condition: resp["status"]
                                            for condition, resp in responses_for_candidate.items()}})
        by_class[row["class_id"]]["reviewed"] += 1

    added = next((row for row in evidence if row["supported"]["original"]), None)
    teacher = None
    if added is not None:
        cls = added["class_id"]
        teacher = next(row for row in evidence if row["class_id"] == cls)
        by_class[cls]["added"] += 1
        by_class[cls]["vlm_" + added["status"]] += 1
        by_class[cls]["teacher_" + teacher["status"]] += 1
    return {"run_id": batch["run_id"], "cell": batch["cell"], "batch_ordinal": batch["batch_ordinal"],
            "b2_has_m2": batch["b2_has_m2"], "b2": dict(b2), "b2_no_finding_fp": b2_nf,
            "no_finding_image_ids": sorted(images & negatives), "b2_claimed_gt_ids": sorted(claimed),
            "candidates": evidence, "b3_added": added, "teacher_added": teacher,
            "by_class": {cls: dict(counts) for cls, counts in by_class.items()}}


def summarize(rows, negatives):
    added = [r["b3_added"] for r in rows if r["b3_added"] is not None]
    teachers = [r["teacher_added"] for r in rows if r["teacher_added"] is not None]
    require(len(added) == len(teachers), "MATCHED_REVIEW_BURDEN_MISMATCH")
    outcome_counts = Counter(r["status"] for r in added)
    teacher_counts = Counter(r["status"] for r in teachers)
    denominator = sum(len(r["no_finding_image_ids"]) for r in rows)
    nf_fp = sum(r["image_id"] in negatives and r["status"] in FP for r in added)
    b2_nf = sum(r["b2_no_finding_fp"] for r in rows)
    b2_tp = sum(r["b2"].get("TP", 0) for r in rows)
    gain = outcome_counts["TP"] - teacher_counts["TP"]
    fp = sum(outcome_counts[label] for label in FP)
    return {"batches": len(rows), "adds_each": len(added), "retained_b2_tp": b2_tp,
            "new_tp": outcome_counts["TP"], "new_fp": fp, "duplicate_fp": outcome_counts["FP_DUPLICATE"],
            "ignored": outcome_counts["IGNORED"], "teacher_new_tp": teacher_counts["TP"],
            "teacher_new_fp": sum(teacher_counts[label] for label in FP),
            "teacher_ignored": teacher_counts["IGNORED"], "delta_tp_matched_teacher": gain,
            "delta_tp_per_100_added": 100 * gain / len(added) if added else None,
            "fp_per_100_added": 100 * fp / len(added) if added else None,
            "unique_tp_images": len({r["image_id"] for r in added if r["status"] == "TP"}),
            "tp_without_m2": sum(not r["b2_has_m2"] and r["b3_added"]["status"] == "TP"
                                 for r in rows if r["b3_added"] is not None),
            "no_finding_unique_images": len({i for r in rows for i in r["no_finding_image_ids"]}),
            "no_finding_image_exposures": denominator, "b2_no_finding_fp": b2_nf,
            "b3_no_finding_fp": b2_nf + nf_fp, "added_no_finding_fp": nf_fp,
            "delta_fp_per_no_finding_image": nf_fp / denominator if denominator else None}


def visual(items):
    # Use the frozen matched triplets of individually recoverable candidates.
    tp = [r for r in items if r["status"] == "TP"]
    counts = Counter({condition: sum(r["supported"][condition] for r in tp) for condition in CONDITIONS})
    usable = sum(all(r["request_status"][c] == "valid" for c in CONDITIONS) for r in tp)
    delta = counts["off_target_occluded"] - counts["target_occluded"]
    return {"tp_triplets": len(tp), "valid_tp_triplets": usable,
            "unique_tp_images": len({r["image_id"] for r in tp}), "supported_counts": dict(counts),
            "off_only": sum(r["supported"]["off_target_occluded"]
                            and not r["supported"]["target_occluded"] for r in tp),
            "target_only": sum(r["supported"]["target_occluded"]
                               and not r["supported"]["off_target_occluded"] for r in tp),
            "delta_support": delta, "delta_pp_off_minus_target": 100 * delta / len(tp) if tp else None}


def main():
    matcher = Path(__file__).resolve().with_name("score_b3_u_addition_oracle.py")
    require(sha256(matcher.read_bytes()).hexdigest() == MATCHER_SHA, "ORACLE_MATCHER_SHA256_MISMATCH")
    plan = locked(ROOT / "oracle_candidate_plan.json", PLAN_SHA)
    c1 = locked(OUTPUT / "c1_frozen_payload_plan.json", C1_PLAN_SHA)
    phase = locked(OUTPUT / "c1_full_v1/phase_a_frozen_responses.json", PHASE_A_SHA)
    truth = locked(ROOT / "dev180_gt_14_classes.json", GT_SHA)
    require(plan["role"] == c1["role"] == phase["role"] == truth["role"] == "VAL_DEV"
            and phase["plan_sha256"] == C1_PLAN_SHA and phase["gt_read"] is False
            and phase["decision"] == "READY_FOR_VAL_DEV_PHASE_B"
            and phase["total_c1_attempts"] == len(phase["records"]) == 5358
            and phase["final_test_firewall"] == "CLOSED"
            and plan["roster_sha256"] == c1["roster_sha256"] == truth["roster_sha256"] == ROSTER_SHA
            and truth["validation_sha256"] == VAL_SHA and truth["classes"] == list(CLASSES),
            "C1_PHASE_B_AUTHORITY_MISMATCH")
    responses = {r["request_sha256"]: r for r in phase["records"]}
    payloads = {tuple(r["candidate_id"]): r for r in c1["records"]}
    require(len(responses) == len(c1["requests"]) == 5358 and set(responses) == set(c1["requests"])
            and len(payloads) == len(c1["records"]) == 1786, "C1_RESPONSE_POPULATION_MISMATCH")
    for response in responses.values():
        require(response["status"] == "valid" and isinstance(response["verdict"], list)
                and len(response["verdict"]) == 2 and response["verdict"][0] in {"support","reject","uncertain"}
                and response["verdict"][1] in {"yes","no","uncertain"}, "C1_RESPONSE_NOT_VALID")
    ids = set(truth["image_ids"])
    require(len(ids) == len(truth["image_ids"]) == 180
            and ids == {i for batch in plan["batches"] for i in batch["image_ids"]
                        if batch["decision_scope"] == "main"}, "C1_GT_ROSTER_MISMATCH")
    gt = defaultdict(list)
    for row in truth["annotations"]:
        require(row["image_id"] in ids and 0 <= row["class_id"] < 14, "GT_OUTSIDE_VAL_DEV")
        gt[row["image_id"], row["class_id"]].append(row)
    negatives = ids - {row["image_id"] for row in truth["annotations"]}
    # Raw No Finding labels and zero-box membership agreed on all 734 VAL images.
    require(len(negatives) == 22, "NO_FINDING_AUDIT_BINDING_MISMATCH")
    batches = [batch for batch in plan["batches"] if batch["decision_scope"] == "main"]
    require(len(batches) == 540 and
            set(payloads) == {tuple(key) for b in batches for key in b["review_candidate_ids"]},
            "C1_SHORTLIST_POPULATION_MISMATCH")
    rows = [score_batch(batch, gt, payloads, responses, negatives) for batch in batches]
    metrics = summarize(rows, negatives)
    by_cell = {cell: summarize([r for r in rows if r["cell"] == cell], negatives)
               for cell in sorted({r["cell"] for r in rows})}
    require(len(by_cell) == 6 and all(cs["batches"] == 90 for cs in by_cell.values()),
            "C1_SIX_CELL_SCOPE_MISMATCH")
    candidates = [candidate for row in rows for candidate in row["candidates"]]
    relevance = visual(candidates)
    by_class = {}
    for cls in range(14):
        counts = Counter()
        for row in rows:
            counts.update(row["by_class"][cls])
        by_class[cls] = {"name": CLASSES[cls], "metrics": dict(counts),
                         "visual_reliance": visual([r for r in candidates if r["class_id"] == cls])}

    additions = metrics["adds_each"]
    checks = {
        "useful_coverage": metrics["new_tp"] >= 27 and all(cs["new_tp"] >= 2 for cs in by_cell.values()),
        "matched_teacher": additions > 0 and 100 * metrics["delta_tp_matched_teacher"] >= 5 * additions,
        "new_fp_rate": additions > 0 and 100 * metrics["new_fp"] <= 20 * additions,
        "no_finding_support": metrics["no_finding_unique_images"] >= 30,
        "no_finding_fp_rate": (metrics["no_finding_image_exposures"] > 0
                               and 20 * metrics["added_no_finding_fp"] <= metrics["no_finding_image_exposures"]),
        "visual_reliance": relevance["tp_triplets"] > 0
                            and 10 * relevance["delta_support"] >= relevance["tp_triplets"],
        "phase_a_primary_resolved": 100 * phase["primary_unresolved"] <= 2 * phase["primary_requests"],
    }
    decision = "REVIEW_FOR_VAL_GATE" if all(checks.values()) else "HOLD"
    report = {"schema": "b3-u-addition-c1-val-dev-score/1", "role": "VAL_DEV", "decision": decision,
              "oracle_plan_sha256": PLAN_SHA, "c1_payload_sha256": C1_PLAN_SHA,
              "phase_a_sha256": PHASE_A_SHA, "gt_sha256": GT_SHA, "no_finding_source_audit": "PASS_75_VAL_22_DEV",
              "no_finding_fp_rate_interpretation": "descriptive_only_if_fewer_than_30_unique_images",
              "metrics": metrics, "by_cell": by_cell, "by_class": by_class, "visual_reliance": relevance,
              "checks": checks, "batches": rows, "budget_accounting": phase["budget_accounting"],
              "new_vlm_calls": 0, "final_test_firewall": "CLOSED"}
    for cell, item in by_cell.items():
        print(f"B3_ADD_C1_SCORE_CELL={cell} ACTION_BATCHES={item['adds_each']}/90 "
              f"NEW_TP={item['new_tp']}/90 NEW_FP={item['new_fp']} TEACHER_TP={item['teacher_new_tp']}")
    print(f"B3_ADD_C1_SCORE_TOTAL ADDS={additions} TP={metrics['new_tp']} FP={metrics['new_fp']} "
          f"TEACHER_TP={metrics['teacher_new_tp']} TEACHER_FP={metrics['teacher_new_fp']} "
          f"DELTA_TP_PER_100={metrics['delta_tp_per_100_added']} NO_FINDING_UNIQUE={metrics['no_finding_unique_images']} "
          f"NO_FINDING_DELTA_FP_PER_IMAGE={metrics['delta_fp_per_no_finding_image']}")
    print(f"B3_ADD_C1_VISUAL={relevance}")
    path = OUTPUT / "c1_phase_b_score_report.json"
    checksum = publish(path, report)
    print(f"B3_ADD_C1_PHASE_B=PASS DECISION={decision} CHECKS={checks} NEW_VLM_CALLS=0 "
          f"FINAL_TEST=CLOSED SHA256={checksum} PATH={path}", flush=True)


if __name__ == "__main__":
    main()
