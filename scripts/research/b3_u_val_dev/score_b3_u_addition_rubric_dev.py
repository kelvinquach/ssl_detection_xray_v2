"""Score the frozen diagnostic against C1 and a burden-matched Teacher on VAL_DEV."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

DEV = Path("/workspace/ssod/staging/b3_ssl_vlm/dev_u_addition_amendment_v1")
PLAN_SHA = "bfc487162f5b88dc0224b0f1f4e5fdf77a76518d8052be1f67a110284b6adfbf"
RESPONSES_SHA = "5488ac0102b5666c902bf8425b8710e5e55f14cd6e49c513902bd081cea2d033"
C1_SCORE_SHA = "b62be5c3973833666d170ad4fd7e3ab06b0797c7b4ca95a73070e7a9c52f60d1"
CONDITIONS = ("original", "target_occluded", "off_target_occluded")
ARMS = ("rubric", "c1_full", "teacher_matched")
OUTCOMES = {"TP", "FP", "FP_DUPLICATE", "IGNORED"}
FP = {"FP", "FP_DUPLICATE"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"HASH_MISMATCH {path}")
    data = json.loads(raw)
    require(data["role"] == "VAL_DEV" and data["final_test_firewall"] == "CLOSED",
            f"SCOPE_MISMATCH {path}")
    return data


def compare(candidates, c1_choice):
    rubric_choice = next((row for row in candidates if row["rubric"]["original"]), None)
    # Match within the same batch and selected class at one addition.
    teacher = (next(row for row in candidates if row["class_id"] == rubric_choice["class_id"])
               if rubric_choice is not None else None)
    return dict(zip(ARMS, (rubric_choice, c1_choice, teacher)))


def summarize(batches):
    exposure_count = sum(len(row["no_finding_ids"]) for row in batches)
    report = {}
    for arm in ARMS:
        selected = [(row, row["choices"][arm]) for row in batches if row["choices"][arm] is not None]
        counts = Counter(box["status"] for _, box in selected)
        fp = sum(counts[outcome] for outcome in FP)
        nf_fp = sum(box["status"] in FP and box["image_id"] in row["no_finding_ids"]
                    for row, box in selected)
        report[arm] = {"added": len(selected), "tp": counts["TP"], "fp": fp,
                       "duplicate_fp": counts["FP_DUPLICATE"], "ignored": counts["IGNORED"],
                       "fp_per_100_added": 100 * fp / len(selected) if selected else None,
                       "no_finding_added_fp": nf_fp,
                       "no_finding_delta_fp_per_image_exposure": (
                           nf_fp / exposure_count if exposure_count else None)}
    return {"batches": len(batches), "no_finding_exposures": exposure_count,
            "no_finding_unique": len({image for row in batches for image in row["no_finding_ids"]}),
            "arms": report}


def visual(candidates, arm):
    # Match the full C1 assay: all individually recoverable TP shortlist candidates.
    tp = [row for row in candidates if row["status"] == "TP"]
    paired = Counter((row[arm]["off_target_occluded"], row[arm]["target_occluded"]) for row in tp)
    off_only, target_only = paired[True, False], paired[False, True]
    return {"tp_triplets": len(tp), "unique_tp_images": len({row["image_id"] for row in tp}),
            "off_only": off_only, "target_only": target_only,
            "delta_pp": 100 * (off_only - target_only) / len(tp) if tp else None}


def main():
    work = DEV / "rubric_dev_v1"
    plan = load(work / "request_plan.json", PLAN_SHA)
    phase = load(work / "phase_a_frozen_responses.json", RESPONSES_SHA)
    c1 = load(DEV / "c1_phase_b_score_report.json", C1_SCORE_SHA)
    require(phase["plan_sha256"] == PLAN_SHA and phase["gt_read"] is False
            and phase["decision_scope"] == plan["decision_scope"] == "DIAGNOSTIC_ONLY"
            and phase["total_attempts"] == len(phase["records"]) == 594
            and c1["oracle_plan_sha256"] == plan["oracle_plan_sha256"]
            and c1["c1_payload_sha256"] == plan["c1_payload_sha256"]
            and c1["phase_a_sha256"] == plan["c1_phase_a_sha256"], "PARENT_BINDING_MISMATCH")
    verdicts = {}
    for row in phase["records"]:
        verdict = row["verdict"]
        require(row["status"] == "valid" and isinstance(verdict, list) and len(verdict) == 2
                and verdict[0] in {"support", "reject", "uncertain"}
                and verdict[1] in {"yes", "no", "uncertain"}, "INVALID_RUBRIC_VERDICT")
        verdicts[row["request_sha256"]] = verdict == ["support", "yes"]
    planned = {tuple(row["candidate_id"]): row for row in plan["records"]}
    reference = {(row["cell"], row["run_id"], row["batch_ordinal"]): row for row in c1["batches"]}
    require(set(verdicts) == set(plan["requests"]) and len(verdicts) == 594
            and len(planned) == len(plan["records"]) == 198
            and len(reference) == len(c1["batches"]) == 540, "PANEL_MISMATCH")

    batches, seen = [], set()
    for cell, run, ordinal, ids in plan["selected_batches"]:
        base = reference[(cell, run, ordinal)]
        require([row["candidate_id"] for row in base["candidates"]] == ids,
                "ORDERED_SHORTLIST_MISMATCH")
        candidates = []
        for original in base["candidates"]:
            key = tuple(original["candidate_id"])
            request_row = planned[key]
            require(key not in seen and original["status"] in OUTCOMES
                    and original["class_id"] == request_row["class_id"]
                    and original["image_id"] == request_row["image_id"]
                    and request_row["cell"] == cell and set(request_row["requests"]) == set(CONDITIONS),
                    "CANDIDATE_BINDING_MISMATCH")
            seen.add(key)
            candidates.append({**original, "rubric": {condition: verdicts[request_row["requests"][condition]]
                                                       for condition in CONDITIONS}})
        require(candidates and base["b3_added"] == base["teacher_added"] == base["candidates"][0],
                "C1_CHOICE_MISMATCH")
        batches.append({"cell": cell, "run": run, "ordinal": ordinal, "candidates": candidates,
                        "no_finding_ids": base["no_finding_image_ids"],
                        "choices": compare(candidates, candidates[0])})
    require(seen == set(planned) and len(batches) == 65
            and len({(r["cell"], r["run"], r["ordinal"]) for r in batches}) == 65,
            "SELECTED_POPULATION_MISMATCH")
    candidates = [row for batch in batches for row in batch["candidates"]]

    summary = summarize(batches)
    cells = {cell: summarize([b for b in batches if b["cell"] == cell])
             for cell in sorted({b["cell"] for b in batches})}
    support = {arm: {status: {"yes": sum(row[arm]["original"] for row in candidates
                                       if row["status"] == status),
                             "total": sum(row["status"] == status for row in candidates)}
                     for status in sorted(OUTCOMES)} for arm in ("supported", "rubric")}
    paired = Counter()
    for batch in batches:
        ruby = batch["choices"]["rubric"]
        c1_box = batch["choices"]["c1_full"]
        teacher = batch["choices"]["teacher_matched"]
        paired["c1_to_rubric", c1_box["status"], ruby["status"] if ruby else "NO_ADD"] += 1
        if ruby is not None:
            paired["teacher_to_rubric", teacher["status"], ruby["status"]] += 1
    transitions = {"|".join(key): value for key, value in sorted(paired.items())}
    visual_report = {arm: visual(candidates, arm) for arm in ("supported", "rubric")}
    report = {
        "schema": "b3-u-addition-rubric-dev-score/1", "role": "VAL_DEV",
        "decision_scope": "DIAGNOSTIC_ONLY", "decision": "HOLD",
        "plan_sha256": PLAN_SHA, "responses_sha256": RESPONSES_SHA,
        "c1_score_sha256": C1_SCORE_SHA, "summary": summary, "by_cell": cells,
        "candidate_support": support, "paired_transitions": transitions,
        "visual_tp": visual_report, "new_vlm_calls": 0, "final_test_firewall": "CLOSED",
    }
    out = work / "phase_b_diagnostic_report.json"
    blob = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with NamedTemporaryFile(dir=work) as temporary:
        temporary.write(blob)
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, out)
        except FileExistsError:
            require(out.read_bytes() == blob, "EXISTING_DIAGNOSTIC_REPORT_DIFFERS")
    for cell, scores in cells.items():
        print(f"RUBRIC_DEV_SCORE_CELL={cell} {scores}")
    print(f"RUBRIC_DEV_SCORE_TOTAL={summary}")
    print(f"RUBRIC_DEV_GT_SUPPORT={support}")
    print(f"RUBRIC_DEV_GT_TRANSITIONS={transitions}")
    print(f"RUBRIC_DEV_GT_VISUAL={visual_report}")
    print(f"RUBRIC_DEV_PHASE_B_DIAGNOSTIC=PASS DECISION=HOLD NEW_VLM_CALLS=0 FINAL_TEST=CLOSED "
          f"SHA256={sha256(blob).hexdigest()} PATH={out}")


if __name__ == "__main__":
    main()
