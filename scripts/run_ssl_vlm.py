"""B3 v0.3 offline replay from frozen image-only B1 Teacher evidence."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from time import monotonic
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.ssl_non_vlm_refinement_batch_audit import fifo_hash
from src.utils.ssl_non_vlm_refinement_history import ClassConfidenceHistory
from src.utils.ssl_non_vlm_refinement_selection import (
    RefinementCandidate,
    select_refined_classification_candidates,
)
from src.utils.ssl_vlm_u_review import (
    PROMPTS, SCHEMA, ReviewCache, digest, file_digest, json_bytes, local_medgemma, publish, render,
)
from src.utils.ssl_vlm_u_selection import (
    DEV_CONFIGS, allocate_review, apply_pairs, eligible_pairs, matched_offline_draws,
)


VARIANTS = ("all_off", "vlm", "support_only", "reject_only")
CONTROLS = ("real", "blank", "shifted", "shuffled")


def read_json(path):
    return json.loads(Path(path).read_bytes())


def verify_digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Expected a lowercase SHA-256 digest")


def replay_batches(plan, candidate_file):
    """Yield one reference batch at a time, starting each Teacher snapshot with empty FIFO."""
    entries = defaultdict(list)
    seen = set()
    for line in candidate_file.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["image_id"], row["native_candidate_index"]
        if any(type(member) is not int or member < 0 for member in key) or key in seen:
            raise ValueError("Duplicate or invalid source candidate identity")
        seen.add(key)
        if (type(row["class_id"]) is not int or not 0 <= row["class_id"] < 14
                or not math.isfinite(row["teacher_score"]) or not 0 <= row["teacher_score"] <= 1):
            raise ValueError("Invalid Teacher class or score")
        entries[key[0]].append(row)
    image_ids = [image["image_id"] for image in plan["images"]]
    if (not image_ids or len(set(image_ids)) != len(image_ids)
            or any(type(key) is not int or key < 0 for key in image_ids)):
        raise ValueError("Frozen image roster must have unique integer IDs")
    if entries.keys() - set(image_ids):
        raise ValueError("Candidate pool contains images outside the frozen role")

    history = ClassConfidenceHistory()
    support = plan["labeled_positive_image_support"]
    batch_size = plan["logical_batch_size"]
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected the audited B2 logical batch size")
    for batch_id, offset in enumerate(range(0, len(image_ids), batch_size)):
        members = image_ids[offset:offset + batch_size]
        candidate_rows = {}
        candidates = []
        scores = {class_id: [] for class_id in range(14)}
        for image_id in members:
            for row in sorted(entries[image_id], key=lambda item: item["native_candidate_index"]):
                if row["teacher_score"] <= .50:
                    continue
                uncertainty = row["reg_unc"]
                candidate = RefinementCandidate(
                    plan["run_id"], batch_id, image_id, row["native_candidate_index"],
                    row["class_id"], row["teacher_score"],
                    float("nan") if uncertainty is None else uncertainty,
                )
                box = row["bbox_original_xyxy"]
                if (len(box) != 4 or not all(math.isfinite(x) for x in box)
                        or box[0] >= box[2] or box[1] >= box[3]):
                    raise ValueError("Invalid original-space candidate box")
                candidates.append(candidate)
                candidate_rows[candidate.stable_id] = row
                scores[candidate.class_id].append(candidate.score)
        before = {index: history.get_committed_scores(index) for index in scores}
        decisions = select_refined_classification_candidates(candidates, before, support)
        history.stage_current_batch(scores)
        history.commit_staged_scores()
        after = {index: history.get_committed_scores(index) for index in scores}
        yield batch_id, members, decisions, candidate_rows, fifo_hash(before), fifo_hash(after)


def acquire_pair_evidence(pairs, candidates, images, terms, prompt, views, cache):
    observations = []
    evidence = {}
    images_by_view = defaultdict(list)
    for image in images.values():
        if image.get("view"):
            images_by_view[image["view"]].append(image)
    for pair in pairs:
        for identity in (pair.incumbent, pair.challenger):
            record = candidates[identity]
            image = images[identity[2]]
            donors = [item for item in images_by_view.get(image.get("view"), [])
                      if item["image_id"] != identity[2]]
            donors.sort(key=lambda item: item["image_id"])
            index = int(digest(json_bytes(identity)), 16)
            donor = donors[index % len(donors)] if donors else None
            for control in CONTROLS:
                verdicts = []
                for view in range(views):
                    entry = {"candidate_id": list(identity), "control": control, "view": view}
                    if control == "shuffled" and donor is None:
                        observations.append({**entry, "status": "unavailable"})
                        break
                    try:
                        payload, box = render(
                            image["resolved_path"], record["bbox_original_xyxy"],
                            crop=bool(view), control=control,
                            donor=donor["resolved_path"] if donor else None,
                        )
                    except ValueError:
                        if control == "real":
                            raise
                        observations.append({**entry, "status": "unavailable"})
                        break
                    event = cache.review(
                        payload, (prompt + SCHEMA).replace("[CLASS]", terms[record["class_id"]]),
                        crop=bool(view), control=control, box=box,
                        donor_id=donor["image_id"] if control == "shuffled" else None,
                    )
                    observations.append({**entry, **event})
                    verdicts.append(event["verdict"])
                if (control == "real" and len(verdicts) == views
                        and verdicts[0] is not None and all(value == verdicts[0] for value in verdicts)):
                    evidence[identity] = verdicts[0]
    return observations, evidence


def phase_a(args):
    plan = read_json(args.plan)
    role = plan["role"]
    if role not in ("VAL_DEV", "VAL_GATE"):
        raise ValueError("Only frozen validation inputs are accepted")
    if role == "VAL_GATE" and args.config is not None:
        raise ValueError("GATE config must be assigned by the frozen plan")
    if role == "VAL_GATE":
        lock = plan["gate_lock_sha256"]
        verify_digest(lock)
        if args.gate_lock is None or file_digest(args.gate_lock) != lock:
            raise ValueError("GATE requires the independent lock artifact identified by the plan")
        gate_lock = read_json(args.gate_lock)
        if gate_lock.get("dev_phase_a_sha256") is None or args.dev_evidence is None:
            raise ValueError("GATE requires certified DEV evidence for overlap verification")
        if file_digest(args.dev_evidence) != gate_lock["dev_phase_a_sha256"]:
            raise ValueError("DEV evidence differs from the lock")
        dev = read_json(args.dev_evidence)
        if dev["role"] != "VAL_DEV" or dev["config"] != plan["config"]:
            raise ValueError("GATE configuration must match the nominated DEV evidence")
        prior = dev["image_sha256_by_id"]
        if any(str(image["image_id"]) in prior or image["sha256"] in prior.values()
               for image in plan["images"]):
            raise ValueError("DEV and GATE overlap by image identity or exact bytes")
        if (gate_lock["configuration"] != plan["config"]
                or gate_lock["enabled_classes"] != plan["enabled_classes"]
                or gate_lock["gate_images_sha256"] != digest(json_bytes(plan["images"]))):
            raise ValueError("GATE plan differs from the frozen configuration or panel")
    config_id = args.config if args.config is not None else plan["config"]
    prompt_name, gap, views = DEV_CONFIGS[config_id]
    terms = plan["class_names"]
    if (len(terms) != 14 or len(set(terms)) != 14
            or any(not isinstance(term, str) or not term.strip() for term in terms)):
        raise ValueError("Expected the audited 14-class taxonomy in detector order")
    verify_digest(plan["teacher_checkpoint_sha256"])
    if file_digest(args.candidates) != plan["candidate_pool_sha256"]:
        raise ValueError("Candidate pool digest differs from the frozen plan")
    images = {}
    for item in plan["images"]:
        image_path = (args.image_root / item["file_name"]).resolve(strict=True)
        if (not image_path.is_relative_to(args.image_root.resolve())
                or file_digest(image_path) != item["sha256"]):
            raise ValueError("Image paths and bytes must match the frozen manifest")
        images[item["image_id"]] = {**item, "resolved_path": image_path}
    if len(images) != len(plan["images"]):
        raise ValueError("Image IDs are duplicated")

    started = monotonic()
    used = 0
    max_requests, max_hours, max_dollars = ((8000, 12, 20) if role == "VAL_DEV" else (12000, 18, 30))
    if not 0 <= args.spent_requests <= max_requests or not math.isfinite(args.spent_seconds) or args.spent_seconds < 0:
        raise ValueError("Invalid prior DEV/GATE budget usage")
    if args.snapshot is not None and (
        args.hourly_cost is None or not math.isfinite(args.hourly_cost) or args.hourly_cost <= 0
    ):
        raise ValueError("GPU acquisition requires a measured positive hourly cost")

    def before_call():
        nonlocal used
        seconds = args.spent_seconds + monotonic() - started + plan["decoding"]["timeout"]
        if (used + args.spent_requests >= max_requests or seconds >= max_hours * 3600
                or seconds * args.hourly_cost / 3600 >= max_dollars):
            raise RuntimeError(f"{role} budget reached after {used} new requests")
        used += 1

    generate = None
    if args.snapshot is not None:
        generate = local_medgemma(args.snapshot, **plan["decoding"])
    cache = ReviewCache(
        args.cache, role=role, provenance={
            "locked_model": plan["decoding"], "cache_schema": 1,
            "renderer_sha256": file_digest(Path(sys.modules[render.__module__].__file__)),
        },
        generate=generate, before_call=before_call,
    )
    batches = []
    for batch_id, members, reference, candidates, before, after in replay_batches(plan, args.candidates):
        pairs = allocate_review(reference, set(plan["enabled_classes"]), gap)
        events, evidence = acquire_pair_evidence(
            pairs, candidates, images, terms, PROMPTS[prompt_name], views, cache,
        )
        variants = {}
        actual_swaps = ()
        for mode in VARIANTS:
            decisions, swaps = apply_pairs(reference, pairs, evidence, mode=mode)
            if mode == "vlm":
                actual_swaps = swaps
            variants[mode] = {
                "selected": [list(row.candidate.stable_id) for row in decisions if row.selected],
                "swaps": [asdict(pair) for pair in swaps],
            }
        expected = [list(row.candidate.stable_id) for row in reference if row.selected]
        if variants["all_off"]["selected"] != expected or variants["all_off"]["swaps"]:
            raise RuntimeError("ALL-OFF must match B2 reference selection")
        sham = []
        if actual_swaps and "sham_gap_edges" in plan:
            if role == "VAL_GATE" and gate_lock["sham_gap_edges"] != plan["sham_gap_edges"]:
                raise ValueError("Sham score strata differ from GATE lock")
            options = eligible_pairs(reference, set(plan["enabled_classes"]), gap)
            for decisions, selected in matched_offline_draws(
                reference, options, actual_swaps, plan["sham_gap_edges"], seed=45111726 + batch_id,
            ):
                sham.append({
                    "selected": [list(row.candidate.stable_id) for row in decisions if row.selected],
                    "swaps": [asdict(pair) for pair in selected],
                })
        batches.append({
            "batch_id": batch_id, "image_ids": members, "fifo_before": before, "fifo_after": after,
            "review_pairs": [asdict(pair) for pair in pairs], "review_events": events,
            "matched_sham": sham,
            "candidates": [{"id": list(identity), **record} for identity, record in candidates.items()],
            "reference": [{
                "id": list(row.candidate.stable_id), "source": row.selection_source,
                "selected": row.selected, "mined": row.is_mined, "slot_id": row.slot_id,
                "weight": row.classification_weight_multiplier, "threshold": row.adaptive_tau,
                "class_quota": row.class_quota, "actual_class_slots": row.actual_class_slots,
            } for row in reference],
            "variants": variants,
        })
    output = {
        "schema": "b3-v0.3-phase-a-preview/1", "role": role, "run_id": plan["run_id"],
        "config": config_id, "teacher_checkpoint_sha256": plan["teacher_checkpoint_sha256"],
        "plan_sha256": file_digest(args.plan), "candidate_pool_sha256": file_digest(args.candidates),
        "image_sha256_by_id": {str(key): image["sha256"] for key, image in images.items()},
        "new_requests": used, "elapsed_seconds": monotonic() - started,
        "decision": "HOLD", "official_training_authorized": False, "final_test_firewall": "CLOSED",
        "batches": batches,
    }
    payload = json_bytes(output)
    publish(args.output, payload)
    print(f"PHASE_A_EVIDENCE_SHA256={digest(payload)}")
    print(f"PHASE_A=REPLAY_COMPLETE BATCHES={len(batches)} NEW_REQUESTS={used} DECISION=HOLD")


def phase_b(args):
    from src.utils.ssl_vlm_u_scoring import build_truth, score_batch

    verify_digest(args.expected_phase_a_sha256)
    if file_digest(args.phase_a) != args.expected_phase_a_sha256:
        raise ValueError("Phase A evidence was changed or was not frozen")
    source = read_json(args.phase_a)
    gt = read_json(args.annotations)
    if (source["schema"] != "b3-v0.3-phase-a-preview/1"
            or source["role"] not in ("VAL_DEV", "VAL_GATE")
            or gt["role"] != source["role"] or gt["plan_sha256"] != source["plan_sha256"]):
        raise ValueError("GT must explicitly match the frozen validation role and plan")
    allowed = {image for batch in source["batches"] for image in batch["image_ids"]}
    if set(gt["image_ids"]) != allowed:
        raise ValueError("GT roster differs from the frozen role")
    negatives = set(gt["no_finding_image_ids"])
    if not negatives <= allowed or any(
        item["image_id"] in negatives and not item.get("ignore", False)
        for item in gt["annotations"]
    ):
        raise ValueError("No Finding stratum conflicts with the annotations")
    truth = build_truth(gt["annotations"], allowed)
    scored = {
        str(threshold): [score_batch(batch, truth, negatives, threshold) for batch in source["batches"]]
        for threshold in (.50, .75)
    }
    output = {
        "schema": "b3-v0.3-phase-b-descriptive/1", "role": source["role"],
        "phase_a_sha256": args.expected_phase_a_sha256,
        "annotations_sha256": file_digest(args.annotations),
        "decision": "HOLD", "decision_reason": "DESCRIPTIVE_ONLY",
        "official_training_authorized": False, "final_test_firewall": "CLOSED",
        "iou_results": scored,
    }
    publish(args.output, json_bytes(output))
    print("PHASE_B=DESCRIPTIVE_COMPLETE DECISION=HOLD")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "next-dev":
        from src.utils.ssl_vlm_u_dev import next_dev_step

        parser = ArgumentParser(description="Route audited DEV findings without opening GATE")
        parser.add_argument("--findings", type=Path, required=True)
        args = parser.parse_args(sys.argv[2:])
        action, configuration = next_dev_step(**read_json(args.findings))
        print(json.dumps({"action": action, "configuration": configuration}))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "score":
        parser = ArgumentParser(description="Score frozen validation evidence")
        parser.add_argument("--phase-a", type=Path, required=True)
        parser.add_argument("--expected-phase-a-sha256", required=True)
        parser.add_argument("--annotations", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        phase_b(parser.parse_args(sys.argv[2:]))
        return
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True, help="Frozen B1 Teacher JSONL")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=int, choices=DEV_CONFIGS)
    parser.add_argument("--gate-lock", type=Path)
    parser.add_argument("--dev-evidence", type=Path)
    parser.add_argument("--snapshot", type=Path, help="Omit to work entirely from the role-local cache")
    parser.add_argument("--hourly-cost", type=float)
    parser.add_argument("--spent-requests", type=int, default=0)
    parser.add_argument("--spent-seconds", type=float, default=0)
    phase_a(parser.parse_args())


if __name__ == "__main__":
    main()
