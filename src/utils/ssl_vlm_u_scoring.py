"""Candidate and object outcomes on frozen B3 validation evidence."""

from collections import Counter, defaultdict
import math


def iou(left, right):
    width = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    overlap = width * height
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return overlap / (left_area + right_area - overlap)


def score_candidates(rows, truth, threshold):
    """Greedily assign one GT per candidate in the same image and class."""
    outcomes = {}
    claimed = set()
    for row in sorted(rows, key=lambda item: (-item["teacher_score"], tuple(item["id"]))):
        identity = tuple(row["id"])
        annotation = truth[row["image_id"], row["class_id"]]
        matches = sorted(
            ((iou(row["bbox_original_xyxy"], box), annotation_id, ignored)
             for annotation_id, box, ignored in annotation),
            key=lambda item: (-item[0], item[1]),
        )
        eligible = [annotation_id for overlap, annotation_id, ignored in matches
                    if not ignored and overlap >= threshold and annotation_id not in claimed]
        if eligible:
            claimed.add(eligible[0])
            outcomes[identity] = "TP"
        elif any(overlap >= threshold and ignored for overlap, _, ignored in matches):
            outcomes[identity] = "IGNORED"
        else:
            outcomes[identity] = "FP"
    return outcomes, claimed


def build_truth(annotations, allowed_images):
    """Consume audited detector-order class IDs, rather than COCO category IDs."""
    truth = defaultdict(list)
    seen = set()
    for item in annotations:
        image_id, class_id, key = item["image_id"], item["class_id"], item["annotation_id"]
        box = item["bbox_xyxy"]
        if (image_id not in allowed_images or type(class_id) is not int or not 0 <= class_id < 14
                or type(key) is not int or key in seen or len(box) != 4
                or not all(math.isfinite(value) for value in box)
                or box[0] >= box[2] or box[1] >= box[3]):
            raise ValueError("Invalid GT identity, class or box")
        ignore = item.get("ignore", False)
        if type(ignore) is not bool:
            raise ValueError("Ground-truth ignore flag must be boolean")
        seen.add(key)
        truth[image_id, class_id].append((key, box, ignore))
    return truth


def score_controls(batch, truth, outcomes, threshold):
    """Keep paired comparisons and exclude controls whose region contains matching GT."""
    items = {tuple(row["id"]): row for row in batch["candidates"]}
    by_candidate = defaultdict(dict)
    for event in batch["review_events"]:
        by_candidate[tuple(event["candidate_id"])].setdefault(event["control"], []).append(event)
    counts = Counter()
    for identity, controls in by_candidate.items():
        if outcomes[identity] == "IGNORED":
            continue
        row = items[identity]
        real = controls["real"]
        for control, events in controls.items():
            if control == "real":
                continue
            if len(events) != len(real) or any(event["status"] != "complete" for event in real + events):
                counts[control, "incomplete"] += 1
                continue
            marker = events[0]["box"]
            image_id = events[0]["donor_id"] if control == "shuffled" else row["image_id"]
            if control != "blank" and any(
                iou(marker, bbox) >= threshold
                for _, bbox, _ in truth[image_id, row["class_id"]]
            ):
                counts[control, "matching_gt_excluded"] += 1
                continue
            reference_support = all(event["verdict"] == ["support", "yes"] for event in real)
            control_support = all(event["verdict"] == ["support", "yes"] for event in events)
            label = outcomes[identity]
            counts[control, label, "paired"] += 1
            counts[control, label, "real_support"] += reference_support
            counts[control, label, "control_support"] += control_support
            for condition, responses in (("real", real), ("control", events)):
                verdicts = [event["verdict"] for event in responses]
                if None in verdicts or len({tuple(v) for v in verdicts}) != 1:
                    counts[control, label, condition + "_unresolved"] += 1
                elif verdicts[0] not in (["support", "yes"], ["reject", "yes"]):
                    counts[control, label, condition + "_unresolved"] += 1
                else:
                    correct = ["support", "yes"] if label == "TP" else ["reject", "yes"]
                    counts[control, label, condition + "_correct"] += verdicts[0] == correct
    return {"/".join(key): value for key, value in sorted(counts.items())}


def score_batch(batch, truth, negatives, threshold):
    rows = batch["candidates"]
    outcomes, _ = score_candidates(rows, truth, threshold)
    reference = {tuple(key) for key in batch["variants"]["all_off"]["selected"]}
    _, reference_claimed = score_candidates(
        [row for row in rows if tuple(row["id"]) in reference], truth, threshold,
    )
    sham_counts = []
    for draw in batch.get("matched_sham", []):
        selected = {tuple(key) for key in draw["selected"]}
        assignment, claimed = score_candidates(
            [row for row in rows if tuple(row["id"]) in selected], truth, threshold,
        )
        sham_counts.append({
            "matched_swap_count": len(draw["swaps"]),
            "net_covered_gt": len(claimed) - len(reference_claimed),
            "negative_image_fp": sum(
                label == "FP" and key[2] in negatives for key, label in assignment.items()
            ),
        })
    comparisons = {}
    for mode, variant in batch["variants"].items():
        if mode == "all_off":
            continue
        selected = {tuple(key) for key in variant["selected"]}
        assignment, claimed = score_candidates(
            [row for row in rows if tuple(row["id"]) in selected], truth, threshold,
        )
        by_class = defaultdict(Counter)
        for row in rows:
            identity = tuple(row["id"])
            before, after = identity in reference, identity in selected
            label = outcomes[identity]
            key = {
                (True, True, "TP"): "retained_tp",
                (True, False, "FP"): "rejected_fp",
                (False, True, "TP"): "recovered_tp",
                (False, True, "FP"): "newly_accepted_fp",
                (True, False, "TP"): "lost_tp",
            }.get((before, after, label))
            if key:
                by_class[row["class_id"]][key] += 1
        comparisons[mode] = {
            "swaps": len(variant["swaps"]),
            "by_class": {str(key): dict(value) for key, value in by_class.items()},
            "newly_covered_gt": len(claimed - reference_claimed),
            "lost_covered_gt": len(reference_claimed - claimed),
            "covered_gt": len(claimed),
            "negative_image_fp": sum(
                result == "FP" and key[2] in negatives for key, result in assignment.items()
            ),
        }
    reference_assignment, _ = score_candidates(
        [row for row in rows if tuple(row["id"]) in reference], truth, threshold,
    )
    return {
        "batch_id": batch["batch_id"], "image_ids": batch["image_ids"],
        "reference_covered_gt": len(reference_claimed),
        "reference_negative_image_fp": sum(
            result == "FP" and key[2] in negatives for key, result in reference_assignment.items()
        ),
        "negative_image_count": len(set(batch["image_ids"]) & negatives),
        "comparisons": comparisons,
        "matched_sham": sham_counts,
        "controls": score_controls(batch, truth, outcomes, threshold),
    }
