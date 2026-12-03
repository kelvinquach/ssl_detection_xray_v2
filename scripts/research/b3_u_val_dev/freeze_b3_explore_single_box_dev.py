"""Freeze a small single-box logit diagnostic on the existing VAL_DEV panel."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from freeze_b3_explore_requests_dev import describe, nearby, render_payload
from freeze_b3_u_addition_c1_payloads import (
    ROSTER_SHA, STAGE, TERMS, digest_json, json_bytes, locked, pixels_sha, publish, require,
)

WORK = STAGE / "dev_uh_explore_v1"
PANEL_SHA = "fd92bf1ea2d5cae00b7fde1078cff222bf80fb38699c02eaae3380078e808dd5"
PLAN_SHA = "af81d45d1d28964af273b71745fdc2eeb3ec25468fc2a55bf8852f315a5938e2"
ORIGINAL_SHA = "557224f254994376defeccc8de60102c6f2dc8ac3432e3e8171f04c5d4ac0527"
HELPERS = {
    "freeze_b3_explore_requests_dev.py": "730a24409203ff071a101f9807ae9ae2040d1fd901b87274c7056a8bdbd773b4",
    "freeze_b3_u_addition_c1_payloads.py": "deb0e73a8c90daabd48f308d57f6bc55c8c739266ef16b446964fe16087a2f0a",
}
LABEL_IDS = {"support": 9442, "reject": 61993, "uncertain": 204081}
PER_CELL = 6
PROMPT = """Evaluate the outlined region for [CLASS]. Both views show the same radiograph: the left view is the full image and the right view is a zoom of the same region. Focus on visible evidence inside the outlined region. The outline is not evidence. Evidence elsewhere does not support this region. Use support if visible evidence supports the finding at this location; reject if the anatomy is readable and the evidence contradicts the finding at this location; uncertain if visibility or evidence is insufficient. Answer with one lowercase word: support, reject, or uncertain."""


def key(batch):
    return batch["cell"], batch["run_id"], batch["batch_ordinal"]


def sample(panel):
    buckets = defaultdict(list)
    for entry in panel:
        buckets[entry["cell"]].append(entry)
    require(len(panel) == 120 and len(buckets) == 6
            and all(len(rows) == 20 for rows in buckets.values()), "PANEL_SCOPE_MISMATCH")
    return [row for cell in sorted(buckets)
            for row in sorted(buckets[cell],
                              key=lambda item: (digest_json(["b3-single-box-v1", *key(item)]),
                                                key(item)))[:PER_CELL]]


def build(panel, images, identity_sha):
    records, requests, missing = [], {}, Counter()
    for batch in panel:
        row = dict(zip(("cell", "run_id", "batch_ordinal"), key(batch)))
        row["candidates"] = []
        candidates = [("U", item) for item in batch["u_pair_teacher_order"]] + [("H", batch["h_target"])]
        descriptions = [describe(item, images) for _, item in candidates]
        for (arm, candidate), view in zip(candidates, descriptions):
            excluded = [item["target"] for item in descriptions if item["image_id"] == view["image_id"]]
            control = nearby(view["target"], view["size"], excluded)
            prompt = PROMPT.replace("[CLASS]", TERMS[candidate["class_id"]])
            variants = {"original": {**view, "mask": None}}
            if control is not None:
                variants["target_occluded"] = {**view, "mask": view["target"]}
                variants["off_target_occluded"] = {**view, "mask": control}
            hashes = {condition: pixels_sha(render_payload("H", [item]))
                      for condition, item in variants.items()}
            if len(set(hashes.values())) < 3:
                missing[arm] += 1
                variants = {"original": variants["original"]}
            refs = {}
            for condition, item in variants.items():
                content = {"identity_sha256": identity_sha, "prompt": prompt,
                           "image_pixels_sha256": hashes[condition]}
                request = digest_json(content)
                requests.setdefault(request, {"content": content, "views": [item]})
                refs[condition] = request
            row["candidates"].append({"arm": arm, "candidate_id": candidate["candidate_id"],
                                      "requests": refs})
        records.append(row)
    return records, requests, missing


def main():
    here = Path(__file__).resolve().parent
    for name, checksum in HELPERS.items():
        locked(here / name, checksum)
    panel = json.loads(locked(WORK / "panel.json", PANEL_SHA))
    prior_plan = json.loads(locked(WORK / "request_plan.json", PLAN_SHA))
    prior = json.loads(locked(WORK / "phase_a_frozen_responses.json", ORIGINAL_SHA))
    roster = json.loads(locked(STAGE / "val_dev_roster_v0_3.json", ROSTER_SHA))
    require(all(obj["role"] == "VAL_DEV" and obj["final_test_firewall"] == "CLOSED"
                and obj["gt_read"] is False for obj in (panel, prior_plan, prior))
            and prior["plan_sha256"] == PLAN_SHA and prior_plan["panel_sha256"] == PANEL_SHA
            and panel["roster_sha256"] == ROSTER_SHA and roster["validation_role"] == "VAL_DEV"
            and prior["total_attempts"] == 836 and panel["budget_limits"] ==
            {"new_calls": 1200, "gpu_seconds": 7200, "usd": 5}, "SOURCE_BINDING_MISMATCH")
    images = {row["image_id"]: row for row in roster["initial_images"] + roster["reserve_images"]}
    require(len(images) == 180, "ROSTER_SIZE_MISMATCH")
    chosen = sample(panel["panel"])
    identity = {**prior_plan["identity"], "config": "single_box_logit_v1",
                "prompt_template_sha256": sha256(PROMPT.encode()).hexdigest(),
                "renderer": "single_box_448_full_zoom_pair_v1", "decoder": "single_forward_label_logits",
                "label_token_ids": LABEL_IDS}
    identity_sha = digest_json(identity)
    rows, requests, missing = build(chosen, images, identity_sha)
    logical = Counter()
    for row in rows:
        for candidate in row["candidates"]:
            logical[candidate["arm"]] += len(candidate["requests"])
    require(len(rows) == 36 and len(requests) <= sum(logical.values()) <= 324
            and prior["total_attempts"] + len(requests) <= panel["budget_limits"]["new_calls"],
            "BUDGET_MISMATCH")
    reserved = panel["budget_limits"]["new_calls"] - prior["total_attempts"] - len(requests)
    report = {"schema": "b3-explore-single-box-dev-request-plan/1", "role": "VAL_DEV",
              "decision_scope": "DIAGNOSTIC_ONLY", "panel_sha256": PANEL_SHA, "prior_plan_sha256": PLAN_SHA,
              "prior_responses_sha256": ORIGINAL_SHA, "prior_attempts": prior["total_attempts"],
              "prior_window_elapsed_seconds": prior["window_elapsed_seconds"],
              "prior_estimated_window_usd": prior["estimated_window_usd"],
              "roster_sha256": ROSTER_SHA, "budget_limits": panel["budget_limits"],
              "identity": identity, "identity_sha256": identity_sha, "prompt_template": PROMPT,
              "logical_requests": dict(logical), "missing_control_pairs": dict(missing),
              "unallocated_calls": reserved, "records": rows, "requests": requests,
              "gt_read": False, "new_vlm_calls": 0, "final_test_firewall": "CLOSED"}
    out = WORK / "single_box_logit_request_plan.json"
    blob = json_bytes(report)
    publish(out, blob)
    print(f"B3_SINGLE_BOX_FREEZE=PASS BATCHES={len(rows)} LOGICAL={dict(logical)} "
          f"UNIQUE={len(requests)} UNALLOCATED={reserved} MISSING_CONTROL_PAIRS={dict(missing)} "
          f"SHA256={sha256(blob).hexdigest()} VLM_CALLS=0 GT_READ=0 FINAL_TEST=CLOSED PATH={out}")


if __name__ == "__main__":
    main()
