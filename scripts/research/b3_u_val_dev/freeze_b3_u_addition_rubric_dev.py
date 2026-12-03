"""Freeze the approved diagnostic prompt and VAL_DEV panel without inference."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path("/workspace/ssod/staging/b3_ssl_vlm")
DEV = ROOT / "dev_u_addition_amendment_v1"
ORACLE_SHA = "fe25801c5f9399afdba23f4e20b839ebe5f37543f205c86d47600056fdf87116"
PAYLOAD_SHA = "bb8db8cda9dd76ad22f45ab8ccc5ee422818fba926b82db52d9e346a0cb10160"
PHASE_A_SHA = "86fbef16c2431c12753e37794047a352711ea2a01a66105c6f43eefd19d57e64"
SELECTION_SHA = "73bb9fcfcaaf9c347f94d9584757f555211cbf1445c3daad1376a7613b548b5b"
CELLS = ("R50_B05", "R50_B10", "R50_B20", "SWIN_B05", "SWIN_B10", "SWIN_B20")
CONDITIONS = ("original", "target_occluded", "off_target_occluded")
TERMS = (
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity", "Nodule/Mass",
    "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
    "Pulmonary fibrosis",
)
PROMPT = """Assess whether this chest radiograph provides visible evidence of [CLASS] inside the outlined box.
Use only findings visible inside the box to decide. The outline is a location cue and is not evidence. A finding visible only outside the box does not support the candidate.
Use support with region yes only when an identifiable finding consistent with the named class is visible inside the box.
Use reject with region no when the relevant area inside the box is readable and does not show evidence of the named class.
Use uncertain with region uncertain when the relevant area is obscured, unreadable, or ambiguous. Do not infer a finding from surrounding anatomy, the outline, or the class name when the evidence inside the box is unavailable.
Return exactly one JSON object with keys "verdict" and "region". Allowed values for verdict are "support", "reject", "uncertain". Allowed values for region are "yes", "no", "uncertain". Do not include explanations or extra keys."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(value):
    return sha256(encode(value)).hexdigest()


def compact_sha(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def load(path, checksum):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == checksum, f"SHA256_MISMATCH {path}")
    data = json.loads(raw)
    require(data["role"] == "VAL_DEV", f"ROLE_MISMATCH {path}")
    return data


def select(batches):
    def batch_key(batch):
        key = [batch["cell"], batch["run_id"], batch["batch_ordinal"]]
        return compact_sha(["b3-rubric-dev-v1", *key]), tuple(key)

    selected = []
    main = [batch for batch in batches if batch["decision_scope"] == "main"]
    require(len(main) == 540 and {b["cell"] for b in main} == set(CELLS), "MAIN_SCOPE_MISMATCH")
    for cell in CELLS:
        panel = [batch for batch in main if batch["cell"] == cell]
        require(len(panel) == 90, f"CELL_SIZE_MISMATCH {cell}")
        count = 0
        for batch in sorted(panel, key=batch_key):
            ids = batch["review_candidate_ids"]
            if ids and count + len(ids) <= 33:
                selected.append([cell, batch["run_id"], batch["batch_ordinal"], ids])
                count += len(ids)
        require(count == 33, f"CELL_SELECTION_MISMATCH {cell}")
    return selected


def build_requests(payload, selected, identity_sha):
    c1_records = {tuple(row["candidate_id"]): row for row in payload["records"]}
    require(len(c1_records) == len(payload["records"]) == 1786, "C1_SHORTLIST_MISMATCH")
    records, requests = [], {}
    for cell, _, _, ids in selected:
        for candidate_id in ids:
            row = c1_records[tuple(candidate_id)]
            require(row["cell"] == cell and row["control_status"] == "PAIR_OK"
                    and set(row["requests"]) == set(CONDITIONS), "C1_TRIPLET_MISMATCH")
            cls = row["class_id"]
            require(type(cls) is int and 0 <= cls < len(TERMS), "CLASS_ID_MISMATCH")
            prompt = PROMPT.replace("[CLASS]", TERMS[cls])
            keys = {}
            for condition in CONDITIONS:
                old_key = row["requests"][condition]
                request = payload["requests"][old_key]
                old_content = request["content"]
                require(digest(old_content) == old_key and prompt != old_content["prompt"]
                        and old_content["identity_sha256"] == payload["identity_sha256"],
                        "C1_REQUEST_IDENTITY_MISMATCH")
                content = {**old_content, "identity_sha256": identity_sha, "prompt": prompt}
                new_key = digest(content)
                require(new_key not in requests and new_key not in payload["requests"],
                        "RUBRIC_REQUEST_NOT_UNIQUE")
                requests[new_key] = {**request, "content": content}
                keys[condition] = new_key
            records.append({**row, "c1_requests": row["requests"], "requests": keys})
    return records, requests


def publish(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(blob)
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            require(path.read_bytes() == blob, "EXISTING_RUBRIC_PLAN_DIFFERS")


def main():
    oracle = load(ROOT / "dev_u_oracle_v1/oracle_candidate_plan.json", ORACLE_SHA)
    payload = load(DEV / "c1_frozen_payload_plan.json", PAYLOAD_SHA)
    phase = load(DEV / "c1_full_v1/phase_a_frozen_responses.json", PHASE_A_SHA)
    require(payload["final_test_firewall"] == phase["final_test_firewall"] == "CLOSED"
            and payload["h_vlm_enabled"] is False and phase["plan_sha256"] == PAYLOAD_SHA,
            "C1_AUTHORITY_MISMATCH")
    require(digest(payload["identity"]) == payload["identity_sha256"], "C1_IDENTITY_MISMATCH")
    selected = select(oracle["batches"])
    require(len(selected) == 65 and compact_sha(selected) == SELECTION_SHA, "SELECTION_MISMATCH")

    prompt_sha = sha256(PROMPT.encode()).hexdigest()
    identity = {**payload["identity"], "config": "rubric_dev_v1", "prompt_template_sha256": prompt_sha}
    identity_sha = digest(identity)
    records, requests = build_requests(payload, selected, identity_sha)
    require(len(records) == 198 and len(requests) == 594, "RUBRIC_PANEL_MISMATCH")
    limits = payload["limits"]
    prior_calls = phase["total_c1_attempts"]
    remaining = limits["max_new_calls"] - prior_calls - len(requests)
    require(prior_calls == 5358 and remaining == 48 and identity["automatic_retries"] == 0,
            "RUBRIC_BUDGET_MISMATCH")
    per_cell = Counter(row["cell"] for row in records)
    require(per_cell == {cell: 33 for cell in CELLS}, "RUBRIC_CELL_POPULATION_MISMATCH")

    plan = {
        "schema": "b3-u-addition-rubric-dev-request-plan/1", "role": "VAL_DEV",
        "decision_scope": "DIAGNOSTIC_ONLY", "h_vlm_enabled": False,
        "identity": identity, "identity_sha256": identity_sha,
        "prompt_template": PROMPT, "prompt_template_sha256": prompt_sha,
        "c1_payload_sha256": PAYLOAD_SHA, "c1_phase_a_sha256": PHASE_A_SHA,
        "oracle_plan_sha256": ORACLE_SHA, "selection_sha256": SELECTION_SHA,
        "limits": limits, "prior_new_calls": prior_calls,
        "prior_budget_accounting": phase["budget_accounting"],
        "planned_new_calls": len(requests), "unallocated_call_headroom": remaining,
        "selected_batches": selected, "records": records, "requests": requests,
        "gt_read": False, "new_vlm_calls": 0, "final_test_firewall": "CLOSED",
    }
    blob = encode(plan)
    out = DEV / "rubric_dev_v1/request_plan.json"
    publish(out, blob)
    print(f"RUBRIC_DEV_FREEZE=PASS BATCHES={len(selected)} TRIPLETS={len(records)} "
          f"PLANNED_CALLS={len(requests)} MARGIN={remaining} PROMPT_SHA256={prompt_sha} "
          f"PLAN_SHA256={sha256(blob).hexdigest()} GT_READ=0 NEW_VLM_CALLS=0 "
          f"FINAL_TEST=CLOSED PATH={out}")


if __name__ == "__main__":
    main()
