"""Reparse sealed DEV responses with one terminal-marker normalization, without inference."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

WORK = Path("/workspace/ssod/staging/b3_ssl_vlm/dev_uh_explore_v1")
PLAN_SHA = "af81d45d1d28964af273b71745fdc2eeb3ec25468fc2a55bf8852f315a5938e2"
RAW_SHA = "557224f254994376defeccc8de60102c6f2dc8ac3432e3e8171f04c5d4ac0527"
RUNNER_SHA = "84598ec49c5c970a4c6e2761db23eaea2dd841ced4bad65448a0414179ecf5ad"
COUNTS = {"U": 476, "H": 360}
MARKER = "<end_of_turn>"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def locked(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, f"SHA256_MISMATCH {path}")
    return raw


def normalize(raw):
    text = raw.rstrip()
    if text.endswith(MARKER):
        return text[:-len(MARKER)].rstrip(), True
    return raw, False


def recover(plan, source, load_receipt, parser):
    requests = plan["requests"]
    require(Counter(item["arm"] for item in requests.values()) == COUNTS
            and len(source["records"]) == source["total_attempts"] == sum(COUNTS.values()),
            "SOURCE_POPULATION_MISMATCH")
    result, seen = [], set()
    for row in source["records"]:
        key, arm = row["request_sha256"], row["arm"]
        require(isinstance(key, str) and re.fullmatch(r"[0-9a-f]{64}", key)
                and key in requests and key not in seen and arm == requests[key]["arm"]
                and row["status"] == "invalid_schema" and row["choice"] is None
                and row["plan_sha256"] == PLAN_SHA, "SOURCE_RECORD_MISMATCH")
        seen.add(key)
        receipt = load_receipt(key)
        digest = receipt.pop("content_sha256")
        require(digest == row["receipt_sha256"] == sha256(encode(receipt)).hexdigest()
                and receipt["request_sha256"] == key and receipt["arm"] == arm
                and receipt["plan_sha256"] == PLAN_SHA and receipt["status"] == row["status"]
                and receipt["choice"] is None, "RECEIPT_MISMATCH")
        raw = receipt["raw"]
        require(isinstance(raw, str) and 0 <= receipt["seconds"] < plan["identity"]["timeout_seconds"]
                and parser(arm, raw) is None, "ORIGINAL_PARSE_MISMATCH")
        normalized, removed = normalize(raw)
        choice = parser(arm, normalized) if removed else None
        result.append({**row, "source_status": row["status"], "terminal_marker_removed": removed,
                       "status": "valid" if choice is not None else "invalid_schema", "choice": choice})
    require(seen == set(requests), "REQUEST_COVERAGE_MISMATCH")
    return result


def publish(path, blob):
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(blob)
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            require(path.read_bytes() == blob, "EXISTING_RECOVERY_DIFFERS")


def main():
    locked(Path(__file__).with_name("run_b3_explore_dev.py"), RUNNER_SHA)
    from run_b3_explore_dev import parse

    plan = json.loads(locked(WORK / "request_plan.json", PLAN_SHA))
    source = json.loads(locked(WORK / "phase_a_frozen_responses.json", RAW_SHA))
    require(plan["role"] == source["role"] == "VAL_DEV"
            and plan["gt_read"] is source["gt_read"] is False
            and plan["final_test_firewall"] == source["final_test_firewall"] == "CLOSED"
            and source["plan_sha256"] == PLAN_SHA and plan["panel_sha256"] == source["panel_sha256"],
            "RECOVERY_SCOPE_MISMATCH")
    records = recover(plan, source, lambda key: json.loads((WORK / "responses" / f"{key}.json").read_bytes()), parse)
    statuses = {arm: dict(Counter(row["status"] for row in records if row["arm"] == arm)) for arm in COUNTS}
    choices = {arm: dict(Counter(row["choice"] for row in records if row["arm"] == arm and row["choice"] is not None))
               for arm in COUNTS}
    recovered = {arm: statuses[arm].get("valid", 0) for arm in COUNTS}
    report = {"schema": "b3-uh-explore-dev-recovered-responses/1", "role": "VAL_DEV",
              "plan_sha256": PLAN_SHA, "raw_responses_sha256": RAW_SHA, "parser_runner_sha256": RUNNER_SHA,
              "normalization": "remove_one_exact_terminal_end_of_turn_then_use_original_parser",
              "status_by_arm": statuses, "choices_by_arm": choices, "recovered_by_arm": recovered,
              "records": records, "gt_read": False, "new_vlm_calls": 0, "final_test_firewall": "CLOSED"}
    blob = encode(report)
    path = WORK / "phase_a_recovered_responses.json"
    publish(path, blob)
    print(f"B3_EXPLORE_RECOVERY=PASS RECOVERED={recovered} STATUS={statuses} CHOICES={choices} "
          f"SHA256={sha256(blob).hexdigest()} NEW_VLM_CALLS=0 GT_READ=0 FINAL_TEST=CLOSED PATH={path}")


if __name__ == "__main__":
    main()
