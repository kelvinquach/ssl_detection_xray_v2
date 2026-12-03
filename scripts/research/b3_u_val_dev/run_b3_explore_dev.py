"""Execute the sealed VAL_DEV U/H requests with durable, non-retrying receipts."""

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import signal
from time import monotonic, time

PLAN_SHA = "af81d45d1d28964af273b71745fdc2eeb3ec25468fc2a55bf8852f315a5938e2"
PANEL_SHA = "fd92bf1ea2d5cae00b7fde1078cff222bf80fb38699c02eaae3380078e808dd5"
HELPERS = {
    "freeze_b3_explore_requests_dev.py": "730a24409203ff071a101f9807ae9ae2040d1fd901b87274c7056a8bdbd773b4",
    "freeze_b3_u_addition_c1_payloads.py": "deb0e73a8c90daabd48f308d57f6bc55c8c739266ef16b446964fe16087a2f0a",
    "benchmark_b3_u_addition_c1.py": "118d7f43a026f1e4e51f0864b8dbf60fa202f5bc5751de99dc6d9e5278821d61",
}
COUNTS = {"U": 476, "H": 360}
BUDGET = {"new_calls": 1200, "gpu_seconds": 7200, "usd": 5}
CHOICES = {"U": {"A", "B", "abstain"}, "H": {"keep", "remove", "abstain"}}


class DeadlineReached(Exception):
    pass


def expire(_signum, _frame):
    raise DeadlineReached


def parse(arm, raw):
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        pairs = json.loads(text, object_pairs_hook=list)
    except (ValueError, RecursionError):
        return None
    if (type(pairs) is list and len(pairs) == 1 and type(pairs[0]) is tuple
            and pairs[0][0] == "choice" and type(pairs[0][1]) is str
            and pairs[0][1] in CHOICES[arm]):
        return pairs[0][1]
    return None


def classify(arm, raw, seconds, timeout):
    if seconds >= timeout:
        return "timeout", None
    choice = parse(arm, raw)
    return ("valid", choice) if choice is not None else ("invalid_schema", None)


def hourly_rate(value):
    try:
        rate = Decimal(value)
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError("Expected a positive USD/hour rate") from error
    if not rate.is_finite() or rate <= 0:
        raise argparse.ArgumentTypeError("Expected a positive USD/hour rate")
    return rate


def request_order(records):
    # Keep arms and controls grouped by batch so progress is interpretable if interrupted.
    return list(dict.fromkeys(ref["request_sha256"] for row in records for arm in ("U", "H")
                              for ref in row[arm].values()))


def main(rate):
    here = Path(__file__).resolve().parent
    for name, expected in HELPERS.items():
        if sha256((here / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"HELPER_SHA256_MISMATCH {name}")

    from benchmark_b3_u_addition_c1 import model_runner, verify_weights
    from freeze_b3_explore_requests_dev import WORK, render_payload
    from freeze_b3_u_addition_c1_payloads import (
        RUNTIME, digest_json, json_bytes, locked, pixels_sha, publish, require,
    )

    plan = json.loads(locked(WORK / "request_plan.json", PLAN_SHA))
    locked(WORK / "panel.json", PANEL_SHA)
    identity, requests = plan["identity"], plan["requests"]
    keys = request_order(plan["records"])
    require(plan["role"] == "VAL_DEV" and plan["panel_sha256"] == PANEL_SHA
            and plan["final_test_firewall"] == "CLOSED" and plan["gt_read"] is False
            and plan["new_vlm_calls"] == 0 and plan["budget_limits"] == BUDGET
            and plan["identity_sha256"] == digest_json(identity) and identity["automatic_retries"] == 0
            and identity["runtime"] == RUNTIME and 0 < identity["timeout_seconds"] <= 60
            and plan["unique_requests"] == COUNTS and len(plan["records"]) == 120
            and Counter(row["arm"] for row in requests.values()) == COUNTS
            and set(keys) == set(requests) and len(keys) <= BUDGET["new_calls"],
            "EXPLORE_PLAN_MISMATCH")
    for key, row in requests.items():
        require(digest_json(row["content"]) == key
                and row["content"]["identity_sha256"] == plan["identity_sha256"],
                "REQUEST_SHA_MISMATCH")
    require({package: version(package) for package in RUNTIME} == RUNTIME, "RUNTIME_MISMATCH")
    timeout = identity["timeout_seconds"]
    cap = int(min(Decimal(BUDGET["gpu_seconds"]), Decimal(3600*BUDGET["usd"]) / rate))
    require(cap > timeout, "INSUFFICIENT_TIME_BUDGET")

    cache, spent = WORK / "responses", WORK / "attempts"
    frozen = WORK / "phase_a_frozen_responses.json"
    cache.mkdir(exist_ok=True)
    spent.mkdir(exist_ok=True)
    with (WORK / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempts = {path.stem for path in spent.glob("*.json")}
        cached = {path.stem for path in cache.glob("*.json")}
        require(cached <= attempts <= set(keys), "REQUEST_CACHE_SCOPE_MISMATCH")
        if frozen.exists():
            raw = frozen.read_bytes()
            prior = json.loads(raw)
            require(prior["plan_sha256"] == PLAN_SHA and prior["total_attempts"] == len(attempts) == len(keys),
                    "FROZEN_REPORT_COVERAGE_MISMATCH")
            print(f"B3_EXPLORE_INFERENCE=ALREADY_FROZEN SHA256={sha256(raw).hexdigest()}", flush=True)
            return 0

        window_path = WORK / "time_window.json"
        terms = {"plan_sha256": PLAN_SHA, "hourly_usd": str(rate), "cap_seconds": cap}
        if window_path.exists():
            window = json.loads(window_path.read_bytes())
            require(all(window[k] == v for k, v in terms.items()), "TIME_WINDOW_MISMATCH")
        else:
            require(not attempts, "MISSING_TIME_WINDOW")
            window = {**terms, "started_unix": time()}
            publish(window_path, json_bytes(window))
        remaining = window["started_unix"] + cap - time()
        print(f"B3_EXPLORE_INPUT=PASS REQUESTS={len(keys)} DURABLE_ATTEMPTS={len(attempts)} "
              f"CAP_SECONDS={cap} REMAINING_SECONDS={max(0, int(remaining))}", flush=True)

        if len(attempts) < len(keys):
            if remaining <= timeout:
                print("B3_EXPLORE_INFERENCE=HOLD REASON=TIME_BUDGET", flush=True)
                return 2
            signal.signal(signal.SIGALRM, expire)
            signal.setitimer(signal.ITIMER_REAL, remaining)

        deadline = monotonic() + remaining
        records, new_calls, generate = [], 0, None
        try:
            for key in keys:
                row = requests[key]
                arm, content = row["arm"], row["content"]
                claim = {"plan_sha256": PLAN_SHA, "request_sha256": key, "arm": arm}
                ticket, path = spent / (key + ".json"), cache / (key + ".json")
                if key in attempts:
                    require(ticket.read_bytes() == json_bytes(claim), "ATTEMPT_BINDING_MISMATCH")
                else:
                    if generate is None:
                        print("B3_EXPLORE_MODEL=VERIFYING", flush=True)
                        verify_weights(identity)
                        generate = model_runner(identity)
                        print("B3_EXPLORE_MODEL=READY", flush=True)
                    image = render_payload(arm, row["views"])
                    require(pixels_sha(image) == content["image_pixels_sha256"], "RENDER_SHA_MISMATCH")
                    if monotonic() + timeout >= deadline:
                        raise DeadlineReached
                    publish(ticket, json_bytes(claim))
                    attempts.add(key)
                    new_calls += 1
                    raw, seconds, tokens = generate(image, content["prompt"])
                    status, choice = classify(arm, raw, seconds, timeout)
                    receipt = {**claim, "raw": raw, "seconds": seconds, "tokens": tokens,
                               "status": status, "choice": choice}
                    publish(path, json_bytes({**receipt, "content_sha256": digest_json(receipt)}))
                    cached.add(key)
                if key in cached:
                    receipt = json.loads(path.read_bytes())
                    checksum = receipt.pop("content_sha256")
                    require(digest_json(receipt) == checksum
                            and all(receipt[k] == v for k, v in claim.items()),
                            "RECEIPT_BINDING_MISMATCH")
                    status, choice = classify(arm, receipt["raw"], receipt["seconds"], timeout)
                    require((receipt["status"], receipt["choice"]) == (status, choice), "RECEIPT_PARSE_MISMATCH")
                else:
                    checksum, status, choice = None, "interrupted", None
                records.append({**claim, "receipt_sha256": checksum, "status": status, "choice": choice})
                if len(records) % 50 == 0 or len(records) == len(keys):
                    print(f"B3_EXPLORE_PROGRESS={len(records)}/{len(keys)} NEW_CALLS_THIS_RUN={new_calls}", flush=True)
        except DeadlineReached:
            print(f"B3_EXPLORE_INFERENCE=HOLD REASON=TIME_BUDGET DURABLE_ATTEMPTS={len(attempts)} "
                  f"RECEIPTS={len(cached)} GT_READ=0 FINAL_TEST=CLOSED", flush=True)
            return 2
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

        elapsed = max(0.0, time() - window["started_unix"])
        status_by_arm = {arm: dict(Counter(row["status"] for row in records if row["arm"] == arm))
                         for arm in CHOICES}
        report = {"schema": "b3-uh-explore-dev-frozen-responses/1", "role": "VAL_DEV",
                  "plan_sha256": PLAN_SHA, "panel_sha256": PANEL_SHA, "total_attempts": len(attempts),
                  "status_by_arm": status_by_arm, "window": window, "window_elapsed_seconds": round(elapsed, 3),
                  "estimated_window_usd": round(elapsed * float(rate) / 3600, 4),
                  "records": records, "gt_read": False, "final_test_firewall": "CLOSED"}
        blob = json_bytes(report)
        publish(frozen, blob)
        print(f"B3_EXPLORE_INFERENCE=FROZEN ATTEMPTS={len(attempts)} STATUS={status_by_arm} GT_READ=0 "
              f"FINAL_TEST=CLOSED SHA256={sha256(blob).hexdigest()} PATH={frozen}", flush=True)
        return 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--hourly-usd", type=hourly_rate, required=True)
    raise SystemExit(main(cli.parse_args().hourly_usd))
