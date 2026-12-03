"""Run the frozen VAL_DEV rubric diagnostic with durable, no-retry receipts."""

from collections import Counter
from decimal import Decimal
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import signal
from time import monotonic, time

PLAN_SHA = "bfc487162f5b88dc0224b0f1f4e5fdf77a76518d8052be1f67a110284b6adfbf"
PROMPT_SHA = "931a54895296f103d0b74e74d715e3015e0b2616a8a47df015fff45566c4d254"
HELPERS = {
    "freeze_b3_u_addition_c1_payloads.py": "deb0e73a8c90daabd48f308d57f6bc55c8c739266ef16b446964fe16087a2f0a",
    "benchmark_b3_u_addition_c1.py": "118d7f43a026f1e4e51f0864b8dbf60fa202f5bc5751de99dc6d9e5278821d61",
    "run_b3_u_addition_c1.py": "ccf829b2aa57cf8619e12cf6e2bb10b0ae9210762c023db94362457d00643f59",
}
COUNT = 594
SESSION_CAP_SECONDS = 1200


class TimeBudgetExceeded(Exception):
    pass


def expire(_signum, _frame):
    raise TimeBudgetExceeded


def available_seconds(limits, prior, rate):
    hours_cap = Decimal(limits["max_gpu_hours"]) * 3600
    prior_seconds = Decimal(str(prior["cumulative_budget_seconds"]))
    prior_usd = Decimal(str(prior["estimated_instance_usd_at_locked_rate"]))
    return min(SESSION_CAP_SECONDS, int(hours_cap - prior_seconds),
               int((Decimal(limits["max_usd"]) - prior_usd) * 3600 / rate))


def main():
    home = Path(__file__).resolve().parent
    for name, expected in HELPERS.items():
        if sha256((home / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"HELPER_SHA256_MISMATCH {name}")

    from benchmark_b3_u_addition_c1 import model_runner, verify_weights
    from freeze_b3_u_addition_c1_payloads import (
        BUDGET, CONDITIONS, OUTPUT, RUNTIME, digest_json, json_bytes, load_image,
        locked, parse_response, pixels_sha, publish, render, require,
    )
    from run_b3_u_addition_c1 import read_receipt

    work = OUTPUT / "rubric_dev_v1"
    plan = json.loads(locked(work / "request_plan.json", PLAN_SHA))
    identity = plan["identity"]
    requests = plan["requests"]
    require(plan["role"] == "VAL_DEV" and plan["decision_scope"] == "DIAGNOSTIC_ONLY"
            and plan["final_test_firewall"] == "CLOSED" and plan["h_vlm_enabled"] is False
            and plan["gt_read"] is False and plan["new_vlm_calls"] == 0
            and plan["limits"] == BUDGET and plan["prior_new_calls"] == 5358
            and plan["planned_new_calls"] == len(requests) == COUNT
            and plan["prior_new_calls"] + COUNT + 48 == BUDGET["max_new_calls"]
            and identity["automatic_retries"] == 0 and identity["runtime"] == RUNTIME
            and plan["identity_sha256"] == digest_json(identity)
            and identity["prompt_template_sha256"] == plan["prompt_template_sha256"]
            == sha256(plan["prompt_template"].encode()).hexdigest() == PROMPT_SHA,
            "RUBRIC_PLAN_MISMATCH")
    require(all(set(row["requests"]) == set(CONDITIONS) for row in plan["records"])
            and len(plan["records"]) == 198
            and {key for row in plan["records"] for key in row["requests"].values()} == set(requests),
            "RUBRIC_REQUEST_POPULATION_MISMATCH")
    for key, request in requests.items():
        content = request["content"]
        require(digest_json(content) == key
                and content["identity_sha256"] == plan["identity_sha256"], "RUBRIC_REQUEST_HASH_MISMATCH")
    require({pkg: version(pkg) for pkg in RUNTIME} == RUNTIME, "RUBRIC_RUNTIME_MISMATCH")

    rate = Decimal("0.48")
    cap = available_seconds(plan["limits"], plan["prior_budget_accounting"], rate)
    require(cap > identity["timeout_seconds"], "RUBRIC_TIME_BUDGET_EXHAUSTED")
    cache, attempts = work / "responses", work / "attempts"
    cache.mkdir(exist_ok=True)
    attempts.mkdir(exist_ok=True)
    report_path, window_path = work / "phase_a_frozen_responses.json", work / "time_window.json"

    with (work / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempted = {path.stem for path in attempts.glob("*.json")}
        cached = {path.stem for path in cache.glob("*.json")}
        require(cached <= attempted <= set(requests), "RUBRIC_CACHE_SCOPE_MISMATCH")
        if report_path.exists():
            require(len(attempted) == COUNT, "RUBRIC_REPORT_MISSING_ATTEMPTS")
            print(f"RUBRIC_DEV_INFERENCE=ALREADY_FROZEN SHA256={sha256(report_path.read_bytes()).hexdigest()}")
            return 0

        if window_path.exists():
            window = json.loads(window_path.read_bytes())
            require(window["plan_sha256"] == PLAN_SHA and window["cap_seconds"] == cap,
                    "RUBRIC_TIME_WINDOW_MISMATCH")
        else:
            require(not attempted, "RUBRIC_MISSING_TIME_WINDOW")
            window = {"plan_sha256": PLAN_SHA, "started_unix": time(), "cap_seconds": cap}
            publish(window_path, json_bytes(window))
        remaining = window["started_unix"] + cap - time()
        print(f"RUBRIC_DEV_INPUT=PASS REQUESTS={COUNT} CACHE_PRESENT={len(cached)} "
              f"CAP_SECONDS={cap} REMAINING_SECONDS={max(0, int(remaining))}", flush=True)
        if len(attempted) < COUNT and remaining <= identity["timeout_seconds"]:
            print("RUBRIC_DEV_INFERENCE=HOLD REASON=TIME_BUDGET", flush=True)
            return 2
        if len(attempted) < COUNT:
            signal.signal(signal.SIGALRM, expire)
            signal.setitimer(signal.ITIMER_REAL, remaining)

        result = []
        model = None
        decoded = None
        last_source = None
        new_calls = 0
        deadline = monotonic() + remaining
        try:
            for key, request in sorted(requests.items(), key=lambda item: (item[1]["source_path"], item[0])):
                claim = {"plan_sha256": PLAN_SHA, "identity_sha256": plan["identity_sha256"],
                         "request_sha256": key}
                marker, receipt_path = attempts / (key + ".json"), cache / (key + ".json")
                content = request["content"]
                if key in attempted:
                    require(marker.read_bytes() == json_bytes(claim), "RUBRIC_ATTEMPT_MISMATCH")
                else:
                    if model is None:
                        print("RUBRIC_DEV_MODEL=VERIFYING", flush=True)
                        verify_weights(identity)
                        model = model_runner(identity)
                        print("RUBRIC_DEV_MODEL=READY", flush=True)
                    source = request["source_path"], request["source_sha256"]
                    if source != last_source:
                        _, decoded = load_image({"path": source[0], "sha256": source[1]})
                        last_source = source
                    mask = request["mask_xyxy"]
                    image = render(decoded, tuple(request["target_xyxy"]),
                                   None if mask is None else tuple(mask), request["mask_gray"])
                    require(pixels_sha(image) == content["image_pixels_sha256"], "RUBRIC_RENDER_MISMATCH")
                    if monotonic() + identity["timeout_seconds"] >= deadline:
                        raise TimeBudgetExceeded
                    publish(marker, json_bytes(claim))
                    attempted.add(key)
                    new_calls += 1
                    raw, elapsed, tokens = model(image, content["prompt"])
                    parsed = parse_response(raw) if elapsed < identity["timeout_seconds"] else None
                    status = ("timeout" if elapsed >= identity["timeout_seconds"] else
                              "valid" if parsed is not None else "invalid_schema")
                    receipt = {**claim, "raw": raw, "parsed": parsed, "status": status,
                               "generation_seconds": elapsed, "generated_tokens": tokens}
                    publish(receipt_path, json_bytes({**receipt, "content_sha256": digest_json(receipt)}))
                    cached.add(key)
                if key in cached:
                    checksum, status, verdict = read_receipt(receipt_path, claim, identity["timeout_seconds"])
                else:
                    checksum, status, verdict = None, "interrupted", None
                result.append({"request_sha256": key, "receipt_sha256": checksum,
                               "status": status, "verdict": verdict})
                if len(result) % 50 == 0 or len(result) == COUNT:
                    print(f"RUBRIC_DEV_PROGRESS={len(result)}/{COUNT} NEW_CALLS_THIS_RUN={new_calls}", flush=True)
        except TimeBudgetExceeded:
            print(f"RUBRIC_DEV_INFERENCE=HOLD REASON=TIME_BUDGET RECEIPTS={len(cached)}/{COUNT} "
                  f"DURABLE_ATTEMPTS={len(attempted)} GT_READ=0 FINAL_TEST=CLOSED", flush=True)
            return 2
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

        elapsed = max(0, time() - window["started_unix"])
        statuses = Counter(row["status"] for row in result)
        valid_keys = {row["request_sha256"] for row in result if row["status"] == "valid"}
        primary_unresolved = sum(row["requests"]["original"] not in valid_keys for row in plan["records"])
        report = {
            "schema": "b3-u-addition-rubric-dev-frozen-responses/1", "role": "VAL_DEV",
            "decision_scope": "DIAGNOSTIC_ONLY", "plan_sha256": PLAN_SHA,
            "total_attempts": len(attempted), "unallocated_call_headroom": 48,
            "status_counts": dict(statuses), "primary_unresolved": primary_unresolved,
            "window_elapsed_seconds": round(elapsed, 3), "window_cap_seconds": cap,
            "estimated_window_usd_at_locked_rate": round(float(rate) * elapsed / 3600, 4),
            "gt_read": False, "final_test_firewall": "CLOSED", "records": result,
        }
        blob = json_bytes(report)
        publish(report_path, blob)
        print(f"RUBRIC_DEV_INFERENCE=FROZEN ATTEMPTS={len(attempted)} STATUS={dict(statuses)} "
              f"PRIMARY_UNRESOLVED={primary_unresolved}/198 GT_READ=0 FINAL_TEST=CLOSED "
              f"SHA256={sha256(blob).hexdigest()} PATH={report_path}", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
