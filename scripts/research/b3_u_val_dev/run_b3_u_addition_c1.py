"""Finish frozen C1 VAL_DEV inference, reusing the verified 50 benchmark receipts."""

from collections import Counter
from decimal import Decimal
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import signal
from time import monotonic, time

from benchmark_b3_u_addition_c1 import (
    ATTEMPTS, CACHE, FREEZER_SHA, PLAN_SHA, WORK as BENCH_DIR, file_hash, model_runner, verify_weights,
)
from freeze_b3_u_addition_c1_payloads import (
    BUDGET, OUTPUT, RUNTIME, digest_json, json_bytes, load_image, locked, parse_response,
    pixels_sha, publish, render, require,
)

BENCH_CODE_SHA = "118d7f43a026f1e4e51f0864b8dbf60fa202f5bc5751de99dc6d9e5278821d61"
BENCH_REPORT_SHA = "28d7041ee345ecbf2e0787a4319140ce74e6becb01b52b0aff55f75566fc18a9"
WORK = OUTPUT / "c1_full_v1"
COUNT = 5358


class OutOfBudget(Exception):
    pass


def stop_time(*_):
    raise OutOfBudget


def authority(plan, key):
    return {"plan_sha256": PLAN_SHA, "identity_sha256": plan["identity_sha256"],
            "request_sha256": key}


def read_receipt(path, expected, timeout):
    raw = json.loads(path.read_bytes())
    checksum = raw.pop("content_sha256")
    require(digest_json(raw) == checksum and all(raw[k] == v for k, v in expected.items()),
            f"RECEIPT_IDENTITY_MISMATCH: {path}")
    elapsed = raw["generation_seconds"]
    require(isinstance(raw["raw"], str) and isinstance(elapsed, (int, float)) and elapsed >= 0,
            f"RECEIPT_PAYLOAD_MISMATCH: {path}")
    verdict = parse_response(raw["raw"]) if elapsed < timeout else None
    status = "timeout" if elapsed >= timeout else "valid" if verdict is not None else "invalid_schema"
    require(raw["status"] == status and raw["parsed"] == (list(verdict) if verdict is not None else None),
            f"RECEIPT_PARSE_MISMATCH: {path}")
    return checksum, status, raw["parsed"]


def verify_benchmark(plan, bench):
    require(bench["schema"] == "b3-u-addition-c1-benchmark/1" and bench["role"] == "VAL_DEV"
            and bench["plan_sha256"] == PLAN_SHA and bench["gt_read"] is False
            and bench["final_test_firewall"] == "CLOSED" and bench["new_calls"] == 50
            and bench["status_counts"] == {"valid": 50}
            and bench["remaining_unique_requests"] == 5308, "BENCHMARK_AUTHORITY_MISMATCH")
    reported = {r["request_sha256"]: r["receipt_sha256"] for r in bench["records"]}
    require(len(reported) == len(bench["records"]) == 50 and set(reported) <= set(plan["requests"]),
            "BENCHMARK_REQUEST_POPULATION_MISMATCH")
    for key, expected in reported.items():
        claim = authority(plan, key)
        require((ATTEMPTS / (key + ".json")).read_bytes() == json_bytes(claim),
                "BENCHMARK_ATTEMPT_MISMATCH")
        checksum, status, _ = read_receipt(CACHE / (key + ".json"), claim, 60)
        require((checksum, status) == (expected, "valid"), "BENCHMARK_RECEIPT_MISMATCH")
    return reported


def budget(bench, already_frozen):
    rate = Decimal(bench["hourly_usd"])
    prior_seconds = Decimal(bench["prior_gpu_seconds"]) + Decimal(str(bench["session_wall_seconds"]))
    prior_usd = Decimal(bench["prior_usd"]) + Decimal(str(bench["session_wall_seconds"])) * rate / 3600
    require(rate == Decimal("0.48") and prior_seconds < 10800 and prior_usd < 10
            and bench["estimated_full_seconds_with_prior"] <= 10800
            and bench["estimated_full_usd_with_prior"] <= 10, "C1_BUDGET_NOT_FEASIBLE")
    cap = int(min(10800 - prior_seconds, (10 - prior_usd) * 3600 / rate))
    seal = {"plan_sha256": PLAN_SHA, "benchmark_sha256": BENCH_REPORT_SHA,
            "hourly_usd": str(rate), "prior_seconds_including_benchmark": str(prior_seconds),
            "prior_usd_including_benchmark": str(prior_usd), "initial_cap_seconds": cap}
    path = WORK / "budget_window.json"
    if not path.exists():
        publish(path, json_bytes({**seal, "deadline_unix": time() + cap}))
    saved = json.loads(path.read_bytes())
    require(all(saved[k] == v for k, v in seal.items()), "C1_BUDGET_WINDOW_MISMATCH")
    if already_frozen:
        return saved, None
    remaining = saved["deadline_unix"] - time()
    if remaining <= 0:
        raise OutOfBudget
    signal.signal(signal.SIGALRM, stop_time)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    return saved, monotonic() + remaining


def run():
    home = Path(__file__).resolve().parent
    locked(home / "benchmark_b3_u_addition_c1.py", BENCH_CODE_SHA)
    locked(home / "freeze_b3_u_addition_c1_payloads.py", FREEZER_SHA)
    plan = json.loads(locked(OUTPUT / "c1_frozen_payload_plan.json", PLAN_SHA))
    identity = plan["identity"]
    requests = plan["requests"]
    require(plan["role"] == "VAL_DEV" and not plan["val_gt_read"]
            and plan["final_test_firewall"] == "CLOSED" and plan["limits"] == BUDGET
            and len(requests) == plan["unique_calls"] == COUNT <= BUDGET["max_new_calls"]
            and plan["identity_sha256"] == digest_json(identity)
            and identity["runtime"] == RUNTIME and identity["timeout_seconds"] == 60
            and identity["automatic_retries"] == 0, "C1_FULL_PLAN_MISMATCH")
    require({package: version(package) for package in RUNTIME} == RUNTIME, "C1_RUNTIME_MISMATCH")
    keys = {key for row in plan["records"] for key in row["requests"].values()}
    require(keys == set(requests) and len(plan["records"]) == 1786, "FULL_REQUEST_COVERAGE_MISMATCH")
    bench = json.loads(locked(BENCH_DIR / "benchmark_report.json", BENCH_REPORT_SHA))
    verified_sample = verify_benchmark(plan, bench)
    attempts = {p.stem for p in ATTEMPTS.glob("*.json")}
    cached = {p.stem for p in CACHE.glob("*.json")}
    require(set(verified_sample) <= cached <= attempts <= keys, "C1_CACHE_SCOPE_MISMATCH")

    result_path = WORK / "phase_a_frozen_responses.json"
    records = []
    new = 0
    model = None
    decoded_source = None
    source_key = None
    window = None
    try:
        window, deadline = budget(bench, result_path.exists())
        print(f"B3_ADD_C1_FULL_INPUT=PASS BENCHMARK_REUSED=50 CACHE_PRESENT={len(cached)} "
              f"TOTAL={COUNT} INITIAL_CAP_SECONDS={window['initial_cap_seconds']}", flush=True)
        for key, request in sorted(requests.items(), key=lambda pair: (pair[1]["source_path"], pair[0])):
            content = request["content"]
            require(digest_json(content) == key and content["identity_sha256"] == plan["identity_sha256"],
                    "C1_REQUEST_HASH_MISMATCH")
            claim = authority(plan, key)
            path = CACHE / (key + ".json")
            marker = ATTEMPTS / (key + ".json")
            if key in attempts:
                require(marker.read_bytes() == json_bytes(claim), f"C1_ATTEMPT_MISMATCH: {key}")
            if key not in cached and key not in attempts:
                require(deadline is not None, "FROZEN_REPORT_MISSING_RECEIPT")
                if model is None:
                    print("B3_ADD_C1_FULL_MODEL=VERIFYING", flush=True)
                    verify_weights(identity)
                    model = model_runner(identity)
                    print("B3_ADD_C1_FULL_MODEL=READY", flush=True)
                source = request["source_path"], request["source_sha256"]
                if source != source_key:
                    _, decoded_source = load_image({"path": source[0], "sha256": source[1]})
                    source_key = source
                target = tuple(request["target_xyxy"])
                mask = None if request["mask_xyxy"] is None else tuple(request["mask_xyxy"])
                image = render(decoded_source, target, mask, request["mask_gray"])
                require(pixels_sha(image) == content["image_pixels_sha256"], "C1_RENDER_HASH_MISMATCH")
                if monotonic() + identity["timeout_seconds"] >= deadline:
                    raise OutOfBudget
                publish(marker, json_bytes(claim))
                attempts.add(key)
                tick = monotonic()
                raw, elapsed, tokens = model(image, content["prompt"])
                wall = monotonic() - tick
                verdict = parse_response(raw) if elapsed < identity["timeout_seconds"] else None
                status = ("timeout" if elapsed >= identity["timeout_seconds"] else
                          "valid" if verdict is not None else "invalid_schema")
                receipt = {**claim, "raw": raw, "parsed": verdict, "status": status,
                           "generation_seconds": elapsed, "request_wall_seconds": wall, "generated_tokens": tokens}
                publish(path, json_bytes({**receipt, "content_sha256": digest_json(receipt)}))
                cached.add(key)
                new += 1
            if key in cached:
                checksum, status, verdict = read_receipt(path, claim, identity["timeout_seconds"])
            else:
                checksum, status, verdict = None, "interrupted", None
            records.append({"request_sha256": key, "receipt_sha256": checksum,
                            "status": status, "verdict": verdict})
            if len(records) % 100 == 0 or len(records) == COUNT:
                print(f"B3_ADD_C1_FULL_PROGRESS={len(records)}/{COUNT} NEW_CALLS_THIS_RUN={new} "
                      f"DURABLE_ATTEMPTS={len(attempts)}", flush=True)
    except OutOfBudget:
        print(f"B3_ADD_C1_FULL=HOLD REASON=BUDGET COMPLETED={len(cached)}/{COUNT} "
              f"DURABLE_ATTEMPTS={len(attempts)} GT_READ=0 FINAL_TEST=CLOSED", flush=True)
        return 2
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

    require(len(records) == len(attempts) == COUNT, "C1_PHASE_A_COUNT_MISMATCH")
    statuses = dict(Counter(row["status"] for row in records))
    status_by_key = {row["request_sha256"]: row["status"] for row in records}
    primary = [row["requests"]["original"] for row in plan["records"]]
    primary_failures = sum(status_by_key[key] != "valid" for key in primary)
    decision = "READY_FOR_VAL_DEV_PHASE_B" if 100 * primary_failures <= 2 * len(primary) else "HOLD_PRIMARY_SCHEMA"
    if result_path.exists():
        observed = json.loads(result_path.read_bytes())["budget_accounting"]
    else:
        elapsed = max(0, time() - (window["deadline_unix"] - window["initial_cap_seconds"]))
        total = float(window["prior_seconds_including_benchmark"]) + elapsed
        estimated_usd = float(window["prior_usd_including_benchmark"]) + elapsed * float(window["hourly_usd"]) / 3600
        observed = {"full_window_seconds_including_interruptions": round(elapsed, 3),
                    "cumulative_budget_seconds": round(total, 3),
                    "estimated_instance_usd_at_locked_rate": round(estimated_usd, 4)}
    report = {"schema": "b3-u-addition-c1-frozen-responses/1", "role": "VAL_DEV",
              "plan_sha256": PLAN_SHA, "benchmark_sha256": BENCH_REPORT_SHA,
              "budget_window_sha256": digest_json(window), "budget_accounting": observed,
              "benchmark_responses_reused": len(verified_sample), "total_c1_attempts": len(attempts),
              "primary_requests": len(primary), "primary_unresolved": primary_failures,
              "statuses": statuses, "records": records, "decision": decision,
              "gt_read": False, "final_test_firewall": "CLOSED"}
    payload = json_bytes(report)
    publish(result_path, payload)
    print(f"B3_ADD_C1_FULL=PASS DECISION={decision} ATTEMPTS={len(attempts)} BENCHMARK_REUSED=50 "
          f"STATUS={statuses} PRIMARY_UNRESOLVED={primary_failures}/{len(primary)} GT_READ=0 "
          f"BUDGET_SECONDS={observed['cumulative_budget_seconds']} "
          f"EST_USD={observed['estimated_instance_usd_at_locked_rate']} "
          f"SHA256={sha256(payload).hexdigest()} PATH={result_path}", flush=True)
    return 0


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / ".run.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(run())
