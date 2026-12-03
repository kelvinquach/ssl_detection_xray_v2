"""Run frozen U-only VAL_GATE requests with no training or ground-truth access."""

import argparse
from collections import Counter
from decimal import Decimal
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import signal
from time import monotonic, time

PLAN_SHA = "6b8de979975357e61d359f4a985a6489662ac3765245a8413cf4672746fd7b42"
HELPERS = {
    "freeze_b3_u_val_gate_request_plan.py": "d3e2c32b3c66dc406e8219ba49bef26816312c708ba36036e623f7b7e639ed93",
    "freeze_b3_explore_single_box_dev.py": "743727cdbdc0d0d6ea34ad6c39f7fd6b6b6a1e1ba4cac9df35b0458c94087646",
    "freeze_b3_explore_requests_dev.py": "730a24409203ff071a101f9807ae9ae2040d1fd901b87274c7056a8bdbd773b4",
    "freeze_b3_u_addition_c1_payloads.py": "deb0e73a8c90daabd48f308d57f6bc55c8c739266ef16b446964fe16087a2f0a",
    "run_b3_explore_single_box_dev.py": "e05548a5023680274161c3261995b60b0959e1d2a0f90e065afc827b43a1438a",
    "benchmark_b3_u_addition_c1.py": "118d7f43a026f1e4e51f0864b8dbf60fa202f5bc5751de99dc6d9e5278821d61",
}
BUDGET = {"new_calls": 400, "gpu_seconds": 3600, "usd": 2}
VALID_CONTROLS = {"original", "target_occluded", "off_target_occluded"}


class TimeBudgetEnded(Exception):
    pass


def timeout(_signal, _frame):
    raise TimeBudgetEnded


def require(ok, message):
    if not ok:
        raise ValueError(message)


def request_order(records, requests):
    require(len(records) == 123, "VALIDATION_BATCH_COUNT_MISMATCH")
    originals, controls = [], []
    seen_batches = set()
    for row in records:
        batch_id = row["cell"], row["run_id"], row["batch_ordinal"]
        require(batch_id not in seen_batches and len(row["candidates"]) == 2, "REPEATED_OR_INVALID_BATCH")
        seen_batches.add(batch_id)
        for candidate in row["candidates"]:
            keys = candidate["requests"]
            require(set(keys) in ({"original"}, VALID_CONTROLS), "INVALID_CONDITION_SET")
            originals.append(keys["original"])
            controls.extend(keys[key] for key in ("target_occluded", "off_target_occluded") if key in keys)
    ordered = list(dict.fromkeys(originals + controls))
    require(len(originals) == len(set(originals)) == 246
            and len(controls) == 132 and len(ordered) == len(requests) == 378
            and set(ordered) == set(requests), "REQUEST_POPULATION_MISMATCH")
    return ordered, set(originals)


def main(hourly):
    here = Path(__file__).resolve().parent
    for name, digest in HELPERS.items():
        require(sha256((here / name).read_bytes()).hexdigest() == digest, f"HELPER_SHA_MISMATCH {name}")

    from benchmark_b3_u_addition_c1 import SNAPSHOT, verify_weights
    from freeze_b3_explore_single_box_dev import LABEL_IDS
    from freeze_b3_u_addition_c1_payloads import RUNTIME, digest_json, json_bytes, pixels_sha, publish
    from freeze_b3_u_val_gate_request_plan import DEV_CONFIG_SHA, IMAGES_SHA, PREFLIGHT_SHA, ROSTER_SHA, WORK, locked, render_request
    from run_b3_explore_single_box_dev import cap_seconds, prepare

    plan = locked(WORK / "request_plan.json", PLAN_SHA)
    identity, requests = plan["identity"], plan["requests"]
    require(plan["role"] == identity["role"] == "VAL_GATE" and plan["val_gate"] == "AUTHORIZED"
            and plan["gt_read"] is False and plan["new_vlm_calls"] == 0
            and plan["h_vlm_enabled"] is False and plan["final_test_firewall"] == "CLOSED"
            and plan["preflight_plan_sha256"] == PREFLIGHT_SHA and plan["roster_sha256"] == ROSTER_SHA
            and plan["image_manifest_sha256"] == IMAGES_SHA and plan["dev_config_sha256"] == DEV_CONFIG_SHA
            and plan["visual_complete"] == 33 and plan["visual_selected"] == 36
            and plan["original_logical_requests"] == 246 and plan["unique_requests"] == 378
            and plan["budget"] == BUDGET and identity["automatic_retries"] == 0
            and identity["label_token_ids"] == LABEL_IDS and identity["runtime"] == RUNTIME
            and digest_json(identity) == plan["identity_sha256"], "PLAN_SCOPE_MISMATCH")
    keys, original = request_order(plan["records"], requests)
    for key, request in requests.items():
        require(digest_json(request["content"]) == key
                and request["content"]["identity_sha256"] == plan["identity_sha256"], "REQUEST_SHA_MISMATCH")
    require({pkg: version(pkg) for pkg in RUNTIME} == RUNTIME, "RUNTIME_MISMATCH")

    cap = cap_seconds(BUDGET, Decimal(0), Decimal(0), hourly)
    guard = identity["timeout_seconds"]
    require(0 < guard <= 60 and cap > guard, "TIME_BUDGET_TOO_SMALL")
    attempts, cache = WORK / "attempts", WORK / "responses"
    for directory in (attempts, cache):
        directory.mkdir(exist_ok=True)

    frozen = WORK / "phase_a_frozen_logits.json"
    window_file = WORK / "time_window.json"
    with (WORK / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spent = {path.stem for path in attempts.glob("*.json")}
        cached = {path.stem for path in cache.glob("*.json")}
        require(cached <= spent <= set(keys), "CACHE_SCOPE_MISMATCH")
        if frozen.exists():
            raw = frozen.read_bytes()
            doc = json.loads(raw)
            require(doc["plan_sha256"] == PLAN_SHA and doc["forwards"] == len(spent) == 378,
                    "FROZEN_REPORT_SCOPE_MISMATCH")
            print(f"B3_U_VAL_GATE_INFERENCE=ALREADY_FROZEN SHA256={sha256(raw).hexdigest()}", flush=True)
            return 0
        terms = {"plan_sha256": PLAN_SHA, "hourly_usd": str(hourly), "cap_seconds": cap}
        if window_file.exists():
            window = json.loads(window_file.read_bytes())
            require(all(window[k] == v for k, v in terms.items()), "TIME_WINDOW_MISMATCH")
        else:
            require(not spent, "MISSING_TIME_WINDOW")
            window = {**terms, "started_unix": time()}
            publish(window_file, json_bytes(window))

        remaining = window["started_unix"] + cap - time()
        deadline = monotonic() + remaining
        print(f"B3_U_VAL_GATE_INPUT=PASS REQUESTS={len(keys)} ORIGINALS={len(original)} "
              f"CAP_SECONDS={cap} ATTEMPTS_PRESENT={len(spent)}", flush=True)
        if len(spent) < len(keys):
            if remaining <= guard:
                print("B3_U_VAL_GATE_INFERENCE=HOLD REASON=TIME_BUDGET", flush=True)
                return 2
            signal.signal(signal.SIGALRM, timeout)
            signal.setitimer(signal.ITIMER_REAL, remaining)

        score = None
        records = []
        new_forwards = 0
        try:
            for key in keys:
                request = requests[key]
                claim = {"plan_sha256": PLAN_SHA, "request_sha256": key}
                marker, path = attempts / (key + ".json"), cache / (key + ".json")
                if key not in spent:
                    if score is None:
                        verify_weights(identity)
                        make_inputs, score = prepare(identity, {item["content"]["prompt"]
                                                               for item in requests.values()}, SNAPSHOT)
                    image = render_request(request["view"])
                    require(pixels_sha(image) == request["content"]["image_pixels_sha256"], "PIXEL_HASH_MISMATCH")
                    inputs = make_inputs(image, request["content"]["prompt"])
                    if monotonic() + guard >= deadline:
                        raise TimeBudgetEnded
                    publish(marker, json_bytes(claim))
                    spent.add(key)
                    new_forwards += 1
                    logits, seconds = score(inputs)
                    status = "valid" if seconds < guard else "timeout"
                    receipt = {**claim, "seconds": seconds, "status": status,
                               "logits": logits if status == "valid" else None}
                    publish(path, json_bytes({**receipt, "content_sha256": digest_json(receipt)}))
                    cached.add(key)

                require(marker.read_bytes() == json_bytes(claim), "ATTEMPT_RECORD_MISMATCH")
                if key in cached:
                    receipt = json.loads(path.read_bytes())
                    checksum = receipt.pop("content_sha256")
                    require(digest_json(receipt) == checksum and all(receipt[k] == v for k, v in claim.items()),
                            "RECEIPT_HASH_MISMATCH")
                    status, logits = receipt["status"], receipt["logits"]
                    require((status == "valid" and set(logits or {}) == set(LABEL_IDS)
                             and all(isfinite(value) for value in logits.values()))
                            or (status == "timeout" and logits is None), "INVALID_LOGIT_RECEIPT")
                else:
                    status, logits, checksum = "interrupted", None, None
                records.append({**claim, "receipt_sha256": checksum, "original": key in original,
                                "status": status, "logits": logits})
                if len(records) % 40 == 0 or len(records) == len(keys):
                    print(f"B3_U_VAL_GATE_PROGRESS={len(records)}/{len(keys)} NEW_FORWARDS={new_forwards}", flush=True)
        except TimeBudgetEnded:
            print(f"B3_U_VAL_GATE_INFERENCE=HOLD REASON=TIME_BUDGET DURABLE_ATTEMPTS={len(spent)} "
                  f"RECEIPTS={len(cached)} GT_READ=0 FINAL_TEST=CLOSED", flush=True)
            return 2
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

        status = dict(Counter(row["status"] for row in records))
        original_valid = sum(row["original"] and row["status"] == "valid" for row in records)
        elapsed = max(0, time() - window["started_unix"])
        report = {"schema": "b3-u-only-val-gate-logits/1", "role": "VAL_GATE",
                  "plan_sha256": PLAN_SHA, "forwards": len(spent), "status_counts": status,
                  "original_valid": original_valid, "window": window,
                  "elapsed_seconds": round(elapsed, 3), "estimated_usd": round(elapsed * float(hourly) / 3600, 4),
                  "gt_read": False, "final_test_firewall": "CLOSED", "records": records}
        blob = json_bytes(report)
        publish(frozen, blob)
        print(f"B3_U_VAL_GATE_INFERENCE=FROZEN FORWARDS={len(spent)} STATUS={status} "
              f"ORIGINAL_VALID={original_valid}/246 SHA256={sha256(blob).hexdigest()} GT_READ=0 "
              f"FINAL_TEST=CLOSED PATH={frozen}", flush=True)
        return 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--hourly-usd", required=True, type=Decimal)
    raise SystemExit(main(cli.parse_args().hourly_usd))
