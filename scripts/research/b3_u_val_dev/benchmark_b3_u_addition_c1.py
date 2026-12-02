"""Benchmark 50 requests from the frozen C1 plan and save reusable responses."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
from math import ceil
from pathlib import Path
import re
import signal
from statistics import mean, median
from time import monotonic, time

from freeze_b3_u_addition_c1_payloads import (
    BUDGET, CONDITIONS, INTEGRITY_PATH, OUTPUT, REVISION, RUNTIME,
    digest_json, json_bytes, load_image, locked, parse_response, pixels_sha, publish, render, require,
)

PLAN_SHA = "bb8db8cda9dd76ad22f45ab8ccc5ee422818fba926b82db52d9e346a0cb10160"
FREEZER_SHA = "deb0e73a8c90daabd48f308d57f6bc55c8c739266ef16b446964fe16087a2f0a"
SNAPSHOT = INTEGRITY_PATH.parent / "hub/models--google--medgemma-1.5-4b-it/snapshots" / REVISION
WORK = OUTPUT / "c1_benchmark_v1"
CACHE = OUTPUT / "c1_responses"
ATTEMPTS = OUTPUT / "c1_attempts"
EXPECTED = 50
LOCAL_LIMIT_SECONDS = 600


class BenchmarkDeadline(Exception):
    pass


def stop_time(*_):
    raise BenchmarkDeadline


def nonnegative(value):
    if re.fullmatch(r"[0-9]{1,10}(?:\.[0-9]{1,8})?", value) is None:
        raise argparse.ArgumentTypeError("Expected a decimal in ordinary notation")
    return Decimal(value)


def priority(key):
    return sha256(("b3-c1-benchmark-v1:" + key).encode()).hexdigest(), key


def sample_keys(plan):
    grouped = defaultdict(list)
    for record in plan["records"]:
        for condition, key in record["requests"].items():
            grouped[record["cell"], condition].append(key)
    cells = sorted({cell for cell, _ in grouped})
    require(len(cells) == 6 and len(grouped) == 18, "BENCHMARK_STRATA_MISMATCH")
    buckets = {pair: sorted(set(keys), key=priority) for pair, keys in grouped.items()}
    strata = [(cell, condition) for cell in cells for condition in CONDITIONS]
    selected = {}
    for index in range(EXPECTED):
        pair = strata[index % len(strata)]
        available = buckets[pair]
        while available and available[0] in selected:
            available.pop(0)
        require(available, f"BENCHMARK_STRATUM_EXHAUSTED: {pair}")
        selected[available.pop(0)] = pair
    return selected


def file_hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_weights(identity):
    payload = locked(INTEGRITY_PATH, identity["model_integrity_manifest_sha256"])
    manifest = json.loads(payload)
    require(manifest["model_id"] == identity["model"] and manifest["revision"] == REVISION
            and manifest["file_count"] == len(manifest["files"]) == 15, "MODEL_AUTHORITY_MISMATCH")
    for row in manifest["files"]:
        name = row["filename"]
        path = SNAPSHOT / name
        require(Path(name).name == name and path.stat().st_size == row["size_bytes"]
                and file_hash(path) == row["sha256"], f"MODEL_FILE_MISMATCH: {name}")


def model_runner(identity):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA_BF16_REQUIRED")
    processor = AutoProcessor.from_pretrained(
        SNAPSHOT, local_files_only=True, use_fast=identity["processor"]["use_fast"],
    )
    model = AutoModelForImageTextToText.from_pretrained(
        SNAPSHOT, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
    ).eval()
    image_token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)

    def generate(image, prompt):
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt},
        ]}]
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=rendered, images=[[image]], return_tensors="pt",
                           images_kwargs={"do_pan_and_scan": identity["processor"]["do_pan_and_scan"]})
        shape = tuple(inputs["pixel_values"].shape)
        require((len(shape) == 4 and shape[:2] == (1, 3)) or
                (len(shape) == 5 and shape[:3] == (1, 1, 3)), f"IMAGE_TENSOR_MISMATCH: {shape}")
        require((inputs["input_ids"] == image_token).sum().item() == processor.image_seq_length,
                "IMAGE_TOKEN_COUNT_MISMATCH")
        inputs = inputs.to(device="cuda:0", dtype=torch.bfloat16)
        start = monotonic()
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, num_beams=1,
                                    max_new_tokens=identity["max_new_tokens"],
                                    max_time=identity["timeout_seconds"])
        torch.cuda.synchronize()
        elapsed = monotonic() - start
        suffix = output[0, inputs["input_ids"].shape[-1]:]
        raw = processor.tokenizer.decode(suffix, skip_special_tokens=True)
        return raw, elapsed, int(suffix.shape[0])

    return generate


def run(args):
    require(args.hourly_usd > 0 and args.prior_gpu_seconds < 10800 and args.prior_usd < 10,
            "DEV_BUDGET_EXHAUSTED")
    prior_receipt_seconds = min(Decimal(10800) - args.prior_gpu_seconds,
                                (Decimal(10) - args.prior_usd) * 3600 / args.hourly_usd)
    local_cap = min(LOCAL_LIMIT_SECONDS, int(prior_receipt_seconds))
    require(local_cap > 60, "INSUFFICIENT_BENCHMARK_BUDGET")
    freezer = Path(__file__).resolve().with_name("freeze_b3_u_addition_c1_payloads.py")
    locked(freezer, FREEZER_SHA)
    plan = json.loads(locked(OUTPUT / "c1_frozen_payload_plan.json", PLAN_SHA))
    identity = plan["identity"]
    require(plan["role"] == "VAL_DEV" and plan["val_gt_read"] is False
            and plan["final_test_firewall"] == "CLOSED" and plan["limits"] == BUDGET
            and plan["unique_calls"] == len(plan["requests"]) == 5358
            and plan["identity_sha256"] == digest_json(identity) and identity["revision"] == REVISION
            and identity["runtime"] == RUNTIME and identity["decoding"] == "greedy"
            and identity["max_new_tokens"] == 96 and identity["timeout_seconds"] == 60
            and identity["automatic_retries"] == 0, "C1_BENCHMARK_PLAN_MISMATCH")
    require({package: version(package) for package in RUNTIME} == RUNTIME, "C1_RUNTIME_MISMATCH")
    selections = sample_keys(plan)
    plan_info = {"plan_sha256": PLAN_SHA, "sample_design": "hash_sorted_round_robin_cell_condition",
                 "requests": [{"key": key, "cell": pair[0], "condition": pair[1]}
                              for key, pair in selections.items()],
                 "hourly_usd": str(args.hourly_usd), "prior_gpu_seconds": str(args.prior_gpu_seconds),
                 "prior_usd": str(args.prior_usd), "local_limit_seconds": local_cap}
    publish(WORK / "sample_and_budget.json", json_bytes(plan_info))
    result_path = WORK / "benchmark_report.json"
    if result_path.exists():
        print(f"B3_ADD_C1_BENCHMARK=ALREADY_FROZEN SHA256={file_hash(result_path)} PATH={result_path}")
        return 0

    start = monotonic()
    claim = WORK / "benchmark_started.json"
    require(not claim.exists(), "BENCHMARK_ALREADY_STARTED_AUDIT_EXISTING_RECEIPTS")
    publish(claim, json_bytes({"benchmark_plan_sha256": digest_json(plan_info), "started_unix": time()}))
    signal.signal(signal.SIGALRM, stop_time)
    signal.setitimer(signal.ITIMER_REAL, local_cap)
    receipts = []
    try:
        print("B3_ADD_C1_BENCHMARK_MODEL=VERIFYING", flush=True)
        verify_weights(identity)
        generate = model_runner(identity)
        startup = monotonic() - start
        print(f"B3_ADD_C1_BENCHMARK_MODEL=READY STARTUP_SECONDS={startup:.2f}", flush=True)
        for key, (cell, condition) in selections.items():
            request = plan["requests"][key]
            content = request["content"]
            require(digest_json(content) == key and content["identity_sha256"] == plan["identity_sha256"],
                    "BENCHMARK_REQUEST_KEY_MISMATCH")
            _, image = load_image({"path": request["source_path"], "sha256": request["source_sha256"]})
            target = tuple(request["target_xyxy"])
            mask = None if request["mask_xyxy"] is None else tuple(request["mask_xyxy"])
            image = render(image, target, mask, request["mask_gray"])
            require(pixels_sha(image) == content["image_pixels_sha256"], "BENCHMARK_IMAGE_PIXELS_MISMATCH")
            if monotonic() + 60 >= start + local_cap:
                raise BenchmarkDeadline
            attempt = ATTEMPTS / (key + ".json")
            cached = CACHE / (key + ".json")
            require(not attempt.exists() and not cached.exists(), "BENCHMARK_REQUEST_ALREADY_ATTEMPTED")
            authority = {"plan_sha256": PLAN_SHA, "request_sha256": key, "identity_sha256": plan["identity_sha256"]}
            publish(attempt, json_bytes(authority))
            tick = monotonic()
            raw, elapsed, tokens = generate(image, content["prompt"])
            wall = monotonic() - tick
            verdict = parse_response(raw) if elapsed < identity["timeout_seconds"] else None
            status = ("timeout" if elapsed >= identity["timeout_seconds"] else
                      "valid" if verdict is not None else "invalid_schema")
            record = {**authority, "raw": raw, "parsed": verdict, "status": status,
                      "generation_seconds": elapsed, "request_wall_seconds": wall, "generated_tokens": tokens}
            receipt_sha = digest_json(record)
            publish(cached, json_bytes({**record, "content_sha256": receipt_sha}))
            receipts.append({"request_sha256": key, "receipt_sha256": receipt_sha, "cell": cell,
                             "condition": condition, "status": status, "wall_seconds": wall})
            if len(receipts) % 10 == 0:
                print(f"B3_ADD_C1_BENCHMARK_PROGRESS={len(receipts)}/{EXPECTED}", flush=True)
    except BenchmarkDeadline:
        print(f"B3_ADD_C1_BENCHMARK=HOLD REASON=BUDGET COMPLETED={len(receipts)}/{EXPECTED} GT_READ=0", flush=True)
        return 2
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

    wall = monotonic() - start
    latencies = sorted(r["wall_seconds"] for r in receipts)
    p95 = latencies[ceil(.95 * len(latencies)) - 1]
    remaining = plan["unique_calls"] - len(receipts)
    # Amortized loop time includes image hashing, rendering, preprocessing and durable writes.
    loop_seconds_per_call = (wall - startup) / len(receipts)
    per_call_estimate = max(p95, loop_seconds_per_call)
    projected_seconds = float(args.prior_gpu_seconds) + wall + startup + remaining * per_call_estimate
    projected_usd = float(args.prior_usd) + (projected_seconds - float(args.prior_gpu_seconds)) * float(
        args.hourly_usd) / 3600
    states = dict(Counter(r["status"] for r in receipts))
    report = {"schema": "b3-u-addition-c1-benchmark/1", "role": "VAL_DEV", **plan_info,
              "startup_seconds": startup, "session_wall_seconds": wall,
              "request_seconds": {"mean": mean(latencies), "p50": median(latencies), "p95": p95},
              "estimated_full_seconds_with_prior": projected_seconds,
              "estimated_full_usd_with_prior": projected_usd, "new_calls": len(receipts),
              "remaining_unique_requests": remaining, "status_counts": states,
              "records": receipts, "gt_read": False, "final_test_firewall": "CLOSED"}
    raw = json_bytes(report)
    publish(result_path, raw)
    print(f"B3_ADD_C1_BENCHMARK=PASS CALLS=50 REMAINING={remaining} STATUS={states} "
          f"WALL_SECONDS={wall:.2f} P95={p95:.3f} PROJECTED_HOURS={projected_seconds/3600:.3f} "
          f"PROJECTED_USD={projected_usd:.3f} GT_READ=0 SHA256={sha256(raw).hexdigest()} PATH={result_path}",
          flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hourly-usd", type=nonnegative, required=True)
    parser.add_argument("--prior-gpu-seconds", type=nonnegative, required=True)
    parser.add_argument("--prior-usd", type=nonnegative, required=True)
    args = parser.parse_args()
    for path in (WORK, CACHE, ATTEMPTS):
        path.mkdir(parents=True, exist_ok=True)
    with (WORK / ".run.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
