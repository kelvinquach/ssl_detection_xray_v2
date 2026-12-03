"""Read one set of three next-token logits per sealed single-box DEV request."""

import argparse
from collections import Counter
from decimal import Decimal
import fcntl
from hashlib import sha256
from importlib.metadata import version
from inspect import signature
import json
from math import isfinite
from pathlib import Path
import signal
from time import monotonic, time

PLAN_SHA = "452d5aeca24809a4c125988013a446349e1fb0fdf315e179d45ecacf448687fc"
HELPERS = {
    "freeze_b3_explore_single_box_dev.py": "743727cdbdc0d0d6ea34ad6c39f7fd6b6b6a1e1ba4cac9df35b0458c94087646",
    "freeze_b3_explore_requests_dev.py": "730a24409203ff071a101f9807ae9ae2040d1fd901b87274c7056a8bdbd773b4",
    "freeze_b3_u_addition_c1_payloads.py": "deb0e73a8c90daabd48f308d57f6bc55c8c739266ef16b446964fe16087a2f0a",
    "benchmark_b3_u_addition_c1.py": "118d7f43a026f1e4e51f0864b8dbf60fa202f5bc5751de99dc6d9e5278821d61",
}


class Deadline(Exception):
    pass


def expire(_signal, _frame):
    raise Deadline


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cap_seconds(limits, past_seconds, past_usd, hourly_usd):
    require(hourly_usd.is_finite() and hourly_usd > 0, "INVALID_HOURLY_RATE")
    return int(min(Decimal(limits["gpu_seconds"]) - past_seconds,
                   3600 * (Decimal(limits["usd"]) - past_usd) / hourly_usd))


def validate_labels(tokenizer, rendered, labels):
    base = tokenizer.encode(rendered, add_special_tokens=False)
    for label, token_id in labels.items():
        require(tokenizer.encode(rendered + label, add_special_tokens=False) == base + [token_id]
                and tokenizer.decode([token_id]).strip() == label, f"LABEL_TOKEN_MISMATCH {label}")


def prepare(identity, prompts, snapshot):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA_BF16_REQUIRED")
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True,
                                              use_fast=identity["processor"]["use_fast"])
    tokenizer = processor.tokenizer
    labels = identity["label_token_ids"]
    rendered = {}
    for prompt in sorted(prompts):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        validate_labels(tokenizer, text, labels)
        rendered[prompt] = text
    print(f"B3_SINGLE_BOX_TOKEN_CHECK=PASS PROMPTS={len(rendered)} LABELS={labels}", flush=True)

    model = AutoModelForImageTextToText.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
    ).eval()
    require("logits_to_keep" in signature(model.forward).parameters, "MISSING_LOGITS_TO_KEEP")
    token_indices = torch.tensor(list(labels.values()), dtype=torch.long, device="cuda:0")
    image_token = tokenizer.convert_tokens_to_ids(processor.image_token)

    def make_inputs(image, prompt):
        inputs = processor(text=rendered[prompt], images=[[image]], return_tensors="pt",
                           images_kwargs={"do_pan_and_scan": identity["processor"]["do_pan_and_scan"]})
        shape = tuple(inputs["pixel_values"].shape)
        require((len(shape) == 4 and shape[:2] == (1, 3))
                or (len(shape) == 5 and shape[:3] == (1, 1, 3)), "ONE_RGB_IMAGE_REQUIRED")
        require((inputs["input_ids"] == image_token).sum().item() == processor.image_seq_length,
                "ONE_IMAGE_TOKEN_BLOCK_REQUIRED")
        return inputs.to(device="cuda:0", dtype=torch.bfloat16)

    def forward(inputs):
        start = monotonic()
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
            require(logits.ndim == 3 and tuple(logits.shape[:2]) == (1, 1)
                    and logits.shape[-1] > max(labels.values()), "NEXT_TOKEN_LOGIT_SHAPE")
            values = logits[0, 0].index_select(0, token_indices).float().tolist()
        torch.cuda.synchronize()
        require(all(isfinite(value) for value in values), "NONFINITE_LOGIT")
        return dict(zip(labels, values, strict=True)), monotonic() - start

    return make_inputs, forward


def main(rate):
    here = Path(__file__).resolve().parent
    for name, expected in HELPERS.items():
        require(sha256((here / name).read_bytes()).hexdigest() == expected, f"HELPER_SHA_MISMATCH {name}")

    from benchmark_b3_u_addition_c1 import SNAPSHOT, verify_weights
    from freeze_b3_explore_requests_dev import render_payload
    from freeze_b3_explore_single_box_dev import LABEL_IDS, ORIGINAL_SHA, PANEL_SHA, WORK
    from freeze_b3_u_addition_c1_payloads import RUNTIME, digest_json, json_bytes, locked, pixels_sha, publish

    plan = json.loads(locked(WORK / "single_box_logit_request_plan.json", PLAN_SHA))
    prior = json.loads(locked(WORK / "phase_a_frozen_responses.json", ORIGINAL_SHA))
    locked(WORK / "panel.json", PANEL_SHA)
    identity, requests, limits = plan["identity"], plan["requests"], plan["budget_limits"]
    keys = list(dict.fromkeys(req for row in plan["records"] for candidate in row["candidates"]
                              for req in candidate["requests"].values()))
    require(plan["role"] == prior["role"] == "VAL_DEV" and plan["panel_sha256"] == PANEL_SHA
            and plan["prior_responses_sha256"] == ORIGINAL_SHA and plan["prior_attempts"] == prior["total_attempts"] == 836
            and plan["gt_read"] is prior["gt_read"] is False and plan["new_vlm_calls"] == 0
            and plan["final_test_firewall"] == prior["final_test_firewall"] == "CLOSED"
            and limits == {"new_calls": 1200, "gpu_seconds": 7200, "usd": 5}
            and len(plan["records"]) == 36 and set(keys) == set(requests) and len(keys) == 324
            and plan["unallocated_calls"] == 40 and 836 + len(keys) <= limits["new_calls"]
            and identity["automatic_retries"] == 0 and identity["runtime"] == RUNTIME
            and plan["identity_sha256"] == digest_json(identity) and identity["label_token_ids"] == LABEL_IDS,
            "PLAN_SCOPE_MISMATCH")
    for key, request in requests.items():
        require(digest_json(request["content"]) == key
                and request["content"]["identity_sha256"] == plan["identity_sha256"], "REQUEST_SHA_MISMATCH")
    require({package: version(package) for package in RUNTIME} == RUNTIME, "RUNTIME_MISMATCH")

    past_seconds = Decimal(str(prior["window_elapsed_seconds"]))
    past_usd = max(Decimal(str(prior["estimated_window_usd"])),
                   past_seconds * Decimal(prior["window"]["hourly_usd"]) / 3600)
    cap = cap_seconds(limits, past_seconds, past_usd, rate)
    guard = identity["timeout_seconds"]
    require(0 < guard <= 60 and cap > guard, "TIME_BUDGET_EXHAUSTED")

    out = WORK / "single_box_logit_v1"
    cache, attempts = out / "responses", out / "attempts"
    for path in (cache, attempts):
        path.mkdir(parents=True, exist_ok=True)
    window_file = out / "time_window.json"
    result_file = out / "phase_a_frozen_logits.json"
    with (out / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempted = {p.stem for p in attempts.glob("*.json")}
        cached = {p.stem for p in cache.glob("*.json")}
        require(cached <= attempted <= set(keys), "CACHE_SCOPE_MISMATCH")
        if result_file.exists():
            raw = result_file.read_bytes()
            result = json.loads(raw)
            require(result["plan_sha256"] == PLAN_SHA
                    and result["total_attempts"] == len(attempted) == len(keys),
                    "FROZEN_RESULT_MISMATCH")
            print(f"B3_SINGLE_BOX_INFERENCE=ALREADY_FROZEN SHA256={sha256(raw).hexdigest()}", flush=True)
            return 0

        terms = {"plan_sha256": PLAN_SHA, "hourly_usd": str(rate), "cap_seconds": cap}
        if window_file.exists():
            window = json.loads(window_file.read_bytes())
            require(all(window[k] == v for k, v in terms.items()), "TIME_WINDOW_MISMATCH")
        else:
            require(not attempted, "TIME_WINDOW_MISSING")
            window = {**terms, "started_unix": time()}
            publish(window_file, json_bytes(window))
        remaining = window["started_unix"] + cap - time()
        deadline = monotonic() + remaining
        print(f"B3_SINGLE_BOX_INPUT=PASS REQUESTS={len(keys)} PRIOR_ATTEMPTS=836 "
              f"CAP_SECONDS={cap} DURABLE_ATTEMPTS={len(attempted)}", flush=True)
        if len(attempted) < len(keys) and remaining <= guard:
            print("B3_SINGLE_BOX_INFERENCE=HOLD REASON=TIME_BUDGET", flush=True)
            return 2
        if len(attempted) < len(keys):
            signal.signal(signal.SIGALRM, expire)
            signal.setitimer(signal.ITIMER_REAL, remaining)

        score, new_calls, records = None, 0, []
        try:
            for key in keys:
                claim = {"plan_sha256": PLAN_SHA, "request_sha256": key}
                ticket, path = attempts / (key + ".json"), cache / (key + ".json")
                if key not in attempted:
                    if score is None:
                        verify_weights(identity)
                        make_inputs, score = prepare(identity, {request["content"]["prompt"]
                                                               for request in requests.values()}, SNAPSHOT)
                    request = requests[key]
                    image = render_payload("H", request["views"])
                    require(pixels_sha(image) == request["content"]["image_pixels_sha256"], "RENDER_SHA_MISMATCH")
                    inputs = make_inputs(image, request["content"]["prompt"])
                    if monotonic() + guard >= deadline:
                        raise Deadline
                    publish(ticket, json_bytes(claim))
                    attempted.add(key)
                    new_calls += 1
                    logits, seconds = score(inputs)
                    state = "valid" if seconds < guard else "timeout"
                    receipt = {**claim, "seconds": seconds, "status": state,
                               "logits": logits if state == "valid" else None}
                    publish(path, json_bytes({**receipt, "content_sha256": digest_json(receipt)}))
                    cached.add(key)
                require(ticket.read_bytes() == json_bytes(claim), "ATTEMPT_MISMATCH")
                if key in cached:
                    receipt = json.loads(path.read_bytes())
                    checksum = receipt.pop("content_sha256")
                    require(digest_json(receipt) == checksum and all(receipt[k] == v for k, v in claim.items()),
                            "RECEIPT_MISMATCH")
                    state, logits = receipt["status"], receipt["logits"]
                    require((state == "valid" and set(logits or {}) == set(LABEL_IDS)
                             and all(isfinite(value) for value in logits.values()))
                            or (state == "timeout" and logits is None), "LOGIT_RECEIPT_MISMATCH")
                else:
                    checksum, state, logits = None, "interrupted", None
                records.append({**claim, "receipt_sha256": checksum, "status": state, "logits": logits})
                if len(records) % 40 == 0 or len(records) == len(keys):
                    print(f"B3_SINGLE_BOX_PROGRESS={len(records)}/{len(keys)} NEW_FORWARDS={new_calls}", flush=True)
        except Deadline:
            print(f"B3_SINGLE_BOX_INFERENCE=HOLD REASON=TIME_BUDGET DURABLE_ATTEMPTS={len(attempted)} "
                  f"RECEIPTS={len(cached)} GT_READ=0 FINAL_TEST=CLOSED", flush=True)
            return 2
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

        elapsed = max(0, time() - window["started_unix"])
        statuses = dict(Counter(row["status"] for row in records))
        result = {"schema": "b3-explore-single-box-dev-logits/1", "role": "VAL_DEV", "plan_sha256": PLAN_SHA,
                  "prior_attempts": 836, "total_attempts": len(attempted), "status_counts": statuses,
                  "window": window, "window_elapsed_seconds": round(elapsed, 3),
                  "estimated_window_usd": round(float(rate) * elapsed / 3600, 4),
                  "records": records, "gt_read": False, "final_test_firewall": "CLOSED"}
        blob = json_bytes(result)
        publish(result_file, blob)
        print(f"B3_SINGLE_BOX_INFERENCE=FROZEN FORWARDS={len(attempted)} STATUS={statuses} "
              f"SHA256={sha256(blob).hexdigest()} GT_READ=0 FINAL_TEST=CLOSED PATH={result_file}", flush=True)
        return 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--hourly-usd", required=True, type=Decimal)
    raise SystemExit(main(cli.parse_args().hourly_usd))
