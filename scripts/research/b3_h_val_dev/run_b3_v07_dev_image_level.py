"""Infer on the frozen B3 v0.7 VAL_DEV plan and publish immutable receipts."""

from collections import Counter
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import signal
import struct
from tempfile import NamedTemporaryFile
from time import monotonic, time

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
OUTPUT = STAGE / "dev_v0_7_image_level"
PLAN_SHA = "003ac8a188bf5d1baaaafd570623f0feeb0c790094fa49248f77d21f19fe7013"
SNAPSHOT = Path("/workspace/ssod/vlm_models/hub/models--google--medgemma-1.5-4b-it/snapshots") / (
    "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"
)
EXPECTED_CALLS = 306
VERDICT_KEYS = {"aortic_enlargement", "cardiomegaly"}
VERDICT_VALUES = {"present", "absent", "uncertain"}
TERMINAL_MARKER = "<end_of_turn>"

MODEL_FILES = {
    ".gitattributes": {
        "size": 1570,
        "sha256": "34448b82c17d60fec9b65b1f093c115ddbaadc04beb1b0140b6bfed2e012a930"
    },
    "README.md": {
        "size": 41503,
        "sha256": "f27a352b40f1437ad0ef1cc070702cc15d5d0869fbb0c48c740d2bad09c01c95"
    },
    "added_tokens.json": {
        "size": 35,
        "sha256": "50b2f405ba56a26d4913fd772089992252d7f942123cc0a034d96424221ba946"
    },
    "chat_template.jinja": {
        "size": 1532,
        "sha256": "7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4"
    },
    "config.json": {
        "size": 2551,
        "sha256": "300c724c2c1fcdea39f1e21865cb1b14a605f1e3bb5ef50550faaa48da944fc8"
    },
    "generation_config.json": {
        "size": 115,
        "sha256": "921a391e0d387377b4c4a05273a68b7bc2196cf2a272ee605007853ea37f3224"
    },
    "model-00001-of-00002.safetensors": {
        "size": 4961251752,
        "sha256": "5e4c75b0ef1fb009caee567ab244f9e354e915fda748d1b76179cc453a39b4b5"
    },
    "model-00002-of-00002.safetensors": {
        "size": 3639026128,
        "sha256": "958e39df78c35ddb812fbcb8b5e7f46e07f1b153c1589f2d3f0b41c3b0748d30"
    },
    "model.safetensors.index.json": {
        "size": 90558,
        "sha256": "77f4b67de084c31c7bcd373b039908108eee6c6181607e6d53da730e5f0bc659"
    },
    "preprocessor_config.json": {
        "size": 570,
        "sha256": "5b2f684b616a25f3cd4a700e5e471a07fcaabc5ec07871d2231b7e376e8648ce"
    },
    "processor_config.json": {
        "size": 70,
        "sha256": "3ffd5f11778dc73e2b69b3c00535e4121e1badf7018136263cd17b5b34fbaa53"
    },
    "special_tokens_map.json": {
        "size": 662,
        "sha256": "2f7b0adf4fb469770bb1490e3e35df87b1dc578246c5e7e6fc76ecf33213a397"
    },
    "tokenizer.json": {
        "size": 33384570,
        "sha256": "7d4046bf0505a327dd5a0abbb427ecd4fc82f99c2ceaa170bc61ecde12809b0c"
    },
    "tokenizer.model": {
        "size": 4689074,
        "sha256": "1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c"
    },
    "tokenizer_config.json": {
        "size": 1155415,
        "sha256": "88269475414d45d3e59892d3519b0d4e28ec6416fecf6b523fb986cbe452075f"
    }
}


class BudgetExpired(Exception):
    pass


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def digest_json(value):
    return sha256(json_bytes(value)).hexdigest()


def publish_once(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json_bytes(body)
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(payload)
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            require(path.read_bytes() == payload, f"FROZEN_OUTPUT_DIFFERS: {path}")
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def unique_object(pairs):
    value = dict(pairs)
    require(len(value) == len(pairs), "DUPLICATE_RESPONSE_KEYS")
    return value


def parse_verdict(raw):
    text = raw.strip()
    if text.endswith(TERMINAL_MARKER):
        text = text.removesuffix(TERMINAL_MARKER).rstrip()
    try:
        value = json.loads(text, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return None
    if (not isinstance(value, dict) or value.keys() != VERDICT_KEYS
            or any(not isinstance(v, str) or v not in VERDICT_VALUES for v in value.values())):
        return None
    return value


def load_plan():
    payload = (OUTPUT / "request_manifest.json").read_bytes()
    require(sha256(payload).hexdigest() == PLAN_SHA, "PLAN_SHA256_MISMATCH")
    plan = json.loads(payload)
    identity = plan["identity"]
    require(plan["schema"] == "b3-v0.7-dev-image-level-plan/1" and plan["role"] == "VAL_DEV"
            and plan["validation_labels_read"] is False and plan["max_calls"] == 333
            and plan["max_gpu_seconds"] == 1800 and plan["original_images"] == 84
            and len(plan["visual_probes"]) == 111 and len(plan["candidates"]) == 359
            and plan["logical_calls"] == plan["unique_calls"]
            == len(plan["requests"]) == EXPECTED_CALLS
            and plan["identity_sha256"] == digest_json(identity)
            and identity["revision"] == SNAPSHOT.name and identity["image_count"] == 1
            and identity["automatic_retries"] == 0, "PLAN_AUTHORITY_MISMATCH")
    for key, request in plan["requests"].items():
        require(key == digest_json({"identity_sha256": plan["identity_sha256"],
                                    "image_pixels_sha256": request["image_pixels_sha256"]}),
                "REQUEST_KEY_MISMATCH")
    return plan


def verify_model():
    for name, expected in MODEL_FILES.items():
        path = SNAPSHOT / name
        require(path.stat().st_size == expected["size"], f"MODEL_SIZE_MISMATCH: {name}")
        with path.open("rb") as stream:
            digest = sha256()
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        require(digest.hexdigest() == expected["sha256"], f"MODEL_SHA_MISMATCH: {name}")


def load_image(request):
    from PIL import Image

    path = Path(request["source_path"]).resolve(strict=True)
    roots = (Path("/workspace/ssod/val_dev_input_package/images").resolve(),
             Path("/workspace/ssod/data/images").resolve())
    require(any(path.is_relative_to(root) for root in roots), "SOURCE_OUTSIDE_DEV_ROOTS")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == request["source_sha256"], "SOURCE_SHA256_MISMATCH")
    with Image.open(BytesIO(raw)) as source:
        require(source.getexif().get(274, 1) == 1, "UNEXPECTED_IMAGE_ORIENTATION")
        image = source.convert("RGB")
    require(list(image.size) == request["size"], "IMAGE_SIZE_MISMATCH")
    if request["mask_xyxy"] is not None:
        fill = request["mask_gray"]
        image.paste((fill, fill, fill), tuple(request["mask_xyxy"]))
    image.info.clear()
    digest = sha256(struct.pack(">II", *image.size))
    digest.update(image.tobytes())
    require(digest.hexdigest() == request["image_pixels_sha256"], "PIXEL_SHA256_MISMATCH")
    return image


def prepare_model(identity):
    import PIL
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    require((torch.__version__, transformers.__version__, PIL.__version__)
            == (identity["torch"], identity["transformers"], identity["pillow"]),
            "RUNTIME_VERSION_MISMATCH")
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA_BF16_REQUIRED")
    processor = AutoProcessor.from_pretrained(
        SNAPSHOT, local_files_only=True, use_fast=identity["use_fast"],
    )
    model = AutoModelForImageTextToText.from_pretrained(
        SNAPSHOT, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
    ).eval()
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": identity["prompt"]},
    ]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)

    def prepare_inputs(image):
        inputs = processor(
            text=prompt, images=[[image]], return_tensors="pt",
            images_kwargs={"do_pan_and_scan": identity["do_pan_and_scan"]},
        )
        shape = tuple(inputs["pixel_values"].shape)
        require((len(shape) == 4 and shape[:2] == (1, 3))
                or (len(shape) == 5 and shape[:3] == (1, 1, 3)),
                f"EXPECTED_ONE_RGB_IMAGE: {shape}")
        require((inputs["input_ids"] == image_token).sum().item() == processor.image_seq_length,
                "EXPECTED_ONE_IMAGE_TOKEN_BLOCK")
        return inputs.to(device="cuda:0", dtype=torch.bfloat16)

    def generate(inputs, timeout):
        start = monotonic()
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, num_beams=1,
                                    max_new_tokens=identity["max_new_tokens"], max_time=timeout)
        torch.cuda.synchronize()
        elapsed = monotonic() - start
        raw = processor.tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:],
                                         skip_special_tokens=True)
        return raw, "timeout" if elapsed >= timeout else "complete", elapsed

    return prepare_inputs, generate


def raise_budget(_signum, _frame):
    raise BudgetExpired


def budget_deadline(path, cap):
    if not path.exists():
        publish_once(path, {"plan_sha256": PLAN_SHA, "deadline_unix": time() + cap,
                            "gpu_window_seconds": cap})
    budget = json.loads(path.read_bytes())
    require(budget["plan_sha256"] == PLAN_SHA and budget["gpu_window_seconds"] == cap,
            "GPU_BUDGET_BINDING_MISMATCH")
    remaining = budget["deadline_unix"] - time()
    if remaining <= 0:
        raise BudgetExpired
    deadline = monotonic() + remaining
    signal.signal(signal.SIGALRM, raise_budget)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    return deadline


def response_receipt(key, request, identity, get_model, deadline):
    attempt = {"plan_sha256": PLAN_SHA, "request_sha256": key}
    receipt_path = OUTPUT / "responses" / (key + ".json")
    attempt_path = OUTPUT / "attempts" / (key + ".json")
    attempted = attempt_path.exists()
    if attempted:
        require(attempt_path.read_bytes() == json_bytes(attempt), "ATTEMPT_BINDING_MISMATCH")
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_bytes())
        digest = receipt.pop("content_sha256")
        require(attempted and digest == digest_json(receipt)
                and all(receipt[field] == value for field, value in attempt.items())
                and receipt["status"] in {"complete", "timeout", "interrupted"}
                and isinstance(receipt["raw"], str), "RESPONSE_BINDING_MISMATCH")
        return receipt, digest, False
    if attempted:
        raw, status, seconds = "", "interrupted", None
    else:
        image = load_image(request)
        prepare, generate = get_model()
        inputs = prepare(image)
        timeout = identity["timeout_seconds"]
        if deadline() - monotonic() <= timeout:
            raise BudgetExpired
        publish_once(attempt_path, attempt)
        raw, status, seconds = generate(inputs, timeout)
    receipt = {**attempt, "raw": raw, "status": status, "seconds": seconds}
    digest = digest_json(receipt)
    publish_once(receipt_path, {**receipt, "content_sha256": digest})
    return receipt, digest, not attempted


def run():
    plan = load_plan()
    identity = plan["identity"]
    original_keys = {probe["requests"]["original"] for probe in plan["visual_probes"]}
    require(len(original_keys) == 84, "ORIGINAL_REQUEST_COUNT_MISMATCH")
    print("DEV_V07_PLAN_VERIFIED=PASS CALLS=306 ROLE=VAL_DEV", flush=True)
    model = None
    gpu_deadline = None
    new_calls = 0
    records = []

    def get_model():
        nonlocal model, gpu_deadline
        if model is None:
            print("DEV_V07_MODEL=VERIFYING", flush=True)
            verify_model()
            gpu_deadline = budget_deadline(OUTPUT / "gpu_budget.json", plan["max_gpu_seconds"])
            print("DEV_V07_MODEL=LOADING", flush=True)
            model = prepare_model(identity)
            print("DEV_V07_MODEL=READY", flush=True)
        return model

    try:
        for key in sorted(plan["requests"], key=lambda key: (key not in original_keys, key)):
            receipt, digest, is_new = response_receipt(
                key, plan["requests"][key], identity, get_model, lambda: gpu_deadline,
            )
            new_calls += is_new
            status = receipt["status"]
            verdict = None
            if status == "complete":
                verdict = parse_verdict(receipt["raw"])
                status = "valid" if verdict is not None else "invalid_schema"
            records.append({"request_sha256": key, "receipt_sha256": digest,
                            "status": status, "verdict": verdict})
            count = len(records)
            if count == 1 or count % 10 == 0 or count == EXPECTED_CALLS:
                print(f"DEV_V07_VLM_PROGRESS={count}/{EXPECTED_CALLS} NEW_CALLS={new_calls}",
                      flush=True)
    except BudgetExpired:
        print(f"DEV_V07_BUDGET=HOLD COMPLETED={len(records)}/{EXPECTED_CALLS} "
              f"DURABLE_ATTEMPTS={len(list((OUTPUT / 'attempts').glob('*.json')))}", flush=True)
        return 2
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

    statuses = dict(Counter(row["status"] for row in records))
    artifact = {
        "schema": "b3-v0.7-dev-image-level-responses/1", "role": "VAL_DEV",
        "request_manifest_sha256": PLAN_SHA, "model_file_inventory_sha256": digest_json(MODEL_FILES),
        "validation_labels_read": False, "final_test_firewall": "CLOSED",
        "scientific_decision": "PENDING_VAL_DEV_SCORING", "statuses": statuses,
        "generation_attempts": len(list((OUTPUT / "attempts").glob("*.json"))),
        "inference_seconds": round(sum(
            json.loads((OUTPUT / "responses" / (r["request_sha256"] + ".json")).read_bytes())["seconds"]
            or 0 for r in records
        ), 3),
        "records": records,
    }
    path = OUTPUT / "phase_a_frozen_responses.json"
    publish_once(path, artifact)
    print(f"DEV_V07_PHASE_A_FROZEN=PASS RESPONSES={len(records)} SHA256={digest_json(artifact)}",
          flush=True)
    print(f"DEV_V07_RESPONSES={statuses}", flush=True)
    print(f"DEV_V07_PHASE_A_PATH={path}", flush=True)
    return 0


if __name__ == "__main__":
    with (OUTPUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(run())
