"""Run B3 v0.6 VAL_DEV MedGemma inference from the frozen two-view plan."""
from collections import Counter
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import monotonic

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
PACKAGE = Path("/workspace/ssod/val_dev_input_package")
V06 = STAGE / "dev_v0_6_two_views"
SNAPSHOT = Path(
    "/workspace/ssod/vlm_models/hub/models--google--medgemma-1.5-4b-it/snapshots/"
    "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"
)
ROSTER_SHA = "0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5"
PLAN_SHA = "1bc046644dece2044b46d97ae74a994ceaefb7783c61cb62a3efd8dd420f4fc7"
CONDITIONS = ("global_plus_crop", "global_plus_duplicate")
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


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_locked(path, expected):
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == expected, f"SHA256_MISMATCH: {path}")
    return payload


def crop_box(target, size):
    x1, y1, x2, y2 = target
    width, height = size
    require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, "INVALID_TARGET_BOX")
    half_width, half_height = (x2 - x1) // 2, (y2 - y1) // 2
    return (
        max(0, x1 - half_width),
        max(0, y1 - half_height),
        min(width, x2 + half_width + (x2 - x1) % 2),
        min(height, y2 + half_height + (y2 - y1) % 2),
    )


def source_path(row):
    source = Path(row["path"])
    if not source.is_absolute():
        source = (PACKAGE / "images" if len(source.parts) == 1 else PACKAGE) / source
    source = source.resolve(strict=True)
    roots = ((PACKAGE / "images").resolve(), Path("/workspace/ssod/data/images").resolve())
    require(any(source.is_relative_to(root) for root in roots), "SOURCE_IMAGE_OUTSIDE_DEV_ROOTS")
    return source


def mark_v05(image, target):
    from PIL import ImageDraw

    marked = image.copy()
    x1, y1, x2, y2 = target
    ImageDraw.Draw(marked).rectangle(
        (x1, y1, x2 - 1, y2 - 1),
        outline=(255, 0, 0),
        width=max(2, round(0.003 * min(image.size))),
    )
    marked.info.clear()
    output = BytesIO()
    marked.save(output, format="PNG")
    return marked, sha256(output.getvalue()).hexdigest()



def image_sha256(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return sha256(buffer.getvalue()).hexdigest()


def publish_once(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(payload)
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            require(path.read_bytes() == payload, f"FROZEN_PLAN_DIFFERS: {path}")


def verified_model_files(files, expected_identity_sha, json_bytes):
    require(sha256(json_bytes(files)).hexdigest() == expected_identity_sha,
            "MODEL_INVENTORY_IDENTITY_MISMATCH")
    for name, entry in files.items():
        path = SNAPSHOT / name
        require(path.stat().st_size == entry["size"], f"MODEL_SIZE_MISMATCH: {name}")
        with path.open("rb") as stream:
            digest = sha256()
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        require(digest.hexdigest() == entry["sha256"], f"MODEL_SHA256_MISMATCH: {name}")


def load_generator(identity):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA_BF16_REQUIRED")
    processor = AutoProcessor.from_pretrained(SNAPSHOT, local_files_only=True, use_fast=False)
    model = AutoModelForImageTextToText.from_pretrained(
        SNAPSHOT, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
    ).eval()
    device = torch.device("cuda:0")

    def prepare(prompt, views):
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt},
        ]}]
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(
            text=rendered, images=[list(views)], return_tensors="pt",
            images_kwargs={"do_pan_and_scan": False},
        )
        pixels = inputs["pixel_values"]
        shape = tuple(pixels.shape)
        require((pixels.ndim == 4 and shape[:2] == (2, 3))
                or (pixels.ndim == 5 and shape[:3] == (1, 2, 3)),
                f"EXPECTED_TWO_IMAGE_TENSORS: {shape}")
        image_token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
        require((inputs["input_ids"] == image_token).sum().item() == 2 * processor.image_seq_length,
                "EXPECTED_TWO_IMAGE_TOKEN_BLOCKS")
        return inputs.to(device=device, dtype=torch.bfloat16)

    def generate(inputs):
        timeout = identity["timeout_seconds"]
        start = monotonic()
        with torch.inference_mode():
            generated = model.generate(
                **inputs, do_sample=False, num_beams=1,
                max_new_tokens=identity["max_new_tokens"], max_time=timeout,
            )
        torch.cuda.synchronize(device)
        elapsed = monotonic() - start
        if elapsed >= timeout:
            return "", "timeout", elapsed
        suffix = generated[0, inputs["input_ids"].shape[-1]:]
        raw = processor.tokenizer.decode(suffix, skip_special_tokens=True)
        return raw, "complete", elapsed

    return prepare, generate


def run():
    posted = monotonic()
    print("DEV_V06_START=PASS CHECKING_FROZEN_PLAN", flush=True)
    plan = json.loads(read_locked(V06 / "request_manifest.json", PLAN_SHA))
    identity = plan["execution_identity"]
    require(plan["schema"] == "b3-v0.6-dev-two-view-request-plan/1"
            and identity["role"] == "VAL_DEV"
            and identity["model"] == "google/medgemma-1.5-4b-it"
            and identity["revision"] == SNAPSHOT.name
            and identity["decoding"] == "greedy"
            and identity["timeout_seconds"] == 60
            and identity["max_new_tokens"] == 128
            and identity["automatic_retries"] == 0
            and identity["processor"] == {"use_fast": False, "do_pan_and_scan": False}
            and plan["val_dev_roster_sha256"] == ROSTER_SHA,
            "PLAN_AUTHORITY_MISMATCH")

    source = STAGE / "B3_SSL_VLM_892991e"
    read_locked(source / "src/utils/ssl_vlm_u_review.py", identity["review_module_sha256"])
    sys.path.insert(0, str(source))
    from src.utils.ssl_vlm_u_review import json_bytes, parse_verdict

    import PIL
    from PIL import Image
    import torch
    import transformers

    require(identity["runtime"] == {"torch": torch.__version__, "transformers": transformers.__version__,
                                    "pillow": PIL.__version__}, "RUNTIME_VERSION_MISMATCH")
    require(sha256(json_bytes(identity)).hexdigest() == plan["execution_identity_sha256"],
            "EXECUTION_IDENTITY_MISMATCH")
    roster = json.loads(read_locked(STAGE / "val_dev_roster_v0_3.json", ROSTER_SHA))
    require(roster["validation_role"] == "VAL_DEV", "NOT_VAL_DEV")
    images = {row["image_id"]: row for row in roster["initial_images"] + roster["reserve_images"]}
    require(len(images) == 180, "VAL_DEV_ROSTER_SIZE_MISMATCH")
    records = plan["records"]
    require(plan["logical_requests"] == plan["unique_requests"] == len(records) == 718
            and len({row["request_sha256"] for row in records}) == 718,
            "PLAN_REQUEST_COUNT_MISMATCH")
    require(len({tuple(row["candidate_id"]) for row in records}) == 359, "PLAN_CANDIDATE_COUNT_MISMATCH")
    for treatment, control in zip(records[::2], records[1::2]):
        require((treatment["condition"], control["condition"]) == CONDITIONS
                and all(treatment[name] == control[name] for name in
                        ("candidate_id", "image_id", "class_id", "cell", "target_xyxy", "source_image_sha256"))
                and control["crop_xyxy"] is None, "PLAN_PAIR_MISMATCH")
        first = treatment["request"]
        second = control["request"]
        require(first["prompt"] == second["prompt"]
                and first["image_sha256_in_order"][0] == second["image_sha256_in_order"][0]
                and second["image_sha256_in_order"][0] == second["image_sha256_in_order"][1]
                and first["image_sha256_in_order"][0] != first["image_sha256_in_order"][1],
                "PLAN_IMAGE_ORDER_MISMATCH")
        for row in (treatment, control):
            require(row["request"]["identity_sha256"] == plan["execution_identity_sha256"]
                    and sha256(json_bytes(row["request"])).hexdigest() == row["request_sha256"],
                    "FROZEN_REQUEST_HASH_MISMATCH")

    prepare = generate = None
    responses = []
    statuses = {condition: Counter() for condition in CONDITIONS}
    actionable_batches = {condition: set() for condition in CONDITIONS}
    actual_calls = 0
    image_paths = {}
    print("DEV_V06_REQUEST_PLAN_VERIFIED=PASS LOGICAL=718 UNIQUE=718", flush=True)

    for treatment, control in zip(records[::2], records[1::2]):
        views = None
        for row in (treatment, control):
            key = row["request_sha256"]
            condition = row["condition"]
            receipt_path = V06 / "responses" / (key + ".json")
            started_path = V06 / "attempts" / (key + ".json")
            attempt = {"plan_sha256": PLAN_SHA, "request_sha256": key}
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_bytes())
                receipt_sha = receipt.pop("content_sha256")
                require(receipt_sha == sha256(json_bytes(receipt)).hexdigest()
                        and receipt["request_sha256"] == key and receipt["plan_sha256"] == PLAN_SHA,
                        "RESPONSE_RECEIPT_MISMATCH")
            else:
                if started_path.exists():
                    require(started_path.read_bytes() == json_bytes(attempt), "ATTEMPT_IDENTITY_MISMATCH")
                    raw, status, seconds = "", "interrupted", None
                else:
                    if views is None:
                        image_id = treatment["image_id"]
                        image_entry = images[image_id]
                        require(treatment["source_image_sha256"] == image_entry["sha256"],
                                "SOURCE_IDENTITY_MISMATCH")
                        if image_id not in image_paths:
                            image_paths[image_id] = source_path(image_entry)
                        raw_image = read_locked(image_paths[image_id], image_entry["sha256"])
                        with Image.open(BytesIO(raw_image)) as image:
                            require(image.getexif().get(274, 1) == 1, "IMAGE_ORIENTATION_MISMATCH")
                            image = image.convert("RGB")
                        target = tuple(treatment["target_xyxy"])
                        crop = crop_box(target, image.size)
                        require(list(crop) == treatment["crop_xyxy"], "FROZEN_CROP_MISMATCH")
                        marked, global_sha = mark_v05(image, target)
                        cropped = marked.crop(crop)
                        require([global_sha, image_sha256(cropped)]
                                == treatment["request"]["image_sha256_in_order"],
                                "FROZEN_IMAGE_PAYLOAD_MISMATCH")
                        views = {CONDITIONS[0]: (marked, cropped), CONDITIONS[1]: (marked, marked)}
                    if generate is None:
                        print("DEV_V06_MODEL=VERIFYING_AND_LOADING", flush=True)
                        verified_model_files(MODEL_FILES, identity["model_files_sha256"], json_bytes)
                        prepare, generate = load_generator(identity)
                        print("DEV_V06_MODEL=READY", flush=True)
                    inputs = prepare(row["request"]["prompt"], views[condition])
                    publish_once(started_path, json_bytes(attempt))
                    raw, status, seconds = generate(inputs)
                    actual_calls += 1
                receipt = {**attempt, "raw": raw, "status": status, "seconds": seconds}
                receipt_sha = sha256(json_bytes(receipt)).hexdigest()
                publish_once(receipt_path, json_bytes({**receipt, "content_sha256": receipt_sha}))

            require(receipt["status"] in {"complete", "timeout", "interrupted"}
                    and isinstance(receipt["raw"], str), "RESPONSE_STATUS_MISMATCH")
            status = receipt["status"]
            verdict = None
            if status == "complete":
                verdict = parse_verdict(receipt["raw"])
                status = "valid" if verdict is not None else "invalid_schema"
            action = verdict is not None and tuple(verdict) == ("reject", "yes")
            statuses[condition][status] += 1
            if action:
                actionable_batches[condition].add(tuple(row["candidate_id"][:2]))
            responses.append({
                "candidate_id": row["candidate_id"], "class_id": row["class_id"],
                "cell": row["cell"], "condition": condition, "request_sha256": key,
                "receipt_sha256": receipt_sha, "status": status, "verdict": verdict,
                "actionable_rejection": action,
            })
            completed = len(responses)
            if completed == 1 or completed % 10 == 0 or completed == 718:
                print(f"DEV_V06_VLM_PROGRESS={completed}/718 NEW_CALLS_THIS_RUN={actual_calls}"
                      f" ELAPSED_SECONDS={monotonic() - posted:.1f}", flush=True)

    require(len(responses) == 718, "RESPONSE_LEDGER_INCOMPLETE")
    artifact = {
        "schema": "b3-v0.6-dev-two-view-responses/1",
        "role": "VAL_DEV", "request_manifest_sha256": PLAN_SHA,
        "validation_labels_read": False, "final_test_firewall": "CLOSED",
        "statuses": {condition: dict(counts) for condition, counts in statuses.items()},
        "actionable_reject_batches": {c: len(batches) for c, batches in actionable_batches.items()},
        "scientific_decision": "PENDING_VAL_DEV_SCORING", "records": responses,
    }
    path = V06 / "phase_a_frozen_responses.json"
    payload = json_bytes(artifact)
    publish_once(path, payload)
    print(f"DEV_V06_PHASE_A_FROZEN=PASS RESPONSES=718 SHA256={sha256(payload).hexdigest()}",
          flush=True)
    print(f"DEV_V06_RESPONSES={artifact['statuses']}", flush=True)
    print(f"DEV_V06_ACTIONABLE_REJECT_BATCHES={artifact['actionable_reject_batches']}", flush=True)
    print(f"DEV_V06_PHASE_A_PATH={path}", flush=True)


if __name__ == "__main__":
    with (V06 / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
