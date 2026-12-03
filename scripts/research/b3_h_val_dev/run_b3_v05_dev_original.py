"""Run the approved label-blind B3 v0.5 VAL_DEV original-image screen."""

from collections import Counter
from hashlib import sha256
import fcntl
from io import BytesIO
import json
from pathlib import Path
import sys

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
SOURCE = STAGE / "B3_SSL_VLM_892991e"
PACKAGE = Path("/workspace/ssod/val_dev_input_package")
OUTPUT = STAGE / "dev_v0_5_original_screen"
REVISION = "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"
MODEL_ID = "google/medgemma-1.5-4b-it"
SNAPSHOT = Path("/workspace/ssod/vlm_models/hub/models--google--medgemma-1.5-4b-it/snapshots") / REVISION
TIMEOUT_SEC = 60
MAX_TOKENS = 128
CONDITIONS = ("original",)
RULES = {
    "fp_rejection_recall_min": 0.30,
    "tp_rejection_rate_max_each_class": 0.10,
    "visual_balanced_accuracy_gap_min_for_followup": 0.10,
    "gt_assignment": "IoU>=0.50, one-to-one within snapshot, image and class; score DESC",
    "action": "reject_and_region_yes_on_original",
    "coverage_role": "descriptive",
}
PROMPT = (
    "Inspect the chest radiograph and assess this candidate for [CLASS]. "
    "Use the whole image for anatomical context, then judge whether the red box points "
    "to the relevant finding. The box need not contain the entire finding. "
    "Use support only when visible evidence supports the named finding at the marked location. "
    "Use reject only when clear visible evidence contradicts the named finding at that location "
    "or clearly contradicts the localization. Use uncertain if the evidence is ambiguous or inadequate. "
    "The region field describes whether the marked region can be meaningfully assessed: "
    "yes if assessable, no if unassessable, uncertain otherwise. "
    "Return exactly one JSON object with verdict (support, reject, or uncertain) "
    "and region (yes, no, or uncertain). Do not include any other text."
)
TERMS = {0: "Aortic enlargement", 3: "Cardiomegaly"}
EXPECTED_COUNTS = {
    "R50_B05": 38, "R50_B10": 36, "R50_B20": 47,
    "SWIN_B05": 85, "SWIN_B10": 82, "SWIN_B20": 71,
}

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


def render(image, target, control, condition):
    from PIL import ImageDraw

    width, height = image.size
    x1, y1, x2, y2 = target
    cx1, cy1, cx2, cy2 = control
    require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
            and 0 <= cx1 < cx2 <= width and 0 <= cy1 < cy2 <= height
            and (x2 - x1, y2 - y1) == (cx2 - cx1, cy2 - cy1)
            and (x2 <= cx1 or cx2 <= x1 or y2 <= cy1 or cy2 <= y1),
            "Invalid paired occlusion geometry")
    canvas = image.copy()
    if condition != "original":
        # Compute one neutral fill from the unmodified image in both controls.
        hist = image.convert("L").histogram()
        cutoff = (width * height - 1) // 2
        count = 0
        for fill, value in enumerate(hist):
            count += value
            if count > cutoff:
                break
        box = target if condition == "target_occluded" else control
        canvas.paste((fill, fill, fill), tuple(box))
    ImageDraw.Draw(canvas).rectangle(
        (x1, y1, x2 - 1, y2 - 1), outline=(255, 0, 0),
        width=max(2, round(0.003 * min(width, height))),
    )
    canvas.info.clear()
    output = BytesIO()
    canvas.save(output, format="PNG")
    return output.getvalue()


def resolve_paths(roster, rows, file_digest):
    expected = {row["image_id"]: row
                for row in roster["initial_images"] + roster["reserve_images"]}
    require(len(expected) == 180, "DEV roster size differs")
    allowed = [(PACKAGE / "images").resolve(), Path("/workspace/ssod/data/images").resolve()]
    paths = {}
    for row in rows:
        image_id = row["image_id"]
        image = expected[image_id]
        require(row["image_sha256"] == image["sha256"], "Image identity differs from roster")
        if image_id in paths:
            continue
        path = Path(image["path"])
        if not path.is_absolute():
            path = PACKAGE / "images" / path if len(path.parts) == 1 else PACKAGE / path
        path = path.resolve(strict=True)
        require(any(path.is_relative_to(directory) for directory in allowed),
                f"Image path outside DEV roots: {image_id}")
        require(file_digest(path) == image["sha256"], f"Image checksum mismatch: {image_id}")
        paths[image_id] = path
    return paths


def run():
    from PIL import Image
    import PIL

    sys.path.insert(0, str(SOURCE))
    from src.utils.ssl_vlm_u_review import (
        file_digest, json_bytes, local_medgemma, parse_verdict, publish,
    )

    def read_locked(path, expected):
        data = path.read_bytes()
        require(sha256(data).hexdigest() == expected, f"Input SHA256 mismatch: {path}")
        return json.loads(data)

    occlusion_sha = "0ab477f426a446be94f0de37ee37244c85ff0249e0e10ad4dde9a9e6f743d8e6"
    roster_sha = "0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5"
    occlusion = read_locked(STAGE / "dev180_v04_occlusion_plan.json", occlusion_sha)
    roster = read_locked(STAGE / "val_dev_roster_v0_3.json", roster_sha)
    require(occlusion["role"] == roster["validation_role"] == "VAL_DEV", "Wrong dataset role")
    rows = sorted(occlusion["rows"], key=lambda row: (row["cell"], tuple(row["id"])))
    require(len(rows) == len({tuple(row["id"]) for row in rows}) == 359,
            "Expected 359 distinct review assignments")
    require(Counter(row["cell"] for row in rows) == EXPECTED_COUNTS, "Unexpected scope by cell")
    require(all(row["class_id"] in TERMS and row["status"] == "PAIR_OK" for row in rows),
            "Invalid review class or missing occlusion pair")
    paths = resolve_paths(roster, rows, file_digest)

    identity = {
        "role": "VAL_DEV", "model": MODEL_ID, "revision": REVISION,
        "model_files_sha256": sha256(json_bytes(MODEL_FILES)).hexdigest(),
        "script_sha256": file_digest(Path(__file__)),
        "review_module_sha256": file_digest(SOURCE / "src/utils/ssl_vlm_u_review.py"),
        "pillow_version": PIL.__version__, "decoding": "greedy",
        "max_new_tokens": MAX_TOKENS, "timeout_seconds": TIMEOUT_SEC,
        "automatic_retries": 0,
    }

    def prepared():
        for row in rows:
            with Image.open(paths[row["image_id"]]) as source:
                require(source.getexif().get(274, 1) == 1, "Image orientation differs")
                image = source.convert("RGB")
            prompt = PROMPT.replace("[CLASS]", TERMS[row["class_id"]])
            for condition in CONDITIONS:
                image_bytes = render(image, row["target_xyxy"], row["control_xyxy"], condition)
                request = {"image_sha256": sha256(image_bytes).hexdigest(), "prompt": prompt,
                           "identity": identity}
                key = sha256(json_bytes(request)).hexdigest()
                entry = {"candidate_id": row["id"], "cell": row["cell"],
                         "condition": condition, "request_sha256": key}
                yield entry, request, image_bytes

    def seal(path, value):
        payload = json_bytes(value)
        if path.exists():
            require(path.read_bytes() == payload, f"Frozen output differs: {path}")
        else:
            publish(path, payload)
        return sha256(payload).hexdigest()

    # Complete the payload manifest before any model acquisition.
    manifest = [entry for entry, _, _ in prepared()]
    require(len(manifest) == 359, "Logical request count differs from approval")
    plan_sha = seal(OUTPUT / "request_manifest.json", {
        "schema": "b3-v0.5-dev-original-screen-plan/1", "identity": identity,
        "roster_sha256": roster_sha, "occlusion_sha256": occlusion_sha,
        "decision_condition": "original", "screen_rules": RULES, "records": manifest,
    })
    unique = len({item["request_sha256"] for item in manifest})
    print(f"DEV_V05_REQUEST_PLAN_FROZEN=PASS LOGICAL=359 UNIQUE={unique} SHA256={plan_sha}", flush=True)

    generate = None
    actual_calls = 0
    results = []
    statuses = Counter()

    for index, (entry, request, image_bytes) in enumerate(prepared()):
        require(entry == manifest[index], "Rendered request differs from frozen plan")
        key = entry["request_sha256"]
        receipt = OUTPUT / "responses" / (key + ".json")
        if receipt.exists():
            record = json.loads(receipt.read_bytes())
            require(record["request"] == request, f"Response request mismatch: {key}")
            digest = record.pop("content_sha256")
            require(digest == sha256(json_bytes(record)).hexdigest(), f"Response checksum mismatch: {key}")
        else:
            started = OUTPUT / "attempts" / (key + ".json")
            if started.exists():
                require(started.read_bytes() == json_bytes(request), f"Attempt mismatch: {key}")
                record = {"request": request, "raw": "", "status": "interrupted", "seconds": None}
            else:
                if generate is None:
                    import torch
                    import transformers
                    require(torch.__version__ == "2.6.0+cu118" and transformers.__version__ == "4.57.3",
                            "VLM runtime versions differ from the verified stack")
                    for name, expected in MODEL_FILES.items():
                        require((SNAPSHOT / name).stat().st_size == expected["size"],
                                f"Model file size mismatch: {name}")
                    generate = local_medgemma(SNAPSHOT, max_tokens=MAX_TOKENS, timeout=TIMEOUT_SEC,
                                              expected_files={k: v["sha256"] for k, v in MODEL_FILES.items()})
                publish(started, json_bytes(request))
                raw, status, elapsed = generate(image_bytes, request["prompt"])
                require(status in {"complete", "timeout"} and isinstance(raw, str), "Unexpected VLM result")
                actual_calls += 1
                record = {"request": request, "raw": raw, "status": status, "seconds": elapsed}
            digest = sha256(json_bytes(record)).hexdigest()
            publish(receipt, json_bytes({**record, "content_sha256": digest}))

        verdict = parse_verdict(record["raw"]) if record["status"] == "complete" else None
        status = "valid" if verdict is not None else (
            "invalid_schema" if record["status"] == "complete" else record["status"]
        )
        statuses[status] += 1
        results.append({**entry, "receipt_sha256": digest, "status": status, "verdict": verdict,
                        "actionable_rejection": entry["condition"] == "original"
                        and verdict == ("reject", "yes")})
        if (index + 1) % 30 == 0 or index + 1 == len(manifest):
            print(f"DEV_V05_VLM_PROGRESS={index + 1}/359 NEW_CALLS_THIS_RUN={actual_calls}", flush=True)

    require(len(results) == 359, "Response ledger is incomplete")
    decision_batches = {(r["candidate_id"][0], r["candidate_id"][1])
                        for r in results if r["actionable_rejection"]}
    response_sha = seal(OUTPUT / "phase_a_frozen_responses.json", {
        "schema": "b3-v0.5-dev-original-screen-responses/1", "role": "VAL_DEV",
        "request_manifest_sha256": plan_sha, "statuses": dict(statuses),
        "records": results, "actionable_reject_batches": len(decision_batches),
        "validation_labels_read": False, "scientific_decision": "PENDING_ORIGINAL_SCREEN_SCORING",
        "final_test_firewall": "CLOSED",
    })
    print(f"DEV_V05_PHASE_A_FROZEN=PASS SHA256={response_sha}")
    print(f"DEV_V05_RESPONSES={dict(statuses)}")
    print(f"DEV_V05_ACTIONABLE_REJECT_BATCHES={len(decision_batches)}/540")
    print(f"DEV_V05_PHASE_A_PATH={OUTPUT / 'phase_a_frozen_responses.json'}")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".run.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()


if __name__ == "__main__":
    main()
