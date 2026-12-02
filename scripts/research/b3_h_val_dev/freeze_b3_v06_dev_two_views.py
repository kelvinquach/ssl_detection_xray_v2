"""Freeze B3 v0.6 VAL_DEV two-view requests without model generation."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
PACKAGE = Path("/workspace/ssod/val_dev_input_package")
V05 = STAGE / "dev_v0_5_original_screen"
V06 = STAGE / "dev_v0_6_two_views"
SNAPSHOT = Path(
    "/workspace/ssod/vlm_models/hub/models--google--medgemma-1.5-4b-it/snapshots/"
    "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"
)
RESPONSES_SHA = "036fe0fa301ce50fcc95b4098b1e06716e0ba96df13a881e043cc96e6ad2982e"
OCCLUSION_SHA = "0ab477f426a446be94f0de37ee37244c85ff0249e0e10ad4dde9a9e6f743d8e6"
ROSTER_SHA = "0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5"
PROCESSOR_FILES = {
    "added_tokens.json": "50b2f405ba56a26d4913fd772089992252d7f942123cc0a034d96424221ba946",
    "chat_template.jinja": "7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4",
    "config.json": "300c724c2c1fcdea39f1e21865cb1b14a605f1e3bb5ef50550faaa48da944fc8",
    "preprocessor_config.json": "5b2f684b616a25f3cd4a700e5e471a07fcaabc5ec07871d2231b7e376e8648ce",
    "processor_config.json": "3ffd5f11778dc73e2b69b3c00535e4121e1badf7018136263cd17b5b34fbaa53",
    "special_tokens_map.json": "2f7b0adf4fb469770bb1490e3e35df87b1dc578246c5e7e6fc76ecf33213a397",
    "tokenizer.json": "7d4046bf0505a327dd5a0abbb427ecd4fc82f99c2ceaa170bc61ecde12809b0c",
    "tokenizer.model": "1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c",
    "tokenizer_config.json": "88269475414d45d3e59892d3519b0d4e28ec6416fecf6b523fb986cbe452075f",
}
ADDED_PROMPT = (
    "The two views show the same radiograph. Use the first for context "
    "and both to assess the marked finding and location."
)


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


def main():
    import PIL
    from PIL import Image

    require(PIL.__version__ == "12.3.0", f"PILLOW_VERSION_MISMATCH: {PIL.__version__}")
    responses = json.loads(read_locked(V05 / "phase_a_frozen_responses.json", RESPONSES_SHA))
    manifest = json.loads(read_locked(
        V05 / "request_manifest.json", responses["request_manifest_sha256"],
    ))
    occlusion = json.loads(read_locked(STAGE / "dev180_v04_occlusion_plan.json", OCCLUSION_SHA))
    roster = json.loads(read_locked(STAGE / "val_dev_roster_v0_3.json", ROSTER_SHA))
    require(
        responses["role"] == manifest["identity"]["role"] == occlusion["role"]
        == roster["validation_role"] == "VAL_DEV"
        and manifest["occlusion_sha256"] == OCCLUSION_SHA and manifest["roster_sha256"] == ROSTER_SHA
        and not responses["validation_labels_read"],
        "VAL_DEV_AUTHORITY_MISMATCH",
    )
    rows = sorted(occlusion["rows"], key=lambda row: (row["cell"], tuple(row["id"])))
    entries = {tuple(row["candidate_id"]): row for row in manifest["records"]}
    require(
        len(rows) == len(entries) == len(manifest["records"]) == 359
        and {tuple(row["id"]) for row in rows} == set(entries)
        and all(entries[tuple(row["id"])]["cell"] == row["cell"] and
                entries[tuple(row["id"])]["condition"] == "original" for row in rows),
        "FROZEN_CANDIDATE_SCOPE_MISMATCH",
    )
    images = {row["image_id"]: row for row in roster["initial_images"] + roster["reserve_images"]}
    require(len(images) == 180, "VAL_DEV_ROSTER_SIZE_MISMATCH")

    for name, digest in PROCESSOR_FILES.items():
        read_locked(SNAPSHOT / name, digest)
    source = STAGE / "B3_SSL_VLM_892991e"
    module_sha = manifest["identity"]["review_module_sha256"]
    read_locked(source / "src/utils/ssl_vlm_u_review.py", module_sha)
    sys.path.insert(0, str(source))
    from src.utils.ssl_vlm_u_review import json_bytes

    source_identity = manifest["identity"]
    require(
        source_identity["model"] == "google/medgemma-1.5-4b-it"
        and source_identity["revision"] == SNAPSHOT.name
        and source_identity["pillow_version"] == PIL.__version__
        and source_identity["decoding"] == "greedy"
        and source_identity["max_new_tokens"] == 128
        and source_identity["timeout_seconds"] == 60
        and source_identity["automatic_retries"] == 0,
        "EXPECTED_V05_MODEL_POLICY",
    )
    frozen_v05 = {tuple(row["candidate_id"]): row for row in responses["records"]}
    require(
        len(frozen_v05) == len(responses["records"]) == 359 and set(frozen_v05) == set(entries)
        and all(r["condition"] == "original" for r in frozen_v05.values()),
        "FROZEN_V05_RESPONSES_SCOPE_MISMATCH",
    )
    identity = {
        "role": "VAL_DEV",
        "model": source_identity["model"],
        "revision": source_identity["revision"],
        "model_files_sha256": source_identity["model_files_sha256"],
        "review_module_sha256": module_sha,
        "processor_files": PROCESSOR_FILES,
        "runtime": {"torch": "2.6.0+cu118", "transformers": "4.57.3", "pillow": PIL.__version__},
        "processor": {"use_fast": False, "do_pan_and_scan": False},
        "image_order": "two_images_then_text",
        "image_encoding": "RGB_PNG",
        "crop_geometry": "window_twice_box_dimensions_centered_clipped",
        "decoding": source_identity["decoding"],
        "max_new_tokens": source_identity["max_new_tokens"],
        "timeout_seconds": source_identity["timeout_seconds"],
        "automatic_retries": source_identity["automatic_retries"],
    }
    identity_sha = sha256(json_bytes(identity)).hexdigest()
    image_paths = {}
    records = []
    for row in rows:
        candidate = tuple(row["id"])
        entry = entries[candidate]
        key = entry["request_sha256"]
        receipt = json.loads((V05 / "responses" / (key + ".json")).read_bytes())
        receipt_sha = receipt.pop("content_sha256")
        require(receipt_sha == frozen_v05[candidate]["receipt_sha256"]
                == sha256(json_bytes(receipt)).hexdigest(), "V05_RECEIPT_MISMATCH")
        old_request = receipt["request"]
        require(old_request["identity"] == source_identity
                and sha256(json_bytes(old_request)).hexdigest() == key,
                "V05_REQUEST_MISMATCH")

        image_id = row["image_id"]
        image_entry = images[image_id]
        require(row["image_sha256"] == image_entry["sha256"], "IMAGE_IDENTITY_MISMATCH")
        if image_id not in image_paths:
            image_paths[image_id] = source_path(image_entry)
        raw = read_locked(image_paths[image_id], image_entry["sha256"])
        with Image.open(BytesIO(raw)) as image:
            require(image.getexif().get(274, 1) == 1, "IMAGE_ORIENTATION_MISMATCH")
            pixels = image.convert("RGB")
        target = tuple(row["target_xyxy"])
        crop = crop_box(target, pixels.size)
        require(crop[2] - crop[0] < pixels.width and crop[3] - crop[1] < pixels.height,
                f"NO_MARKER_SCALE_INCREASE: {candidate}")
        marked, global_sha = mark_v05(pixels, target)
        require(global_sha == old_request["image_sha256"], "V05_ORIGINAL_RENDER_MISMATCH")
        crop_sha = image_sha256(marked.crop(crop))
        require(crop_sha != global_sha, "CROP_VIEW_NOT_DISTINCT")
        prompt = old_request["prompt"] + " " + ADDED_PROMPT

        for condition, second_sha in (
            ("global_plus_crop", crop_sha),
            ("global_plus_duplicate", global_sha),
        ):
            request = {
                "identity_sha256": identity_sha,
                "image_sha256_in_order": [global_sha, second_sha],
                "prompt": prompt,
            }
            records.append({
                "candidate_id": row["id"], "image_id": image_id,
                "class_id": row["class_id"], "cell": row["cell"],
                "source_image_sha256": image_entry["sha256"],
                "target_xyxy": target, "crop_xyxy": crop if condition == "global_plus_crop" else None,
                "condition": condition, "request": request,
                "request_sha256": sha256(json_bytes(request)).hexdigest(),
            })

    logical_keys = {(tuple(row["candidate_id"]), row["condition"]) for row in records}
    require(len(records) == len(logical_keys) == 718, "EXPECTED_718_PAIRED_REQUESTS")
    unique = len({row["request_sha256"] for row in records})
    plan = {
        "schema": "b3-v0.6-dev-two-view-request-plan/1",
        "execution_identity": identity,
        "execution_identity_sha256": identity_sha,
        "v05_request_manifest_sha256": responses["request_manifest_sha256"],
        "v05_frozen_responses_sha256": RESPONSES_SHA,
        "val_dev_roster_sha256": ROSTER_SHA,
        "v04_candidate_plan_sha256": OCCLUSION_SHA,
        "rules": {
            "action": "reject_and_region_yes",
            "fp_rejection_recall_min_pooled": 0.30,
            "tp_rejection_rate_max_each_class": 0.10,
            "treatment_requires_more_rejected_fp_than_control": True,
        },
        "logical_requests": len(records),
        "unique_requests": unique,
        "records": records,
    }
    payload = json_bytes(plan)
    path = V06 / "request_manifest.json"
    publish_once(path, payload)
    print(f"DEV_V06_REQUEST_PLAN_FROZEN=PASS LOGICAL={len(records)} UNIQUE={unique} GENERATIONS=0")
    print(f"SHA256={sha256(payload).hexdigest()} PATH={path}")


if __name__ == "__main__":
    main()
