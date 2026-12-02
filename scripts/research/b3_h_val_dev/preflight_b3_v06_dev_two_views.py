"""Verify the two-image B3 v0.6 VAL_DEV input without model generation."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
PACKAGE = Path("/workspace/ssod/val_dev_input_package")
V05 = STAGE / "dev_v0_5_original_screen"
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


def process(processor, text, first, second):
    import torch

    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "image"}, {"type": "text", "text": text},
    ]}]
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    output = processor(
        text=rendered, images=[[first, second]], return_tensors="pt",
        images_kwargs={"do_pan_and_scan": False},
    )
    pixels = output["pixel_values"]
    if pixels.ndim == 5 and pixels.shape[0] == 1:
        pixels = pixels[0]
    require(pixels.ndim == 4 and tuple(pixels.shape[:2]) == (2, 3),
            f"EXPECTED_TWO_RGB_IMAGE_TENSORS: {tuple(pixels.shape)}")
    require(torch.isfinite(pixels).all().item(), "NONFINITE_IMAGE_TENSORS")
    token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    image_tokens = int((output["input_ids"] == token).sum().item())
    require(image_tokens == 2 * processor.image_seq_length,
            f"EXPECTED_TWO_IMAGE_TOKEN_BLOCKS: {image_tokens}")
    return pixels, image_tokens


def main():
    import PIL
    from PIL import Image
    import torch
    import transformers
    from transformers import AutoProcessor

    require(
        (torch.__version__, transformers.__version__, PIL.__version__)
        == ("2.6.0+cu118", "4.57.3", "12.3.0"),
        f"RUNTIME_VERSION_MISMATCH: {torch.__version__} {transformers.__version__} {PIL.__version__}",
    )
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
    checked_sources = {}
    probes = {}
    for row in rows:
        identity = tuple(row["id"])
        image_id = row["image_id"]
        image_entry = images[image_id]
        require(row["image_sha256"] == image_entry["sha256"], "IMAGE_IDENTITY_MISMATCH")
        if image_id not in checked_sources:
            path = source_path(image_entry)
            raw = read_locked(path, image_entry["sha256"])
            with Image.open(BytesIO(raw)) as image:
                require(image.getexif().get(274, 1) == 1, "IMAGE_ORIENTATION_MISMATCH")
                checked_sources[image_id] = path, image.size
        path, size = checked_sources[image_id]
        target = tuple(row["target_xyxy"])
        crop = crop_box(target, size)
        require(crop[2] - crop[0] < size[0] and crop[3] - crop[1] < size[1],
                f"NO_MARKER_SCALE_INCREASE: {identity}")
        probes.setdefault(row["class_id"], (identity, path, target, crop))
    require(set(probes) == {0, 3}, "EXPECTED_BOTH_DEV_CLASSES")

    for name, digest in PROCESSOR_FILES.items():
        read_locked(SNAPSHOT / name, digest)
    processor = AutoProcessor.from_pretrained(SNAPSHOT, local_files_only=True, use_fast=False)
    require(bool(processor.image_processor.do_resize)
            and not getattr(processor.image_processor, "do_center_crop", False)
            and not getattr(processor.image_processor, "do_pad", False),
            "EXPECTED_FIXED_RESIZE_WITHOUT_CROP_OR_PAD")
    source = STAGE / "B3_SSL_VLM_892991e"
    read_locked(source / "src/utils/ssl_vlm_u_review.py", manifest["identity"]["review_module_sha256"])
    sys.path.insert(0, str(source))
    from src.utils.ssl_vlm_u_review import json_bytes

    frozen_receipts = {tuple(row["candidate_id"]): row for row in responses["records"]}
    for class_id, (identity, path, target, crop) in sorted(probes.items()):
        entry = entries[identity]
        receipt = json.loads((V05 / "responses" / (entry["request_sha256"] + ".json")).read_bytes())
        receipt_digest = receipt.pop("content_sha256")
        require(receipt_digest == sha256(json_bytes(receipt)).hexdigest()
                == frozen_receipts[identity]["receipt_sha256"],
                "V05_RECEIPT_REFERENCE_MISMATCH")
        base_request = receipt["request"]
        require(base_request["identity"] == manifest["identity"]
                and sha256(json_bytes(base_request)).hexdigest() == entry["request_sha256"],
                "V05_REQUEST_IDENTITY_MISMATCH")
        with Image.open(path) as image:
            marked, marked_sha = mark_v05(image.convert("RGB"), target)
        require(marked_sha == base_request["image_sha256"], "V05_ORIGINAL_RENDER_MISMATCH")
        prompt = base_request["prompt"] + " " + ADDED_PROMPT
        treatment, treatment_tokens = process(processor, prompt, marked, marked.crop(crop))
        control, control_tokens = process(processor, prompt, marked, marked)
        require(tuple(treatment.shape) == tuple(control.shape), "VIEW_TENSOR_SHAPE_MISMATCH")
        require(torch.equal(treatment[0], control[0]) and torch.equal(control[0], control[1]),
                "GLOBAL_VIEW_OR_DUPLICATE_CONTROL_MISMATCH")
        require(not torch.equal(treatment[0], treatment[1]), "CROP_VIEW_NOT_DISTINCT")
        ratio_width = marked.width / (crop[2] - crop[0])
        ratio_height = marked.height / (crop[3] - crop[1])
        print(
            f"DEV_V06_PROBE=PASS CLASS={class_id} VIEWS=2 PER_CONDITION"
            f" IMAGE_TOKENS={treatment_tokens}/{control_tokens}"
            f" MARKER_SCALE_X={ratio_width:.4f} MARKER_SCALE_Y={ratio_height:.4f}",
            flush=True,
        )
    print("DEV_V06_TWO_VIEW_PREFLIGHT=PASS CANDIDATES=359 CONDITIONS=2 GENERATIONS=0")


if __name__ == "__main__":
    main()
