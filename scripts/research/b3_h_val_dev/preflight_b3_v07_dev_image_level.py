"""Freeze the approved B3 v0.7 VAL_DEV image-level plan without inference."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import PIL
from PIL import Image

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
PACKAGE = Path("/workspace/ssod/val_dev_input_package")
ROSTER_SHA = "0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5"
PAIR_SHA = "0ab477f426a446be94f0de37ee37244c85ff0249e0e10ad4dde9a9e6f743d8e6"
REVISION = "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"
MAX_CALLS = 333
MAX_GPU_SECONDS = 1800
CLASSES = {0: "aortic_enlargement", 3: "cardiomegaly"}
CELL_COUNTS = {
    "R50_B05": 38, "R50_B10": 36, "R50_B20": 47,
    "SWIN_B05": 85, "SWIN_B10": 82, "SWIN_B20": 71,
}
PROMPT = (
    "Assess this chest radiograph using visible evidence. Assess aortic enlargement "
    "and cardiomegaly independently. For each finding, use present if visible evidence "
    "supports it, absent if the image permits assessment and the finding is visibly absent, "
    "or uncertain if the image provides insufficient or ambiguous evidence. "
    'Return only one JSON object with exactly two keys: "aortic_enlargement" and '
    '"cardiomegaly". Each value must be "present", "absent", or "uncertain".'
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def read_locked(path, expected):
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == expected, f"SHA256_MISMATCH: {path}")
    return payload


def read_image(entry):
    source = Path(entry["path"])
    if not source.is_absolute():
        source = (PACKAGE / "images" if len(source.parts) == 1 else PACKAGE) / source
    source = source.resolve(strict=True)
    roots = ((PACKAGE / "images").resolve(), Path("/workspace/ssod/data/images").resolve())
    require(any(source.is_relative_to(root) for root in roots), "IMAGE_OUTSIDE_ALLOWED_ROOTS")
    with Image.open(BytesIO(read_locked(source, entry["sha256"]))) as image:
        require(image.getexif().get(274, 1) == 1, "UNEXPECTED_IMAGE_ORIENTATION")
        return source, image.convert("RGB")


def digest_rgb(image):
    digest = sha256(struct.pack(">II", *image.size))
    digest.update(image.tobytes())
    return digest.hexdigest()


def pair_boxes(row, size):
    width, height = size
    target, control = (tuple(row[key]) for key in ("target_xyxy", "control_xyxy"))
    for x, y, right, bottom in (target, control):
        require(0 <= x < right <= width and 0 <= y < bottom <= height,
                f"PAIR_BOX_OUTSIDE_IMAGE: {row['id']}")
    x, y, right, bottom = target
    cx, cy, cright, cbottom = control
    require((right - x, bottom - y) == (cright - cx, cbottom - cy)
            and (right <= cx or cright <= x or bottom <= cy or cbottom <= y),
            f"INVALID_PAIR_GEOMETRY: {row['id']}")
    return target, control


def grayscale_median(image):
    rank = (image.width * image.height - 1) // 2
    for value, count in enumerate(image.convert("L").histogram()):
        rank -= count
        if rank < 0:
            return value
    raise ValueError("EMPTY_IMAGE")


def masked_digest(image, box, fill):
    masked = image.copy()
    masked.paste((fill, fill, fill), box)
    return digest_rgb(masked)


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


def build_plan(roster, pairs):
    require(roster["validation_role"] == pairs["role"] == "VAL_DEV", "ROLE_MISMATCH")
    images = {row["image_id"]: row for row in roster["initial_images"] + roster["reserve_images"]}
    require(len(roster["initial_images"]) == 120 and len(roster["reserve_images"]) == 60
            and len(images) == 180, "DEV_ROSTER_MISMATCH")
    rows = sorted(pairs["rows"], key=lambda row: tuple(row["id"]))
    require(len(rows) == len({tuple(row["id"]) for row in rows}) == 359
            and Counter(row["cell"] for row in rows) == CELL_COUNTS
            and Counter(row["class_id"] for row in rows) == {0: 236, 3: 123},
            "DEV_CANDIDATE_SCOPE_MISMATCH")

    by_image = {}
    for row in rows:
        image_id = row["image_id"]
        require(row["status"] == "PAIR_OK" and image_id in images
                and row["image_sha256"] == images[image_id]["sha256"],
                f"DEV_CANDIDATE_IMAGE_MISMATCH: {row['id']}")
        by_image.setdefault(image_id, []).append(row)
    require(len({images[i]["sha256"] for i in by_image}) == len(by_image),
            "DUPLICATE_SOURCE_IMAGE_CONTENT")

    identity = {
        "model": "google/medgemma-1.5-4b-it", "revision": REVISION,
        "prompt": PROMPT, "image_count": 1, "use_fast": False, "do_pan_and_scan": False,
        "pixel_hash": "sha256_uint32be_width_height_then_rgb_bytes",
        "pillow": PIL.__version__, "torch": "2.6.0+cu118", "transformers": "4.57.3",
        "dtype": "bfloat16", "decoding": "greedy", "max_new_tokens": 128,
        "timeout_seconds": 60, "automatic_retries": 0,
    }
    identity_hash = sha256(json_bytes(identity)).hexdigest()
    requests = {}
    probes = []
    candidates = []
    for index, (image_id, image_rows) in enumerate(sorted(by_image.items()), 1):
        entry = images[image_id]
        path, image = read_image(entry)
        original = digest_rgb(image)
        fill = grayscale_median(image)
        representatives = {}
        for row in image_rows:
            boxes = pair_boxes(row, image.size)
            representatives.setdefault(row["class_id"], (row, boxes))
            candidates.append({
                "candidate_id": row["id"], "image_id": image_id, "class_id": row["class_id"],
                "cell": row["cell"], "run": row["run"], "original_pixels_sha256": original,
            })
        for class_id, (row, (target, control)) in sorted(representatives.items()):
            keys = {}
            for condition, box in (
                ("original", None), ("target_occluded", target), ("off_target_occluded", control)
            ):
                pixels_hash = original if box is None else masked_digest(image, box, fill)
                key = sha256(json_bytes({"identity_sha256": identity_hash,
                                          "image_pixels_sha256": pixels_hash})).hexdigest()
                request = {
                    "image_id": image_id, "source_path": str(path), "source_sha256": entry["sha256"],
                    "size": list(image.size), "mask_xyxy": box, "mask_gray": fill if box else None,
                    "image_pixels_sha256": pixels_hash,
                }
                previous = requests.setdefault(key, request)
                require(previous["image_id"] == image_id, "DUPLICATE_RENDER_ACROSS_IMAGE_IDS")
                keys[condition] = key
            require(len(set(keys.values())) == 3,
                    f"CONTROL_PIXELS_NOT_DISTINCT: {image_id}/{class_id}")
            probes.append({"image_id": image_id, "class_id": class_id,
                           "representative_candidate_id": row["id"], "requests": keys})
        if index % 20 == 0 or index == len(by_image):
            print(f"DEV_V07_PREFLIGHT_PROGRESS={index}/{len(by_image)}", flush=True)

    class_pairs = Counter(row["class_id"] for row in probes)
    require(class_pairs == {0: 69, 3: 42}, "DEV_VISUAL_SUPPORT_MISMATCH")
    logical_calls = len(by_image) + 2 * len(probes)
    require(0 < len(requests) <= logical_calls <= MAX_CALLS, "DEV_REQUEST_BUDGET_EXCEEDED")
    return {
        "schema": "b3-v0.7-dev-image-level-plan/1", "role": "VAL_DEV",
        "roster_sha256": ROSTER_SHA, "occlusion_plan_sha256": PAIR_SHA,
        "identity": identity, "identity_sha256": identity_hash,
        "probe_selection": "first_candidate_id_per_image_and_class_in_sorted_candidate_id_order",
        "action": {"condition": "original", "verdict": "absent", "positive_roi_cls_weight": 0.50},
        "dev_screen": {"fp_rejection_min_count": 8, "fp_denominator": 24,
                       "tp_action_max_rate_each_class": 0.10},
        "max_calls": MAX_CALLS, "max_gpu_seconds": MAX_GPU_SECONDS,
        "original_images": len(by_image), "pairs_by_class": dict(class_pairs),
        "logical_calls": logical_calls, "unique_calls": len(requests),
        "validation_labels_read": False, "visual_probes": probes,
        "candidates": candidates, "requests": requests,
    }


def main():
    require(PIL.__version__ == "12.3.0", f"UNEXPECTED_PILLOW_VERSION: {PIL.__version__}")
    roster = json.loads(read_locked(STAGE / "val_dev_roster_v0_3.json", ROSTER_SHA))
    pairs = json.loads(read_locked(STAGE / "dev180_v04_occlusion_plan.json", PAIR_SHA))
    plan = build_plan(roster, pairs)
    payload = json_bytes(plan)
    output = STAGE / "dev_v0_7_image_level" / "request_manifest.json"
    publish_once(output, payload)
    print(f"DEV_V07_PREFLIGHT=PASS CANDIDATES={len(plan['candidates'])} "
          f"ORIGINAL_IMAGES={plan['original_images']} VISUAL_PAIRS={len(plan['visual_probes'])} "
          f"LOGICAL_CALLS={plan['logical_calls']} UNIQUE_CALLS={plan['unique_calls']}/{MAX_CALLS} "
          f"GPU_SECONDS_CAP={MAX_GPU_SECONDS} GENERATIONS=0", flush=True)
    print(f"DEV_V07_PLAN_SHA256={sha256(payload).hexdigest()} PATH={output}", flush=True)


if __name__ == "__main__":
    main()
