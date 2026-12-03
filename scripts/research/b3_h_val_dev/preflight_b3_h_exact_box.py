"""Freeze exact-box marked/unmarked B3 H pairs on VAL_DEV without inference."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import PIL
from PIL import Image, ImageDraw

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
PACKAGE = Path("/workspace/ssod/val_dev_input_package")
ROSTER_SHA = "0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5"
PAIR_SHA = "0ab477f426a446be94f0de37ee37244c85ff0249e0e10ad4dde9a9e6f743d8e6"
REVISION = "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"
MAX_CALLS = 718
MAX_GPU_SECONDS = 1800
CELL_COUNTS = {
    "R50_B05": 38, "R50_B10": 36, "R50_B20": 47,
    "SWIN_B05": 85, "SWIN_B10": 82, "SWIN_B20": 71,
}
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


OUTPUT = STAGE / "dev_h_exact_box"
TEACHER_SHA = "a928b275b267eb6dfb4e8bdfd89d7f0b6cfedf2f70c9dfd52713528757e6e059"
MODEL_ID = "google/medgemma-1.5-4b-it"
TERMS = {0: "Aortic enlargement", 3: "Cardiomegaly"}
PROMPT = (
    "Review this full chest radiograph for {term}. Assess whether the finding is "
    "supported at the specified region, using the rest of the image as context. "
    "The region on a normalized 0-to-1000 coordinate grid is [left, top, right, bottom] "
    "= {coordinates}, with origin at the upper-left. If a box outline is shown, it "
    "only marks this region. The outline is not evidence. Finding this class elsewhere "
    "does not support the proposed box. Reply SUPPORT if visible evidence supports "
    "the finding at this location. Reply REJECT only if the region can be assessed "
    "and the visible evidence contradicts the finding there or clearly supports its "
    "absence there. Reply UNCERTAIN if the finding or its location cannot be assessed "
    "with confidence. Return exactly one word: SUPPORT, REJECT, or UNCERTAIN."
)


def render_pair(image, box, class_id):
    x1, y1, x2, y2 = box
    width, height = image.size
    require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, "BOX_OUTSIDE_IMAGE")
    coordinates = [1000 * value / size for value, size in zip(box, (width, height, width, height))]
    coordinate_text = "[" + ", ".join(format(value, ".3f") for value in coordinates) + "]"
    prompt = PROMPT.format(term=TERMS[class_id], coordinates=coordinate_text)
    marked = image.copy()
    stroke = min(max(2, round(.003 * min(image.size))), max(1, min(x2 - x1, y2 - y1) // 4))
    ImageDraw.Draw(marked).rectangle((x1, y1, x2 - 1, y2 - 1), outline=(255, 0, 0), width=stroke)
    return marked, prompt, stroke


def build_plan(roster, placement):
    require(roster["validation_role"] == placement["role"] == "VAL_DEV", "ROLE_MISMATCH")
    images = {row["image_id"]: row for row in roster["initial_images"] + roster["reserve_images"]}
    require(len(images) == 180, "VAL_DEV_ROSTER_SIZE_MISMATCH")
    rows = sorted(placement["rows"], key=lambda row: (row["image_id"], tuple(row["id"])))
    require(len(rows) == len({tuple(row["id"]) for row in rows}) == 359
            and Counter(row["class_id"] for row in rows) == {0: 236, 3: 123}
            and Counter(row["cell"] for row in rows) == CELL_COUNTS,
            "FROZEN_CANDIDATE_SCOPE_MISMATCH")
    identity = {
        "model": MODEL_ID, "revision": REVISION, "pillow": PIL.__version__,
        "torch": "2.6.0+cu118", "transformers": "4.57.3",
        "image_count": 1, "use_fast": False, "do_pan_and_scan": False,
        "pixel_hash": "sha256_uint32be_width_height_then_rgb_bytes",
        "dtype": "bfloat16", "decoding": "greedy", "max_new_tokens": 16,
        "timeout_seconds": 60, "automatic_retries": 0,
        "verdict_values": ["SUPPORT", "REJECT", "UNCERTAIN"],
        "prompt_template": PROMPT,
    }
    identity_hash = sha256(json_bytes(identity)).hexdigest()
    requests = {}
    candidate_pairs = []
    last_image = None
    for row in rows:
        image_id = row["image_id"]
        entry = images[image_id]
        require(row["status"] == "PAIR_OK" and row["image_sha256"] == entry["sha256"],
                "PLACEMENT_IMAGE_MISMATCH")
        if image_id != last_image:
            path, image = read_image(entry)
            unmarked_hash = digest_rgb(image)
            last_image = image_id
        box = row["target_xyxy"]
        require(len(box) == 4 and all(type(value) is int for value in box), "INVALID_BOX_COORDINATES")
        marked, prompt, stroke = render_pair(image, box, row["class_id"])
        marked_hash = digest_rgb(marked)
        require(marked_hash != unmarked_hash, "MARKING_DID_NOT_CHANGE_PIXELS")
        keys = {}
        for condition, pixels_sha in (("marked", marked_hash), ("unmarked", unmarked_hash)):
            key_identity = {"identity_sha256": identity_hash, "prompt": prompt,
                            "image_pixels_sha256": pixels_sha}
            key = sha256(json_bytes(key_identity)).hexdigest()
            request = {
                **key_identity, "image_id": image_id, "source_path": str(path),
                "source_sha256": entry["sha256"], "size": list(image.size),
                "mark_xyxy": box if condition == "marked" else None,
                "mark_stroke": stroke if condition == "marked" else None,
            }
            if key not in requests:
                requests[key] = request
            else:
                require(requests[key] == request, "REQUEST_REPLAY_METADATA_MISMATCH")
            keys[condition] = key
        require(keys["marked"] != keys["unmarked"], "PAIRED_REQUESTS_NOT_DISTINCT")
        candidate_pairs.append({
            "candidate_id": row["id"], "image_id": image_id, "class_id": row["class_id"],
            "run": row["run"], "cell": row["cell"], "target_xyxy": box, "requests": keys,
        })
        if len(candidate_pairs) % 60 == 0 or len(candidate_pairs) == len(rows):
            print(f"DEV_H_BOX_PREFLIGHT_PROGRESS={len(candidate_pairs)}/{len(rows)}", flush=True)

    logical = 2 * len(candidate_pairs)
    require(0 < len(requests) <= logical <= MAX_CALLS, "REQUEST_BUDGET_EXCEEDED")
    return {
        "schema": "b3-h-exact-box-dev-plan/1", "role": "VAL_DEV",
        "roster_sha256": ROSTER_SHA, "placement_sha256": PAIR_SHA, "teacher_frontier_sha256": TEACHER_SHA,
        "identity": identity, "identity_sha256": identity_hash,
        "validation_labels_read": False, "final_test_firewall": "CLOSED",
        "action": {"trigger": "REJECT", "positive_roi_cls_weight": .50},
        "controls": {"vlm": "same_prompt_and_coordinates_without_outline",
                     "teacher": "lowest_score_equal_actions_within_run_and_class"},
        "dev_checks": {"fp_min_count": 8, "fp_total": 24, "tp_max_rate_each_class": .10,
                       "more_fp_than_matched_teacher": True},
        "logical_calls": logical, "unique_calls": len(requests), "max_calls": MAX_CALLS,
        "max_gpu_seconds": MAX_GPU_SECONDS, "candidate_pairs": candidate_pairs, "requests": requests,
    }


def main():
    require(PIL.__version__ == "12.3.0", f"UNEXPECTED_PILLOW_VERSION: {PIL.__version__}")
    read_locked(STAGE / "dev_v0_7_image_level/audit_h_teacher_score_frontier.json", TEACHER_SHA)
    roster = json.loads(read_locked(STAGE / "val_dev_roster_v0_3.json", ROSTER_SHA))
    placement = json.loads(read_locked(STAGE / "dev180_v04_occlusion_plan.json", PAIR_SHA))
    plan = build_plan(roster, placement)
    payload = json_bytes(plan)
    path = OUTPUT / "request_manifest.json"
    publish_once(path, payload)
    print(f"DEV_H_BOX_PREFLIGHT=PASS BOXES={len(plan['candidate_pairs'])} "
          f"LOGICAL_CALLS={plan['logical_calls']} UNIQUE_CALLS={plan['unique_calls']}/{MAX_CALLS} "
          f"GPU_CAP_SECONDS={MAX_GPU_SECONDS} GENERATIONS=0", flush=True)
    print(f"DEV_H_BOX_PLAN_SHA256={sha256(payload).hexdigest()} PATH={path}", flush=True)


if __name__ == "__main__":
    main()
