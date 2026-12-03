"""Freeze C1 marked-image payloads and deduplicated request counts, without VLM."""

from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import os
import re
import struct
import sys
from tempfile import NamedTemporaryFile

from PIL import Image, ImageDraw

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
PACKAGE = Path("/workspace/ssod/val_dev_input_package")
OUTPUT = STAGE / "dev_u_addition_amendment_v1"
PREFLIGHT_SHA = "433fa9ae2cd5895def5538f7b58f38874d105f6cd320b9bc2e56aa200e5c1050"
ROSTER_SHA = "0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5"
REVIEW_SHA = "d972d120ec4122dc0c5589e1e8814944e7e059db4083531c84179e3e36fc0c89"
REVISION = "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"
SOURCE = STAGE / "B3_SSL_VLM_892991e"
INTEGRITY_PATH = Path("/workspace/ssod/vlm_models/medgemma_snapshot_integrity_manifest.json")
TERMS = ("Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
         "Consolidation", "ILD", "Infiltration", "Lung Opacity", "Nodule/Mass",
         "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
         "Pulmonary fibrosis")
CONDITIONS = ("original", "target_occluded", "off_target_occluded")
BUDGET = {"max_dev_configurations": 3, "max_new_calls": 6000, "max_gpu_hours": 3, "max_usd": 10}
RUNTIME = {"torch": "2.6.0+cu118", "transformers": "4.57.3", "pillow": "12.3.0"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest_json(value):
    return sha256(json_bytes(value)).hexdigest()


def locked(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"SHA256_MISMATCH: {path}")
    return data


def load_image(entry):
    path = Path(entry["path"])
    if not path.is_absolute():
        path = (PACKAGE / "images" if len(path.parts) == 1 else PACKAGE) / path
    path = path.resolve(strict=True)
    roots = ((PACKAGE / "images").resolve(), Path("/workspace/ssod/data/images").resolve())
    require(any(path.is_relative_to(root) for root in roots), "IMAGE_OUTSIDE_VAL_DEV_ROOTS")
    with Image.open(BytesIO(locked(path, entry["sha256"]))) as image:
        require(image.getexif().get(274, 1) == 1, "UNEXPECTED_IMAGE_ORIENTATION")
        return path, image.convert("RGB")


def gray_median(image):
    rank = (image.width * image.height - 1) // 2
    for fill, count in enumerate(image.convert("L").histogram()):
        rank -= count
        if rank < 0:
            return fill
    raise ValueError("EMPTY_IMAGE")


def check_masks(target, off_target, size):
    width, height = size
    boxes = (target,) if off_target is None else (target, off_target)
    for x1, y1, x2, y2 in boxes:
        require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, "BOX_OUTSIDE_IMAGE")
    if off_target is not None:
        x1, y1, x2, y2 = target
        a1, b1, a2, b2 = off_target
        require((x2-x1, y2-y1) == (a2-a1, b2-b1)
                and (x2 <= a1 or a2 <= x1 or y2 <= b1 or b2 <= y1), "INVALID_OFF_TARGET_MASK")


def render(image, target, mask, gray):
    x1, y1, x2, y2 = target
    canvas = image.copy()
    if mask is not None:
        canvas.paste((gray, gray, gray), mask)
    width = min(max(2, round(.003 * min(image.size))), max(1, min(x2-x1, y2-y1) // 4))
    ImageDraw.Draw(canvas).rectangle((x1, y1, x2-1, y2-1), outline=(255, 0, 0), width=width)
    canvas.info.clear()
    return canvas


def pixels_sha(image):
    result = sha256(struct.pack(">II", *image.size))
    result.update(image.tobytes())
    return result.hexdigest()


def object_from_pairs(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "DUPLICATE_RESPONSE_KEYS")
    return obj


def parse_response(raw):
    """Normalize only wrappers around a complete strict v0.3 response object."""
    text = raw.strip().removesuffix("<end_of_turn>").rstrip()
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    elif text.startswith('"'):
        text = "{" + text + "}"
    try:
        obj = json.loads(text, object_pairs_hook=object_from_pairs)
    except (ValueError, RecursionError):
        return None
    if (not isinstance(obj, dict) or obj.keys() != {"verdict", "region"}
            or not all(isinstance(value, str) for value in obj.values())
            or obj["verdict"] not in {"support", "reject", "uncertain"}
            or obj["region"] not in {"yes", "no", "uncertain"}):
        return None
    return obj["verdict"], obj["region"]


def publish(path, payload):
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(payload)
        temporary.flush()
        os.fsync(temporary.fileno())
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            require(path.read_bytes() == payload, "EXISTING_C1_PLAN_DIFFERS")


def main():
    layout = json.loads(locked(OUTPUT / "geometry_budget_preflight.json", PREFLIGHT_SHA))
    roster = json.loads(locked(STAGE / "val_dev_roster_v0_3.json", ROSTER_SHA))
    require(layout["role"] == roster["validation_role"] == "VAL_DEV"
            and layout["gt_read"] is False and layout["vlm_calls"] == 0
            and layout["final_test_firewall"] == "CLOSED" and layout["revision"] == REVISION
            and layout["limits"] == BUDGET, "C1_GEOMETRY_AUTHORITY_MISMATCH")
    require({package: version(package) for package in RUNTIME} == RUNTIME, "C1_RUNTIME_MISMATCH")
    locked(SOURCE / "src/utils/ssl_vlm_u_review.py", REVIEW_SHA)
    sys.path.insert(0, str(SOURCE))
    from src.utils.ssl_vlm_u_review import PROMPTS, SCHEMA

    full_prompt = PROMPTS["P1"] + SCHEMA
    require("[CLASS]" in full_prompt, "C1_CLASS_PLACEHOLDER_MISSING")
    prompts = {cls: full_prompt.replace("[CLASS]", term) for cls, term in enumerate(TERMS)}
    integrity = INTEGRITY_PATH.read_bytes()
    inventory = json.loads(integrity)
    require(inventory["revision"] == REVISION and inventory["model_id"] == "google/medgemma-1.5-4b-it",
            "C1_SNAPSHOT_IDENTITY_MISMATCH")
    identity = {
        "role": "VAL_DEV", "config": "C1", "model": inventory["model_id"], "revision": REVISION,
        "model_integrity_manifest_sha256": sha256(integrity).hexdigest(),
        "source_review_sha256": REVIEW_SHA, "runtime": RUNTIME,
        "processor": {"use_fast": False, "do_pan_and_scan": False},
        "image_count": 1, "dtype": "bfloat16", "decoding": "greedy", "max_new_tokens": 96,
        "timeout_seconds": 60, "automatic_retries": 0,
        "pixel_hash": "uint32be_width_height_then_rgb",
        "renderer": "neutral_grayscale_median_mask_then_target_outline_width_capped_by_box_size",
        "parser": "exact_json_keys_optional_full_fence_or_missing_braces_and_one_terminal_marker",
    }
    identity_sha = digest_json(identity)
    images = {r["image_id"]: r for r in roster["initial_images"] + roster["reserve_images"]}
    require(len(images) == 180, "C1_ROSTER_SIZE_MISMATCH")
    by_image = defaultdict(list)
    for row in layout["candidates"]:
        by_image[row["image_id"]].append(row)

    records, requests = [], {}
    condition_totals = Counter()
    for i, (image_id, candidates) in enumerate(sorted(by_image.items()), 1):
        entry = images[image_id]
        path, image = load_image(entry)
        gray = gray_median(image)
        hashes = {}
        for row in candidates:
            require(row["image_sha256"] == entry["sha256"] and list(image.size) == row["image_size"],
                    "C1_IMAGE_GEOMETRY_MISMATCH")
            target = tuple(row["target_xyxy"])
            control = None if row["off_target_xyxy"] is None else tuple(row["off_target_xyxy"])
            check_masks(target, control, image.size)
            choices = [("original", None)]
            if control is not None:
                choices.extend((("target_occluded", target), ("off_target_occluded", control)))
            generated = {}
            for condition, mask in choices:
                if (target, mask) not in hashes:
                    hashes[target, mask] = pixels_sha(render(image, target, mask, gray))
                content = {"identity_sha256": identity_sha, "image_pixels_sha256": hashes[target, mask],
                           "prompt": prompts[row["class_id"]]}
                key = digest_json(content)
                generated[condition] = (key, {"content": content, "source_sha256": entry["sha256"],
                                              "source_path": str(path), "target_xyxy": target,
                                              "mask_xyxy": mask, "mask_gray": gray})
            control_status = "PAIR_OK" if control is not None else "NO_DISJOINT_EQUAL_AREA_CONTROL"
            if len({key for key, _ in generated.values()}) != len(generated):
                generated = {"original": generated["original"]}
                control_status = "NON_DISTINCT_RENDERED_CONTROL"
            keys = {}
            for condition, (key, request) in generated.items():
                requests.setdefault(key, request)
                keys[condition] = key
                condition_totals[condition] += 1
            records.append({"candidate_id": row["id"], "cell": row["cell"], "image_id": image_id,
                            "class_id": row["class_id"], "control_status": control_status, "requests": keys})
        if i % 20 == 0 or i == len(by_image):
            print(f"B3_ADD_C1_FREEZE_PROGRESS={i}/{len(by_image)}", flush=True)

    logical = sum(condition_totals.values())
    require(len({tuple(row["candidate_id"]) for row in records}) == len(records)
            == layout["primary_logical_requests"] == 1786
            and logical <= layout["c1_logical_upper_bound"] == 5358
            and condition_totals["target_occluded"] == condition_totals["off_target_occluded"]
            and len(requests) <= logical <= BUDGET["max_new_calls"], "C1_REQUEST_COUNT_MISMATCH")
    report = {"schema": "b3-u-addition-c1-payload-plan/1", "role": "VAL_DEV", "identity": identity,
              "identity_sha256": identity_sha, "geometry_preflight_sha256": PREFLIGHT_SHA,
              "roster_sha256": ROSTER_SHA, "limits": BUDGET, "val_gt_read": False, "new_vlm_calls": 0,
              "final_test_firewall": "CLOSED", "h_vlm_enabled": False,
              "condition_logical_counts": dict(condition_totals),
              "control_status_counts": dict(Counter(r["control_status"] for r in records)),
              "logical_calls": logical, "unique_calls": len(requests),
              "max_call_headroom_after_c1": BUDGET["max_new_calls"] - len(requests),
              "billing_projection": "NOT_VERIFIED", "records": records, "requests": requests}
    payload = json_bytes(report)
    path = OUTPUT / "c1_frozen_payload_plan.json"
    publish(path, payload)
    print(f"B3_ADD_C1_PAYLOAD_FREEZE=PASS LOGICAL={logical} UNIQUE={len(requests)} "
          f"PAIRED={condition_totals['target_occluded']} "
          f"NON_DISTINCT={report['control_status_counts'].get('NON_DISTINCT_RENDERED_CONTROL', 0)} "
          f"CALL_MARGIN={BUDGET['max_new_calls'] - len(requests)} BILLING=NOT_VERIFIED "
          f"GT_READ=0 VLM_CALLS=0 SHA256={sha256(payload).hexdigest()} PATH={path}", flush=True)


if __name__ == "__main__":
    main()
