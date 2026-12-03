"""Freeze the approved U-only confirmation requests without reading GT or calling VLM."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
PREFLIGHT = STAGE / "u_val_gate_internal_preflight_v1"
WORK = PREFLIGHT / "val_gate_u_only_v1"
PREFLIGHT_SHA = "9ed1b03e2bcd74198699f0df3ad405d4d717d94486ac8a42a539172e07a8ed0e"
IMAGES_SHA = "5468a195ce500289620cda2fc358b7013c71da7c260bf4e9eece64ba9a404dc8"
ROSTER_SHA = "525fe5f8e425c2510fd150b8429de9a298fcc0cf66699609ed8cfa3869cac832"
DEV_CONFIG_SHA = "452d5aeca24809a4c125988013a446349e1fb0fdf315e179d45ecacf448687fc"
HELPERS = {
    "freeze_b3_explore_single_box_dev.py": "743727cdbdc0d0d6ea34ad6c39f7fd6b6b6a1e1ba4cac9df35b0458c94087646",
    "freeze_b3_explore_requests_dev.py": "730a24409203ff071a101f9807ae9ae2040d1fd901b87274c7056a8bdbd773b4",
    "freeze_b3_u_addition_c1_payloads.py": "deb0e73a8c90daabd48f308d57f6bc55c8c739266ef16b446964fe16087a2f0a",
}
BUDGET = {"new_calls": 400, "gpu_seconds": 3600, "usd": 2}
COUNTS = {"R50_B05": 21, "R50_B10": 17, "R50_B20": 20, "SWIN_B05": 21, "SWIN_B10": 21, "SWIN_B20": 23}
SALT = "b3-u-gate-visual-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def locked(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, f"SHA256_MISMATCH {path}")
    return json.loads(raw)


def batch_key(row):
    return row["cell"], row["run_id"], row["batch_ordinal"]


def choose_controls(batches):
    buckets = defaultdict(list)
    for batch in batches:
        buckets[batch["cell"]].append(batch_key(batch))
    require(Counter({cell: len(keys) for cell, keys in buckets.items()}) == COUNTS,
            "ELIGIBLE_CELL_POPULATION_MISMATCH")
    return {key for keys in buckets.values()
            for key in sorted(keys, key=lambda key: (sha(f"{SALT}:{':'.join(map(str, key))}".encode()), key))[:6]}


@lru_cache(maxsize=4)
def read_image(path, checksum):
    from freeze_b3_u_addition_c1_payloads import gray_median

    source = Path(path).resolve(strict=True)
    roots = [(PREFLIGHT / "jpg_inputs/images").resolve(),
             Path("/workspace/ssod/val_dev_input_package/images").resolve()]
    require(source.suffix.lower() in {".jpg", ".jpeg"} and any(source.is_relative_to(root) for root in roots),
            "IMAGE_OUTSIDE_APPROVED_ROOTS")
    raw = source.read_bytes()
    require(sha(raw) == checksum, "IMAGE_SHA_MISMATCH")
    with Image.open(BytesIO(raw)) as image:
        require(image.getexif().get(274, 1) == 1, "IMAGE_ORIENTATION_MISMATCH")
        rgb = image.convert("RGB")
    return rgb, gray_median(rgb)


def render_request(view):
    from freeze_b3_explore_requests_dev import TILE, tile
    from freeze_b3_u_addition_c1_payloads import render

    image, gray = read_image(view["path"], view["source_sha256"])
    require(list(image.size) == list(view["size"]), "IMAGE_SIZE_MISMATCH")
    display = render(image, tuple(view["target"]), view["mask"], gray)
    canvas = Image.new("RGB", (2*TILE, TILE))
    tile(canvas, display, (0, 0))
    tile(canvas, display.crop(tuple(view["zoom"])), (TILE, 0))
    return canvas


def image_path(entry):
    ident = str(entry["image_id"])
    require(ident.isascii() and ident.isdigit(), "INVALID_IMAGE_ID")
    if entry["mode"] == "reuse":
        path = Path(entry["path"]).resolve(strict=True)
        require(path.is_relative_to(Path("/workspace/ssod/val_dev_input_package/images").resolve()),
                "INVALID_REUSED_IMAGE_PATH")
        return str(path)
    name = f"images/{ident}.jpg"
    require(entry["mode"] == "upload" and entry["path"] == name, "INVALID_STAGED_IMAGE_PATH")
    return str(PREFLIGHT / "jpg_inputs" / name)


def describe(candidate, entries):
    from freeze_b3_explore_requests_dev import pixel_box, zoom_box

    entry = entries[str(candidate["image_id"])]
    path = image_path(entry)
    image, _ = read_image(path, entry["sha256"])
    target = pixel_box(candidate["bbox_xyxy"], image.size)
    return {"candidate_id": candidate["candidate_id"], "image_id": candidate["image_id"],
            "path": path, "source_sha256": entry["sha256"], "size": image.size,
            "target": target, "zoom": zoom_box(target, image.size)}


def build(batches, entries, identity_sha, prompt_template):
    from freeze_b3_explore_requests_dev import nearby
    from freeze_b3_u_addition_c1_payloads import TERMS, digest_json, pixels_sha

    controls = choose_controls(batches)
    requests, records = {}, []
    controls_complete = 0
    for batch in sorted(batches, key=batch_key):
        group = batch_key(batch)
        pair = batch["u_pair_teacher_order"]
        chosen = {tuple(item["candidate_id"]) for item in batch["b2_selected"]}
        require(len(pair) == 2 and pair[0]["class_id"] == pair[1]["class_id"]
                and all(item["score"] > .50 and item["image_id"] in batch["image_ids"]
                        and tuple(item["candidate_id"]) not in chosen for item in pair)
                and pair == sorted(pair, key=lambda item: (-item["score"], tuple(item["candidate_id"]))),
                "PAIR_AUTHORITY_MISMATCH")
        prompt = prompt_template.replace("[CLASS]", TERMS[pair[0]["class_id"]])
        views = [describe(candidate, entries) for candidate in pair]
        configs = [{"original": {**view, "mask": None}} for view in views]
        originals = [pixels_sha(render_request(variant["original"])) for variant in configs]
        controls_ready = group in controls
        if controls_ready:
            for i, view in enumerate(views):
                excluded = [item["target"] for item in views if item["image_id"] == view["image_id"]]
                mask = nearby(view["target"], view["size"], excluded)
                if mask is None:
                    controls_ready = False
                    break
                target = {**view, "mask": view["target"]}
                off_target = {**view, "mask": mask}
                if len({originals[i], pixels_sha(render_request(target)),
                        pixels_sha(render_request(off_target))}) != 3:
                    controls_ready = False
                    break
                configs[i].update({"target_occluded": target, "off_target_occluded": off_target})
        if not controls_ready:
            configs = [{"original": variant["original"]} for variant in configs]
        controls_complete += controls_ready
        record = dict(zip(("cell", "run_id", "batch_ordinal"), group))
        record.update({"visual_selected": group in controls, "visual_complete": controls_ready, "candidates": []})
        for candidate, variants, original_sha in zip(pair, configs, originals):
            refs = {}
            for condition, view in variants.items():
                content = {"identity_sha256": identity_sha, "prompt": prompt,
                           "image_pixels_sha256": original_sha if condition == "original"
                           else pixels_sha(render_request(view))}
                request = digest_json(content)
                requests.setdefault(request, {"content": content, "view": view})
                refs[condition] = request
            record["candidates"].append({"candidate_id": candidate["candidate_id"], "requests": refs})
        records.append(record)
    return records, requests, controls_complete


def main():
    here = Path(__file__).resolve().parent
    for name, expected in HELPERS.items():
        require(sha((here / name).read_bytes()) == expected, f"HELPER_SHA_MISMATCH {name}")
    from freeze_b3_explore_single_box_dev import LABEL_IDS, PROMPT
    from freeze_b3_u_addition_c1_payloads import RUNTIME, digest_json, json_bytes, publish

    require(version("pillow") == RUNTIME["pillow"], "PILLOW_VERSION_MISMATCH")
    plan = locked(PREFLIGHT / "teacher_preflight_plan.json", PREFLIGHT_SHA)
    roster = locked(PREFLIGHT / "jpg_inputs/roster.json", ROSTER_SHA)
    image_manifest = locked(PREFLIGHT / "jpg_inputs/image_manifest.json", IMAGES_SHA)
    dev = locked(STAGE / "dev_uh_explore_v1/single_box_logit_request_plan.json", DEV_CONFIG_SHA)
    require(plan["role"] == roster["role"] == image_manifest["role"] == "VAL_GATE_CANDIDATE_PREFLIGHT"
            and plan["roster_sha256"] == image_manifest["roster_sha256"] == ROSTER_SHA
            and plan["image_manifest_sha256"] == IMAGES_SHA and plan["gt_read"] is False
            and plan["new_vlm_calls"] == 0 and plan["final_test_firewall"] == "CLOSED"
            and plan["h_vlm_enabled"] is False and plan["eligible_u_pairs"] == 123
            and len(plan["batches"]) == 138 and len(plan["teacher_runs"]) == 12
            and all(row["all_off_parity"] for row in plan["teacher_runs"]), "PREFLIGHT_AUTHORITY_MISMATCH")
    require(dev["role"] == "VAL_DEV" and dev["prompt_template"] == PROMPT
            and dev["identity"]["label_token_ids"] == LABEL_IDS, "DEV_CONFIG_MISMATCH")
    entries = {str(row["image_id"]): row for row in image_manifest["images"]}
    ids = {str(image["image_id"]) for batch in roster["batches"] for image in batch["images"]}
    require(len(entries) == len(image_manifest["images"]) == len(ids) == 552 and set(entries) == ids,
            "IMAGE_ROSTER_MISMATCH")
    eligible = [row for row in plan["batches"] if row["u_pair_teacher_order"] is not None]
    identity = {**dev["identity"], "role": "VAL_GATE", "config": "u_only_single_box_confirm_v1"}
    records, requests, controls_complete = build(eligible, entries, digest_json(identity), dev["prompt_template"])
    logical = sum(len(item["requests"]) for batch in records for item in batch["candidates"])
    require(len(records) == 123 and logical == 246 + 4 * controls_complete
            and len(requests) <= logical <= 390 < BUDGET["new_calls"], "REQUEST_BUDGET_MISMATCH")

    report = {"schema": "b3-u-only-val-gate-request-plan/1", "role": "VAL_GATE",
              "preflight_plan_sha256": PREFLIGHT_SHA, "roster_sha256": ROSTER_SHA,
              "image_manifest_sha256": IMAGES_SHA, "dev_config_sha256": DEV_CONFIG_SHA,
              "identity": identity, "identity_sha256": digest_json(identity),
              "h_vlm_enabled": False, "visual_sampling_salt": SALT, "visual_selected": 36,
              "visual_complete": controls_complete, "original_logical_requests": 246,
              "logical_requests": logical, "unique_requests": len(requests), "budget": BUDGET,
              "records": records, "requests": requests, "gt_read": False,
              "new_vlm_calls": 0, "val_gate": "AUTHORIZED", "final_test_firewall": "CLOSED"}
    WORK.mkdir(exist_ok=True)
    path = WORK / "request_plan.json"
    blob = json_bytes(report)
    publish(path, blob)
    print(f"B3_U_VAL_GATE_FREEZE=PASS BATCHES=123 ORIGINAL_LOGICAL=246 VISUAL_PAIRS={controls_complete}/36 "
          f"LOGICAL={logical} UNIQUE={len(requests)} SHA256={sha(blob)} GT_READ=0 VLM_CALLS=0 "
          f"FINAL_TEST=CLOSED PATH={path}")


if __name__ == "__main__":
    main()
