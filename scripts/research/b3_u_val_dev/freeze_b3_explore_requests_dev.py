"""Freeze rendered U/H exploratory request identities on VAL_DEV without inference."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
from math import ceil, floor
from pathlib import Path

from PIL import Image

from freeze_b3_u_addition_c1_payloads import (
    INTEGRITY_PATH, ROSTER_SHA, RUNTIME, STAGE, TERMS, digest_json, gray_median,
    json_bytes, load_image, locked, pixels_sha, publish, render, require,
)

WORK = STAGE / "dev_uh_explore_v1"
PANEL_SHA = "fd92bf1ea2d5cae00b7fde1078cff222bf80fb38699c02eaae3380078e808dd5"
C1_SHA = "bb8db8cda9dd76ad22f45ab8ccc5ee422818fba926b82db52d9e346a0cb10160"
HELPER_SHA = "deb0e73a8c90daabd48f308d57f6bc55c8c739266ef16b446964fe16087a2f0a"
TILE = 448
U_PROMPT = """Compare two candidate boxes for [CLASS]. The left column is A and the right column is B. In each column the upper image shows the full radiograph and the lower image enlarges the same outlined region. The outline is a location marker, not evidence. Compare visible evidence of the named finding inside each box, using the rest of its own image only as context. Choose A or B only if its box has visible evidence and clearly stronger support than the other. If the evidence is comparable, obscured, or insufficient, choose abstain. Return only a JSON object with one key "choice" and one value "A", "B", or "abstain"."""
H_PROMPT = """Review one candidate box for [CLASS]. The left image shows the full radiograph and the right image enlarges the same outlined region. The outline is a location marker, not evidence. Keep the box if there is visible evidence of the named finding inside the box. Remove it only when the target anatomy inside the box is clearly readable and the visible anatomy contradicts that finding at this location. A finding outside the box does not count as support. If the target is obscured, ambiguous, or unreadable, abstain. Return only a JSON object with one key "choice" and one value "keep", "remove", or "abstain"."""


@lru_cache(maxsize=4)
def image_by_source(path, checksum):
    _, image = load_image({"path": path, "sha256": checksum})
    return image, gray_median(image)


def pixel_box(box, size):
    left, top, right, bottom = box
    w, h = size
    require(0 <= left < right <= w and 0 <= top < bottom <= h, "BOX_OUTSIDE_IMAGE")
    return floor(left), floor(top), ceil(right), ceil(bottom)


def disjoint(a, b):
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def nearby(region, size, excluded):
    x1, y1, x2, y2 = region
    w, h = x2 - x1, y2 - y1
    candidates = ((x1-w, y1, x1, y2), (x2, y1, x2+w, y2),
                  (x1, y1-h, x2, y1), (x1, y2, x2, y2+h))
    valid = [box for box in candidates if 0 <= box[0] < box[2] <= size[0]
             and 0 <= box[1] < box[3] <= size[1]
             and all(disjoint(box, region) for region in excluded)]
    return min(valid, key=lambda box: abs(box[0]-x1) + abs(box[1]-y1)) if valid else None


def zoom_box(box, size):
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    return (max(0, x1-w), max(0, y1-h), min(size[0], x2+w), min(size[1], y2+h))


def tile(canvas, image, offset):
    preview = image.copy()
    preview.thumbnail((TILE, TILE), Image.Resampling.LANCZOS)
    x, y = offset
    canvas.paste(preview, (x + (TILE-preview.width)//2, y + (TILE-preview.height)//2))


def render_payload(arm, views):
    require((arm == "U" and len(views) == 2) or (arm == "H" and len(views) == 1),
            "VIEW_COUNT_MISMATCH")
    canvas = Image.new("RGB", (2*TILE, 2*TILE if arm == "U" else TILE))
    for i, view in enumerate(views):
        image, gray = image_by_source(view["path"], view["source_sha256"])
        display = render(image, tuple(view["target"]), view["mask"], gray)
        zoom = display.crop(tuple(view["zoom"]))
        if arm == "U":
            tile(canvas, display, (i*TILE, 0))
            tile(canvas, zoom, (i*TILE, TILE))
        else:
            tile(canvas, display, (0, 0))
            tile(canvas, zoom, (TILE, 0))
    return canvas


def describe(row, roster):
    entry = roster[row["image_id"]]
    image, _ = image_by_source(entry["path"], entry["sha256"])
    target = pixel_box(row["bbox_xyxy"], image.size)
    return {"candidate_id": row["candidate_id"], "image_id": row["image_id"],
            "path": entry["path"], "source_sha256": entry["sha256"],
            "size": image.size, "target": target, "zoom": zoom_box(target, image.size)}


def build_requests(panel, roster, identity_sha):
    requests, rows, omitted = {}, [], Counter()
    for batch in panel:
        row = {key: batch[key] for key in ("cell", "run_id", "batch_ordinal")}
        for arm, candidates, prompt_template in (
            ("U", batch["u_pair_teacher_order"], U_PROMPT), ("H", [batch["h_target"]], H_PROMPT),
        ):
            require(len({item["class_id"] for item in candidates}) == 1, "CLASS_MISMATCH")
            prompt = prompt_template.replace("[CLASS]", TERMS[candidates[0]["class_id"]])
            views = [describe(item, roster) for item in candidates]
            controls = [nearby(view["target"], view["size"],
                               [other["target"] for other in views if other["image_id"] == view["image_id"]])
                        for view in views]
            original = [{**view, "mask": None} for view in views]
            variants = {"original_ab" if arm == "U" else "original": original}
            if arm == "U":
                variants["original_ba"] = original[::-1]
            rendered = {label: pixels_sha(render_payload(arm, items)) for label, items in variants.items()}
            if all(control is not None for control in controls):
                masked = {
                    "target_occluded_ab" if arm == "U" else "target_occluded":
                        [{**view, "mask": view["target"]} for view in views],
                    "off_target_occluded_ab" if arm == "U" else "off_target_occluded":
                        [{**view, "mask": control} for view, control in zip(views, controls)],
                }
                mask_hashes = {label: pixels_sha(render_payload(arm, items))
                               for label, items in masked.items()}
                if len(set(mask_hashes.values())) == 2 and not set(mask_hashes.values()) & set(rendered.values()):
                    rendered.update(mask_hashes)
                    variants.update(masked)
            if len(variants) < (4 if arm == "U" else 3):
                omitted[arm] += 1

            refs = {}
            for label, items in variants.items():
                content = {"identity_sha256": identity_sha, "prompt": prompt,
                           "image_pixels_sha256": rendered[label]}
                key = digest_json(content)
                requests.setdefault(key, {"arm": arm, "content": content, "views": items})
                require(requests[key]["arm"] == arm, "CROSS_ARM_REQUEST_COLLISION")
                refs[label] = {"request_sha256": key, "slot_candidate_ids":
                               [item["candidate_id"] for item in items]}
            row[arm] = refs
        rows.append(row)
    return rows, requests, omitted


def main():
    here = Path(__file__).resolve().parent
    locked(here / "freeze_b3_u_addition_c1_payloads.py", HELPER_SHA)
    require(version("pillow") == RUNTIME["pillow"], "PILLOW_VERSION_MISMATCH")
    panel = json.loads(locked(WORK / "panel.json", PANEL_SHA))
    old = json.loads(locked(STAGE / "dev_u_addition_amendment_v1/c1_frozen_payload_plan.json", C1_SHA))
    roster = json.loads(locked(STAGE / "val_dev_roster_v0_3.json", ROSTER_SHA))
    require(panel["role"] == roster["validation_role"] == "VAL_DEV"
            and panel["roster_sha256"] == ROSTER_SHA and panel["gt_read"] is False
            and panel["final_test_firewall"] == "CLOSED" and panel["new_vlm_calls"] == 0
            and panel["budget_limits"] == {"new_calls": 1200, "gpu_seconds": 7200, "usd": 5},
            "PANEL_AUTHORITY_MISMATCH")
    images = {row["image_id"]: row for row in roster["initial_images"] + roster["reserve_images"]}
    require(len(images) == 180 and len(panel["panel"]) == 120, "PANEL_SIZE_MISMATCH")
    identity = {**old["identity"], "config": "uh_explore_v1",
                "prompt_templates_sha256": digest_json({"U": U_PROMPT, "H": H_PROMPT}),
                "renderer": "448_pixel_full_and_zoom_tiles_v1",
                "parser": "exact_json_single_choice_key_with_optional_full_fence"}
    locked(INTEGRITY_PATH, identity["model_integrity_manifest_sha256"])
    identity_sha = digest_json(identity)
    rows, requests, omitted = build_requests(panel["panel"], images, identity_sha)
    logical = {arm: sum(len(row[arm]) for row in rows) for arm in ("U", "H")}
    unique = dict(Counter(request["arm"] for request in requests.values()))
    require(sum(unique.values()) <= sum(logical.values()) <= 840
            and all(logical[arm] <= panel["planned_logical_requests"][arm] for arm in logical),
            "REQUEST_BUDGET_MISMATCH")
    blob = json_bytes({"schema": "b3-uh-explore-dev-request-plan/1", "role": "VAL_DEV",
                       "panel_sha256": PANEL_SHA, "identity": identity,
                       "identity_sha256": identity_sha, "logical_requests": logical,
                       "unique_requests": unique, "missing_control_pairs": dict(omitted),
                       "budget_limits": panel["budget_limits"], "records": rows, "requests": requests,
                       "gt_read": False, "new_vlm_calls": 0, "final_test_firewall": "CLOSED"})
    out = WORK / "request_plan.json"
    publish(out, blob)
    print(f"B3_EXPLORE_REQUEST_FREEZE=PASS LOGICAL={logical} UNIQUE={unique} "
          f"MISSING_CONTROL_PAIRS={dict(omitted)} SHA256={sha256(blob).hexdigest()} "
          f"GT_READ=0 NEW_VLM_CALLS=0 FINAL_TEST=CLOSED PATH={out}")


if __name__ == "__main__":
    main()
