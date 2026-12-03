"""Extract one B1 snapshot's candidates for the frozen 120-image B3 DEV roster."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def image_only_steps(configured):
    steps = [dict(step) for step in configured if step["type"] != "LoadAnnotations"]
    require([step["type"] for step in steps] == [
        "LoadImageFromFile", "Resize", "Pad", "PackDetInputs",
    ], "Unexpected image-only validation pipeline")
    # The resolved YAML encodes the MMDetection resize tuple as a sequence.
    steps[1]["scale"] = tuple(steps[1]["scale"])
    require(steps[1]["scale"] == (1333, 800), "Unexpected canonical validation resize")
    return steps


def resolve_images(roster, package, shared_images):
    rows = roster["initial_images"]
    ids = [row["image_id"] for row in rows]
    require(all(type(value) is int for value in ids) and len(set(ids)) == len(ids) == 120,
            "Expected 120 unique initial DEV image IDs")
    roots = [(package / "images").resolve(), shared_images.resolve()]
    resolved = []
    for row in rows:
        path = Path(row["path"])
        if not path.is_absolute():
            path = package / "images" / path if len(path.parts) == 1 else package / path
        path = path.resolve(strict=True)
        require(any(path.is_relative_to(root) for root in roots),
                f"DEV image is outside the permitted roots: {row['image_id']}")
        require(file_sha256(path) == row["sha256"],
                f"DEV image SHA-256 mismatch: {row['image_id']}")
        resolved.append((row, path))
    require(len({path for _, path in resolved}) == 120, "DEV image paths are duplicated")
    return resolved


def read_checkpoint_identity(attempt, expected_sha):
    manifest = read_json(attempt / "artifact_manifest.json")
    run = read_json(attempt / "run_manifest.json")
    index = read_json(attempt / "checkpoints/checkpoint_index.json")
    role = ("LAST", "EMA_TEACHER", "EMA_TEACHER_ONLY", run["total_optimizer_updates"])
    checkpoint = "checkpoints/last_ema_teacher.pth"
    entries = {entry["path"]: entry for entry in manifest["artifacts"]}
    require(manifest["run_id"] == run["run_id"] and manifest["attempt_id"] == run["attempt_id"]
            and manifest["mandatory_artifacts_complete"] and run["method"] == "SSL",
            "B1 attempt manifest identity mismatch")
    last, = (entry for entry in index["entries"] if entry["path"] == "last_ema_teacher.pth")
    require(last["role"] == role[0] and last["model_role"] == role[1]
            and last["optimizer_update"] == role[3] and last["retained"] is True
            and last["sha256"] == expected_sha == entries[checkpoint]["sha256"],
            "B1 LAST EMA Teacher index mismatch")
    names = ("run_manifest.json", "resolved_config.yaml", "checkpoints/checkpoint_index.json",
             checkpoint)
    hashes = {name: file_sha256(attempt / name) for name in names}
    for name in names:
        require(hashes[name] == entries[name]["sha256"], f"B1 SHA-256 mismatch: {name}")
    return run, hashes, role


def extract(args):
    import torch
    from mmengine.config import Config
    from mmengine.dataset import Compose
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules
    from src.evaluation.b2_offline_candidate_extraction import extract_b2_teacher_candidates
    from src.evaluation.b2_rng_isolation import isolated_b2_torch_rng

    require(not args.output_dir.exists(), f"Output directory already exists: {args.output_dir}")
    require(file_sha256(args.roster) == args.roster_sha256, "DEV roster SHA-256 mismatch")
    roster = read_json(args.roster)
    require(roster["validation_role"] == "VAL_DEV", "Expected the frozen DEV roster")
    images = resolve_images(roster, args.image_package, args.shared_images)
    run, hashes, role = read_checkpoint_identity(args.attempt, args.checkpoint_sha256)

    register_all_modules()
    cfg = Config.fromfile(str(args.attempt / "resolved_config.yaml"))
    pipeline = Compose(image_only_steps(cfg.val_dataloader.dataset.pipeline))
    checkpoint = args.attempt / "checkpoints/last_ema_teacher.pth"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    observed = tuple(payload["meta"].get(key) for key in (
        "scientific_checkpoint_role", "model_role", "serialization_scope", "optimizer_update",
    ))
    require(observed == role, "B1 checkpoint payload metadata mismatch")
    model = MODELS.build(cfg.model)
    model.teacher.load_state_dict(payload["state_dict"], strict=True)
    model.cuda().eval()
    del payload

    total = 0
    coverage = []
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent, prefix=".extract-b3-") as temporary:
        output = Path(temporary) / "payload"
        output.mkdir()
        candidates = output / "teacher_candidates.jsonl"
        with candidates.open("w", encoding="utf-8", newline="\n") as stream, isolated_b2_torch_rng(
            seed=run["training_seed"], cuda_devices=[torch.cuda.current_device()],
        ):
            for position, (row, path) in enumerate(images, start=1):
                image_id = row["image_id"]
                item = pipeline({"img_path": str(path), "img_id": image_id})
                batch = model.data_preprocessor(
                    {"inputs": [item["inputs"]], "data_samples": [item["data_samples"]]},
                    training=False,
                )
                result, = extract_b2_teacher_candidates(
                    model=model, batch_inputs=batch["inputs"], batch_data_samples=batch["data_samples"],
                )
                require(result["image_id"] == image_id, f"Candidate image ID mismatch: {image_id}")
                records = result["candidates"]
                for record in records:
                    if not math.isfinite(record["reg_unc"]):
                        record = {**record, "reg_unc": None}
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                coverage.append({
                    "image_id": image_id, "image_sha256": row["sha256"],
                    "native": result["detector_native_count"], "kept": len(records),
                })
                total += len(records)
                if position % 20 == 0:
                    print(f"DEV_EXTRACT_PROGRESS={position}/120 CANDIDATES={total}", flush=True)
        torch.cuda.synchronize()
        sha = file_sha256(candidates)
        manifest = {
            "schema": "b3-v0.3-candidate-extract/1", "validation_role": "VAL_DEV",
            "run_id": run["run_id"], "attempt_id": run["attempt_id"],
            "training_seed": run["training_seed"], "checkpoint_role": "LAST_EMA_TEACHER",
            "optimizer_update": role[3], "input_sha256": hashes,
            "source_script_sha256": file_sha256(Path(__file__)),
            "roster_sha256": args.roster_sha256, "candidate_pool_sha256": sha,
            "candidate_count": total, "images": coverage,
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "validation_annotations_read": False, "vlm_inference": "NOT_RUN",
            "final_test_firewall": "CLOSED",
        }
        (output / "candidate_extract_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
        output.rename(args.output_dir)

    print(f"B1_DEV_CANDIDATE_EXTRACT=PASS IMAGES={len(coverage)} CANDIDATES={total}")
    print(f"DEV_CANDIDATE_SHA256={sha}")
    print(f"DEV_CANDIDATE_DIR={args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source-root", "attempt", "roster", "image-package", "shared-images", "output-dir"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--roster-sha256", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root.resolve(strict=True)))
    extract(args)


if __name__ == "__main__":
    main()
