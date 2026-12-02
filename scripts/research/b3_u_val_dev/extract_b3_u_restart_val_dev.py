"""Regenerate all B1 LAST EMA Teacher candidates for the locked U-only VAL_DEV roster."""

from hashlib import sha256
import fcntl
import importlib.util
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
SOURCE = STAGE / "B3_SSL_VLM_892991e"
PACKAGE = Path("/workspace/ssod/val_dev_input_package")
OUTPUT = STAGE / "dev_u_restart_v1"
ROSTER_SHA = "0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5"
EXTRACTOR_SHA = "54e1a539d0fe8440d08ca66334dcfe7fb0ad031c8b4d075e0416ebcafeb56a5e"
CHECKPOINT = "checkpoints/last_ema_teacher.pth"
META_FIELDS = ("scientific_checkpoint_role", "model_role", "serialization_scope", "optimizer_update")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def json_bytes(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def roster_images():
    path = STAGE / "val_dev_roster_v0_3.json"
    require(file_sha(path) == ROSTER_SHA, "ROSTER_SHA256_MISMATCH")
    roster = read_json(path)
    require(roster["validation_role"] == "VAL_DEV", "ROSTER_ROLE_MISMATCH")
    initial, reserve = roster["initial_images"], roster["reserve_images"]
    rows = initial + reserve
    require((len(initial), len(reserve), len({row["image_id"] for row in rows})) == (120, 60, 180),
            "ROSTER_SIZE_MISMATCH")
    roots = ((PACKAGE / "images").resolve(), Path("/workspace/ssod/data/images").resolve())
    images = []
    for row in rows:
        path = Path(row["path"])
        if not path.is_absolute():
            path = (PACKAGE / "images" if len(path.parts) == 1 else PACKAGE) / path
        path = path.resolve(strict=True)
        require(any(path.is_relative_to(root) for root in roots)
                and file_sha(path) == row["sha256"], f"IMAGE_AUTHORITY_MISMATCH: {row['image_id']}")
        images.append((row, path))
    return images


def run_specs():
    for arch in ("R50", "SWIN"):
        for budget in ("01", "05", "10", "20"):
            for seed in ("01", "02"):
                run_id = f"OFF_SSL_{arch}_B{budget}_S{seed}"
                attempt = "attempt_002" if budget == seed == "01" else "attempt_001"
                metadata = STAGE / f"dev_{arch.lower()}_b{budget}_s{seed}_candidates/candidate_extract_manifest.json"
                yield run_id, STAGE / "b1" / run_id / attempt, metadata


def view(record):
    if math.isfinite(record["reg_unc"]):
        return record
    return {**record, "reg_unc": None}


def extract_one(api, run_id, attempt, metadata, images, candidate_root):
    import torch
    from mmengine.config import Config
    from mmengine.dataset import Compose
    from mmdet.registry import MODELS
    from src.evaluation.b2_offline_candidate_extraction import extract_b2_teacher_candidates
    from src.evaluation.b2_rng_isolation import isolated_b2_torch_rng

    # Only reuse the previously verified B1 checkpoint identity, no candidate rows.
    anchor = read_json(metadata)
    require(anchor["run_id"] == run_id and anchor["roster_sha256"] == ROSTER_SHA,
            f"CHECKPOINT_ANCHOR_MISMATCH: {run_id}")
    run, hashes, role = api.read_checkpoint_identity(attempt, anchor["input_sha256"][CHECKPOINT])
    require(run["run_id"] == run_id and hashes == anchor["input_sha256"]
            and run["training_seed"] == anchor["training_seed"], f"B1_IDENTITY_MISMATCH: {run_id}")
    directory = candidate_root / run_id
    expected = {"role": "VAL_DEV", "run_id": run_id, "roster_sha256": ROSTER_SHA,
                "extractor_sha256": EXTRACTOR_SHA, "source_snapshot": SOURCE.name,
                "input_sha256": hashes, "training_seed": run["training_seed"],
                "source_attempt": attempt.name, "preexisting_candidate_rows_used": 0}
    if directory.exists():
        proof = read_json(directory / "candidate_extract_manifest.json")
        require(all(proof.get(field) == value for field, value in expected.items())
                and proof["candidate_pool_sha256"] == file_sha(directory / "teacher_candidates.jsonl")
                and [(row["image_id"], row["image_sha256"]) for row in proof["images"]]
                == [(row["image_id"], row["sha256"]) for row, _ in images],
                f"RESTART_OUTPUT_MISMATCH: {run_id}")
        return proof, "VERIFIED_RESTART_OUTPUT"

    cfg = Config.fromfile(str(attempt / "resolved_config.yaml"))
    pipeline = Compose(api.image_only_steps(cfg.val_dataloader.dataset.pipeline))
    payload = torch.load(attempt / CHECKPOINT, map_location="cpu", weights_only=True)
    require(tuple(payload["meta"].get(key) for key in META_FIELDS) == role,
            f"CHECKPOINT_ROLE_MISMATCH: {run_id}")
    model = MODELS.build(cfg.model)
    model.teacher.load_state_dict(payload["state_dict"], strict=True)
    model.cuda().eval()
    del payload

    image_rows = []
    count = 0
    with TemporaryDirectory(dir=candidate_root, prefix=".extract-") as temporary:
        pending = Path(temporary) / run_id
        pending.mkdir()
        pool = pending / "teacher_candidates.jsonl"
        with pool.open("w", encoding="utf-8", newline="\n") as stream, isolated_b2_torch_rng(
            seed=run["training_seed"], cuda_devices=[torch.cuda.current_device()],
        ):
            for index, (row, image_path) in enumerate(images, 1):
                image_id = row["image_id"]
                item = pipeline({"img_path": str(image_path), "img_id": image_id})
                batch = model.data_preprocessor(
                    {"inputs": [item["inputs"]], "data_samples": [item["data_samples"]]}, training=False,
                )
                result, = extract_b2_teacher_candidates(
                    model=model, batch_inputs=batch["inputs"], batch_data_samples=batch["data_samples"],
                )
                require(result["image_id"] == image_id, f"EXTRACT_IMAGE_ID_MISMATCH: {run_id}/{image_id}")
                records = result["candidates"]
                for record in records:
                    stream.write(json.dumps(view(record), ensure_ascii=False, allow_nan=False) + "\n")
                count += len(records)
                image_rows.append({"image_id": image_id, "image_sha256": row["sha256"],
                                   "native": result["detector_native_count"], "kept": len(records)})
                if index % 30 == 0:
                    print(f"U_RESTART_EXTRACT_PROGRESS={index}/180 RUN={run_id} CANDIDATES={count}", flush=True)
        torch.cuda.synchronize()
        proof = {**expected, "candidate_pool_sha256": file_sha(pool), "candidate_count": count,
                 "images": image_rows}
        (pending / "candidate_extract_manifest.json").write_bytes(json_bytes(proof))
        require(not directory.exists(), f"RESTART_DESTINATION_EXISTS: {directory}")
        pending.rename(directory)
    return proof, "FRESH_EXTRACTION"


def main():
    sys.path.insert(0, str(SOURCE))
    import torch
    from mmdet.utils import register_all_modules

    require(torch.cuda.is_available(), "CUDA_REQUIRED")
    extractor_path = Path(__file__).resolve().with_name("extract_b3_dev_candidates.py")
    require(file_sha(extractor_path) == EXTRACTOR_SHA, "EXTRACTOR_SHA256_MISMATCH")
    spec = importlib.util.spec_from_file_location("b3_verified_extractor", extractor_path)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    images = roster_images()
    candidate_root = OUTPUT / "candidates"
    candidate_root.mkdir(exist_ok=True)
    register_all_modules()
    runs = []
    fresh = 0
    for run_id, attempt, metadata in run_specs():
        proof, status = extract_one(api, run_id, attempt, metadata, images, candidate_root)
        fresh += status == "FRESH_EXTRACTION"
        directory = candidate_root / run_id
        runs.append({"run_id": run_id, "candidate_count": proof["candidate_count"],
                     "candidate_pool_sha256": proof["candidate_pool_sha256"],
                     "manifest_sha256": file_sha(directory / "candidate_extract_manifest.json")})
        print(f"U_RESTART_EXTRACT_RUN=PASS RUN={run_id} MODE={status} IMAGES=180 "
              f"CANDIDATES={proof['candidate_count']} SHA256={proof['candidate_pool_sha256']}", flush=True)

    require(len(runs) == 16, "RESTART_RUN_COUNT_MISMATCH")
    summary = {"schema": "b3-u-restart-candidates/1", "role": "VAL_DEV", "roster_sha256": ROSTER_SHA,
               "extractor_sha256": EXTRACTOR_SHA, "runs": runs, "preexisting_candidate_rows_used": 0}
    path = OUTPUT / "candidate_restart_manifest.json"
    data = json_bytes(summary)
    if path.exists():
        require(path.read_bytes() == data, "RESTART_MANIFEST_DIFFERS")
    else:
        with TemporaryDirectory(dir=OUTPUT) as temporary:
            staging = Path(temporary) / path.name
            staging.write_bytes(data)
            staging.rename(path)
    print(f"U_RESTART_CANDIDATES=PASS RUNS=16 IMAGE_RUNS=2880 NEW_RUNS={fresh} OLD_ROWS=0 "
          f"H=OFF VLM_CALLS=0 FINAL_TEST=CLOSED SHA256={sha256(data).hexdigest()} PATH={path}", flush=True)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".extract.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
