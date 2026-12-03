"""Prepare the approved internal U-only preflight roster from metadata only."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

DEV_SHA = "0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5"
VAL_MEMBERSHIP_SHA = "87c23ebed4d1e6965731fc0b31245859f49e777119813c6152efde3531ba58c6"
CELLS = ("R50_B05", "R50_B10", "R50_B20", "SWIN_B05", "SWIN_B10", "SWIN_B20")
BATCHES_PER_CELL = 23
BATCH_SIZE = 4
SALT = "b3-u-internal-val-gate-preflight-v1"
VAL_ROLES = {"val", "valid", "validation"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(blob):
    return sha256(blob).hexdigest()


def read_validation(path):
    raw = path.read_bytes()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require({"image_id", "split", "file_name"} <= set(reader.fieldnames or []), "FIXED_MANIFEST_COLUMNS")
        validation = {}
        for row in reader:
            if row["split"].strip().casefold() not in VAL_ROLES:
                continue
            ident = row["image_id"].strip()
            name = PurePosixPath(row["file_name"].strip().replace(chr(92), "/")).name
            require(ident and name and ident not in validation, "INVALID_VALIDATION_ENTRY")
            validation[ident] = name
    require(len(validation) == len({name.casefold() for name in validation.values()}) == 734,
            "VALIDATION_METADATA_POPULATION_MISMATCH")
    membership = sha("\n".join(sorted(validation)).encode())
    require(membership == VAL_MEMBERSHIP_SHA, "VALIDATION_MEMBERSHIP_SHA_MISMATCH")
    return validation, sha(raw)


def read_dev(path):
    raw = path.read_bytes()
    require(sha(raw) == DEV_SHA, "DEV_ROSTER_SHA_MISMATCH")
    doc = json.loads(raw)
    require(doc["validation_role"] == "VAL_DEV", "DEV_ROLE_MISMATCH")
    rows = doc["initial_images"] + doc["reserve_images"]
    ids = {str(row["image_id"]).strip() for row in rows}
    require(len(rows) == len(ids) == 180 and "" not in ids, "DEV_ROSTER_POPULATION_MISMATCH")
    return ids


def allocate(validation, dev):
    require(dev <= set(validation), "DEV_OUTSIDE_VALIDATION")
    pool = sorted(set(validation) - dev, key=lambda ident: (sha(f"{SALT}:{ident}".encode()), ident))
    require(len(pool) == 554, "CANDIDATE_POPULATION_MISMATCH")
    batches, cursor = [], 0
    for cell_index, cell in enumerate(CELLS):
        for index in range(BATCHES_PER_CELL):
            seed = "01" if (cell_index + index) % 2 == 0 else "02"
            ids = pool[cursor:cursor + BATCH_SIZE]
            cursor += BATCH_SIZE
            batches.append({"cell": cell, "batch_ordinal": index + 1, "seed": seed,
                            "run_id": f"OFF_SSL_{cell}_S{seed}",
                            "images": [{"image_id": ident, "file_name": validation[ident]} for ident in ids]})
    used = [item["image_id"] for batch in batches for item in batch["images"]]
    require(len(batches) == 138 and len(used) == len(set(used)) == 552
            and set(used).isdisjoint(dev) and len(pool[cursor:]) == 2, "BATCH_ALLOC_MISMATCH")
    reserve = [{"image_id": ident, "file_name": validation[ident]} for ident in pool[cursor:]]
    return batches, reserve


def publish(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(blob)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            require(path.read_bytes() == blob, "EXISTING_ROSTER_DIFFERS")
    finally:
        temporary.unlink()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fixed-split", required=True, type=Path)
    cli.add_argument("--dev-roster", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    validation, fixed_sha = read_validation(args.fixed_split)
    dev = read_dev(args.dev_roster)
    batches, reserve = allocate(validation, dev)
    per_run = Counter(batch["run_id"] for batch in batches)
    report = {
        "schema": "b3-u-internal-val-preflight-roster/1", "role": "VAL_GATE_CANDIDATE_PREFLIGHT",
        "fixed_manifest_sha256": fixed_sha, "validation_membership_sha256": VAL_MEMBERSHIP_SHA,
        "dev_roster_sha256": DEV_SHA, "assignment_salt": SALT, "candidate_count": 554,
        "batch_size": BATCH_SIZE, "batches_per_cell": BATCHES_PER_CELL,
        "batches_per_run": dict(per_run), "batches": batches, "unbatched": reserve,
        "teacher_preflight_executed": False, "gt_read": False, "new_vlm_calls": 0,
        "val_gate": "CLOSED", "final_test_firewall": "CLOSED",
    }
    blob = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    publish(args.output, blob)
    for cell in CELLS:
        print(f"B3_U_GATE_ROSTER_CELL CELL={cell} BATCHES={BATCHES_PER_CELL} "
              f"S01={per_run[f'OFF_SSL_{cell}_S01']} S02={per_run[f'OFF_SSL_{cell}_S02']}")
    print(f"B3_U_GATE_ROSTER=PASS CANDIDATES=554 BATCHES=138 BATCHED_IMAGES=552 "
          f"UNBATCHED=2 SHA256={sha(blob)} GT_READ=0 NEW_VLM_CALLS=0 "
          f"VAL_GATE=CLOSED FINAL_TEST=CLOSED PATH={args.output}")


if __name__ == "__main__":
    main()
