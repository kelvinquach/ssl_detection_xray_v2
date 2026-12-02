"""Replay B2/ALL-OFF and recompute the U opportunity ceiling on fresh VAL_DEV pools."""

import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

STAGE = Path("/workspace/ssod/staging/b3_ssl_vlm")
SOURCE = STAGE / "B3_SSL_VLM_892991e"
OUTPUT = STAGE / "dev_u_restart_v1"
ROSTER_SHA = "0e67162c5f6febd19701512b01a7901304d7e1a8761bb98c3fa977df22162ac5"
CANDIDATES_SHA = "f4a256a7bb2dadcb11d8413d96f2d4eecea7cb1c8405e587e515298bdc6f3eaf"
EXTRACTOR_SHA = "54e1a539d0fe8440d08ca66334dcfe7fb0ad031c8b4d075e0416ebcafeb56a5e"
BATCH_SIZE = 4
DEV_CLASSES = frozenset(range(14))
TOTAL_BATCHES = 720
REQUIRED_POOLED = 36
CELL_MIN_PERCENT = 2
HISTORICAL_C3 = 19
SOURCE_FILES = {
    "scripts/run_ssl_vlm.py": "32b7c380fe87a917bbdfbce87d18c7840ca62360e0ad798972884d729a75a282",
    "src/utils/ssl_vlm_u_selection.py": "133aa9e3b1ff774d54c9a919b659bcc1e00154ba39e1d2e7ce95e99efdfb81c0",
}
CONFIG_SHAS = {
    ("R50", 1): "870b0b1d8b6cac3f7761d1b85c1f4f14b681a53915e71900773effa62dbc42ee",
    ("R50", 5): "e7295913574362a5486847aade6694dd9d48d5eb59d471c4fe176ebc8a73f276",
    ("R50", 10): "9ac91349ed5185cf2607535422381eed2bbedc7f7ca574db46b936a52b0e2306",
    ("R50", 20): "0de7d661d6027a4095967d2ed82380235fd9378610387b87ee8f898c5e287879",
    ("SWIN", 1): "f1fffeab9048779c174153256a7ebffabe97d9558acfb5aca3893d68beed6c9a",
    ("SWIN", 5): "ee5572e528bdab2414d0710ea701da85028b435c766901db6272feacfcebc184",
    ("SWIN", 10): "ada657b097c855f143879eafe2ba5bdcf4852de454bf8ee72858a6102af62b59",
    ("SWIN", 20): "5fc677bd1ab2664ee35828d89b81fe4d99c5965eea498967dee00ed5dd598f3c",
}
RUN_PATTERN = re.compile(r"OFF_SSL_(R50|SWIN)_B(01|05|10|20)_S(01|02)")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_locked(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"SHA256_MISMATCH: {path}")
    return data


def class_support(arch, budget):
    name = {"R50": "r50_fpn", "SWIN": "swin_t_fpn"}[arch]
    path = SOURCE / "configs/ssl" / f"ssl_non_vlm_refinement_{name}_{budget}pct.py"
    code = read_locked(path, CONFIG_SHAS[arch, budget]).decode("utf-8-sig")
    support, = [ast.literal_eval(node.value) for node in ast.walk(ast.parse(code))
                if isinstance(node, ast.keyword) and node.arg == "labeled_positive_image_support"]
    return support


def replay_run(row, images, configs, replay_batches, allocate_review, apply_pairs):
    run_id = row["run_id"]
    match = RUN_PATTERN.fullmatch(run_id)
    require(match is not None, f"UNEXPECTED_RUN: {run_id}")
    arch, budget, _ = match.groups()
    path = OUTPUT / "candidates" / run_id
    proof = json.loads(read_locked(path / "candidate_extract_manifest.json", row["manifest_sha256"]))
    require(proof["role"] == "VAL_DEV" and proof["run_id"] == run_id
            and proof["roster_sha256"] == ROSTER_SHA and proof["extractor_sha256"] == EXTRACTOR_SHA
            and proof["source_snapshot"] == SOURCE.name and proof["preexisting_candidate_rows_used"] == 0
            and proof["candidate_count"] == row["candidate_count"]
            and proof["candidate_pool_sha256"] == row["candidate_pool_sha256"],
            f"CANDIDATE_PROOF_MISMATCH: {run_id}")
    require([(r["image_id"], r["image_sha256"]) for r in proof["images"]]
            == [(r["image_id"], r["sha256"]) for r in images], f"CANDIDATE_ROSTER_MISMATCH: {run_id}")
    pool = path / "teacher_candidates.jsonl"
    data = read_locked(pool, row["candidate_pool_sha256"])
    require(len(data.splitlines()) == row["candidate_count"], f"CANDIDATE_COUNT_MISMATCH: {run_id}")
    plan = {"run_id": run_id, "images": images, "logical_batch_size": BATCH_SIZE,
            "labeled_positive_image_support": class_support(arch, int(budget))}
    opportunity = {config_id: 0 for config_id in configs}
    sources = Counter()
    batch_count = 0
    for _, _, reference, _, _, _ in replay_batches(plan, pool):
        batch_count += 1
        allocations = {}
        for config_id, (_, gap, _) in configs.items():
            if gap not in allocations:
                pairs = allocate_review(reference, set(DEV_CLASSES), gap)
                restored, swaps = apply_pairs(reference, pairs, {}, mode="all_off")
                require(restored == reference and not swaps,
                        f"ALL_OFF_MISMATCH: {run_id} BATCH={batch_count} CONFIG=C{config_id}")
                allocations[gap] = bool(pairs)
            opportunity[config_id] += allocations[gap]
        sources.update(item.selection_source for item in reference if item.selected)
    require(batch_count == 45, f"BATCH_COUNT_MISMATCH: {run_id}")
    return {"run_id": run_id, "cell": f"{arch}_B{budget}", "batches": batch_count,
            "all_off_parity": True, "candidate_pool_sha256": row["candidate_pool_sha256"],
            "opportunity_batches": opportunity,
            "reference_selection_counts": {key: sources[key] for key in ("H", "M2", "Z2")}}


def coverage_summary(runs, config_ids):
    by_cell = defaultdict(list)
    for row in runs:
        by_cell[row["cell"]].append(row)
    require(len(by_cell) == 8 and all(len(group) == 2 for group in by_cell.values()),
            "CELL_SIZE_MISMATCH")
    results = {}
    for config_id in config_ids:
        cells = {}
        for name, group in sorted(by_cell.items()):
            n = sum(r["batches"] for r in group)
            actions = sum(r["opportunity_batches"][config_id] for r in group)
            require(n == 90 and 0 <= actions <= n, f"COVERAGE_COUNT_MISMATCH: {name}")
            cells[name] = {"batches": n, "upper_bound": actions,
                           "meets_cell_floor": 100 * actions >= CELL_MIN_PERCENT * n}
        total = sum(row["upper_bound"] for row in cells.values())
        results[config_id] = {"cells": cells, "upper_bound": total,
                              "passes_ceiling_check": total >= REQUIRED_POOLED
                              and all(row["meets_cell_floor"] for row in cells.values())}
    return results


def main():
    for name, expected in SOURCE_FILES.items():
        read_locked(SOURCE / name, expected)
    sys.path.insert(0, str(SOURCE))
    from scripts.run_ssl_vlm import replay_batches
    from src.utils.ssl_vlm_u_selection import DEV_CONFIGS, allocate_review, apply_pairs

    require(set(DEV_CONFIGS) == {1, 2, 3, 4, 5}, "DEV_CONFIG_SCOPE_MISMATCH")
    roster = json.loads(read_locked(STAGE / "val_dev_roster_v0_3.json", ROSTER_SHA))
    manifest = json.loads(read_locked(OUTPUT / "candidate_restart_manifest.json", CANDIDATES_SHA))
    require(roster["validation_role"] == manifest["role"] == "VAL_DEV"
            and manifest["roster_sha256"] == ROSTER_SHA and manifest["extractor_sha256"] == EXTRACTOR_SHA
            and manifest["schema"] == "b3-u-restart-candidates/1"
            and manifest["preexisting_candidate_rows_used"] == 0, "DEV_AUTHORITY_MISMATCH")
    images = roster["initial_images"] + roster["reserve_images"]
    require(len(images) == len({r["image_id"] for r in images}) == 180, "DEV_ROSTER_SIZE_MISMATCH")
    expected_runs = {f"OFF_SSL_{arch}_B{budget:02d}_S{seed}"
                     for arch, budget in CONFIG_SHAS for seed in ("01", "02")}
    require(len(manifest["runs"]) == 16 and {r["run_id"] for r in manifest["runs"]} == expected_runs,
            "DEV_RUN_SCOPE_MISMATCH")

    runs = []
    for row in manifest["runs"]:
        result = replay_run(row, images, DEV_CONFIGS, replay_batches, allocate_review, apply_pairs)
        runs.append(result)
        print(f"U_RESTART_ALL_OFF_RUN=PASS RUN={result['run_id']} BATCHES=45 SWAPS=0 "
              f"REF={result['reference_selection_counts']}", flush=True)
    require(sum(row["batches"] for row in runs) == TOTAL_BATCHES, "DEV_TOTAL_BATCH_COUNT_MISMATCH")
    results = coverage_summary(runs, DEV_CONFIGS)
    for config_id, entry in sorted(results.items()):
        print(f"U_RESTART_COVERAGE=C{config_id} UPPER={entry['upper_bound']}/{TOTAL_BATCHES} "
              f"REQUIRED={REQUIRED_POOLED}/{TOTAL_BATCHES} CAN_MEET_COVERAGE={entry['passes_ceiling_check']}",
              flush=True)
    for cell, entry in results[3]["cells"].items():
        print(f"U_RESTART_C3_CELL={cell} UPPER={entry['upper_bound']}/{entry['batches']} "
              f"MEETS_2PCT={entry['meets_cell_floor']}", flush=True)

    decision = ("REVIEW_FOR_VAL_DEV_INFERENCE"
                if any(row["passes_ceiling_check"] for row in results.values()) else "HOLD")
    report = {"schema": "b3-u-restart-replay/1", "role": "VAL_DEV", "decision": decision,
              "candidate_manifest_sha256": CANDIDATES_SHA, "roster_sha256": ROSTER_SHA,
              "runs": runs, "coverage_ceilings": results, "required_batch_count": REQUIRED_POOLED,
              "total_batch_count": TOTAL_BATCHES, "minimum_cell_percent": CELL_MIN_PERCENT,
              "historical_c3_reference": HISTORICAL_C3, "val_gt_read": False, "new_vlm_calls": 0,
              "h_vlm_enabled": False, "final_test_firewall": "CLOSED"}
    payload = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path = OUTPUT / "u_restart_replay_coverage.json"
    if path.exists():
        require(path.read_bytes() == payload, "EXISTING_REPLAY_REPORT_DIFFERS")
    else:
        with TemporaryDirectory(dir=OUTPUT) as temp:
            pending = Path(temp) / path.name
            pending.write_bytes(payload)
            pending.rename(path)
    print(f"U_RESTART_REPLAY=PASS ALL_OFF=PASS RUNS=16 BATCHES=720 SWAPS=0 "
          f"DECISION={decision} FRESH_C3={results[3]['upper_bound']}/720 HISTORICAL_C3=19/720 "
          f"VLM_CALLS=0 H=OFF FINAL_TEST=CLOSED SHA256={sha256(payload).hexdigest()} PATH={path}", flush=True)


if __name__ == "__main__":
    main()
