#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Allow direct execution:
# python scripts/run_b2_posthoc_evaluation.py ...
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE = ROOT / "artifacts/runs/ssl_ref"
PROTOCOL = (
    ROOT / "docs/contracts/"
    "B2_POSTHOC_EVALUATION_PROTOCOL_V1_1_LOCKED.json"
)
ACCEPTANCE_PROVENANCE = (
    ROOT / "docs/contracts/"
    "B2_QPSEUDO_ACCEPTANCE_PROVENANCE_V1_0_LOCKED.json"
)
EVALUATOR_CONFIG = (
    ROOT / "configs/ssl/"
    "s5_06_ssl_scientific_validation_common.py"
)
VAL_ANN = ROOT / "data/processed/coco/instances_val.json"

FIXED_VAL_SHA = (
    "33064f47ba690be13e9d418d8ec5d4a6"
    "a2bec8482c24ea3eadf83fb33d01762a"
)

TEACHER_FIELDS = [
    "protocol_version",
    "run_id",
    "architecture",
    "budget",
    "training_seed",
    "checkpoint_role",
    "checkpoint_sha256",
    "validation_role",
    "logical_batch_id",
    "image_id",
    "native_candidate_index",
    "candidate_id",
    "bbox_original_xyxy",
    "bbox_teacher_xyxy",
    "class_id",
    "class_name",
    "teacher_score",
    "reg_unc",
    "initial_keep",
    "adaptive_tau",
    "branch_H_or_U",
    "K_c",
    "q_c",
    "b2_selected",
    "b2_slot_id",
    "image_cap_state",
    "global_cap_state",
    "fifo_hash_before",
    "fifo_hash_after",
]

REFERENCE_FIELDS = TEACHER_FIELDS + [
    "selection_source",
    "is_mined",
    "classification_weight_multiplier",
    "validation_manifest_sha256",
    "validation_image_id",
]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    if path.exists():
        raise RuntimeError(f"REFUSING_TO_OVERWRITE:{path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")

    with tmp.open("w", encoding="utf-8") as f:
        json.dump(
            payload,
            f,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)


def atomic_csv(path, fieldnames, rows):
    path = Path(path)
    if path.exists():
        raise RuntimeError(f"REFUSING_TO_OVERWRITE:{path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")

    with tmp.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)


def load_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def parse_run_id(run_id):
    m = re.fullmatch(
        r"SSLREF_(R50|SWIN)_B(01|05|10|20)_S(\d{2})",
        run_id,
    )
    if not m:
        raise ValueError(
            f"UNSUPPORTED_SSL_REF_RUN_ID:{run_id}"
        )

    architecture_token = m.group(1)
    budget_number = int(m.group(2))
    seed_index = int(m.group(3))

    arch_file = {
        "R50": "r50_fpn",
        "SWIN": "swin_t_fpn",
    }[architecture_token]

    cfg = (
        ROOT
        / "configs/ssl"
        / (
            "ssl_non_vlm_refinement_"
            f"{arch_file}_{budget_number}pct.py"
        )
    )

    return {
        "config": cfg,
        "budget_number": budget_number,
        "seed_index": seed_index,
    }


def load_context(run_id, attempt_id):
    parsed = parse_run_id(run_id)

    run_root = BASE / run_id
    manifest_path = run_root / "run_root_manifest.json"
    attempt = run_root / attempt_id
    attempt_manifest_path = attempt / "run_manifest.json"
    checkpoint_index_path = (
        attempt / "checkpoints" / "checkpoint_index.json"
    )
    fifo = (
        attempt
        / "method_evidence"
        / "b2_final_training_fifo.json"
    )

    required = [
        PROTOCOL,
        ACCEPTANCE_PROVENANCE,
        EVALUATOR_CONFIG,
        VAL_ANN,
        parsed["config"],
        manifest_path,
        attempt_manifest_path,
        checkpoint_index_path,
        fifo,
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    if sha256(VAL_ANN) != FIXED_VAL_SHA:
        raise RuntimeError(
            "FIXED_VALIDATION_SHA_MISMATCH"
        )

    protocol = load_json(PROTOCOL)
    acceptance = load_json(ACCEPTANCE_PROVENANCE)
    manifest = load_json(manifest_path)
    attempt_manifest = load_json(
        attempt_manifest_path
    )
    checkpoint_index = load_json(
        checkpoint_index_path
    )

    if protocol.get("status") != "LOCKED":
        raise RuntimeError("GLOBAL_PROTOCOL_NOT_LOCKED")

    if acceptance.get("status") != "LOCKED":
        raise RuntimeError(
            "ACCEPTANCE_PROVENANCE_NOT_LOCKED"
        )

    if manifest.get("run_id") != run_id:
        raise RuntimeError(
            "RUN_ROOT_MANIFEST_ID_MISMATCH"
        )

    if attempt_manifest.get("run_id") != run_id:
        raise RuntimeError(
            "ATTEMPT_MANIFEST_RUN_ID_MISMATCH"
        )

    if attempt_manifest.get("attempt_id") != attempt_id:
        raise RuntimeError(
            "ATTEMPT_MANIFEST_ATTEMPT_ID_MISMATCH"
        )

    entries = checkpoint_index.get("entries")
    if not isinstance(entries, list):
        raise RuntimeError(
            "CHECKPOINT_INDEX_ENTRIES_INVALID"
        )

    by_role = {
        row.get("role"): row
        for row in entries
        if isinstance(row, dict)
    }

    if "LAST" not in by_role or "BEST" not in by_role:
        raise RuntimeError(
            "CHECKPOINT_INDEX_REQUIRED_ROLE_MISSING"
        )

    last_entry = by_role["LAST"]
    best_entry = by_role["BEST"]

    last = attempt / "checkpoints" / last_entry["path"]
    best = attempt / "checkpoints" / best_entry["path"]

    for path in (attempt, last, best, fifo):
        if not path.exists():
            raise FileNotFoundError(path)

    if sha256(last) != last_entry["sha256"]:
        raise RuntimeError(
            "LAST_CHECKPOINT_SHA_MISMATCH"
        )

    if sha256(best) != best_entry["sha256"]:
        raise RuntimeError(
            "BEST_CHECKPOINT_SHA_MISMATCH"
        )

    fifo_sha = sha256(fifo)

    validation_identity = attempt_manifest[
        "data_identity"
    ]["validation_annotations"]

    if (
        validation_identity["sha256"]
        != FIXED_VAL_SHA
    ):
        raise RuntimeError(
            "VALIDATION_MANIFEST_SHA_MISMATCH"
        )

    resolved = {
        "status": "RUNTIME_RESOLVED",
        "run_id": run_id,
        "attempt_id": attempt_id,
        "training_seed":
            int(manifest["training_seed"]),
        "validation_role": "VAL_DEV",
        "validation_manifest_sha256":
            validation_identity["sha256"],
        "global_protocol_sha256":
            sha256(PROTOCOL),
        "source_git_commit":
            attempt_manifest["git_commit"],
        "last_ema_branch": {
            "checkpoint_path":
                str(last.relative_to(ROOT)),
            "checkpoint_sha256":
                last_entry["sha256"],
            "fifo_snapshot_path":
                str(fifo.relative_to(ROOT)),
            "fifo_snapshot_sha256":
                fifo_sha,
        },
        "best_ema_branch": {
            "checkpoint_path":
                str(best.relative_to(ROOT)),
            "checkpoint_sha256":
                best_entry["sha256"],
        },
    }

    val_payload = load_json(VAL_ANN)
    image_ids = [
        int(row["id"])
        for row in val_payload["images"]
    ]

    if len(image_ids) != 734:
        raise RuntimeError(
            "VALIDATION_IMAGE_COUNT_MISMATCH"
        )

    categories = sorted(
        val_payload["categories"],
        key=lambda row: int(row["id"]),
    )

    if [
        int(row["id"])
        for row in categories
    ] != list(range(1, 15)):
        raise RuntimeError(
            "VALIDATION_CATEGORY_ID_MISMATCH"
        )

    class_names = [
        str(row["name"])
        for row in categories
    ]

    return {
        "run_id": run_id,
        "config": parsed["config"],
        "run_root": run_root,
        "attempt": attempt,
        "manifest": manifest,
        "resolved": resolved,
        "protocol": protocol,
        "last": last,
        "best": best,
        "fifo": fifo,
        "image_ids": image_ids,
        "class_names": class_names,
    }

def expected_outputs(ctx):
    attempt = ctx["attempt"]

    return [
        attempt / "pseudo/qpseudo_validation.json",
        attempt / "pseudo/qpseudo_classwise.csv",
        attempt / "pseudo/val_last_teacher_predictions.json",
        attempt / "method_evidence/teacher_candidate_pool.parquet",
        attempt / "method_evidence/b2_reference_selection.parquet",
        attempt / "evaluation/validation/best_teacher_predictions.json",
        attempt / "evaluation/validation/operating_point_metrics.json",
    ]


def build_model_and_loader(config_path, seed):
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings
    from mmdet.registry import MODELS

    cfg = Config.fromfile(str(config_path))
    cfg.default_scope = "mmdet"

    custom_imports = cfg.get(
        "custom_imports",
        {},
    )

    import_modules_from_strings(
        custom_imports.get("imports", []),
        allow_failed_imports=custom_imports.get(
            "allow_failed_imports",
            False,
        ),
    )

    init_default_scope("mmdet")

    if cfg.get("test_dataloader", None) is not None:
        raise RuntimeError(
            "POSTHOC_CONFIG_EXPOSES_TEST_DATALOADER"
        )

    if cfg.get("test_evaluator", None) is not None:
        raise RuntimeError(
            "POSTHOC_CONFIG_EXPOSES_TEST_EVALUATOR"
        )

    val_cfg = deepcopy(cfg.val_dataloader)
    val_cfg.batch_size = 1

    if val_cfg.sampler.get("shuffle", None) is not False:
        raise RuntimeError(
            "VALIDATION_SAMPLER_MUST_BE_NONSHUFFLED"
        )

    val_cfg.dataset.ann_file = str(
        VAL_ANN.resolve()
    )

    model = MODELS.build(cfg.model)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_REQUIRED")

    model = model.cuda()
    model.eval()

    loader = Runner.build_dataloader(
        val_cfg,
        seed=int(seed),
        diff_rank_seed=False,
    )

    return model, loader


def evaluation_cfg():
    from mmengine.config import Config

    cfg = Config.fromfile(
        str(EVALUATOR_CONFIG)
    )

    return dict(cfg.val_evaluator)


def load_best_ema_teacher(model, checkpoint_path):
    import torch

    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    if not isinstance(payload, dict):
        raise RuntimeError(
            "BEST_CHECKPOINT_INVALID_PAYLOAD"
        )

    meta = payload.get("meta", {})
    state_dict = payload.get("state_dict")

    expected = {
        "scientific_checkpoint_role": "BEST",
        "model_role": "EMA_TEACHER",
        "serialization_scope": "EMA_TEACHER_ONLY",
    }

    for key, value in expected.items():
        if meta.get(key) != value:
            raise RuntimeError(
                "BEST_CHECKPOINT_METADATA_MISMATCH:"
                f"{key}:{meta.get(key)!r}"
            )

    if not isinstance(state_dict, dict):
        raise RuntimeError(
            "BEST_CHECKPOINT_STATE_DICT_MISSING"
        )

    teacher = getattr(model, "teacher", None)

    if teacher is None:
        raise RuntimeError(
            "BEST_MODEL_TEACHER_MISSING"
        )

    incompatible = teacher.load_state_dict(
        state_dict,
        strict=True,
    )

    if (
        incompatible.missing_keys
        or incompatible.unexpected_keys
    ):
        raise RuntimeError(
            "BEST_CHECKPOINT_STRICT_LOAD_FAILED"
        )

    semi_test_cfg = getattr(
        model,
        "semi_test_cfg",
        {},
    )

    if semi_test_cfg.get(
        "predict_on",
        "teacher",
    ) != "teacher":
        raise RuntimeError(
            "BEST_EVALUATION_NOT_CONFIGURED_FOR_TEACHER"
        )

    model.eval()
    teacher.eval()


def materialize_last_branch(ctx):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from src.evaluation.b2_fifo_snapshot import (
        load_b2_final_training_fifo,
    )
    from src.evaluation.b2_grouped_validation_inference import (
        run_b2_grouped_validation_inference,
    )
    from src.evaluation.b2_qpseudo_writer import (
        write_b2_qpseudo_validation,
    )
    from src.evaluation.b2_rng_isolation import (
        isolated_b2_torch_rng,
    )
    from src.evaluation.qpseudo import (
        evaluate_qpseudo_predictions,
        load_last_ema_teacher_checkpoint,
    )
    from src.utils.ssl_non_vlm_refinement_batch_audit import (
        fifo_hash,
    )

    resolved = ctx["resolved"]
    seed = int(resolved["training_seed"])

    model, loader = build_model_and_loader(
        ctx["config"],
        seed,
    )

    checkpoint_meta = (
        load_last_ema_teacher_checkpoint(
            model,
            ctx["last"],
        )
    )

    fifo = load_b2_final_training_fifo(
        ctx["fifo"]
    )

    if fifo["training_seed"] != seed:
        raise RuntimeError(
            "FIFO_TRAINING_SEED_MISMATCH"
        )

    committed_history = fifo[
        "committed_history"
    ]

    with isolated_b2_torch_rng(
        seed=seed,
        cuda_devices=[torch.cuda.current_device()],
    ):
        result = run_b2_grouped_validation_inference(
            model=model,
            dataloader=loader,
            run_id=ctx["run_id"],
            committed_history=committed_history,
            expected_image_ids=ctx["image_ids"],
            logical_group_size=4,
        )

    predictions = result[
        "qpseudo_predictions"
    ]

    metrics = evaluate_qpseudo_predictions(
        predictions,
        VAL_ANN,
        evaluation_cfg(),
    )

    fifo_state_hash = fifo_hash(
        committed_history
    )

    architecture = str(
        ctx["manifest"]["architecture"]
    )
    budget = str(
        ctx["manifest"]["budget"]
    )

    enriched = []

    for row in result["candidate_records"]:
        class_id = int(row["class_id"])

        item = {
            **row,
            "protocol_version": "1.0.0",
            "architecture": architecture,
            "budget": budget,
            "training_seed": seed,
            "checkpoint_role":
                "LAST_EMA_TEACHER",
            "checkpoint_sha256":
                checkpoint_meta[
                    "checkpoint_sha256"
                ],
            "validation_role":
                resolved["validation_role"],
            "class_name":
                ctx["class_names"][class_id],
            "fifo_hash_before":
                fifo_state_hash,
            "fifo_hash_after":
                fifo_state_hash,
            "validation_manifest_sha256":
                resolved[
                    "validation_manifest_sha256"
                ],
            "validation_image_id":
                int(row["image_id"]),
        }

        enriched.append(item)

    if not enriched:
        teacher_schema = pa.schema([
            ("protocol_version", pa.string()),
            ("run_id", pa.string()),
            ("architecture", pa.string()),
            ("budget", pa.string()),
            ("training_seed", pa.int64()),
            ("checkpoint_role", pa.string()),
            ("checkpoint_sha256", pa.string()),
            ("validation_role", pa.string()),
            ("logical_batch_id", pa.int64()),
            ("image_id", pa.int64()),
            ("native_candidate_index", pa.int64()),
            ("candidate_id", pa.string()),
            ("bbox_original_xyxy", pa.list_(pa.float64())),
            ("bbox_teacher_xyxy", pa.list_(pa.float64())),
            ("class_id", pa.int64()),
            ("class_name", pa.string()),
            ("teacher_score", pa.float64()),
            ("reg_unc", pa.float64()),
            ("initial_keep", pa.bool_()),
            ("adaptive_tau", pa.float64()),
            ("branch_H_or_U", pa.string()),
            ("K_c", pa.int64()),
            ("q_c", pa.int64()),
            ("b2_selected", pa.bool_()),
            ("b2_slot_id", pa.string()),
            ("image_cap_state", pa.string()),
            ("global_cap_state", pa.string()),
            ("fifo_hash_before", pa.string()),
            ("fifo_hash_after", pa.string()),
        ])

    method_dir = (
        ctx["attempt"] / "method_evidence"
    )
    method_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    teacher_path = (
        method_dir
        / "teacher_candidate_pool.parquet"
    )

    if teacher_path.exists():
        raise RuntimeError(
            f"REFUSING_TO_OVERWRITE:{teacher_path}"
        )

    teacher_rows = [
        {
            key: row[key]
            for key in TEACHER_FIELDS
        }
        for row in enriched
    ]

    teacher_table = (
        pa.Table.from_pylist(teacher_rows).select(TEACHER_FIELDS)
        if teacher_rows
        else pa.Table.from_pylist([], schema=teacher_schema)
    )

    teacher_tmp = teacher_path.with_name(
        teacher_path.name + ".tmp"
    )

    pq.write_table(
        teacher_table,
        teacher_tmp,
        compression="zstd",
    )
    teacher_tmp.replace(teacher_path)

    source_jsonl = (
        method_dir
        / "b2_reference_selection_source.jsonl"
    )

    if source_jsonl.exists():
        raise RuntimeError(
            f"REFUSING_TO_OVERWRITE:{source_jsonl}"
        )

    with source_jsonl.open(
        "w",
        encoding="utf-8",
    ) as f:
        for row in enriched:
            payload = {
                key: row[key]
                for key in REFERENCE_FIELDS
            }
            f.write(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )

    reference_path = (
        method_dir
        / "b2_reference_selection.parquet"
    )

    subprocess.run(
        [
            sys.executable,
            str(
                ROOT
                / "scripts/"
                "materialize_b2_reference_selection.py"
            ),
            "--input-jsonl",
            str(source_jsonl),
            "--output-parquet",
            str(reference_path),
        ],
        check=True,
        cwd=ROOT,
    )

    pseudo_dir = ctx["attempt"] / "pseudo"
    pseudo_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_by_image = {
        image_id: []
        for image_id in ctx["image_ids"]
    }

    for row in enriched:
        if bool(row["b2_selected"]):
            selected_by_image[
                int(row["image_id"])
            ].append(row)

    prediction_images = []

    prediction_lookup = {
        int(row["img_id"]): row
        for row in predictions
    }

    for image_id in ctx["image_ids"]:
        pred = prediction_lookup[image_id]
        selected = selected_by_image[
            image_id
        ]

        detections = []

        for row in selected:
            detections.append({
                "candidate_id":
                    row["candidate_id"],
                "bbox_original_xyxy":
                    row["bbox_original_xyxy"],
                "bbox_teacher_xyxy":
                    row["bbox_teacher_xyxy"],
                "class_id":
                    int(row["class_id"]),
                "category_id":
                    int(row["class_id"]) + 1,
                "class_name":
                    row["class_name"],
                "teacher_score":
                    float(row["teacher_score"]),
                "reg_unc":
                    float(row["reg_unc"]),
                "selection_source":
                    row["selection_source"],
                "is_mined":
                    bool(row["is_mined"]),
                "classification_weight_multiplier":
                    float(
                        row[
                            "classification_weight_multiplier"
                        ]
                    ),
            })

        if len(detections) != int(
            pred["accepted_count"]
        ):
            raise RuntimeError(
                "B2_PREDICTION_ARTIFACT_COUNT_MISMATCH"
            )

        prediction_images.append({
            "image_id": image_id,
            "ori_shape": [
                int(v)
                for v in pred["ori_shape"][:2]
            ],
            "detector_native_count":
                int(pred["detector_native_count"]),
            "accepted_count":
                int(pred["accepted_count"]),
            "detections": detections,
        })

    prediction_payload = {
        "schema_version": "B2_QPSEUDO_PREDICTIONS_V1",
        "checkpoint_role":
            "LAST_EMA_TEACHER",
        "checkpoint_sha256":
            checkpoint_meta[
                "checkpoint_sha256"
            ],
        "dataset":
            "VinDr-CXR_FIXED_VALIDATION",
        "pseudo_set":
            "B2_NONZERO_POSITIVE_RCNN_CLASSIFICATION",
        "validation_role":
            resolved["validation_role"],
        "validation_manifest_sha256":
            resolved[
                "validation_manifest_sha256"
            ],
        "fifo_snapshot_sha256":
            resolved[
                "last_ema_branch"
            ]["fifo_snapshot_sha256"],
        "evaluation_protocol_id":
            "B2_POSTHOC_EVALUATION_PROTOCOL_V1_1",
        "acceptance": {
            "initial_candidate_score_comparator":
                ">",
            "initial_candidate_score_threshold":
                0.50,
            "selection_method":
                "B2_H_U_M2_Z2",
            "selected_positive_weight_required":
                True,
            "AP_uses_classification_weight":
                False,
            "fifo_mutation":
                False,
        },
        "images": prediction_images,
    }

    atomic_json(
        pseudo_dir
        / "val_last_teacher_predictions.json",
        prediction_payload,
    )

    classwise_rows = []

    for category_id, class_name in enumerate(
        ctx["class_names"],
        1,
    ):
        prefix = (
            f"coco/classwise/{class_name}/"
        )

        classwise_rows.append({
            "category_id": category_id,
            "class_name": class_name,
            "PL_AP_50_95":
                float(
                    metrics[
                        prefix + "AP_50_95"
                    ]
                ),
            "PL_AP50":
                float(
                    metrics[prefix + "AP50"]
                ),
            "PL_AP75":
                float(
                    metrics[prefix + "AP75"]
                ),
        })

    atomic_csv(
        pseudo_dir / "qpseudo_classwise.csv",
        [
            "category_id",
            "class_name",
            "PL_AP_50_95",
            "PL_AP50",
            "PL_AP75",
        ],
        classwise_rows,
    )

    flat_protocol = {
        "status": "LOCKED",
        "protocol_id":
            "B2_POSTHOC_EVALUATION_PROTOCOL_V1_1",
        "fifo_policy":
            ctx["protocol"][
                "last_ema_branch"
            ]["fifo_policy"],
        "validation_batch_policy":
            (
                "INFERENCE_BATCH_1__"
                "CONSECUTIVE_SELECTION_GROUP_4__"
                "FIXED_VALIDATION_ORDER"
            ),
        "fifo_snapshot_sha256":
            resolved[
                "last_ema_branch"
            ]["fifo_snapshot_sha256"],
        "validation_manifest_sha256":
            resolved[
                "validation_manifest_sha256"
            ],
        "validation_role":
            resolved["validation_role"],
    }

    write_b2_qpseudo_validation(
        output_dir=pseudo_dir,
        predictions=predictions,
        metrics=metrics,
        checkpoint_path=ctx["last"],
        acceptance_config_path=
            ACCEPTANCE_PROVENANCE,
        evaluator_config_path=
            EVALUATOR_CONFIG,
        ann_file=VAL_ANN,
        evaluation_protocol=flat_protocol,
    )

    del model
    del loader
    torch.cuda.empty_cache()

    return {
        "candidate_count":
            len(enriched),
        "selected_count":
            sum(
                int(row["b2_selected"])
                for row in enriched
            ),
        "PL_mAP_50_95":
            float(metrics["coco/bbox_mAP"]),
    }


def materialize_best_branch(ctx):
    import numpy as np
    import torch

    from src.metrics.operating_point_metric import (
        OperatingPointMetric,
    )
    from src.metrics.protocol_coco_metric import (
        ProtocolCocoMetric,
    )

    resolved = ctx["resolved"]
    seed = int(resolved["training_seed"])

    model, loader = build_model_and_loader(
        ctx["config"],
        seed,
    )

    load_best_ema_teacher(
        model,
        ctx["best"],
    )

    cfg = evaluation_cfg()
    cfg.pop("_delete_", None)

    metric_type = cfg.pop("type", None)

    if metric_type != "ProtocolCocoMetric":
        raise RuntimeError(
            "BEST_PROTOCOL_METRIC_TYPE_MISMATCH"
        )

    cfg["ann_file"] = str(
        VAL_ANN.resolve()
    )

    protocol_metric = ProtocolCocoMetric(
        **cfg
    )

    protocol_metric.dataset_meta = {
        "classes": tuple(
            ctx["class_names"]
        )
    }

    operating_metric = OperatingPointMetric(
        ann_file=str(
            VAL_ANN.resolve()
        ),
        tau_eval=0.50,
        iou_match_threshold=0.50,
        max_dets_per_image=100,
        prefix="operating",
    )

    native_records = []

    with torch.no_grad():
        for raw_batch in loader:
            samples = model.test_step(
                raw_batch
            )

            metric_samples = [
                sample.to_dict()
                for sample in samples
            ]

            protocol_metric.process(
                raw_batch,
                metric_samples,
            )

            operating_metric.process(
                raw_batch,
                metric_samples,
            )

            for sample in samples:
                image_id = int(
                    sample.img_id
                )

                pred = sample.pred_instances

                bboxes = (
                    pred.bboxes
                    .detach()
                    .cpu()
                    .numpy()
                )
                scores = (
                    pred.scores
                    .detach()
                    .cpu()
                    .numpy()
                )
                labels = (
                    pred.labels
                    .detach()
                    .cpu()
                    .numpy()
                )

                if len(bboxes) > 100:
                    raise RuntimeError(
                        "BEST_NATIVE_COUNT_EXCEEDS_100"
                    )

                ori_shape = tuple(
                    int(v)
                    for v in sample.ori_shape[:2]
                )

                native_records.append({
                    "image_id": image_id,
                    "ori_shape": ori_shape,
                    "bboxes": np.asarray(
                        bboxes,
                        dtype=np.float64,
                    ).reshape(-1, 4),
                    "scores": np.asarray(
                        scores,
                        dtype=np.float64,
                    ),
                    "labels": np.asarray(
                        labels,
                        dtype=np.int64,
                    ),
                })

    observed_ids = [
        row["image_id"]
        for row in native_records
    ]

    if observed_ids != ctx["image_ids"]:
        raise RuntimeError(
            "BEST_VALIDATION_IMAGE_ORDER_MISMATCH"
        )

    detector_metrics = (
        protocol_metric.evaluate(
            size=len(native_records)
        )
    )

    operating_metrics = (
        operating_metric.evaluate(
            size=len(native_records)
        )
    )

    output_dir = (
        ctx["attempt"]
        / "evaluation/validation"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    prediction_images = []

    for row in native_records:
        detections = []

        for bbox, score, label in zip(
            row["bboxes"],
            row["scores"],
            row["labels"],
        ):
            label = int(label)

            detections.append({
                "bbox_xyxy": [
                    float(v)
                    for v in bbox.tolist()
                ],
                "score": float(score),
                "class_id": label,
                "category_id": label + 1,
                "class_name":
                    ctx["class_names"][label],
            })

        prediction_images.append({
            "image_id":
                row["image_id"],
            "ori_shape": list(
                row["ori_shape"]
            ),
            "detector_native_count":
                len(detections),
            "detections": detections,
        })

    atomic_json(
        output_dir
        / "best_teacher_predictions.json",
        {
            "schema_version": "1.0.0",
            "checkpoint_role":
                "BEST_EMA_TEACHER",
            "checkpoint_sha256":
                ctx["resolved"][
                    "best_ema_branch"
                ]["checkpoint_sha256"],
            "dataset":
                "VinDr-CXR_FIXED_VALIDATION",
            "validation_role":
                ctx["resolved"][
                    "validation_role"
                ],
            "validation_manifest_sha256":
                ctx["resolved"][
                    "validation_manifest_sha256"
                ],
            "native_detector_output":
                True,
            "native_max_per_image":
                100,
            "second_nms":
                False,
            "score_threshold_applied":
                False,
            "images":
                prediction_images,
        },
    )

    atomic_json(
        output_dir
        / "operating_point_metrics.json",
        {
            "schema_version": "1.0.0",
            "checkpoint_role":
                "BEST_EMA_TEACHER",
            "checkpoint_sha256":
                ctx["resolved"][
                    "best_ema_branch"
                ]["checkpoint_sha256"],
            "dataset":
                "VinDr-CXR_FIXED_VALIDATION",
            "validation_role":
                ctx["resolved"][
                    "validation_role"
                ],
            "validation_manifest_sha256":
                ctx["resolved"][
                    "validation_manifest_sha256"
                ],
            "operating_point": {
                "score_threshold": 0.50,
                "iou_match_threshold": 0.50,
                "category_aware": True,
                "one_to_one": True,
                "max_detections_per_image": 100,
            },
            "detector_metrics": {
                key: float(value)
                for key, value
                in detector_metrics.items()
            },
            "operating_metrics": {
                key: float(value)
                for key, value
                in operating_metrics.items()
            },
            "matched_fp_calculation_authorized":
                False,
        },
    )

    del model
    del loader
    torch.cuda.empty_cache()

    return {
        "bbox_mAP_50_95":
            float(
                detector_metrics[
                    "coco/bbox_mAP"
                ]
            ),
        "Recall_tau_eval":
            float(
                operating_metrics[
                    "operating/Recall_tau_eval"
                ]
            ),
        "FP_per_image":
            float(
                operating_metrics[
                    "operating/FP_per_image"
                ]
            ),
    }


def preflight(ctx):
    outputs = expected_outputs(ctx)

    print("=" * 100)
    print("B2_POSTHOC_ORCHESTRATOR_PREFLIGHT")
    print("RUN_ID =", ctx["run_id"])
    print("ATTEMPT =", ctx["attempt"].name)
    print("CONFIG =", ctx["config"])
    print(
        "ARCHITECTURE =",
        ctx["manifest"].get("architecture"),
    )
    print(
        "BUDGET =",
        ctx["manifest"].get("budget"),
    )
    print(
        "TRAINING_SEED =",
        ctx["resolved"]["training_seed"],
    )
    print(
        "VALIDATION_ROLE =",
        ctx["resolved"]["validation_role"],
    )
    print(
        "VALIDATION_IMAGES =",
        len(ctx["image_ids"]),
    )
    print(
        "LAST_SHA256 =",
        sha256(ctx["last"]),
    )
    print(
        "BEST_SHA256 =",
        sha256(ctx["best"]),
    )
    print(
        "FIFO_SHA256 =",
        sha256(ctx["fifo"]),
    )
    print(
        "ACCEPTANCE_PROVENANCE_SHA256 =",
        sha256(ACCEPTANCE_PROVENANCE),
    )

    existing = [
        str(path)
        for path in outputs
        if path.exists()
    ]

    print(
        "EXISTING_REQUIRED_OUTPUT_COUNT =",
        len(existing),
    )

    for path in existing:
        print("EXISTING_OUTPUT =", path)

    if existing:
        raise RuntimeError(
            "POSTHOC_REQUIRED_OUTPUT_ALREADY_EXISTS"
        )

    print("TRAINING_AUTHORIZED = False")
    print("TEST_ACCESS_AUTHORIZED = False")
    print(
        "MATCHED_FP_CALCULATION_AUTHORIZED = False"
    )
    print(
        "B2_POSTHOC_ORCHESTRATOR_PREFLIGHT = PASS"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        required=True,
    )

    parser.add_argument(
        "--attempt-id",
        required=True,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    os.chdir(ROOT)

    ctx = load_context(
        args.run_id,
        args.attempt_id,
    )

    preflight(ctx)

    if not args.execute:
        return 0

    print("\n" + "=" * 100)
    print("LAST_BRANCH_START")

    last = materialize_last_branch(
        ctx
    )

    print(
        "LAST_BRANCH = PASS",
        json.dumps(
            last,
            sort_keys=True,
        ),
    )

    print("\n" + "=" * 100)
    print("BEST_BRANCH_START")

    best = materialize_best_branch(
        ctx
    )

    print(
        "BEST_BRANCH = PASS",
        json.dumps(
            best,
            sort_keys=True,
        ),
    )

    print("\n" + "=" * 100)
    print(
        "B2_POSTHOC_EVALUATION = PASS"
    )
    print("TRAINING_EXECUTED = False")
    print("TEST_ACCESSED = False")
    print(
        "MATCHED_FP_CALCULATED = False"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
