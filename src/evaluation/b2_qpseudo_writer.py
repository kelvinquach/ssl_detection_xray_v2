"""Write B2 Q_pseudo metadata using the locked validation set.

Metrics and predictions must already have been computed by the
approved B2 evaluation pipeline. This writer does not run inference.
"""

import json
import math
import os
import re
from pathlib import Path

from src.evaluation.qpseudo import (
    FIXED_VALIDATION_SHA256,
    _assert_fixed_validation_identity,
    sha256_file,
)


def write_b2_qpseudo_validation(
    *,
    output_dir,
    predictions,
    metrics,
    checkpoint_path,
    acceptance_config_path,
    evaluator_config_path,
    ann_file,
    evaluation_protocol,
):
    """Write B2-specific Q_pseudo without B1 acceptance metadata."""

    if not isinstance(evaluation_protocol, dict):
        raise ValueError("B2_QPSEUDO_PROTOCOL_MISSING")

    if evaluation_protocol.get("status") != "LOCKED":
        raise RuntimeError("B2_QPSEUDO_PROTOCOL_NOT_LOCKED")

    required_protocol = (
        "protocol_id",
        "fifo_policy",
        "validation_batch_policy",
        "fifo_snapshot_sha256",
        "validation_manifest_sha256",
        "validation_role",
    )

    missing = [
        key for key in required_protocol
        if not evaluation_protocol.get(key)
    ]

    if missing:
        raise ValueError(
            "B2_QPSEUDO_PROTOCOL_FIELDS_MISSING:"
            + ",".join(missing)
        )

    if evaluation_protocol["validation_role"] not in (
        "VAL_DEV", "VAL_GATE"
    ):
        raise ValueError("B2_QPSEUDO_INVALID_VALIDATION_ROLE")

    for key in (
        "fifo_snapshot_sha256",
        "validation_manifest_sha256",
    ):
        value = evaluation_protocol[key]
        if not isinstance(value, str) or not re.fullmatch(
            r"[0-9a-fA-F]{64}", value
        ):
            raise ValueError("B2_QPSEUDO_INVALID_SHA256:" + key)

    observed_validation_sha = _assert_fixed_validation_identity(
        ann_file
    )

    if observed_validation_sha != FIXED_VALIDATION_SHA256:
        raise RuntimeError("B2_QPSEUDO_VALIDATION_SHA_MISMATCH")

    validation_data = json.loads(
        Path(ann_file).read_text(encoding="utf-8")
    )

    expected_image_ids = [
        int(image["id"])
        for image in validation_data["images"]
    ]

    if len(expected_image_ids) != 734:
        raise RuntimeError("B2_QPSEUDO_VALIDATION_IMAGE_COUNT")

    actual_image_ids = [
        int(row["img_id"])
        for row in predictions
    ]

    if actual_image_ids != expected_image_ids:
        raise RuntimeError("B2_QPSEUDO_IMAGE_ORDER_MISMATCH")

    accepted_count = 0

    for row in predictions:
        count = row["accepted_count"]

        if type(count) is not int or count < 0:
            raise ValueError("B2_QPSEUDO_INVALID_ACCEPTED_COUNT")

        if not (
            len(row["bboxes"])
            == len(row["scores"])
            == len(row["labels"])
            == count
        ):
            raise ValueError("B2_QPSEUDO_PREDICTION_COUNT_MISMATCH")

        accepted_count += count

    required_metrics = {
        "PL_mAP_50_95": "coco/bbox_mAP",
        "PL_AP50": "coco/bbox_mAP_50",
        "PL_AP75": "coco/bbox_mAP_75",
    }

    metric_values = {}

    for output_key, source_key in required_metrics.items():
        value = float(metrics[source_key])

        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                "B2_QPSEUDO_INVALID_METRIC:" + output_key
            )

        metric_values[output_key] = value

    checkpoint_path = Path(checkpoint_path)
    acceptance_config_path = Path(acceptance_config_path)
    evaluator_config_path = Path(evaluator_config_path)

    for required_file in (
        checkpoint_path,
        acceptance_config_path,
        evaluator_config_path,
    ):
        if not required_file.is_file():
            raise FileNotFoundError(required_file)

    if acceptance_config_path.name == "s5_06_qpseudo_acceptance.py":
        raise ValueError("B2_QPSEUDO_CANNOT_USE_B1_ACCEPTANCE_CONFIG")

    payload = {
        "schema_version": "1.0.0",
        "checkpoint_role": "LAST_EMA_TEACHER",
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "dataset": "VinDr-CXR_FIXED_VALIDATION",
        "validation_split_sha256": observed_validation_sha,
        "pseudo_set": "B2_NONZERO_POSITIVE_RCNN_CLASSIFICATION",
        "pseudo_acceptance_config_sha256": sha256_file(
            acceptance_config_path
        ),
        "evaluator_config_sha256": sha256_file(
            evaluator_config_path
        ),
        "hidden_u_gt_used": False,
        "test_used": False,
        "acceptance": {
            "initial_candidate_score_comparator": ">",
            "initial_candidate_score_threshold": 0.50,
            "selection_method": "B2_H_U_M2_Z2",
            "selected_positive_weight_required": True,
            "AP_uses_classification_weight": False,
            "fifo_policy": evaluation_protocol["fifo_policy"],
            "validation_batch_policy": evaluation_protocol[
                "validation_batch_policy"
            ],
        },
        "validation_image_count": len(expected_image_ids),
        "accepted_pseudo_count": accepted_count,
        "validation_role": evaluation_protocol["validation_role"],
        "validation_manifest_sha256": evaluation_protocol[
            "validation_manifest_sha256"
        ],
        "fifo_snapshot_sha256": evaluation_protocol[
            "fifo_snapshot_sha256"
        ],
        "evaluation_protocol_id": evaluation_protocol["protocol_id"],
        **metric_values,
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "qpseudo_validation.json"

    if output_path.exists():
        raise RuntimeError("B2_QPSEUDO_REFUSING_TO_OVERWRITE")

    temporary = output_path.with_name(output_path.name + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())

    os.replace(temporary, output_path)

    return output_path
