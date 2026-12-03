"""Build B2 Q_pseudo predictions without changing selection rules.

Image specifications and selected candidate records must originate
from the same fixed validation evaluation.
"""

from collections.abc import Mapping, Sequence

import numpy as np


def build_b2_qpseudo_predictions(
    *,
    image_specs: Sequence[Mapping],
    candidate_records: Sequence[Mapping],
) -> list[dict]:
    """Create evaluator-compatible predictions for every validation image."""

    if not image_specs:
        raise ValueError("B2_QPSEUDO_EMPTY_VALIDATION")

    image_order = []
    image_metadata = {}

    for image in image_specs:
        image_id = image["img_id"]
        original_shape = image["ori_shape"]
        native_count = image["detector_native_count"]

        if type(image_id) is not int:
            raise ValueError("B2_QPSEUDO_INVALID_IMAGE_ID")

        if image_id in image_metadata:
            raise ValueError("B2_QPSEUDO_DUPLICATE_IMAGE")

        if (
            len(original_shape) < 2
            or any(type(v) is not int or v <= 0
                   for v in original_shape[:2])
        ):
            raise ValueError("B2_QPSEUDO_INVALID_IMAGE_SHAPE")

        if type(native_count) is not int or not 0 <= native_count <= 100:
            raise ValueError("B2_QPSEUDO_INVALID_NATIVE_COUNT")

        image_order.append(image_id)
        image_metadata[image_id] = {
            "ori_shape": tuple(original_shape[:2]),
            "detector_native_count": native_count,
        }

    selected_by_image = {
        image_id: [] for image_id in image_order
    }
    seen_candidates = set()

    for record in candidate_records:
        image_id = record["image_id"]
        candidate_id = record["candidate_id"]

        if image_id not in image_metadata:
            raise ValueError("B2_QPSEUDO_UNKNOWN_IMAGE")

        if candidate_id in seen_candidates:
            raise ValueError("B2_QPSEUDO_DUPLICATE_CANDIDATE")

        seen_candidates.add(candidate_id)

        selected = record["b2_selected"]
        weight = record["classification_weight_multiplier"]

        if type(selected) is not bool:
            raise ValueError("B2_QPSEUDO_INVALID_SELECTION_FLAG")

        if selected:
            if weight is None or float(weight) <= 0:
                raise ValueError("B2_QPSEUDO_SELECTED_WITHOUT_WEIGHT")

            if record["selection_source"] not in ("H", "M2", "Z2"):
                raise ValueError("B2_QPSEUDO_INVALID_SELECTION_SOURCE")

            selected_by_image[image_id].append(record)

        elif weight is not None:
            raise ValueError("B2_QPSEUDO_UNSELECTED_WITH_WEIGHT")

    predictions = []

    for image_id in image_order:
        selected = selected_by_image[image_id]
        metadata = image_metadata[image_id]

        boxes = np.asarray(
            [row["bbox_original_xyxy"] for row in selected],
            dtype=np.float32,
        ).reshape(-1, 4)

        scores = np.asarray(
            [row["teacher_score"] for row in selected],
            dtype=np.float32,
        )

        labels = np.asarray(
            [row["class_id"] for row in selected],
            dtype=np.int64,
        )

        if (
            not np.all(np.isfinite(boxes))
            or not np.all(np.isfinite(scores))
            or np.any(scores <= 0.50)
            or np.any(scores > 1.0)
            or np.any(labels < 0)
            or np.any(labels >= 14)
        ):
            raise ValueError("B2_QPSEUDO_INVALID_PREDICTION_VALUES")

        if len(selected) > metadata["detector_native_count"]:
            raise ValueError("B2_QPSEUDO_COUNT_EXCEEDS_NATIVE")

        predictions.append({
            "img_id": image_id,
            "ori_shape": metadata["ori_shape"],
            "bboxes": boxes,
            "scores": scores,
            "labels": labels,
            "detector_native_count": metadata["detector_native_count"],
            "accepted_count": len(selected),
        })

    return predictions
