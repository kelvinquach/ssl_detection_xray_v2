"""B2 validation inference with separate inference and selection batches.

The caller supplies the checkpoint-loaded model, validation dataloader,
frozen FIFO, image order, group size, and externally controlled RNG.

This module does not authorize scientific evaluation or write artifacts.
"""

from collections.abc import Mapping, Sequence

import torch

from src.evaluation.b2_offline_candidate_extraction import (
    extract_b2_teacher_candidates,
)
from src.evaluation.b2_grouped_selection import (
    select_b2_grouped_validation_candidates,
)
from src.evaluation.b2_qpseudo_predictions import (
    build_b2_qpseudo_predictions,
)


@torch.no_grad()
def run_b2_grouped_validation_inference(
    *,
    model,
    dataloader,
    run_id: str,
    committed_history: Mapping,
    expected_image_ids: Sequence[int],
    logical_group_size: int,
):
    """Extract one image at a time, then select by logical group."""

    if model.training or model.teacher.training:
        raise RuntimeError(
            "B2_GROUPED_INFERENCE_MODEL_NOT_IN_EVAL_MODE"
        )

    if not isinstance(run_id, str) or not run_id:
        raise ValueError("B2_GROUPED_INFERENCE_INVALID_RUN_ID")

    if type(logical_group_size) is not int or logical_group_size < 1:
        raise ValueError("B2_GROUPED_INFERENCE_INVALID_GROUP_SIZE")

    expected_ids = list(expected_image_ids)

    if (
        len(expected_ids) != 734
        or any(type(value) is not int for value in expected_ids)
        or len(set(expected_ids)) != len(expected_ids)
    ):
        raise ValueError(
            "B2_GROUPED_INFERENCE_INVALID_VALIDATION_IDS"
        )

    extracted_images = []
    image_specs = []

    for raw_batch in dataloader:
        processed = model.data_preprocessor(
            raw_batch,
            False,
        )

        if (
            not isinstance(processed, dict)
            or "inputs" not in processed
            or "data_samples" not in processed
        ):
            raise RuntimeError(
                "B2_GROUPED_INFERENCE_INVALID_PREPROCESSOR_OUTPUT"
            )

        if len(processed["data_samples"]) != 1:
            raise RuntimeError(
                "B2_GROUPED_INFERENCE_REQUIRES_SINGLE_IMAGE_BATCH"
            )

        extracted = extract_b2_teacher_candidates(
            model=model,
            batch_inputs=processed["inputs"],
            batch_data_samples=processed["data_samples"],
        )

        if len(extracted) != 1:
            raise RuntimeError(
                "B2_GROUPED_INFERENCE_EXTRACTION_COUNT_MISMATCH"
            )

        image = extracted[0]
        position = len(extracted_images)

        if position >= len(expected_ids):
            raise RuntimeError(
                "B2_GROUPED_INFERENCE_TOO_MANY_IMAGES"
            )

        if image["image_id"] != expected_ids[position]:
            raise RuntimeError(
                "B2_GROUPED_INFERENCE_IMAGE_ORDER_MISMATCH"
            )

        extracted_images.append(image)

        image_specs.append({
            "img_id": image["image_id"],
            "ori_shape": image["ori_shape"],
            "detector_native_count": image["detector_native_count"],
        })

    if len(extracted_images) != len(expected_ids):
        raise RuntimeError(
            "B2_GROUPED_INFERENCE_INCOMPLETE_IMAGE_COVERAGE"
        )

    labeled_positive_image_support = getattr(
        model,
        "_ssl_ref_labeled_positive_image_support",
        None,
    )

    if labeled_positive_image_support is None:
        raise RuntimeError(
            "B2_GROUPED_INFERENCE_LABELED_SUPPORT_MISSING"
        )

    grouped = select_b2_grouped_validation_candidates(
        images=extracted_images,
        run_id=run_id,
        committed_history=committed_history,
        labeled_positive_image_support=(
            labeled_positive_image_support
        ),
        group_size=logical_group_size,
    )

    if grouped["image_ids"] != expected_ids:
        raise RuntimeError(
            "B2_GROUPED_INFERENCE_GROUPED_IMAGE_ORDER_MISMATCH"
        )

    candidate_records = grouped["candidate_records"]

    predictions = build_b2_qpseudo_predictions(
        image_specs=image_specs,
        candidate_records=candidate_records,
    )

    if len(predictions) != len(expected_ids):
        raise RuntimeError(
            "B2_GROUPED_INFERENCE_PREDICTION_COUNT_MISMATCH"
        )

    return {
        "image_specs": image_specs,
        "candidate_records": candidate_records,
        "qpseudo_predictions": predictions,
        "logical_batch_count": grouped["logical_batch_count"],
        "logical_group_size": grouped["logical_group_size"],
        "inference_batch_size": 1,
    }
