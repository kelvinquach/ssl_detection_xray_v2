"""Coordinate B2 inference over a fixed validation dataloader.

The caller supplies the checkpoint-loaded model, FIFO history,
validation dataloader, and expected image order.

No checkpoint selection, FIFO updates, metric evaluation,
or artifact writing occurs in this module.
"""

from collections.abc import Mapping, Sequence

import torch

from src.evaluation.b2_offline_batch import (
    process_b2_validation_dataloader_batch,
)
from src.evaluation.b2_qpseudo_predictions import (
    build_b2_qpseudo_predictions,
)


@torch.no_grad()
def run_b2_validation_inference(
    *,
    model,
    dataloader,
    run_id: str,
    committed_history: Mapping,
    expected_image_ids: Sequence[int],
    expected_batch_size: int,
):
    """Produce B2 candidate records and evaluator-ready predictions."""

    if model.training or model.teacher.training:
        raise RuntimeError(
            "B2_VALIDATION_MODEL_NOT_IN_EVAL_MODE"
        )

    if type(expected_batch_size) is not int or expected_batch_size < 1:
        raise ValueError("B2_VALIDATION_INVALID_BATCH_SIZE")

    expected_ids = list(expected_image_ids)

    if (
        len(expected_ids) != 734
        or any(type(value) is not int for value in expected_ids)
        or len(set(expected_ids)) != len(expected_ids)
    ):
        raise ValueError(
            "B2_VALIDATION_EXPECTED_IDS_INVALID"
        )

    image_specs = []
    candidate_records = []

    for batch_id, raw_batch in enumerate(dataloader):
        batch_images, batch_candidates = (
            process_b2_validation_dataloader_batch(
                model=model,
                raw_batch=raw_batch,
                run_id=run_id,
                logical_batch_id=batch_id,
                committed_history=committed_history,
            )
        )

        remaining = len(expected_ids) - len(image_specs)

        if remaining <= 0:
            raise RuntimeError(
                "B2_VALIDATION_TOO_MANY_BATCHES"
            )

        expected_count = min(expected_batch_size, remaining)

        if len(batch_images) != expected_count:
            raise RuntimeError(
                "B2_VALIDATION_BATCH_COMPOSITION_MISMATCH:"
                f"batch={batch_id},"
                f"expected={expected_count},"
                f"actual={len(batch_images)}"
            )

        offset = len(image_specs)

        for position, image in enumerate(batch_images):
            expected_id = expected_ids[offset + position]

            if image["img_id"] != expected_id:
                raise RuntimeError(
                    "B2_VALIDATION_IMAGE_ORDER_MISMATCH:"
                    f"batch={batch_id}"
                )

        image_specs.extend(batch_images)
        candidate_records.extend(batch_candidates)

    if len(image_specs) != len(expected_ids):
        raise RuntimeError(
            "B2_VALIDATION_INCOMPLETE_IMAGE_COVERAGE"
        )

    predictions = build_b2_qpseudo_predictions(
        image_specs=image_specs,
        candidate_records=candidate_records,
    )

    if len(predictions) != len(expected_ids):
        raise RuntimeError(
            "B2_VALIDATION_PREDICTION_COUNT_MISMATCH"
        )

    return {
        "image_specs": image_specs,
        "candidate_records": candidate_records,
        "qpseudo_predictions": predictions,
        "logical_batch_count": (
            (len(expected_ids) + expected_batch_size - 1)
            // expected_batch_size
        ),
    }
