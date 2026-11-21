"""Connect B2 Teacher candidate extraction and locked selection.

The caller must supply the FIFO history and fixed logical batch ID.
This module does not choose the evaluation protocol.
"""

from collections.abc import Mapping

from src.evaluation.b2_offline_candidate_extraction import (
    extract_b2_teacher_candidates,
)
from src.evaluation.b2_offline_selection import (
    select_b2_offline_candidate_batch,
)


def process_b2_offline_batch(
    *,
    model,
    batch_inputs,
    batch_data_samples,
    run_id: str,
    logical_batch_id: int,
    committed_history: Mapping,
    return_image_specs: bool = False,
):
    """Extract and select candidates together for one logical batch."""

    extracted = extract_b2_teacher_candidates(
        model=model,
        batch_inputs=batch_inputs,
        batch_data_samples=batch_data_samples,
    )

    records = []
    image_specs = []
    expected_images = set()

    for image in extracted:
        image_id = image["image_id"]

        if image_id in expected_images:
            raise RuntimeError(
                "B2_OFFLINE_DUPLICATE_IMAGE_IN_BATCH"
            )

        expected_images.add(image_id)

        image_specs.append({
            "img_id": image_id,
            "ori_shape": image["ori_shape"],
            "detector_native_count": image["detector_native_count"],
        })

        for candidate in image["candidates"]:
            if candidate["image_id"] != image_id:
                raise RuntimeError(
                    "B2_OFFLINE_CANDIDATE_IMAGE_MISMATCH"
                )

            records.append(candidate)

    labeled_positive_image_support = getattr(
        model,
        "_ssl_ref_labeled_positive_image_support",
        None,
    )

    if labeled_positive_image_support is None:
        raise RuntimeError(
            "B2_OFFLINE_LABELED_SUPPORT_MISSING"
        )

    decisions = select_b2_offline_candidate_batch(
        run_id=run_id,
        logical_batch_id=logical_batch_id,
        candidate_records=records,
        committed_history=committed_history,
        labeled_positive_image_support=(
            labeled_positive_image_support
        ),
    )

    candidate_lookup = {
        (
            row["image_id"],
            row["native_candidate_index"],
        ): row
        for row in records
    }

    if len(candidate_lookup) != len(records):
        raise RuntimeError(
            "B2_OFFLINE_DUPLICATE_NATIVE_CANDIDATE"
        )

    output = []

    for decision in decisions:
        key = (
            decision["image_id"],
            decision["native_candidate_index"],
        )

        original = candidate_lookup[key]

        if (
            decision["class_id"] != original["class_id"]
            or decision["teacher_score"] != original["teacher_score"]
            or decision["reg_unc"] != original["reg_unc"]
        ):
            raise RuntimeError(
                "B2_OFFLINE_EXTRACTION_SELECTION_MISMATCH"
            )

        output.append({
            **original,
            **decision,
        })

    if len(output) != len(records):
        raise RuntimeError(
            "B2_OFFLINE_BATCH_OUTPUT_COUNT_MISMATCH"
        )

    if return_image_specs:
        return image_specs, output

    return output


def process_b2_validation_dataloader_batch(
    *,
    model,
    raw_batch,
    run_id: str,
    logical_batch_id: int,
    committed_history: Mapping,
):
    """Process one validation batch using MMDetection preprocessing.

    The caller controls validation ordering and FIFO snapshot.
    No training updates or FIFO mutations are performed here.
    """

    if model.training or model.teacher.training:
        raise RuntimeError(
            "B2_OFFLINE_MODEL_MUST_BE_IN_EVAL_MODE"
        )

    processed = model.data_preprocessor(
        raw_batch,
        False,
    )

    if not isinstance(processed, dict):
        raise RuntimeError(
            "B2_OFFLINE_PREPROCESSOR_OUTPUT_NOT_DICT"
        )

    if (
        "inputs" not in processed
        or "data_samples" not in processed
    ):
        raise RuntimeError(
            "B2_OFFLINE_PREPROCESSOR_OUTPUT_INVALID"
        )

    return process_b2_offline_batch(
        model=model,
        batch_inputs=processed["inputs"],
        batch_data_samples=processed["data_samples"],
        run_id=run_id,
        logical_batch_id=logical_batch_id,
        committed_history=committed_history,
        return_image_specs=True,
    )
