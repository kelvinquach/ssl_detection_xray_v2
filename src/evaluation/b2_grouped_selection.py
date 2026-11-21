"""Apply the existing B2 selector to grouped validation candidates.

The caller supplies extracted images, FIFO history and group size.
This module does not run Teacher inference or authorize evaluation.
"""

from collections.abc import Mapping, Sequence

from src.evaluation.b2_logical_batch_grouping import (
    group_b2_validation_images,
)
from src.evaluation.b2_offline_selection import (
    select_b2_offline_candidate_batch,
)


def select_b2_grouped_validation_candidates(
    *,
    images,
    run_id: str,
    committed_history: Mapping,
    labeled_positive_image_support: Sequence[int],
    group_size: int,
):
    """Select candidates once per logical group."""

    groups = group_b2_validation_images(
        images=images,
        group_size=group_size,
    )

    selected_records = []
    image_ids = []

    for group in groups:
        image_ids.extend(group["image_ids"])

        original_records = group["candidate_records"]

        decisions = select_b2_offline_candidate_batch(
            run_id=run_id,
            logical_batch_id=group["logical_batch_id"],
            candidate_records=original_records,
            committed_history=committed_history,
            labeled_positive_image_support=(
                labeled_positive_image_support
            ),
        )

        if len(decisions) != len(original_records):
            raise RuntimeError(
                "B2_GROUPED_SELECTION_COUNT_MISMATCH"
            )

        original_lookup = {
            (
                row["image_id"],
                row["native_candidate_index"],
            ): row
            for row in original_records
        }

        if len(original_lookup) != len(original_records):
            raise RuntimeError(
                "B2_GROUPED_DUPLICATE_NATIVE_CANDIDATE"
            )

        for decision in decisions:
            key = (
                decision["image_id"],
                decision["native_candidate_index"],
            )

            original = original_lookup[key]

            if (
                decision["class_id"] != original["class_id"]
                or decision["teacher_score"] != original["teacher_score"]
                or decision["reg_unc"] != original["reg_unc"]
            ):
                raise RuntimeError(
                    "B2_GROUPED_SELECTION_RECORD_MISMATCH"
                )

            selected_records.append({
                **original,
                **decision,
            })

    return {
        "image_ids": image_ids,
        "candidate_records": selected_records,
        "logical_batch_count": len(groups),
        "logical_group_size": group_size,
    }
