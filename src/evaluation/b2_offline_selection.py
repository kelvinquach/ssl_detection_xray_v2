"""Reuse locked B2 selection for offline Teacher candidate batches.

This module does not choose a FIFO snapshot, checkpoint, validation
partition or batch order. Those belong to the evaluation protocol.
"""

import json
from math import isfinite
from typing import Mapping, Sequence

from src.utils.ssl_non_vlm_refinement_selection import (
    RefinementCandidate,
    select_refined_classification_candidates,
)


def select_b2_offline_candidate_batch(
    *,
    run_id: str,
    logical_batch_id: int,
    candidate_records: Sequence[Mapping[str, object]],
    committed_history: Mapping[int, Sequence[float]],
    labeled_positive_image_support: Sequence[int],
) -> list[dict]:
    """Apply the exact training selection function to one fixed batch."""

    if not isinstance(run_id, str) or not run_id:
        raise ValueError("B2_OFFLINE_INVALID_RUN_ID")

    if type(logical_batch_id) is not int or logical_batch_id < 0:
        raise ValueError("B2_OFFLINE_INVALID_BATCH_ID")

    if set(committed_history) != set(range(14)):
        raise ValueError("B2_OFFLINE_HISTORY_MUST_HAVE_14_CLASSES")

    candidates = []
    seen = set()

    for record in candidate_records:
        image_id = record["image_id"]
        native_index = record["native_candidate_index"]
        class_id = record["class_id"]
        score = float(record["teacher_score"])
        reg_unc = float(record["reg_unc"])

        if (
            type(image_id) is not int
            or type(native_index) is not int
            or native_index < 0
            or type(class_id) is not int
            or not 0 <= class_id < 14
        ):
            raise ValueError("B2_OFFLINE_INVALID_CANDIDATE_FIELDS")

        if not isfinite(score) or not 0.50 < score <= 1.0:
            raise ValueError("B2_OFFLINE_INVALID_INITIAL_CANDIDATE")

        candidate = RefinementCandidate(
            run_id=run_id,
            logical_batch_id=logical_batch_id,
            image_id=image_id,
            native_candidate_index=native_index,
            class_id=class_id,
            score=score,
            reg_unc=reg_unc,
        )

        if candidate.stable_id in seen:
            raise ValueError("B2_OFFLINE_DUPLICATE_CANDIDATE")
        seen.add(candidate.stable_id)
        candidates.append(candidate)

    decisions = select_refined_classification_candidates(
        candidates,
        committed_history,
        labeled_positive_image_support,
    )

    output = []

    for decision in decisions:
        candidate = decision.candidate
        selected = bool(decision.selected)

        output.append({
            "run_id": candidate.run_id,
            "logical_batch_id": candidate.logical_batch_id,
            "image_id": candidate.image_id,
            "native_candidate_index": candidate.native_candidate_index,
            "candidate_id": json.dumps(
                list(candidate.stable_id),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "teacher_score": candidate.score,
            "reg_unc": candidate.reg_unc,
            "class_id": candidate.class_id,
            "initial_keep": True,
            "adaptive_tau": decision.adaptive_tau,
            "branch_H_or_U": decision.branch,
            "K_c": decision.class_quota,
            "q_c": decision.actual_class_slots,
            "b2_selected": selected,
            "b2_slot_id": decision.slot_id,
            "selection_source": decision.selection_source,
            "is_mined": bool(decision.is_mined),
            "classification_weight_multiplier": (
                float(decision.classification_weight_multiplier)
                if selected else None
            ),
            "image_cap_state": decision.image_cap_state,
            "global_cap_state": decision.global_cap_state,
        })

    if len(output) != len(candidate_records):
        raise RuntimeError("B2_OFFLINE_DECISION_COUNT_MISMATCH")

    return output
