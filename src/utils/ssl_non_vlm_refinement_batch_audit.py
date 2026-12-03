"""Evidence-only B2 batch audit utilities.

This module MUST NOT participate in candidate selection or loss computation.

Pre-execution counter clarification:
- class_cap_hits:
    number of branch-eligible U candidates excluded because the
    per-class quota K_c is exhausted, before image/global allocation.
- image_cap_hits:
    number of class proposals rejected by C_image.
- global_cap_hits:
    number of class proposals rejected by C_global.

These counters describe the already-locked B2 allocation. They do not
modify allocation.
"""

import hashlib
import json
from math import isfinite
from typing import Mapping, Sequence

from src.utils.ssl_non_vlm_refinement_selection import (
    RefinementCandidate,
    RefinementDecision,
)


NUMBER_OF_CLASSES = 14
COUNTER_SEMANTICS_VERSION = "B2_BATCH_AUDIT_PREEXEC_V1"


def _canonical_json(value) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def fifo_state_payload(
    history: Mapping[int, Sequence[float]],
) -> dict:
    return {
        str(class_id): [
            float(score)
            for score in history.get(class_id, ())
        ]
        for class_id in range(NUMBER_OF_CLASSES)
    }


def fifo_hash(
    history: Mapping[int, Sequence[float]],
) -> str:
    payload = fifo_state_payload(history)
    return hashlib.sha256(
        _canonical_json(payload).encode("utf-8")
    ).hexdigest()


def fifo_sizes(
    history: Mapping[int, Sequence[float]],
) -> dict:
    return {
        str(class_id):
            int(len(history.get(class_id, ())))
        for class_id in range(NUMBER_OF_CLASSES)
    }


def _decision_map(
    decisions: Sequence[RefinementDecision],
):
    return {
        decision.candidate.stable_id: decision
        for decision in decisions
    }


def build_b2_selection_batch_audit(
    *,
    candidates: Sequence[RefinementCandidate],
    decisions: Sequence[RefinementDecision],
    committed_history: Mapping[int, Sequence[float]],
) -> dict:
    """Summarize one already-computed B2 selection transaction."""

    if len(candidates) != len(decisions):
        raise RuntimeError(
            "B2_AUDIT_CANDIDATE_DECISION_LENGTH_MISMATCH"
        )

    decision_by_id = _decision_map(decisions)

    candidate_ids = {
        candidate.stable_id
        for candidate in candidates
    }

    if set(decision_by_id) != candidate_ids:
        raise RuntimeError(
            "B2_AUDIT_CANDIDATE_IDENTITY_MISMATCH"
        )

    by_class = {
        class_id: []
        for class_id in range(NUMBER_OF_CLASSES)
    }

    for candidate in candidates:
        if (
            candidate.class_id < 0
            or candidate.class_id >= NUMBER_OF_CLASSES
        ):
            raise RuntimeError(
                "B2_AUDIT_CLASS_ID_OUT_OF_RANGE"
            )
        by_class[candidate.class_id].append(candidate)

    K_c = {
        str(class_id): 0
        for class_id in range(NUMBER_OF_CLASSES)
    }
    q_c = {
        str(class_id): 0
        for class_id in range(NUMBER_OF_CLASSES)
    }

    n_H = 0
    n_U = 0
    n_M2_pre_global_cap = 0
    class_cap_hits = 0

    for class_id in range(NUMBER_OF_CLASSES):
        class_candidates = by_class[class_id]

        if not class_candidates:
            continue

        class_decisions = [
            decision_by_id[candidate.stable_id]
            for candidate in class_candidates
        ]

        quota_values = {
            int(decision.class_quota)
            for decision in class_decisions
        }
        q_values = {
            int(decision.actual_class_slots)
            for decision in class_decisions
        }

        if len(quota_values) != 1:
            raise RuntimeError(
                "B2_AUDIT_INCONSISTENT_K_C"
            )

        if len(q_values) != 1:
            raise RuntimeError(
                "B2_AUDIT_INCONSISTENT_Q_C"
            )

        k = quota_values.pop()
        q = q_values.pop()

        K_c[str(class_id)] = int(k)
        q_c[str(class_id)] = int(q)

        high = [
            decision
            for decision in class_decisions
            if decision.branch == "H"
        ]
        uncertain = [
            decision
            for decision in class_decisions
            if decision.branch == "U"
        ]

        n_H += len(high)
        n_U += len(uncertain)

        if high:
            # M2 eligible pool = all U.
            eligible_count = len(uncertain)
            proposed_count = min(k, eligible_count)

            n_M2_pre_global_cap += proposed_count
            class_cap_hits += max(
                0,
                eligible_count - k,
            )
        else:
            # Z2 eligible pool.
            eligible_z = [
                decision
                for decision in uncertain
                if (
                    decision.candidate.score >= 0.85
                    and isfinite(
                        decision.candidate.reg_unc
                    )
                    and decision.candidate.reg_unc < 0.02
                )
            ]

            class_cap_hits += max(
                0,
                len(eligible_z) - k,
            )

    n_M2_final = sum(
        1
        for decision in decisions
        if (
            decision.selected
            and decision.is_mined
            and decision.selection_source == "M2"
        )
    )

    n_Z2 = sum(
        1
        for decision in decisions
        if (
            decision.selected
            and decision.is_mined
            and decision.selection_source == "Z2"
        )
    )

    n_mined = sum(
        1
        for decision in decisions
        if decision.selected and decision.is_mined
    )

    n_active = sum(
        1
        for decision in decisions
        if decision.selected
    )

    image_cap_hits = sum(
        1
        for decision in decisions
        if decision.image_cap_state == "BLOCKED"
    )

    global_cap_hits = sum(
        1
        for decision in decisions
        if decision.global_cap_state == "BLOCKED"
    )

    if n_mined != n_M2_final + n_Z2:
        raise RuntimeError(
            "B2_AUDIT_MINED_SOURCE_ACCOUNTING_MISMATCH"
        )

    for class_id in range(NUMBER_OF_CLASSES):
        if q_c[str(class_id)] > K_c[str(class_id)]:
            raise RuntimeError(
                "B2_AUDIT_Q_C_EXCEEDS_K_C"
            )

    if n_mined > 2:
        raise RuntimeError(
            "B2_AUDIT_GLOBAL_CAP_VIOLATION"
        )

    return {
        "schema_version": "1.0.0",
        "counter_semantics_version":
            COUNTER_SEMANTICS_VERSION,

        "n_initial_candidates": int(len(candidates)),
        "n_H": int(n_H),
        "n_U": int(n_U),

        "K_c": K_c,
        "q_c": q_c,

        "n_M2_pre_global_cap":
            int(n_M2_pre_global_cap),
        "n_M2_final": int(n_M2_final),
        "n_Z2": int(n_Z2),

        "n_active_classification_pseudo_labels":
            int(n_active),
        "n_mined_positive_pseudo_labels":
            int(n_mined),

        "image_cap_hits":
            int(image_cap_hits),
        "global_cap_hits":
            int(global_cap_hits),
        "class_cap_hits":
            int(class_cap_hits),

        "fifo_size_before":
            fifo_sizes(committed_history),
        "fifo_hash_before":
            fifo_hash(committed_history),
    }


def finalize_b2_batch_audit(
    *,
    staged: Mapping,
    committed_history_after:
        Mapping[int, Sequence[float]],
    optimizer_update_committed: bool,
) -> dict:
    """Add transactional outcome after commit/discard is known."""

    result = dict(staged)

    result["fifo_size_after"] = fifo_sizes(
        committed_history_after
    )
    result["fifo_hash_after"] = fifo_hash(
        committed_history_after
    )

    result["optimizer_update_committed"] = bool(
        optimizer_update_committed
    )

    # In this training path, after_train_iter with no actual optimizer
    # update corresponds to AMP overflow/step skip. Exceptions do not
    # reach this normal transaction finalization.
    result["amp_step_skipped"] = not bool(
        optimizer_update_committed
    )

    return result


__all__ = [
    "COUNTER_SEMANTICS_VERSION",
    "build_b2_selection_batch_audit",
    "fifo_hash",
    "fifo_sizes",
    "finalize_b2_batch_audit",
]
