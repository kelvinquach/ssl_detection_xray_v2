"""Locked pseudo-label selection for SSL + REF."""

import json
from dataclasses import dataclass
from math import floor, isfinite
from typing import Mapping, Sequence

from src.utils.ssl_non_vlm_refinement_policy import adaptive_class_threshold


@dataclass(frozen=True)
class RefinementCandidate:
    run_id: str
    logical_batch_id: int
    image_id: int
    native_candidate_index: int
    class_id: int
    score: float
    reg_unc: float

    @property
    def stable_id(self):
        return (
            self.run_id,
            self.logical_batch_id,
            self.image_id,
            self.native_candidate_index,
        )


@dataclass(frozen=True)
class RefinementDecision:
    candidate: RefinementCandidate
    adaptive_tau: float
    branch: str
    selected: bool
    is_mined: bool
    classification_weight_multiplier: float

    # Evidence-only metadata. These fields do not affect selection/loss.
    class_quota: int = 0
    actual_class_slots: int = 0
    selection_source: str = "NOT_SELECTED"
    slot_id: str | None = None
    image_cap_state: str = "NOT_APPLICABLE"
    global_cap_state: str = "NOT_APPLICABLE"


def _rank_key(candidate: RefinementCandidate):
    return (
        -candidate.score,
        candidate.run_id,
        candidate.logical_batch_id,
        candidate.image_id,
        candidate.native_candidate_index,
    )


def _slot_id(
    candidate: RefinementCandidate,
    slot_rank: int,
) -> str:
    """Deterministic identity of one actual mined slot within a class."""
    return json.dumps(
        [
            candidate.run_id,
            candidate.logical_batch_id,
            candidate.class_id,
            int(slot_rank),
        ],
        separators=(",", ":"),
    )


def select_refined_classification_candidates(
    candidates: Sequence[RefinementCandidate],
    committed_history: Mapping[int, Sequence[float]],
    labeled_positive_image_support: Sequence[int],
) -> list[RefinementDecision]:
    """Apply locked SSL + REF H/U mining and fallback policy."""

    if len(labeled_positive_image_support) != 14:
        raise ValueError(
            "SSL_REF_REQUIRES_14_CLASS_LABELED_SUPPORT_VALUES"
        )

    for class_id, support in enumerate(
        labeled_positive_image_support
    ):
        if (
            isinstance(support, bool)
            or not isinstance(support, int)
            or support < 0
        ):
            raise ValueError(
                "SSL_REF_INVALID_LABELED_SUPPORT:"
                f"class_id={class_id}:support={support!r}"
            )

    by_class: dict[int, list[RefinementCandidate]] = {}
    for candidate in candidates:
        by_class.setdefault(candidate.class_id, []).append(candidate)

    thresholds: dict[int, float] = {}
    class_quota: dict[int, int] = {}

    high_ids = set()
    proposed_mined: list[RefinementCandidate] = []
    proposed_source: dict[tuple, str] = {}

    for class_id, class_candidates in by_class.items():
        tau = adaptive_class_threshold(
            committed_history.get(class_id, ()),
            labeled_positive_image_support=int(
                labeled_positive_image_support[class_id]
            ),
        )
        thresholds[class_id] = tau

        high = [
            c for c in class_candidates
            if c.score > tau
        ]
        uncertain = [
            c for c in class_candidates
            if c.score <= tau
        ]

        for candidate in high:
            high_ids.add(candidate.stable_id)

        if high:
            k = min(2, floor(0.50 * len(high)))
            class_quota[class_id] = int(k)

            if k > 0:
                selected_for_proposal = sorted(
                    uncertain,
                    key=_rank_key,
                )[:k]

                for candidate in selected_for_proposal:
                    proposed_mined.append(candidate)
                    proposed_source[candidate.stable_id] = "M2"

        else:
            fallback = [
                c for c in uncertain
                if c.score >= 0.85
                and isfinite(c.reg_unc)
                and c.reg_unc < 0.02
            ]

            k = min(1, len(fallback))
            class_quota[class_id] = int(k)

            if k > 0:
                candidate = sorted(
                    fallback,
                    key=_rank_key,
                )[0]
                proposed_mined.append(candidate)
                proposed_source[candidate.stable_id] = "Z2"

    # Global mined caps:
    # - max 1 mined candidate per image
    # - max 2 mined candidates per logical batch
    accepted_mined_ids = set()
    used_images = set()

    image_blocked_ids = set()
    global_blocked_ids = set()

    for candidate in sorted(proposed_mined, key=_rank_key):
        if len(accepted_mined_ids) >= 2:
            global_blocked_ids.add(candidate.stable_id)
            continue

        image_key = (
            candidate.run_id,
            candidate.logical_batch_id,
            candidate.image_id,
        )

        if image_key in used_images:
            image_blocked_ids.add(candidate.stable_id)
            continue

        accepted_mined_ids.add(candidate.stable_id)
        used_images.add(image_key)

    actual_class_slots = {
        class_id: 0
        for class_id in by_class
    }

    for candidate in candidates:
        if candidate.stable_id in accepted_mined_ids:
            actual_class_slots[candidate.class_id] += 1

    slot_id_by_candidate = {}

    for class_id in sorted(by_class):
        accepted_for_class = [
            candidate
            for candidate in candidates
            if (
                candidate.class_id == class_id
                and candidate.stable_id in accepted_mined_ids
            )
        ]

        for slot_rank, candidate in enumerate(
            sorted(accepted_for_class, key=_rank_key),
            start=1,
        ):
            slot_id_by_candidate[candidate.stable_id] = _slot_id(
                candidate,
                slot_rank,
            )

    decisions = []

    for candidate in candidates:
        tau = thresholds[candidate.class_id]
        stable_id = candidate.stable_id

        k_c = int(class_quota[candidate.class_id])
        q_c = int(actual_class_slots[candidate.class_id])

        if stable_id in high_ids:
            decisions.append(
                RefinementDecision(
                    candidate=candidate,
                    adaptive_tau=tau,
                    branch="H",
                    selected=True,
                    is_mined=False,
                    classification_weight_multiplier=1.0,
                    class_quota=k_c,
                    actual_class_slots=q_c,
                    selection_source="H",
                )
            )

        elif stable_id in accepted_mined_ids:
            decisions.append(
                RefinementDecision(
                    candidate=candidate,
                    adaptive_tau=tau,
                    branch="U",
                    selected=True,
                    is_mined=True,
                    classification_weight_multiplier=0.5,
                    class_quota=k_c,
                    actual_class_slots=q_c,
                    selection_source=proposed_source[stable_id],
                    slot_id=slot_id_by_candidate[stable_id],
                    image_cap_state="PASS",
                    global_cap_state="PASS",
                )
            )

        else:
            image_state = "NOT_APPLICABLE"
            global_state = "NOT_APPLICABLE"

            if stable_id in image_blocked_ids:
                image_state = "BLOCKED"
                global_state = "PASS"
            elif stable_id in global_blocked_ids:
                image_state = "NOT_EVALUATED"
                global_state = "BLOCKED"

            decisions.append(
                RefinementDecision(
                    candidate=candidate,
                    adaptive_tau=tau,
                    branch="U",
                    selected=False,
                    is_mined=False,
                    classification_weight_multiplier=0.0,
                    class_quota=k_c,
                    actual_class_slots=q_c,
                    selection_source="NOT_SELECTED",
                    image_cap_state=image_state,
                    global_cap_state=global_state,
                )
            )

    return decisions
