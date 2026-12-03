"""B3 v0.3 selection over the canonical B2 decision records."""

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import isfinite
from random import Random

from src.utils.ssl_non_vlm_refinement_selection import RefinementDecision


CandidateID = tuple[str, int, int, int]
SUPPORTED = ("support", "yes")
REJECTED = ("reject", "yes")
DEV_CONFIGS = {
    1: ("P1", 0.05, 1),
    2: ("P1", 0.025, 1),
    3: ("P1", 0.10, 1),
    4: ("P2", 0.05, 1),
    5: ("P2", 0.05, 2),
}


@dataclass(frozen=True)
class ReviewPair:
    incumbent: CandidateID
    challenger: CandidateID
    class_id: int
    score_gap: float


def _fits_image_cap(incumbent, challenger, decisions):
    return not any(
        row.selected and row.is_mined
        and row.candidate.stable_id != incumbent
        and row.candidate.image_id == challenger[2]
        for row in decisions
    )


def eligible_pairs(
    reference: list[RefinementDecision], enabled_classes: set[int], score_gap: float,
) -> tuple[ReviewPair, ...]:
    """Enumerate compatible B2 replacements before reading VLM verdicts."""
    if score_gap not in {value[1] for value in DEV_CONFIGS.values()}:
        raise ValueError("Score gap is outside the v0.3 DEV design")
    if not enabled_classes <= set(range(14)):
        raise ValueError("Enabled classes must be VinDr-CXR class indices 0–13")
    identities = [row.candidate.stable_id for row in reference]
    if len(identities) != len(set(identities)) or len({key[:2] for key in identities}) > 1:
        raise ValueError("Expected unique candidates from one logical batch")

    challengers = sorted(
        (row.candidate for row in reference if row.branch == "U" and not row.selected),
        key=lambda candidate: (-candidate.score, candidate.stable_id),
    )
    incumbents = sorted(
        (row.candidate for row in reference
         if row.selected and row.is_mined and row.selection_source == "M2"
         and row.candidate.class_id in enabled_classes),
        key=lambda candidate: (candidate.class_id, candidate.stable_id),
    )
    pairs = []
    for incumbent in incumbents:
        for challenger in challengers:
            gap = max(incumbent.score - challenger.score, 0.0)
            if (
                challenger.class_id == incumbent.class_id
                and gap <= score_gap + 1e-12
                and _fits_image_cap(incumbent.stable_id, challenger.stable_id, reference)
            ):
                pairs.append(ReviewPair(
                    incumbent.stable_id, challenger.stable_id, incumbent.class_id, gap,
                ))
    return tuple(pairs)


def allocate_review(reference, enabled_classes, score_gap):
    """Allocate one complete review pair per class and at most four candidates."""
    chosen = {}
    for pair in eligible_pairs(reference, enabled_classes, score_gap):
        chosen.setdefault(pair.class_id, pair)
        if len(chosen) == 2:
            break
    return tuple(chosen.values())


def apply_pairs(reference, pairs, evidence, *, mode="vlm"):
    """Apply eligible swaps without changing the B2 slot or its weight."""
    if mode not in {"all_off", "vlm", "support_only", "reject_only", "matched_random"}:
        raise ValueError(f"Unknown B3 selection mode: {mode}")
    decisions = list(reference)
    if mode == "all_off":
        return decisions, ()

    index = {row.candidate.stable_id: i for i, row in enumerate(decisions)}
    acted_classes = set()
    swaps = []
    for pair in pairs:
        if pair.class_id in acted_classes:
            continue
        old_index, new_index = index[pair.incumbent], index[pair.challenger]
        old, new = decisions[old_index], decisions[new_index]
        if not (
            old.selected and old.is_mined and old.selection_source == "M2"
            and not new.selected and new.branch == "U"
            and old.candidate.class_id == new.candidate.class_id == pair.class_id
            and _fits_image_cap(pair.incumbent, pair.challenger, decisions)
        ):
            continue
        if mode != "matched_random":
            old_verdict = evidence.get(pair.incumbent)
            new_verdict = evidence.get(pair.challenger)
            if old_verdict is None or new_verdict is None:
                continue
            if mode != "support_only" and old_verdict != REJECTED:
                continue
            if mode != "reject_only" and new_verdict != SUPPORTED:
                continue

        decisions[old_index] = replace(
            old, selected=False, is_mined=False, classification_weight_multiplier=0.0,
            selection_source="NOT_SELECTED", slot_id=None, image_cap_state="NOT_APPLICABLE",
            global_cap_state="NOT_APPLICABLE",
        )
        decisions[new_index] = replace(
            new, selected=True, is_mined=True,
            classification_weight_multiplier=old.classification_weight_multiplier,
            selection_source="M2", slot_id=old.slot_id, image_cap_state=old.image_cap_state,
            global_cap_state=old.global_cap_state,
        )
        swaps.append(pair)
        acted_classes.add(pair.class_id)

    return decisions, tuple(swaps)


def choose_random_pairs(eligible_pairs, *, rate_by_stratum, stratum_of, seed):
    """Apply a frozen DEV intervention rate using an isolated per-opportunity RNG.

    stratum_of receives the complete class-batch opportunity and returns one
    stratum, so a class-batch with several score gaps is only counted once.
    Pass all eligible pairs for training, or matched candidates for replay.
    """
    classes = sorted({pair.class_id for pair in eligible_pairs})
    chosen = []
    for class_id in classes:
        options = sorted(
            (pair for pair in eligible_pairs if pair.class_id == class_id),
            key=lambda pair: (pair.incumbent, pair.challenger),
        )
        stratum = stratum_of(tuple(options))
        probability = rate_by_stratum.get(stratum)
        if probability is None:
            continue  # Unmatched stratum. The caller audits missed opportunities.
        if not isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Intervention rates must be between zero and one")
        run_id, batch_id = options[0].incumbent[:2]
        material = json.dumps([seed, run_id, batch_id, class_id], separators=(",", ":"))
        rng = Random(int.from_bytes(sha256(material.encode()).digest(), "big"))
        if rng.random() < probability:
            chosen.append(rng.choice(options))
    return tuple(chosen)


def matched_offline_draws(reference, options, actual, gap_edges, *, seed):
    """Hold the incumbent and score stratum fixed, then sample valid alternatives.

    Sparse or colliding opportunities count against match coverage. The actual
    replacement remains in the random choice set to model a score-stratified
    draw rather than selection conditioned on disagreeing with the VLM.
    """
    from bisect import bisect_right

    if (any(not isfinite(edge) for edge in gap_edges)
            or sorted(set(gap_edges)) != list(gap_edges)):
        raise ValueError("Expected unique increasing gap edges")
    rng = Random(seed)
    matched = []
    for real in actual:
        group = bisect_right(gap_edges, real.score_gap)
        alternatives = [pair for pair in options if pair.incumbent == real.incumbent
                        and bisect_right(gap_edges, pair.score_gap) == group]
        if len(alternatives) > 1:
            matched.append(alternatives)
    for _ in range(100):
        decisions = list(reference)
        chosen = []
        for alternatives in matched:
            permissible = [pair for pair in alternatives
                           if _fits_image_cap(pair.incumbent, pair.challenger, decisions)]
            if permissible:
                sampled = rng.choice(permissible)
                decisions, swaps = apply_pairs(decisions, (sampled,), {}, mode="matched_random")
                chosen.extend(swaps)
        yield decisions, tuple(chosen)
