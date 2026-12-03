from src.utils.ssl_non_vlm_refinement_batch_audit import (
    build_b2_selection_batch_audit,
    finalize_b2_batch_audit,
)
from src.utils.ssl_non_vlm_refinement_selection import (
    RefinementCandidate,
    select_refined_classification_candidates,
)


def c(image_id, index, class_id, score, reg_unc=0.01):
    return RefinementCandidate(
        run_id="RUN",
        logical_batch_id=7,
        image_id=image_id,
        native_candidate_index=index,
        class_id=class_id,
        score=score,
        reg_unc=reg_unc,
    )


def test_batch_audit_counts_and_fifo_transaction():
    candidates = [
        # class 0: 4 H => K=2; both U candidates are M2 proposals.
        c(1, 0, 0, 0.99),
        c(2, 0, 0, 0.98),
        c(3, 0, 0, 0.97),
        c(4, 0, 0, 0.96),
        c(10, 0, 0, 0.88),
        c(11, 0, 0, 0.87),

        # class 1: H=0 => Z2 one proposal.
        c(20, 0, 1, 0.86),

        # class 2: H=0 => Z2 proposal on image 10;
        # blocked by per-image cap after class-0 M2 wins.
        c(10, 1, 2, 0.875),
    ]

    history = {
        class_id: ()
        for class_id in range(14)
    }

    decisions = select_refined_classification_candidates(
        candidates,
        history,
        [1] * 14,
    )

    audit = build_b2_selection_batch_audit(
        candidates=candidates,
        decisions=decisions,
        committed_history=history,
    )

    assert audit["n_initial_candidates"] == 8
    assert audit["n_H"] == 4
    assert audit["n_U"] == 4

    assert audit["K_c"]["0"] == 2
    assert audit["K_c"]["1"] == 1
    assert audit["K_c"]["2"] == 1

    assert audit["q_c"]["0"] == 2
    assert audit["q_c"]["1"] == 0
    assert audit["q_c"]["2"] == 0

    assert audit["n_M2_pre_global_cap"] == 2
    assert audit["n_M2_final"] == 2
    assert audit["n_Z2"] == 0

    assert (
        audit[
            "n_active_classification_pseudo_labels"
        ]
        == 6
    )
    assert (
        audit[
            "n_mined_positive_pseudo_labels"
        ]
        == 2
    )

    assert audit["image_cap_hits"] == 1
    assert audit["global_cap_hits"] == 1
    assert audit["class_cap_hits"] == 0

    after = {
        class_id: ()
        for class_id in range(14)
    }
    after[0] = (0.99, 0.98)

    final = finalize_b2_batch_audit(
        staged=audit,
        committed_history_after=after,
        optimizer_update_committed=True,
    )

    assert final["optimizer_update_committed"] is True
    assert final["amp_step_skipped"] is False
    assert final["fifo_size_after"]["0"] == 2
    assert (
        final["fifo_hash_after"]
        != final["fifo_hash_before"]
    )


def test_amp_skip_preserves_fifo_hash():
    history = {
        class_id: ()
        for class_id in range(14)
    }

    audit = build_b2_selection_batch_audit(
        candidates=[],
        decisions=[],
        committed_history=history,
    )

    final = finalize_b2_batch_audit(
        staged=audit,
        committed_history_after=history,
        optimizer_update_committed=False,
    )

    assert final["optimizer_update_committed"] is False
    assert final["amp_step_skipped"] is True
    assert (
        final["fifo_hash_after"]
        == final["fifo_hash_before"]
    )
