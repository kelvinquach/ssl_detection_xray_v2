from types import SimpleNamespace

import torch

from src.detectors.ssl_non_vlm_refinement_soft_teacher import (
    SSLNonVLMRefinementSoftTeacher,
)


def _sampling(pos, neg, assigned):
    return SimpleNamespace(
        pos_priors=torch.zeros((pos, 4)),
        neg_priors=torch.zeros((neg, 4)),
        pos_assigned_gt_inds=torch.tensor(
            assigned,
            dtype=torch.long,
        ),
    )


def _sample(weights, mined):
    return SimpleNamespace(
        gt_instances=SimpleNamespace(
            ssl_ref_cls_weight=torch.tensor(
                weights,
                dtype=torch.float32,
            ),
            ssl_ref_is_mined=torch.tensor(
                mined,
                dtype=torch.bool,
            ),
        )
    )


def test_reference_weights_are_reconstructed_after_lambda():
    weighted = torch.tensor(
        [0.5, 1.0, 0.2],
        dtype=torch.float32,
    )

    audit = (
        SSLNonVLMRefinementSoftTeacher
        ._build_rcnn_reference_weight_audit(
            weighted,
            [
                _sampling(
                    pos=2,
                    neg=1,
                    assigned=[0, 1],
                )
            ],
            [
                _sample(
                    weights=[0.5, 1.0],
                    mined=[True, False],
                )
            ],
        )
    )

    assert torch.allclose(
        audit["reference_label_weights"],
        torch.tensor(
            [1.0, 1.0, 0.2],
            dtype=torch.float32,
        ),
    )

    assert audit["n_sampled_rois"] == 3
    assert audit["n_positive_rois"] == 2
    assert audit["n_negative_rois"] == 1
    assert (
        audit[
            "n_positive_rois_assigned_to_mined"
        ]
        == 1
    )
    assert abs(
        audit["weighted_positive_weight_sum"]
        - 1.5
    ) < 1e-7


def test_no_mined_positive_keeps_reference_equal():
    weighted = torch.tensor(
        [1.0, 1.0, 0.3],
        dtype=torch.float32,
    )

    audit = (
        SSLNonVLMRefinementSoftTeacher
        ._build_rcnn_reference_weight_audit(
            weighted,
            [
                _sampling(
                    pos=2,
                    neg=1,
                    assigned=[0, 1],
                )
            ],
            [
                _sample(
                    weights=[1.0, 1.0],
                    mined=[False, False],
                )
            ],
        )
    )

    assert torch.equal(
        audit["reference_label_weights"],
        weighted,
    )
    assert (
        audit[
            "n_positive_rois_assigned_to_mined"
        ]
        == 0
    )


def test_rcnn_method_uses_locked_reference_normalizer():
    import inspect

    source = inspect.getsource(
        SSLNonVLMRefinementSoftTeacher
        .rcnn_cls_loss_by_pseudo_instances
    )

    assert "* F_ref" in source
    assert "sum(cls_reg_targets[1])" not in source

    assert (
        "classification_loss_before_method_weighting"
        in source
    )

    assert (
        "classification_loss_after_method_weighting"
        in source
    )
