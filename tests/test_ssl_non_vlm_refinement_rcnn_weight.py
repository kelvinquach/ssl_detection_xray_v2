import unittest
from types import SimpleNamespace

import torch
from mmengine.structures import InstanceData

from src.detectors.ssl_non_vlm_refinement_soft_teacher import (
    SSLNonVLMRefinementSoftTeacher,
)


class TestSSLNonVLMRefinementRCNNWeight(unittest.TestCase):

    def test_only_positive_weights_are_scaled(self):
        label_weights = torch.ones(4)

        sampling = SimpleNamespace(
            pos_priors=torch.zeros((2, 4)),
            neg_priors=torch.zeros((2, 4)),
            pos_assigned_gt_inds=torch.tensor(
                [1, 0]
            ),
        )

        sample = SimpleNamespace(
            gt_instances=InstanceData(
                ssl_ref_cls_weight=torch.tensor(
                    [1.0, 0.5]
                )
            )
        )

        SSLNonVLMRefinementSoftTeacher\
            ._apply_positive_classification_weights(
                label_weights,
                [sampling],
                [sample],
            )

        self.assertTrue(
            torch.equal(
                label_weights,
                torch.tensor(
                    [0.5, 1.0, 1.0, 1.0]
                ),
            )
        )


if __name__ == "__main__":
    unittest.main()
