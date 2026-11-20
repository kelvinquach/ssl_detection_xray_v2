"""Extract B2 Teacher candidates without changing training history.

Inputs must be model-preprocessed validation batches.
This module does not select candidates or access validation ground truth.
"""

import copy

import torch

from mmdet.models.utils import filter_gt_instances
from mmdet.structures.bbox import bbox_project


@torch.no_grad()
def extract_b2_teacher_candidates(
    *,
    model,
    batch_inputs,
    batch_data_samples,
):
    """Return detector-native candidates with SoftTeacher regression uncertainty."""

    if not batch_data_samples:
        raise ValueError("B2_OFFLINE_EMPTY_BATCH")

    teacher = model.teacher

    if teacher.training:
        raise RuntimeError("B2_OFFLINE_TEACHER_MUST_BE_IN_EVAL_MODE")

    if float(model.semi_train_cfg.pseudo_label_initial_score_thr) != 0.50:
        raise RuntimeError("B2_OFFLINE_INITIAL_THRESHOLD_MUST_BE_0_50")

    # Do not modify the caller's data samples or model FIFO.
    samples = copy.deepcopy(batch_data_samples)

    features = teacher.extract_feat(batch_inputs)

    if samples[0].get("proposals", None) is None:
        proposals = teacher.rpn_head.predict(
            features,
            samples,
            rescale=False,
        )
    else:
        proposals = [
            sample.proposals
            for sample in samples
        ]

    predictions = teacher.roi_head.predict(
        features,
        proposals,
        samples,
        rescale=False,
    )

    if len(predictions) != len(samples):
        raise RuntimeError("B2_OFFLINE_PREDICTION_BATCH_MISMATCH")

    image_metadata = {}

    for sample, prediction in zip(samples, predictions):
        image_id = int(sample.img_id)

        if image_id in image_metadata:
            raise RuntimeError(
                "B2_OFFLINE_DUPLICATE_IMAGE_ID"
            )

        original_shape = sample.get("ori_shape", None)
        if original_shape is None or len(original_shape) < 2:
            raise RuntimeError(
                "B2_OFFLINE_MISSING_ORIGINAL_SHAPE"
            )

        native_count = len(prediction)
        if native_count > 100:
            raise RuntimeError(
                "B2_OFFLINE_NATIVE_PREDICTION_LIMIT_EXCEEDED"
            )

        image_metadata[image_id] = {
            "img_id": image_id,
            "ori_shape": tuple(
                int(value)
                for value in original_shape[:2]
            ),
            "detector_native_count": native_count,
        }

        prediction["native_candidate_index"] = torch.arange(
            len(prediction),
            dtype=torch.long,
            device=prediction.scores.device,
        )
        sample.gt_instances = prediction

    samples = filter_gt_instances(
        samples,
        score_thr=0.50,
    )

    previous_roi_test_cfg = teacher.roi_head.test_cfg

    try:
        uncertainty_list = model.compute_uncertainty_with_aug(
            features,
            samples,
        )
    finally:
        teacher.roi_head.test_cfg = previous_roi_test_cfg

    if len(uncertainty_list) != len(samples):
        raise RuntimeError("B2_OFFLINE_UNCERTAINTY_BATCH_MISMATCH")

    output = []

    for sample, uncertainty in zip(samples, uncertainty_list):
        instances = sample.gt_instances

        if len(instances) != len(uncertainty):
            raise RuntimeError("B2_OFFLINE_UNCERTAINTY_COUNT_MISMATCH")

        image_id = int(sample.img_id)

        # Match the coordinate projection used by B2 training.
        homography = sample.get("homography_matrix", None)
        original_shape = sample.get("ori_shape", None)

        if original_shape is None:
            raise RuntimeError(
                "B2_OFFLINE_MISSING_ORIGINAL_SHAPE"
            )

        if homography is None:
            # The locked validation pipeline uses Resize + Pad,
            # without geometric flipping or cropping.
            if sample.get("flip", False) is not False:
                raise RuntimeError(
                    "B2_OFFLINE_FLIPPED_IMAGE_WITHOUT_HOMOGRAPHY"
                )

            scale_factor = sample.get("scale_factor", None)

            if scale_factor is None:
                raise RuntimeError(
                    "B2_OFFLINE_MISSING_SCALE_FACTOR"
                )

            scale = torch.as_tensor(
                scale_factor,
                dtype=instances.bboxes.dtype,
                device=instances.bboxes.device,
            ).flatten()

            if scale.numel() != 2:
                raise RuntimeError(
                    "B2_OFFLINE_INVALID_SCALE_FACTOR_SHAPE"
                )

            if (
                not torch.isfinite(scale).all()
                or not (scale > 0).all()
            ):
                raise RuntimeError(
                    "B2_OFFLINE_INVALID_SCALE_FACTOR_VALUES"
                )

            homography = torch.eye(
                3,
                dtype=instances.bboxes.dtype,
                device=instances.bboxes.device,
            )
            homography[0, 0] = scale[0]
            homography[1, 1] = scale[1]

        else:
            homography = torch.as_tensor(
                homography,
                dtype=instances.bboxes.dtype,
                device=instances.bboxes.device,
            )

        if homography.shape != (3, 3):
            raise RuntimeError(
                "B2_OFFLINE_INVALID_HOMOGRAPHY_SHAPE"
            )

        if not torch.isfinite(homography).all():
            raise RuntimeError(
                "B2_OFFLINE_NONFINITE_HOMOGRAPHY"
            )

        if torch.linalg.det(homography).abs() < 1e-12:
            raise RuntimeError(
                "B2_OFFLINE_SINGULAR_HOMOGRAPHY"
            )

        original_bboxes = bbox_project(
            instances.bboxes,
            torch.linalg.inv(homography),
            original_shape,
        )

        if original_bboxes.shape != instances.bboxes.shape:
            raise RuntimeError(
                "B2_OFFLINE_PROJECTED_BBOX_SHAPE_MISMATCH"
            )

        if not torch.isfinite(original_bboxes).all():
            raise RuntimeError(
                "B2_OFFLINE_NONFINITE_PROJECTED_BBOX"
            )

        records = []

        for index in range(len(instances)):
            score = float(instances.scores[index].item())
            reg_unc = float(uncertainty[index].item())

            if not score > 0.50:
                raise RuntimeError("B2_OFFLINE_INVALID_FILTER_RESULT")

            records.append({
                "image_id": image_id,
                "native_candidate_index": int(
                    instances.native_candidate_index[index].item()
                ),
                "class_id": int(instances.labels[index].item()),
                "teacher_score": score,
                "reg_unc": reg_unc,
                "bbox_teacher_xyxy": [
                    float(value)
                    for value in instances.bboxes[index].detach().cpu().tolist()
                ],
                "bbox_original_xyxy": [
                    float(value)
                    for value in original_bboxes[index].detach().cpu().tolist()
                ],
            })

        output.append({
            "image_id": image_id,
            **image_metadata[image_id],
            "candidates": records,
        })

    return output
