"""B1 SoftTeacher plus locked non-VLM pseudo-label refinement."""

import copy
import json
from typing import Mapping, Optional, Sequence, Tuple

import torch
from mmengine.structures import InstanceData
from mmdet.models.detectors.soft_teacher import SoftTeacher
from mmdet.models.utils import filter_gt_instances, unpack_gt_instances
from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.structures.bbox import bbox2roi, bbox_project
from torch import Tensor

from src.detectors.empty_pseudo_safe_soft_teacher import (
    EmptyPseudoSafeSoftTeacher,
)
from src.utils.ssl_non_vlm_refinement_history import (
    ClassConfidenceHistory,
)
from src.utils.ssl_non_vlm_refinement_selection import (
    RefinementCandidate,
    select_refined_classification_candidates,
)
from src.utils.ssl_non_vlm_refinement_batch_audit import (
    build_b2_selection_batch_audit,
    fifo_hash,
)


@MODELS.register_module()
class SSLNonVLMRefinementSoftTeacher(EmptyPseudoSafeSoftTeacher):
    """Inherit B1 and change only positive RCNN pseudo-label refinement."""

    def __init__(
        self,
        *args,
        labeled_positive_image_support=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        if labeled_positive_image_support is None:
            raise ValueError(
                "SSL_REF_LABELED_POSITIVE_IMAGE_SUPPORT_MISSING"
            )

        labeled_positive_image_support = list(
            labeled_positive_image_support
        )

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

        self._ssl_ref_labeled_positive_image_support = tuple(
            int(value)
            for value in labeled_positive_image_support
        )

        self._non_vlm_refinement_history = ClassConfidenceHistory(
            number_of_classes=14,
            maximum_scores_per_class=256,
        )
        self._non_vlm_refinement_run_id = None
        self._non_vlm_refinement_logical_batch_id = None
        self._non_vlm_refinement_pending_batch_audit = None
        self._non_vlm_refinement_pending_candidate_records = None

    # ------------------------------------------------------------------
    # Runtime identity / history interface
    # ------------------------------------------------------------------

    def set_non_vlm_refinement_run_id(self, run_id: str) -> None:
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("run_id must be a non-empty string")
        self._non_vlm_refinement_run_id = run_id

    def set_non_vlm_refinement_logical_batch_id(
        self,
        logical_batch_id: int,
    ) -> None:
        if (
            isinstance(logical_batch_id, bool)
            or not isinstance(logical_batch_id, int)
            or logical_batch_id < 0
        ):
            raise ValueError(
                "logical_batch_id must be a non-negative integer"
            )
        self._non_vlm_refinement_logical_batch_id = logical_batch_id

    def get_non_vlm_refinement_runtime_identity(self) -> tuple[str, int]:
        if self._non_vlm_refinement_run_id is None:
            raise RuntimeError("SSL_REF_RUN_ID_NOT_SET")

        if self._non_vlm_refinement_logical_batch_id is None:
            raise RuntimeError("SSL_REF_LOGICAL_BATCH_ID_NOT_SET")

        return (
            self._non_vlm_refinement_run_id,
            self._non_vlm_refinement_logical_batch_id,
        )

    def stage_non_vlm_refinement_history(
        self,
        scores_by_class: Mapping[int, Sequence[float]],
    ) -> None:
        self._non_vlm_refinement_history.stage_current_batch(
            scores_by_class
        )

    def commit_non_vlm_refinement_history(self) -> None:
        self._non_vlm_refinement_history.commit_staged_scores()

    def discard_non_vlm_refinement_history(self) -> None:
        self._non_vlm_refinement_history.discard_staged_scores()

    def get_non_vlm_refinement_history_state(self) -> dict:
        return self._non_vlm_refinement_history.committed_state()

    def get_non_vlm_refinement_committed_history(self) -> dict:
        return {
            class_id:
            self._non_vlm_refinement_history.get_committed_scores(
                class_id
            )
            for class_id in range(14)
        }

    def stage_non_vlm_refinement_batch_audit(
        self,
        payload: dict,
    ) -> None:
        if self._non_vlm_refinement_pending_batch_audit is not None:
            raise RuntimeError(
                "SSL_REF_BATCH_AUDIT_ALREADY_STAGED"
            )

        if not isinstance(payload, dict):
            raise TypeError(
                "SSL_REF_BATCH_AUDIT_MUST_BE_DICT"
            )

        self._non_vlm_refinement_pending_batch_audit = dict(
            payload
        )

    def update_non_vlm_refinement_batch_audit(
        self,
        fields: dict,
    ) -> None:
        if self._non_vlm_refinement_pending_batch_audit is None:
            raise RuntimeError(
                "SSL_REF_BATCH_AUDIT_NOT_STAGED"
            )

        if not isinstance(fields, dict):
            raise TypeError(
                "SSL_REF_BATCH_AUDIT_UPDATE_MUST_BE_DICT"
            )

        overlap = (
            set(fields)
            & set(self._non_vlm_refinement_pending_batch_audit)
        )
        if overlap:
            raise RuntimeError(
                "SSL_REF_BATCH_AUDIT_FIELD_OVERWRITE:"
                + ",".join(sorted(overlap))
            )

        self._non_vlm_refinement_pending_batch_audit.update(
            fields
        )

    def pop_non_vlm_refinement_batch_audit(self) -> dict:
        if self._non_vlm_refinement_pending_batch_audit is None:
            raise RuntimeError(
                "SSL_REF_BATCH_AUDIT_NOT_STAGED"
            )

        payload = (
            self._non_vlm_refinement_pending_batch_audit
        )
        self._non_vlm_refinement_pending_batch_audit = None
        return payload

    def stage_non_vlm_refinement_candidate_records(
        self,
        records: list[dict],
    ) -> None:
        """Stage candidate evidence without changing B2 selection."""
        if self._non_vlm_refinement_pending_candidate_records is not None:
            raise RuntimeError(
                "SSL_REF_CANDIDATE_RECORDS_ALREADY_STAGED"
            )

        if not isinstance(records, list):
            raise TypeError(
                "SSL_REF_CANDIDATE_RECORDS_MUST_BE_LIST"
            )

        if not all(isinstance(row, dict) for row in records):
            raise TypeError(
                "SSL_REF_CANDIDATE_RECORD_MUST_BE_DICT"
            )

        self._non_vlm_refinement_pending_candidate_records = [
            dict(row) for row in records
        ]

    def pop_non_vlm_refinement_candidate_records(
        self,
    ) -> list[dict]:
        """Return and clear evidence for one logical batch."""
        records = self._non_vlm_refinement_pending_candidate_records

        if records is None:
            raise RuntimeError(
                "SSL_REF_CANDIDATE_RECORDS_NOT_STAGED"
            )

        self._non_vlm_refinement_pending_candidate_records = None
        return records

    def restore_non_vlm_refinement_history_state(
        self,
        state: dict,
    ) -> None:
        self._non_vlm_refinement_history.restore_committed_state(state)

    # ------------------------------------------------------------------
    # Teacher candidate pool + B2 refinement
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_pseudo_instances(
        self,
        batch_inputs: Tensor,
        batch_data_samples: SampleList,
    ) -> Tuple[SampleList, Optional[dict]]:
        """B1 Teacher inference plus locked SSL+REF candidate refinement."""

        assert self.teacher.with_bbox, "Bbox head must be implemented."

        run_id, logical_batch_id = (
            self.get_non_vlm_refinement_runtime_identity()
        )

        x = self.teacher.extract_feat(batch_inputs)

        if batch_data_samples[0].get("proposals", None) is None:
            rpn_results_list = self.teacher.rpn_head.predict(
                x,
                batch_data_samples,
                rescale=False,
            )
        else:
            rpn_results_list = [
                data_sample.proposals
                for data_sample in batch_data_samples
            ]

        results_list = self.teacher.roi_head.predict(
            x,
            rpn_results_list,
            batch_data_samples,
            rescale=False,
        )

        # Stable native index is attached BEFORE initial score filtering.
        for data_sample, results in zip(
            batch_data_samples,
            results_list,
        ):
            results["native_candidate_index"] = torch.arange(
                len(results),
                device=results.scores.device,
                dtype=torch.long,
            )
            data_sample.gt_instances = results

        # Preserve B1 candidate-pool rule: strict score > 0.50.
        batch_data_samples = filter_gt_instances(
            batch_data_samples,
            score_thr=self.semi_train_cfg.pseudo_label_initial_score_thr,
        )

        reg_uncs_list = self.compute_uncertainty_with_aug(
            x,
            batch_data_samples,
        )

        for data_sample, reg_uncs in zip(
            batch_data_samples,
            reg_uncs_list,
        ):
            data_sample.gt_instances["reg_uncs"] = reg_uncs

        candidates = []
        scores_by_class = {
            class_id: []
            for class_id in range(14)
        }

        for data_sample in batch_data_samples:
            instances = data_sample.gt_instances
            image_id = int(data_sample.img_id)

            for index in range(len(instances)):
                class_id = int(instances.labels[index].item())
                score = float(instances.scores[index].item())
                reg_unc = float(instances.reg_uncs[index].item())
                native_index = int(
                    instances.native_candidate_index[index].item()
                )

                candidates.append(
                    RefinementCandidate(
                        run_id=run_id,
                        logical_batch_id=logical_batch_id,
                        image_id=image_id,
                        native_candidate_index=native_index,
                        class_id=class_id,
                        score=score,
                        reg_unc=reg_unc,
                    )
                )
                scores_by_class[class_id].append(score)

        committed_history = {
            class_id:
            self._non_vlm_refinement_history.get_committed_scores(
                class_id
            )
            for class_id in range(14)
        }

        decisions = select_refined_classification_candidates(
            candidates,
            committed_history,
            self._ssl_ref_labeled_positive_image_support,
        )

        selection_audit = build_b2_selection_batch_audit(
            candidates=candidates,
            decisions=decisions,
            committed_history=committed_history,
        )
        selection_audit.update(
            {
                "run_id": run_id,
                "logical_batch_id": int(
                    logical_batch_id
                ),
            }
        )
        self.stage_non_vlm_refinement_batch_audit(
            selection_audit
        )

        decision_by_id = {
            decision.candidate.stable_id: decision
            for decision in decisions
        }

        # Current batch is staged only after thresholds used committed history.
        self.stage_non_vlm_refinement_history(scores_by_class)

        candidate_records = []
        history_hash_before = fifo_hash(committed_history)

        for data_sample in batch_data_samples:
            instances = data_sample.gt_instances
            image_id = int(data_sample.img_id)
            teacher_bboxes = instances.bboxes.detach().cpu().tolist()

            selected = []
            mined = []
            weights = []
            taus = []

            for index in range(len(instances)):
                stable_id = (
                    run_id,
                    logical_batch_id,
                    image_id,
                    int(
                        instances.native_candidate_index[index].item()
                    ),
                )
                decision = decision_by_id[stable_id]

                selected.append(decision.selected)
                mined.append(decision.is_mined)
                weights.append(
                    decision.classification_weight_multiplier
                )
                taus.append(decision.adaptive_tau)

            device = instances.scores.device

            instances["ssl_ref_cls_selected"] = torch.tensor(
                selected,
                dtype=torch.bool,
                device=device,
            )
            instances["ssl_ref_is_mined"] = torch.tensor(
                mined,
                dtype=torch.bool,
                device=device,
            )
            instances["ssl_ref_cls_weight"] = torch.tensor(
                weights,
                dtype=torch.float32,
                device=device,
            )
            instances["ssl_ref_adaptive_tau"] = torch.tensor(
                taus,
                dtype=torch.float32,
                device=device,
            )

            instances.bboxes = bbox_project(
                instances.bboxes,
                torch.from_numpy(
                    data_sample.homography_matrix
                ).inverse().to(
                    self.data_preprocessor.device
                ),
                data_sample.ori_shape,
            )

            original_bboxes = instances.bboxes.detach().cpu().tolist()

            for index in range(len(instances)):
                native_index = int(
                    instances.native_candidate_index[index].item()
                )
                decision = decision_by_id[
                    (run_id, logical_batch_id, image_id, native_index)
                ]
                candidate = decision.candidate

                candidate_records.append({
                    "run_id": run_id,
                    "logical_batch_id": int(logical_batch_id),
                    "image_id": image_id,
                    "native_candidate_index": native_index,
                    "candidate_id": json.dumps(
                        [run_id, logical_batch_id, image_id, native_index],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    "bbox_teacher_xyxy": teacher_bboxes[index],
                    "bbox_original_xyxy": original_bboxes[index],
                    "class_id": int(candidate.class_id),
                    "teacher_score": float(candidate.score),
                    "reg_unc": float(candidate.reg_unc),
                    "initial_keep": True,
                    "adaptive_tau": float(decision.adaptive_tau),
                    "branch_H_or_U": decision.branch,
                    "K_c": int(decision.class_quota),
                    "q_c": int(decision.actual_class_slots),
                    "b2_selected": bool(decision.selected),
                    "b2_slot_id": decision.slot_id,
                    "selection_source": decision.selection_source,
                    "is_mined": bool(decision.is_mined),
                    "classification_weight_multiplier": (
                        float(decision.classification_weight_multiplier)
                        if decision.selected else None
                    ),
                    "image_cap_state": decision.image_cap_state,
                    "global_cap_state": decision.global_cap_state,
                    "fifo_hash_before": history_hash_before,
                })


        self.stage_non_vlm_refinement_candidate_records(
            candidate_records
        )

        batch_info = {
            "feat": x,
            "img_shape": [],
            "homography_matrix": [],
            "metainfo": [],
        }

        for data_sample in batch_data_samples:
            batch_info["img_shape"].append(
                data_sample.img_shape
            )
            batch_info["homography_matrix"].append(
                torch.from_numpy(
                    data_sample.homography_matrix
                ).to(self.data_preprocessor.device)
            )
            batch_info["metainfo"].append(
                data_sample.metainfo
            )

        return batch_data_samples, batch_info

    # ------------------------------------------------------------------
    # Correct B2 evidence counts while preserving B1 empty-pseudo safety
    # ------------------------------------------------------------------

    def loss_by_pseudo_instances(
        self,
        batch_inputs: Tensor,
        batch_data_samples: SampleList,
        batch_info: Optional[dict] = None,
    ) -> dict:
        total_pseudo = sum(
            len(data_sample.gt_instances)
            for data_sample in batch_data_samples
        )

        classification_pseudo = 0
        regression_pseudo = 0

        for data_sample in batch_data_samples:
            instances = data_sample.gt_instances

            required = (
                "reg_uncs",
                "ssl_ref_cls_selected",
            )
            if any(field not in instances for field in required):
                raise RuntimeError(
                    "SSL_REF_PSEUDO_EVIDENCE_FIELDS_MISSING"
                )

            classification_pseudo += int(
                instances.ssl_ref_cls_selected.sum().item()
            )

            regression_pseudo += int(
                (
                    instances.reg_uncs
                    < self.semi_train_cfg.reg_pseudo_thr
                ).sum().item()
            )

        if (
            classification_pseudo > total_pseudo
            or regression_pseudo > total_pseudo
        ):
            raise RuntimeError(
                "SSL_REF_PSEUDO_COUNT_EXCEEDS_BASE_SET"
            )

        self._official_last_pseudo_counts = {
            "pseudo_count": int(total_pseudo),
            "classification_pseudo_count": int(
                classification_pseudo
            ),
            "regression_pseudo_count": int(
                regression_pseudo
            ),
        }

        if total_pseudo == 0:
            zero = next(
                parameter
                for parameter in self.student.parameters()
                if parameter.requires_grad
            ).sum() * 0.0

            self.update_non_vlm_refinement_batch_audit(
                {
                    "n_sampled_rois": 0,
                    "n_positive_rois": 0,
                    "n_negative_rois": 0,
                    "n_positive_rois_assigned_to_mined": 0,
                    "reference_weight_sum": 0.0,
                    "weighted_positive_weight_sum": 0.0,
                    "F_ref": 0.0,
                    "classification_loss_before_method_weighting": 0.0,
                    "classification_loss_after_method_weighting": 0.0,
                }
            )

            return {
                "unsup_loss_rpn_cls": [
                    zero for _ in range(5)
                ],
                "unsup_loss_rpn_bbox": [
                    zero for _ in range(5)
                ],
                "unsup_loss_cls": zero,
                "unsup_loss_bbox": zero,
            }

        # Use original SoftTeacher loss orchestration.
        # Our overridden RCNN classification method is dispatched below.
        return SoftTeacher.loss_by_pseudo_instances(
            self,
            batch_inputs,
            batch_data_samples,
            batch_info,
        )

    # ------------------------------------------------------------------
    # Positive RCNN classification only
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_positive_classification_weights(
        label_weights,
        sampling_results,
        cls_data_samples,
    ) -> None:
        """Map pseudo-GT weight to positive sampled RoIs only."""

        offset = 0

        for sampling_result, data_sample in zip(
            sampling_results,
            cls_data_samples,
        ):
            num_pos = int(
                sampling_result.pos_priors.shape[0]
            )
            num_neg = int(
                sampling_result.neg_priors.shape[0]
            )

            if num_pos:
                assigned = (
                    sampling_result
                    .pos_assigned_gt_inds
                    .long()
                )

                positive_weights = (
                    data_sample.gt_instances
                    .ssl_ref_cls_weight[assigned]
                    .to(label_weights.device)
                )

                label_weights[
                    offset:offset + num_pos
                ] *= positive_weights

            offset += num_pos + num_neg

        if offset != len(label_weights):
            raise RuntimeError(
                "SSL_REF_RCNN_TARGET_LENGTH_MISMATCH"
            )

    @staticmethod
    def _build_rcnn_reference_weight_audit(
        weighted_label_weights,
        sampling_results,
        cls_data_samples,
    ):
        """Recover a_j^(0) after B1 background weighting.

        weighted_label_weights contains:
        - B1 negative/background weights;
        - B2 lambda multiplier for mined positive RoIs.

        Only the B2 positive multiplier is undone here.
        """
        reference_label_weights = (
            weighted_label_weights.clone()
        )

        offset = 0
        n_positive = 0
        n_negative = 0
        n_positive_assigned_to_mined = 0
        weighted_positive_weight_sum = 0.0

        for sampling_result, data_sample in zip(
            sampling_results,
            cls_data_samples,
        ):
            num_pos = int(
                sampling_result.pos_priors.shape[0]
            )
            num_neg = int(
                sampling_result.neg_priors.shape[0]
            )

            n_positive += num_pos
            n_negative += num_neg

            if num_pos:
                assigned = (
                    sampling_result
                    .pos_assigned_gt_inds
                    .long()
                )

                multipliers = (
                    data_sample.gt_instances
                    .ssl_ref_cls_weight[assigned]
                    .to(reference_label_weights.device)
                )

                mined = (
                    data_sample.gt_instances
                    .ssl_ref_is_mined[assigned]
                    .to(reference_label_weights.device)
                )

                if torch.any(multipliers <= 0):
                    raise RuntimeError(
                        "SSL_REF_SELECTED_POSITIVE_HAS_NONPOSITIVE_WEIGHT"
                    )

                pos_slice = slice(
                    offset,
                    offset + num_pos,
                )

                weighted_positive_weight_sum += float(
                    weighted_label_weights[
                        pos_slice
                    ].detach().sum().item()
                )

                reference_label_weights[
                    pos_slice
                ] = (
                    weighted_label_weights[pos_slice]
                    / multipliers
                )

                n_positive_assigned_to_mined += int(
                    mined.sum().item()
                )

            offset += num_pos + num_neg

        if offset != len(weighted_label_weights):
            raise RuntimeError(
                "SSL_REF_RCNN_AUDIT_TARGET_LENGTH_MISMATCH"
            )

        return {
            "reference_label_weights":
                reference_label_weights,
            "n_sampled_rois": int(offset),
            "n_positive_rois": int(n_positive),
            "n_negative_rois": int(n_negative),
            "n_positive_rois_assigned_to_mined":
                int(n_positive_assigned_to_mined),
            "weighted_positive_weight_sum":
                float(weighted_positive_weight_sum),
        }

    def rcnn_cls_loss_by_pseudo_instances(
        self,
        x: Tuple[Tensor],
        unsup_rpn_results_list,
        batch_data_samples: SampleList,
        batch_info: dict,
    ) -> dict:
        """B1 RCNN classification with B2 positive pseudo-label weights."""

        rpn_results_list = copy.deepcopy(
            unsup_rpn_results_list
        )
        cls_data_samples = copy.deepcopy(
            batch_data_samples
        )

        # B2 replaces B1's fixed score>.90 positive pseudo-GT filter.
        for data_sample in cls_data_samples:
            instances = data_sample.gt_instances

            if "ssl_ref_cls_selected" not in instances:
                raise RuntimeError(
                    "SSL_REF_SELECTION_FIELD_MISSING"
                )

            data_sample.gt_instances = instances[
                instances.ssl_ref_cls_selected
            ]

        outputs = unpack_gt_instances(
            cls_data_samples
        )
        (
            batch_gt_instances,
            batch_gt_instances_ignore,
            _,
        ) = outputs

        num_imgs = len(cls_data_samples)
        sampling_results = []

        for i in range(num_imgs):
            rpn_results = rpn_results_list[i]
            rpn_results.priors = rpn_results.pop(
                "bboxes"
            )

            assign_result = (
                self.student.roi_head
                .bbox_assigner.assign(
                    rpn_results,
                    batch_gt_instances[i],
                    batch_gt_instances_ignore[i],
                )
            )

            sampling_result = (
                self.student.roi_head
                .bbox_sampler.sample(
                    assign_result,
                    rpn_results,
                    batch_gt_instances[i],
                    feats=[
                        lvl_feat[i][None]
                        for lvl_feat in x
                    ],
                )
            )
            sampling_results.append(
                sampling_result
            )

        selected_bboxes = [
            result.priors
            for result in sampling_results
        ]
        rois = bbox2roi(selected_bboxes)

        bbox_results = (
            self.student.roi_head._bbox_forward(
                x,
                rois,
            )
        )

        cls_reg_targets = list(
            self.student.roi_head.bbox_head.get_targets(
                sampling_results,
                self.student.train_cfg.rcnn,
            )
        )

        # B2 change: only positive classification supervision weight.
        self._apply_positive_classification_weights(
            cls_reg_targets[1],
            sampling_results,
            cls_data_samples,
        )

        # Preserve B1 negative/background classification weighting exactly.
        selected_results_list = []

        for (
            bboxes,
            data_sample,
            teacher_matrix,
            teacher_img_shape,
        ) in zip(
            selected_bboxes,
            batch_data_samples,
            batch_info["homography_matrix"],
            batch_info["img_shape"],
        ):
            student_matrix = torch.tensor(
                data_sample.homography_matrix,
                device=teacher_matrix.device,
            )

            homography_matrix = (
                teacher_matrix
                @ student_matrix.inverse()
            )

            projected_bboxes = bbox_project(
                bboxes,
                homography_matrix,
                teacher_img_shape,
            )

            selected_results_list.append(
                InstanceData(
                    bboxes=projected_bboxes
                )
            )

        with torch.no_grad():
            results_list = (
                self.teacher.roi_head.predict_bbox(
                    batch_info["feat"],
                    batch_info["metainfo"],
                    selected_results_list,
                    rcnn_test_cfg=None,
                    rescale=False,
                )
            )

            bg_score = torch.cat([
                result.scores[:, -1]
                for result in results_list
            ])

            neg_inds = (
                cls_reg_targets[0]
                == self.student.roi_head
                .bbox_head.num_classes
            )

            cls_reg_targets[1][neg_inds] = (
                bg_score[neg_inds].detach()
            )

        # Locked L2-B reference state.
        # At this point:
        # - negative weights already contain B1 background weighting;
        # - mined positive weights already contain lambda.
        rcnn_weight_audit = (
            self._build_rcnn_reference_weight_audit(
                cls_reg_targets[1],
                sampling_results,
                cls_data_samples,
            )
        )

        reference_label_weights = (
            rcnn_weight_audit[
                "reference_label_weights"
            ]
        )

        reference_weight_sum = float(
            reference_label_weights
            .detach()
            .sum()
            .item()
        )

        n_sampled_rois = int(
            rcnn_weight_audit[
                "n_sampled_rois"
            ]
        )

        F_ref = (
            float(n_sampled_rois)
            / max(reference_weight_sum, 1.0)
        )

        reference_targets = list(
            cls_reg_targets
        )
        reference_targets[1] = (
            reference_label_weights
        )

        # Audit-only reference loss.
        # Same logits, RoIs and targets; only B2 lambda is removed.
        with torch.no_grad():
            reference_losses = (
                self.student.roi_head
                .bbox_head.loss(
                    bbox_results["cls_score"],
                    bbox_results["bbox_pred"],
                    rois,
                    *reference_targets,
                )
            )

        reference_loss_cls = (
            reference_losses["loss_cls"]
            * F_ref
        )

        losses = (
            self.student.roi_head.bbox_head.loss(
                bbox_results["cls_score"],
                bbox_results["bbox_pred"],
                rois,
                *cls_reg_targets,
            )
        )

        losses["loss_cls"] = (
            losses["loss_cls"]
            * F_ref
        )

        actual_loss_cls = (
            losses["loss_cls"]
        )

        if (
            not torch.is_tensor(actual_loss_cls)
            or actual_loss_cls.numel() != 1
        ):
            raise RuntimeError(
                "SSL_REF_LOSS_CLS_NOT_SCALAR"
            )

        if (
            not torch.is_tensor(reference_loss_cls)
            or reference_loss_cls.numel() != 1
        ):
            raise RuntimeError(
                "SSL_REF_REFERENCE_LOSS_CLS_NOT_SCALAR"
            )

        self.update_non_vlm_refinement_batch_audit(
            {
                "n_sampled_rois": int(
                    rcnn_weight_audit[
                        "n_sampled_rois"
                    ]
                ),
                "n_positive_rois": int(
                    rcnn_weight_audit[
                        "n_positive_rois"
                    ]
                ),
                "n_negative_rois": int(
                    rcnn_weight_audit[
                        "n_negative_rois"
                    ]
                ),
                "n_positive_rois_assigned_to_mined": int(
                    rcnn_weight_audit[
                        "n_positive_rois_assigned_to_mined"
                    ]
                ),
                "reference_weight_sum": float(
                    reference_weight_sum
                ),
                "weighted_positive_weight_sum": float(
                    rcnn_weight_audit[
                        "weighted_positive_weight_sum"
                    ]
                ),
                "F_ref": float(
                    F_ref
                ),
                "classification_loss_before_method_weighting": float(
                    reference_loss_cls
                    .detach()
                    .item()
                ),
                "classification_loss_after_method_weighting": float(
                    actual_loss_cls
                    .detach()
                    .item()
                ),
            }
        )

        return losses


__all__ = ["SSLNonVLMRefinementSoftTeacher"]
