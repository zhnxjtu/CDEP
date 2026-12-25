import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

from ...utils.spconv_utils import spconv
from ...ops.pointnet2.pointnet2_stack import pointnet2_modules as pointnet2_stack_modules
from ...ops.pointnet2.pointnet2_stack import pointnet2_utils as pointnet2_stack_utils
from ...utils import common_utils, loss_utils
from ..model_utils import model_nms_utils
from ..model_utils.model_nms_utils import class_agnostic_nms, class_agnostic_nms_minor
from .target_assigned_teacher.proposal_taget_layer_teacher import ProposalTargetLayer
from ..model_utils import centernet_utils

from scipy.optimize import linear_sum_assignment
from pcdet.ops.iou3d_nms import iou3d_nms_cuda, iou3d_nms_utils

class KDPointTrans_former2anchor_multi(nn.Module):
    def __init__(self, model_cfg, voxel_size, point_cloud_range, num_bev_features=None,
                 num_rawpoint_features=None, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range
        
    def height_overlaps(self, boxes1, boxes2):
        """
        Calculate height overlaps of two boxes.
        """
        boxes1_top_height = (boxes1[:, 2] + boxes1[:, 5]).view(-1, 1)
        boxes1_bottom_height = boxes1[:, 2].view(-1, 1)
        boxes2_top_height = (boxes2[:, 2] + boxes2[:, 5]).view(1, -1)
        boxes2_bottom_height = boxes2[:, 2].view(1, -1)

        heighest_of_bottom = torch.max(boxes1_bottom_height, boxes2_bottom_height)
        lowest_of_top = torch.min(boxes1_top_height, boxes2_top_height)
        overlaps_h = torch.clamp(lowest_of_top - heighest_of_bottom, min=0)
        return overlaps_h

    def overlaps(self, boxes1, boxes2):
        """
        Calculate 3D overlaps of two boxes.
        """
        rows = len(boxes1)
        cols = len(boxes2)
        if rows * cols == 0:
            return boxes1.new(rows, cols)

        # height overlap
        overlaps_h = self.height_overlaps(boxes1, boxes2)
        boxes1_bev = boxes1[:, :7]
        boxes2_bev = boxes2[:, :7]

        # bev overlap
        overlaps_bev = boxes1_bev.new_zeros(
            (boxes1_bev.shape[0], boxes2_bev.shape[0])
        ).cuda()  # (N, M)
        iou3d_nms_cuda.boxes_overlap_bev_gpu(
            boxes1_bev.contiguous().cuda(), boxes2_bev.contiguous().cuda(), overlaps_bev
        )

        # 3d overlaps
        overlaps_3d = overlaps_bev.to(boxes1.device) * overlaps_h

        volume1 = (boxes1[:, 3] * boxes1[:, 4] * boxes1[:, 5]).view(-1, 1)
        volume2 = (boxes2[:, 3] * boxes2[:, 4] * boxes2[:, 5]).view(1, -1)

        iou3d = overlaps_3d / torch.clamp(volume1 + volume2 - overlaps_3d, min=1e-8)

        return iou3d

    
    def assign_use_gt(self, bboxes, tea_bboxes, cur_stu_label, cur_tea_label, cur_stu_score, cur_tea_score, point_cloud_range, gt_boxes, stu2tea_iou_threshold=0.0, tea2gt_threshold=0.5):

        tea_bboxes_ori = copy.deepcopy(tea_bboxes)

        num_gts, num_bboxes = tea_bboxes.size(0), bboxes.size(0)
        # 1. assign -1 by default
        assigned_gt_inds = bboxes.new_full((num_bboxes,), -1, dtype=torch.long)
        # assigned_labels = bboxes.new_full((num_bboxes,), -1, dtype=torch.long)
        if num_gts == 0 or num_bboxes == 0:
            # No ground truth or boxes, return empty assignment
            if num_gts == 0:
                # No ground truth, assign all to background
                assigned_gt_inds[:] = 0
            max_overlaps = torch.zeros_like(assigned_gt_inds)
            return assigned_gt_inds, max_overlaps

        # 2+add. select the teacher knowledge
        gt_boxes_cur = gt_boxes[..., :-1]
        gt_boxes_label = gt_boxes[..., -1]
        # select the valid GT
        valid_idx = []
        for i_gt in range(len(gt_boxes_cur)):
            if gt_boxes_cur[i_gt][3] > 0 and gt_boxes_cur[i_gt][4] > 0:
                valid_idx.append(i_gt)
        gt_boxes_cur, gt_boxes_label = gt_boxes_cur[valid_idx], gt_boxes_label[valid_idx]
        gt_boxes_label = gt_boxes_label - 1

        iou_tea2gt = self.overlaps(tea_bboxes, gt_boxes_cur)
        iou_tea2gt_value, iou_tea2gt_inds = iou_tea2gt.max(0)
        gt_label_tea2gt = cur_tea_label[iou_tea2gt_inds].int()
        mask1 = (gt_label_tea2gt == gt_boxes_label) * (iou_tea2gt_value > tea2gt_threshold)

        iou_stu2gt = self.overlaps(bboxes, gt_boxes_cur)
        iou_stu2gt_value, iou_stu2gt_inds = iou_stu2gt.max(0)
        gt_label_stu2gt = cur_stu_label[iou_stu2gt_inds].int()
        if (gt_label_stu2gt == gt_boxes_label).sum() != 0:
            mask2 = (gt_label_stu2gt == gt_boxes_label) * (iou_stu2gt_value > 0.0)
        else:
            mask2 = (iou_stu2gt_value > 0.0)

        iou_gt2stu_value, _ = iou_stu2gt.max(1)
        mask2 = mask2*(iou_gt2stu_value[iou_stu2gt_inds] == iou_stu2gt_value)

        mask_match = mask1 * mask2

        matched_row_inds = iou_stu2gt_inds[mask_match.bool()]
        matched_col_inds = iou_tea2gt_inds[mask_match.bool()]

        if matched_row_inds.numel() == 0 or matched_row_inds.numel() == 0:
            assigned_gt_inds[:] = 0
            max_overlaps = []
            select_gt = []
            return assigned_gt_inds, max_overlaps, select_gt

        # 4. assign backgrounds and foregrounds
        # assign all indices to backgrounds first
        assigned_gt_inds[:] = 0
        # assign foregrounds based on matching results
        assigned_gt_inds[matched_row_inds] = matched_col_inds + 1

        iou_stu2tea = self.overlaps(bboxes, tea_bboxes)
        max_overlaps = torch.zeros_like(iou_stu2tea.max(1).values)
        max_overlaps[matched_row_inds] = iou_stu2tea[matched_row_inds, matched_col_inds]

        return assigned_gt_inds, max_overlaps, gt_boxes_cur[mask_match.bool()] 


    def encode_bbox(self, bboxes, code_size):
        self.feature_map_stride = self.model_cfg.DECODE_FORMER.FEATURE_MAP_STRIDE
        targets = torch.zeros([bboxes.shape[0], code_size]).to(bboxes.device)
        targets[:, 0] = torch.clamp(((bboxes[:, 0] - self.point_cloud_range[0]) / (self.feature_map_stride * self.voxel_size[0])), min=0 , max=self.feature_map_size[0] - 0.5)
        targets[:, 1] = torch.clamp(((bboxes[:, 1] - self.point_cloud_range[1]) / (self.feature_map_stride * self.voxel_size[1])), min=0 , max=self.feature_map_size[1] - 0.5)
        targets[:, 2] = bboxes[:, 2]
        targets[:, 3:6] = bboxes[:, 3:6].log()
        targets[:, 6] = torch.sin(bboxes[:, 6])
        targets[:, 7] = torch.cos(bboxes[:, 6])
        if code_size == 10:
            targets[:, 8:10] = bboxes[:, 7:]

        return targets

    def forward(self, batch_dict):
        self.feature_map_size = batch_dict['spatial_features_2d'].size()[2:][::-1]
        stu_cls_pred = batch_dict['batch_cls_preds']
        stu_box_pred = batch_dict['batch_box_preds']
        stu_label_mapping = batch_dict['multihead_label_mapping']
        batch_size = batch_dict['batch_size']

        with torch.no_grad():
            tea_preds_decode = batch_dict['final_box_dicts_tea']

        stu_encode_box = []
        tea_encode_box = []
        stu_kd_score = []
        tea_kd_score = []
        matched_gt_list = []
        for index in range(batch_size):
            # generate stu predictions
            box_preds = stu_box_pred[index]
            src_box_preds = box_preds

            cls_preds = [x[index] for x in stu_cls_pred]
            src_cls_preds = cls_preds
            if not batch_dict['cls_preds_normalized']:
                cls_preds = [torch.sigmoid(x) for x in cls_preds]

            cur_start_idx = 0
            pred_scores, pred_scores_raw, pred_labels, pred_boxes = [], [], [], []
            for cur_cls_preds, cur_cls_preds_raw, cur_label_mapping in zip(cls_preds, src_cls_preds, stu_label_mapping):
                assert cur_cls_preds.shape[1] == len(cur_label_mapping)
                cur_box_preds = box_preds[cur_start_idx: cur_start_idx + cur_cls_preds.shape[0]]
                cur_pred_scores, cur_pred_scores_raw, cur_pred_labels, cur_pred_boxes = model_nms_utils.multi_classes_nms_for_kd(
                    cls_scores=cur_cls_preds, cls_scores_raw=cur_cls_preds_raw, box_preds=cur_box_preds,
                    nms_config=self.model_cfg.POST_PROCESSING.NMS_CONFIG,
                    score_thresh=self.model_cfg.POST_PROCESSING.SCORE_THRESH
                )
                cur_pred_labels = cur_label_mapping[cur_pred_labels]
                pred_scores.append(cur_pred_scores)
                pred_scores_raw.append(cur_pred_scores_raw)
                pred_labels.append(cur_pred_labels)
                pred_boxes.append(cur_pred_boxes)
                cur_start_idx += cur_cls_preds.shape[0]

            cur_stu_score = torch.cat(pred_scores, dim=0)
            cur_stu_score_raw = torch.cat(pred_scores_raw, dim=0)
            cur_stu_label = torch.cat(pred_labels, dim=0) - 1
            cur_stu_box = torch.cat(pred_boxes, dim=0)

            if cur_stu_box.shape[0] > 0:
                cur_tea_box = tea_preds_decode[index]['pred_boxes']
                cur_tea_label = tea_preds_decode[index]['pred_labels'] - 1
                cur_tea_score = tea_preds_decode[index]['pred_scores']
                cur_tea_score_raw = tea_preds_decode[index]['cls_raw_scores']
                assert cur_tea_score_raw.shape == cur_tea_score.shape

                cur_gt = copy.deepcopy(batch_dict['gt_boxes_unchanged'][index])
                assigned_gt_inds, ious, matched_gt = self.assign_use_gt(cur_stu_box, cur_tea_box, cur_stu_label, cur_tea_label,
                                                        cur_stu_score, cur_tea_score, self.point_cloud_range, cur_gt,
                                                        stu2tea_iou_threshold=self.model_cfg.ALIGN.STU_TO_TEA_THRE,
                                                        tea2gt_threshold=self.model_cfg.ALIGN.TEA_TO_GT_THRE)

                pos_inds = torch.nonzero(assigned_gt_inds > 0, as_tuple=False).squeeze(-1).unique()
                neg_inds = torch.nonzero(assigned_gt_inds == 0, as_tuple=False).squeeze(-1).unique()
                pos_assigned_gt_inds = assigned_gt_inds[pos_inds] - 1

                if pos_inds.numel() != 0:
                    if cur_tea_box.numel() == 0:
                        assert pos_inds.numel() == 0
                        pos_tea_bboxes = torch.empty_like(cur_tea_box).view(-1, 9)
                    else:
                        pos_tea_bboxes = cur_tea_box[pos_assigned_gt_inds.long(), :]
                        pos_tea_scores = cur_tea_score_raw[pos_assigned_gt_inds.long()]
           
                    cur_stu_box_selected = cur_stu_box[pos_inds.long(), :]
                    cur_stu_score_selected = cur_stu_score_raw[pos_inds.long()]

                    tea_pos_bbox = self.encode_bbox(pos_tea_bboxes, self.model_cfg.CODE_SIZE)
                    tea_encode_box.append(tea_pos_bbox)
                    tea_kd_score.append(pos_tea_scores)

                    stu_pos_bbox = self.encode_bbox(cur_stu_box_selected, self.model_cfg.CODE_SIZE)
                    stu_encode_box.append(stu_pos_bbox)
                    stu_kd_score.append(cur_stu_score_selected)

                    matched_gt_list.append(self.encode_bbox(matched_gt, self.model_cfg.CODE_SIZE))
            else:
                continue

        if len(tea_encode_box) != 0 and len(stu_encode_box) != 0:
            tea_encode_box = torch.cat(tea_encode_box, dim=0)
            stu_encode_box = torch.cat(stu_encode_box, dim=0)
            tea_kd_score = torch.cat(tea_kd_score, dim=0)
            stu_kd_score = torch.cat(stu_kd_score, dim=0)
            matched_gt_list = torch.cat(matched_gt_list, dim=0)
        else:
            print('****** No alignment in current batch, please retry. ******')
            assert False

        batch_dict['box_selected_tea'] = tea_encode_box
        batch_dict['box_selected_stu'] = stu_encode_box
        batch_dict['score_selected_tea'] = tea_kd_score
        batch_dict['score_selected_stu'] = stu_kd_score

        batch_dict['matched_gt'] = matched_gt_list

        return batch_dict
