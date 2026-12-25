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
from ..model_utils.model_nms_utils import class_agnostic_nms, class_agnostic_nms_minor
from .target_assigned_teacher.proposal_taget_layer_teacher import ProposalTargetLayer
from ..model_utils import centernet_utils

from scipy.optimize import linear_sum_assignment
from pcdet.ops.iou3d_nms import iou3d_nms_cuda, iou3d_nms_utils

class KDPointTrans_former2cp(nn.Module):
    def __init__(self, model_cfg, voxel_size, point_cloud_range, num_bev_features=None,
                 num_rawpoint_features=None, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range

    def _gather_feat(self, feat, ind, mask=None):
        dim = feat.size(2)
        ind = ind.unsqueeze(2).expand(ind.size(0), ind.size(1), dim)
        feat = feat.gather(1, ind)
        if mask is not None:
            mask = mask.unsqueeze(2).expand_as(feat)
            feat = feat[mask]
            feat = feat.view(-1, dim)
        return feat

    def _transpose_and_gather_feat(self, feat, ind):
        feat = feat.permute(0, 2, 3, 1).contiguous()
        feat = feat.view(feat.size(0), -1, feat.size(3))
        feat = self._gather_feat(feat, ind)
        return feat

    def _topk(self, scores, K=40):
        batch, num_class, height, width = scores.size()

        topk_scores, topk_inds = torch.topk(scores.flatten(2, 3), K)
        topk_inds = topk_inds % (height * width)
        topk_ys = (topk_inds // width).float()
        topk_xs = (topk_inds % width).int().float()

        topk_score, topk_ind = torch.topk(topk_scores.view(batch, -1), K)
        topk_classes = (topk_ind // K).int()
        topk_inds = self._gather_feat(topk_inds.view(batch, -1, 1), topk_ind).view(batch, K)
        topk_ys = self._gather_feat(topk_ys.view(batch, -1, 1), topk_ind).view(batch, K)
        topk_xs = self._gather_feat(topk_xs.view(batch, -1, 1), topk_ind).view(batch, K)

        return topk_score, topk_inds, topk_classes, topk_ys, topk_xs

    def decode_bbox_from_heatmap(self, heatmap, rot_cos, rot_sin, center, center_z, dim,
                                 point_cloud_range=None, voxel_size=None, feature_map_stride=None, vel=None, K=100,
                                 circle_nms=False, score_thresh=None, post_center_limit_range=None):
        batch_size, num_class, _, _ = heatmap.size()

        # if circle_nms:
        #     # TODO: not checked yet
        #     assert False, 'not checked yet'
        #     heatmap = _nms(heatmap)

        scores, inds, class_ids, ys, xs = self._topk(heatmap, K=K)
        center = self._transpose_and_gather_feat(center, inds).view(batch_size, K, 2)
        rot_sin = self._transpose_and_gather_feat(rot_sin, inds).view(batch_size, K, 1)
        rot_cos = self._transpose_and_gather_feat(rot_cos, inds).view(batch_size, K, 1)
        center_z = self._transpose_and_gather_feat(center_z, inds).view(batch_size, K, 1)
        dim = self._transpose_and_gather_feat(dim, inds).view(batch_size, K, 3)
        # dim = self._transpose_and_gather_feat(dim.exp(), inds).view(batch_size, K, 3)

        angle = torch.atan2(rot_sin, rot_cos)
        xs = xs.view(batch_size, K, 1) + center[:, :, 0:1]
        ys = ys.view(batch_size, K, 1) + center[:, :, 1:2]

        xs = xs * feature_map_stride * voxel_size[0] + point_cloud_range[0]
        ys = ys * feature_map_stride * voxel_size[1] + point_cloud_range[1]

        box_part_list = [xs, ys, center_z, dim, angle]
        if vel is not None:
            vel = self._transpose_and_gather_feat(vel, inds).view(batch_size, K, 2)
            box_part_list.append(vel)

        final_box_preds = torch.cat((box_part_list), dim=-1)
        final_scores = scores.view(batch_size, K)
        final_class_ids = class_ids.view(batch_size, K)


        assert post_center_limit_range is not None
        mask = (final_box_preds[..., :3] >= post_center_limit_range[:3]).all(2)
        mask &= (final_box_preds[..., :3] <= post_center_limit_range[3:]).all(2)

        if score_thresh is not None:
            mask &= (final_scores > score_thresh)

        ret_pred_dicts = []
        for k in range(batch_size):
            cur_mask = mask[k]
            cur_boxes = final_box_preds[k, cur_mask]
            cur_scores = final_scores[k, cur_mask]
            cur_labels = final_class_ids[k, cur_mask]
            cur_index = inds[k, cur_mask]

            ret_pred_dicts.append({
                'pred_boxes': cur_boxes,
                'pred_scores': cur_scores,
                'pred_labels': cur_labels,
                'index': cur_index,
            })
        return ret_pred_dicts


    def proposal_layer_cp(self, batch_dict, nms_config):
        post_process_cfg = nms_config.POST_CONFIG
        post_center_limit_range = torch.tensor(post_process_cfg.POST_CENTER_LIMIT_RANGE).cuda().float()

        pred_dicts = batch_dict['pred_dicts_stu']
        pred_dicts_before = batch_dict['pred_dicts_stu']
        batch_size = batch_dict['batch_size']

        target_stu = batch_dict['target_dicts_stu']


        select_mask = []
        select_index = []
        select_cls_pre = []
        select_label = []
        # select_box = []
        select_box_decode = []
        for idx, pred_dict in enumerate(pred_dicts):

            # STUDENT DECODE
            batch_hm = pred_dict['hm'].sigmoid()
            batch_center = pred_dict['center']
            batch_center_z = pred_dict['center_z']
            batch_dim = pred_dict['dim'].exp()
            batch_rot_cos = pred_dict['rot'][:, 0].unsqueeze(dim=1)
            batch_rot_sin = pred_dict['rot'][:, 1].unsqueeze(dim=1)
            batch_vel = pred_dict['vel'] if 'vel' in post_process_cfg.HEAD_ORDER else None

            # STUDENT TARGET
            cur_head_target_stu_inds = target_stu['inds'][idx]
            cur_head_target_stu_masks = target_stu['masks'][idx]

            final_pred_dicts = self.decode_bbox_from_heatmap(
                heatmap=batch_hm, rot_cos=batch_rot_cos, rot_sin=batch_rot_sin,
                center=batch_center, center_z=batch_center_z, dim=batch_dim, vel=batch_vel,
                point_cloud_range=self.point_cloud_range, voxel_size=self.voxel_size,
                feature_map_stride=post_process_cfg.FEATURE_MAP_STRIDE,
                K=post_process_cfg.MAX_OBJ_PER_SAMPLE,
                circle_nms=(post_process_cfg.NMS_TYPE == 'circle_nms'),
                score_thresh=post_process_cfg.SCORE_THRESH,
                post_center_limit_range=post_center_limit_range
            )

            cls_select_reverse = pred_dicts_before[idx]['hm'].new_zeros((batch_size, nms_config.TRAIN.NMS_POST_MAXSIZE, pred_dict['hm'].shape[1]))
            mask = pred_dicts_before[idx]['hm'].new_zeros((batch_size, nms_config.TRAIN.NMS_POST_MAXSIZE))
            cur_index = pred_dicts_before[idx]['hm'].new_zeros((batch_size, nms_config.TRAIN.NMS_POST_MAXSIZE), dtype=torch.long)
            cur_label = pred_dicts_before[idx]['hm'].new_zeros((batch_size, nms_config.TRAIN.NMS_POST_MAXSIZE), dtype=torch.long)
            if idx >= 1:
                label_start += pred_dicts_before[idx - 1]['hm'].shape[1]
            else:
                label_start = 0
            
            height, width = batch_hm.shape[-2], batch_hm.shape[-1]
            box_select_decode = pred_dicts_before[idx]['hm'].new_zeros((batch_size, nms_config.TRAIN.NMS_POST_MAXSIZE, self.model_cfg.CODE_SIZE-1))


            for k, final_dict in enumerate(final_pred_dicts):
                if 'SCORE_THRESH_MINOR' in nms_config.TRAIN:
                    selected, selected_scores = class_agnostic_nms_minor(
                        box_scores=final_dict['pred_scores'], box_preds=final_dict['pred_boxes'],
                        nms_config=nms_config.TRAIN,
                        score_thresh_minor=nms_config.TRAIN.SCORE_THRESH_MINOR,
                    )
                else:
                    selected, selected_scores = class_agnostic_nms_minor(
                        box_scores=final_dict['pred_scores'], box_preds=final_dict['pred_boxes'],
                        nms_config=nms_config.TRAIN,
                    )

                cur_index_tmp = final_dict['index'][selected].cuda()   # index selected by NMS

                mask[k, :len(selected)] = 1.0
                cur_index[k, :len(selected)] = cur_index_tmp
                cls_select_reverse[k, :len(selected), :] = pred_dicts_before[idx]['hm'][k, :, cur_index_tmp // width, cur_index_tmp % width].t()
                cur_label[k, :len(selected)] = final_dict['pred_labels'][selected] + label_start
                box_select_decode[k, :len(selected), :] = final_dict['pred_boxes'][selected]


            if cls_select_reverse.shape[-1] != 1:
                cls_select_reverse = cls_select_reverse.max(-1, keepdim=True)[0]
            select_cls_pre.append(cls_select_reverse)

            select_mask.append(mask)
            select_index.append(cur_index)
            select_label.append(cur_label)
            select_box_decode.append(box_select_decode)

        select_cls_pre = torch.cat(select_cls_pre, 1)
        select_mask = torch.cat(select_mask, 1)
        select_index = torch.cat(select_index, 1)
        select_label = torch.cat(select_label, 1)
        select_box_decode = torch.cat(select_box_decode, 1)

        batch_dict['cls_preds_selected_reverse'] = select_cls_pre
        batch_dict['mask_use_item'] = select_mask
        batch_dict['select_index'] = select_index
        batch_dict['select_label'] = select_label
        batch_dict['select_box_decode'] = select_box_decode

        return batch_dict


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
        if num_gts == 0 or num_bboxes == 0:
            # No ground truth or boxes, return empty assignment
            if num_gts == 0:
                # No ground truth, assign all to background
                assigned_gt_inds[:] = 0
            max_overlaps = torch.zeros_like(assigned_gt_inds)
            return assigned_gt_inds, max_overlaps

        # select the teacher knowledge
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

        if (gt_label_tea2gt == gt_boxes_label).sum() != 0:
            mask1 = (gt_label_tea2gt == gt_boxes_label) * (iou_tea2gt_value > tea2gt_threshold)
        else:
            mask1 = (iou_tea2gt_value > tea2gt_threshold)


        iou_stu2gt = self.overlaps(bboxes, gt_boxes_cur)
        iou_stu2gt_value, iou_stu2gt_inds = iou_stu2gt.max(0)
        gt_label_stu2gt = cur_stu_label[iou_stu2gt_inds].int()
        if (gt_label_stu2gt == gt_boxes_label).sum() != 0:
            mask2 = (gt_label_stu2gt == gt_boxes_label) * (iou_stu2gt_value > 0.0)
        else:
            mask2 = (iou_stu2gt_value > 0.0)

        iou_gt2stu_value, _ = iou_stu2gt.max(1)
        mask2 = mask2 * (iou_gt2stu_value[iou_stu2gt_inds] == iou_stu2gt_value)


        mask_match = mask1 * mask2

        if mask_match.sum() == 0:
            assigned_gt_inds[:] = 0
            max_overlaps = []
            return assigned_gt_inds, max_overlaps

        matched_row_inds = iou_stu2gt_inds[mask_match.bool()]
        matched_col_inds = iou_tea2gt_inds[mask_match.bool()]


        # 4. assign backgrounds and foregrounds
        # assign all indices to backgrounds first
        assigned_gt_inds[:] = 0
        # assign foregrounds based on matching results
        assigned_gt_inds[matched_row_inds] = matched_col_inds + 1

        iou_stu2tea = self.overlaps(bboxes, tea_bboxes)
        max_overlaps = torch.zeros_like(iou_stu2tea.max(1).values)
        max_overlaps[matched_row_inds] = iou_stu2tea[matched_row_inds, matched_col_inds]

        return assigned_gt_inds, gt_boxes_cur[mask_match.bool()] 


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

    def _gather_feat(self, feat, ind, mask=None):
        dim = feat.size(2)
        ind = ind.unsqueeze(2).expand(ind.size(0), ind.size(1), dim)
        feat = feat.gather(1, ind)
        if mask is not None:
            mask = mask.unsqueeze(2).expand_as(feat)
            feat = feat[mask]
            feat = feat.view(-1, dim)
        return feat

    def _transpose_and_gather_feat(self, feat, ind):
        feat = feat.permute(0, 2, 3, 1).contiguous()
        feat = feat.view(feat.size(0), -1, feat.size(3))
        feat = self._gather_feat(feat, ind)
        return feat

    def forward(self, batch_dict):

        _, _, ph, pw = batch_dict['pred_dicts_stu'][0]['hm'].shape
        target_stu = batch_dict['target_dicts_stu']

        batch_size = batch_dict['batch_size']
        self.feature_map_size = batch_dict['pred_dicts_stu'][0]['hm'].size()[2:][::-1]

        # kd for reg
        _ = self.proposal_layer_cp(
            batch_dict, nms_config=self.model_cfg.NMS_CONFIG
        )

        stu_boxes_decode = batch_dict['select_box_decode']
        stu_label = batch_dict['select_label']
        mask = batch_dict['mask_use_item']
        stu_score = batch_dict['cls_preds_selected_reverse']

        with torch.no_grad():
            tea_preds_decode = batch_dict['final_box_dicts_tea']

            hm_query = copy.deepcopy(batch_dict['res_layer_transformer']["heatmap"].detach()).sigmoid()
            prop_cls = copy.deepcopy(batch_dict['res_layer_transformer']['top_proposals_class'].detach())
            one_hot = F.one_hot(
                prop_cls, num_classes=self.model_cfg.DECODE_FORMER.NUM_CLASS
            ).permute(0, 2, 1)

        stu_indices = batch_dict['select_index']
        tea_indices = batch_dict['res_layer_transformer']['top_proposals_index']


        stu_encode_box = []
        tea_encode_box = []
        stu_kd_score = []
        tea_kd_score = []
        matched_gt_list = []
        score_instance_list = []
        for bs in range(batch_size):
            if sum(mask[bs]) != 0:

                cur_stu_box = stu_boxes_decode[bs][mask[bs].bool()]
                cur_stu_label = stu_label[bs][mask[bs].bool()]
                cur_stu_score = stu_score[bs][mask[bs].bool()].squeeze(-1)

                cur_tea_box = tea_preds_decode[bs]['pred_boxes']
                cur_tea_label = tea_preds_decode[bs]['pred_labels'] - 1
                cur_tea_score = tea_preds_decode[bs]['pred_scores']
                cur_tea_raw_cls = tea_preds_decode[bs]['cls_raw_scores']

                cur_hm_query = hm_query[bs]
                cur_one_hot = one_hot[bs]
                cur_hm_query = (cur_hm_query*cur_one_hot).max(0).values

                cur_stu_indices = stu_indices[bs][mask[bs].bool()]
                cur_tea_indices = tea_indices[bs]
                assert cur_tea_raw_cls.shape == cur_tea_score.shape

                cur_gt = copy.deepcopy(batch_dict['gt_boxes_unchanged'][bs])
                assigned_gt_inds, matched_gt = self.assign_use_gt(cur_stu_box, cur_tea_box, cur_stu_label, cur_tea_label,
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
                        pos_tea_scores = cur_tea_raw_cls[pos_assigned_gt_inds.long()]
                        score_instance = cur_hm_query[pos_assigned_gt_inds.long()]
                        
                    cur_stu_box_selected = cur_stu_box[pos_inds.long(), :]
                    cur_stu_score_selected = cur_stu_score[pos_inds.long()]
                    pos_stu_indices = cur_stu_indices[pos_inds.long()]

                    tea_pos_bbox = self.encode_bbox(pos_tea_bboxes, self.model_cfg.CODE_SIZE)
                    tea_encode_box.append(tea_pos_bbox)
                    tea_kd_score.append(pos_tea_scores)
                    score_instance_list.append(score_instance)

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
            score_instance_list = torch.cat(score_instance_list, dim=0)
        else:
            print('****** No alignment in current batch, please retry. ******')
            assert False

        batch_dict['box_selected_tea'] = tea_encode_box
        batch_dict['box_selected_stu'] = stu_encode_box
        batch_dict['score_selected_tea'] = tea_kd_score
        batch_dict['score_selected_stu'] = stu_kd_score

        batch_dict['matched_gt'] = matched_gt_list
        batch_dict['score_instance_from_query'] = score_instance_list

        return batch_dict
