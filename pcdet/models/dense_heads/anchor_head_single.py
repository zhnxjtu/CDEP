import time

import numpy as np
import torch.nn as nn
import torch

from .anchor_head_template import AnchorHeadTemplate
from pcdet.models.model_utils.basic_block_2d import build_block
from ..model_utils import model_nms_utils

class AnchorHeadSingle(AnchorHeadTemplate):
    def __init__(self, model_cfg, input_channels, num_class, class_names, grid_size, point_cloud_range, voxel_size,
                 predict_boxes_when_training=True, **kwargs):
        super().__init__(
            model_cfg=model_cfg, num_class=num_class, class_names=class_names, grid_size=grid_size, point_cloud_range=point_cloud_range,
            predict_boxes_when_training=predict_boxes_when_training
        )

        self.voxel_size = voxel_size
        self.feature_map_stride = model_cfg.ANCHOR_GENERATOR_CONFIG[0]['feature_map_stride']

        if self.model_cfg.get('VOXEL_SIZE', None):
            self.voxel_size = model_cfg.VOXEL_SIZE

        # build pre block
        if self.model_cfg.get('PRE_BLOCK', None):
            pre_block = []

            block_types = self.model_cfg.PRE_BLOCK.BLOCK_TYPE
            num_filters = self.model_cfg.PRE_BLOCK.NUM_FILTERS
            layer_strides = self.model_cfg.PRE_BLOCK.LAYER_STRIDES
            kernel_sizes = self.model_cfg.PRE_BLOCK.KERNEL_SIZES
            paddings = self.model_cfg.PRE_BLOCK.PADDINGS
            in_channels = input_channels

            for i in range(len(num_filters)):
                pre_block.extend(build_block(
                    block_types[i], in_channels, num_filters[i], kernel_size=kernel_sizes[i],
                    stride=layer_strides[i], padding=paddings[i], bias=False
                ))
                in_channels = num_filters[i]
            self.pre_block = nn.Sequential(*pre_block)

        self.num_anchors_per_location = sum(self.num_anchors_per_location)

        self.conv_cls = nn.Conv2d(
            input_channels, self.num_anchors_per_location * self.num_class,
            kernel_size=1
        )
        self.conv_box = nn.Conv2d(
            input_channels, self.num_anchors_per_location * self.box_coder.code_size,
            kernel_size=1
        )

        if self.model_cfg.get('USE_DIRECTION_CLASSIFIER', None) is not None:
            self.conv_dir_cls = nn.Conv2d(
                input_channels,
                self.num_anchors_per_location * self.model_cfg.NUM_DIR_BINS,
                kernel_size=1
            )
        else:
            self.conv_dir_cls = None
        self.init_weights()


    def init_weights(self):
        pi = 0.01
        nn.init.constant_(self.conv_cls.bias, -np.log((1 - pi) / pi))
        nn.init.normal_(self.conv_box.weight, mean=0, std=0.001)


    def forward(self, data_dict):
        spatial_features_2d = data_dict['spatial_features_2d']

        in_feature_2d = spatial_features_2d

        if self.model_cfg.get('VOXEL_SIZE', None):
            output_size = [self.grid_size[0], self.grid_size[1]]
            in_feature_2d = nn.functional.interpolate(
                in_feature_2d, output_size, mode='bilinear', align_corners=False
            )

        if hasattr(self, 'pre_block'):
            in_feature_2d = self.pre_block(in_feature_2d)
            data_dict['spatial_features_2d_preblock'] = in_feature_2d

        cls_preds = self.conv_cls(in_feature_2d)
        box_preds = self.conv_box(in_feature_2d)

        cls_preds = cls_preds.permute(0, 2, 3, 1).contiguous()  # [N, H, W, C]
        box_preds = box_preds.permute(0, 2, 3, 1).contiguous()  # [N, H, W, C]

        self.forward_ret_dict['cls_preds'] = cls_preds
        self.forward_ret_dict['box_preds'] = box_preds

        if self.conv_dir_cls is not None:
            dir_cls_preds = self.conv_dir_cls(in_feature_2d)
            dir_cls_preds = dir_cls_preds.permute(0, 2, 3, 1).contiguous()
            self.forward_ret_dict['dir_cls_preds'] = dir_cls_preds
        else:
            dir_cls_preds = None

        if self.training:
            target_boxes = data_dict['gt_boxes']
            data_dict['gt_boxes_unchanged'] = data_dict['gt_boxes'].clone()

            # label assign kd
            if self.kd_head is not None and not self.is_teacher and self.model_cfg.get('LABEL_ASSIGN_KD', None):
                # import ipdb; ipdb.set_trace(context=20)
                # from pcdet.datasets.dataset import DatasetTemplate
                # DatasetTemplate.__vis_open3d__(
                #     data_dict['points'][:, 1:].cpu().numpy(), target_boxes[0, :, :7].cpu().numpy(),
                #     data_dict['decoded_pred_tea'][0]['pred_boxes'][:, :7].cpu().numpy()
                # )
                if data_dict['teacher_model'].__class__.__name__ in ['TransFusion', 'BevFusion']:
                    if self.model_cfg.LABEL_ASSIGN_KD.get('USE_STU', None) and self.model_cfg.LABEL_ASSIGN_KD.USE_STU:
                        pred_dicts_for_kd = self.get_pred_for_lad(data_dict)
                        target_boxes, num_target_boxes_list = self.kd_head.parse_teacher_pred_to_targets_with_stu(
                            kd_cfg=self.model_cfg.LABEL_ASSIGN_KD, pred_boxes_tea=data_dict['final_box_dicts'],
                            pred_boxes_stu=pred_dicts_for_kd, gt_boxes=target_boxes
                        )
                    else:
                        target_boxes, num_target_boxes_list = self.kd_head.parse_teacher_pred_to_targets(
                            kd_cfg=self.model_cfg.LABEL_ASSIGN_KD, pred_boxes_tea=data_dict['final_box_dicts'],
                            gt_boxes=target_boxes
                        )
                else:
                    target_boxes, num_target_boxes_list = self.kd_head.parse_teacher_pred_to_targets(
                        kd_cfg=self.model_cfg.LABEL_ASSIGN_KD, pred_boxes_tea=data_dict['decoded_pred_tea'],
                        gt_boxes=target_boxes
                    )

            targets_dict = self.assign_targets(
                gt_boxes=target_boxes
            )

            self.forward_ret_dict.update(targets_dict)
            if not self.is_teacher:
                data_dict['cls_preds'] = self.forward_ret_dict['cls_preds']
                data_dict['box_preds'] = self.forward_ret_dict['box_preds']

        if not self.training or self.predict_boxes_when_training or (self.kd_head is not None):
            batch_cls_preds, batch_box_preds = self.generate_predicted_boxes(
                batch_size=data_dict['batch_size'],
                cls_preds=cls_preds, box_preds=box_preds, dir_cls_preds=dir_cls_preds
            )
            data_dict['batch_cls_preds'] = batch_cls_preds
            data_dict['batch_box_preds'] = batch_box_preds
            data_dict['cls_preds_normalized'] = False

            if self.is_teacher:
                data_dict['batch_cls_preds_tea_densehead'] = batch_cls_preds
                data_dict['batch_box_preds_tea_densehead'] = batch_box_preds
                data_dict['cls_preds_normalized_tea_densehead'] = False

            data_dict['cls_preds_vina'] = cls_preds

            if 'SAVE_TARGET_FOR_PRUNING' in self.model_cfg and self.model_cfg['SAVE_TARGET_FOR_PRUNING']:
                target_dict = self.assign_targets(
                    gt_boxes=data_dict['gt_boxes']
                )
                data_dict['target_dict'] = target_dict

        return data_dict
    
    
    def get_pred_for_lad(self, data_dict):
        batch_size = data_dict['batch_size']
        batch_cls_preds, batch_box_preds = self.generate_predicted_boxes(
                batch_size=data_dict['batch_size'],
                cls_preds=self.forward_ret_dict['cls_preds'], box_preds=self.forward_ret_dict['box_preds'],
                dir_cls_preds=self.forward_ret_dict['dir_cls_preds']
            )

        ret_dict = [{
            'pred_boxes': [],
            'pred_scores': [],
            'pred_labels': []
        } for _ in range(batch_size)]

        for index in range(batch_size):
            # generate stu predictions
            box_preds = batch_box_preds[index]
            src_box_preds = box_preds

            cls_preds = batch_cls_preds[index]
            cls_preds, label_preds = torch.max(cls_preds, dim=-1)
            label_preds = label_preds + 1
            cls_preds = torch.sigmoid(cls_preds)

            selected, selected_scores = model_nms_utils.class_agnostic_nms(
                    box_scores=cls_preds, box_preds=box_preds,
                    nms_config=self.model_cfg.POST_PROCESSING.NMS_CONFIG,
                    score_thresh=self.model_cfg.POST_PROCESSING.SCORE_THRESH
                )
   
            ret_dict[index]['pred_scores'] = selected_scores
            ret_dict[index]['pred_labels'] = label_preds[selected]
            ret_dict[index]['pred_boxes'] = box_preds[selected]
        
        return ret_dict
