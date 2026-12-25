import numpy as np
import torch
import torch.nn as nn
from pcdet.models.model_utils.efficientnet_utils import get_act_layer
from pcdet.models.model_utils.basic_block_2d import build_block, build_deconv_block, Focus
from pcdet.models.model_utils.batch_norm_utils import get_norm_layer


class BaseBEVBackbone_pruning(nn.Module):
    def __init__(self, model_cfg, input_channels):
        super().__init__()
        self.model_cfg = model_cfg

        if self.model_cfg.get('LAYER_NUMS', None) is not None:
            assert len(self.model_cfg.LAYER_NUMS) == len(self.model_cfg.LAYER_STRIDES) == len(self.model_cfg.NUM_FILTERS)
            layer_nums = self.model_cfg.LAYER_NUMS
            layer_strides = self.model_cfg.LAYER_STRIDES
            num_filters = self.model_cfg.NUM_FILTERS
        else:
            layer_nums = layer_strides = num_filters = []

        if self.model_cfg.get('UPSAMPLE_STRIDES', None) is not None:
            assert len(self.model_cfg.UPSAMPLE_STRIDES) == len(self.model_cfg.NUM_UPSAMPLE_FILTERS)
            num_upsample_filters = self.model_cfg.NUM_UPSAMPLE_FILTERS
            upsample_strides = self.model_cfg.UPSAMPLE_STRIDES
        else:
            upsample_strides = num_upsample_filters = []

        if model_cfg.get('WIDTH', None):
            num_filters = (np.array(num_filters, dtype=np.int32) * model_cfg.WIDTH).astype(int)
            num_upsample_filters = (np.array(num_upsample_filters, dtype=np.int32) * model_cfg.WIDTH).astype(int)

        num_levels = len(layer_nums)
        c_in_list = [input_channels, *num_filters[:-1]]
        self.blocks = nn.ModuleList()
        self.deblocks = nn.ModuleList()
        for idx in range(num_levels):
            cur_layers = [
                nn.ZeroPad2d(1),
                nn.Conv2d(
                    c_in_list[idx], num_filters[idx], kernel_size=3,
                    stride=layer_strides[idx], padding=0, bias=False
                ),
                nn.BatchNorm2d(num_filters[idx], eps=1e-3, momentum=0.01),
                nn.ReLU()
            ]
            for k in range(layer_nums[idx]):
                cur_layers.extend([
                    nn.Conv2d(num_filters[idx], num_filters[idx], kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(num_filters[idx], eps=1e-3, momentum=0.01),
                    nn.ReLU()
                ])
            self.blocks.append(nn.Sequential(*cur_layers))
            if len(upsample_strides) > 0:
                stride = upsample_strides[idx]
                if stride > 1 or (stride == 1 and not self.model_cfg.get('USE_CONV_FOR_NO_STRIDE', False)):
                    self.deblocks.append(nn.Sequential(
                        nn.ConvTranspose2d(
                            num_filters[idx], num_upsample_filters[idx],
                            upsample_strides[idx],
                            stride=upsample_strides[idx], bias=False
                        ),
                        nn.BatchNorm2d(num_upsample_filters[idx], eps=1e-3, momentum=0.01),
                        nn.ReLU()
                    ))
                else:
                    stride = np.round(1 / stride).astype(np.int)
                    self.deblocks.append(nn.Sequential(
                        nn.Conv2d(
                            num_filters[idx], num_upsample_filters[idx],
                            stride,
                            stride=stride, bias=False
                        ),
                        nn.BatchNorm2d(num_upsample_filters[idx], eps=1e-3, momentum=0.01),
                        nn.ReLU()
                    ))

        c_in = sum(num_upsample_filters)
        if len(upsample_strides) > num_levels:
            self.deblocks.append(nn.Sequential(
                nn.ConvTranspose2d(c_in, c_in, upsample_strides[-1], stride=upsample_strides[-1], bias=False),
                nn.BatchNorm2d(c_in, eps=1e-3, momentum=0.01),
                nn.ReLU(),
            ))

        self.num_bev_features = c_in

    def forward(self, data_dict):
        """
        Args:
            data_dict:
                spatial_features
        Returns:
        """
        spatial_features = data_dict['spatial_features']
        ups = []
        ret_dict = {}
        x = spatial_features

        # TODO: added by zhanghn, for pruning calculation
        x_tmp = x
        criterion_list = []
        for i in range(len(self.blocks)):
            # added by zhanghn, for pruning calculation
            if data_dict['PRUNING_MODE'] == 'mfpr':
                if 'RUN_FOR_PRUNING' in data_dict and data_dict['RUN_FOR_PRUNING']:
                    if isinstance(data_dict['target_dict'], dict):
                        if 'heatmaps' in data_dict['target_dict']:
                            gt_label = []
                            for c_hm in range(len(data_dict['target_dict']['heatmaps'])):
                                gt_label.append(data_dict['target_dict']['heatmaps'][c_hm])
                            gt_label = torch.cat(gt_label, dim=1).permute(0, 2, 3, 1)
                        elif 'box_cls_labels' in data_dict['target_dict']:
                            gt_label = data_dict['target_dict']['box_cls_labels'].reshape(data_dict['batch_size'], *data_dict['spatial_features'].shape[2:], -1)
                        else:
                            raise NotImplementedError
                    else:
                        gt_label = data_dict['target_dict']['box_cls_labels'].reshape(data_dict['batch_size'], *data_dict['spatial_features'].shape[2:], -1)
                   
                    gt_label_splat = gt_label.sum(-1)
                    gt_label_mask = (gt_label_splat > 0).float().unsqueeze(1)
                    ori_h = gt_label_mask.shape[-2]

                    pruned_layer_list = [3, 6, 9, 12, 15, 18] # for apoz
                    for key, cur_layer in enumerate(self.blocks[i]):
                        x_tmp = cur_layer(x_tmp)
                        if key in pruned_layer_list:
                            bs, channel, h_p, w_p = x_tmp.shape
                            cur_gt_label_mask = nn.functional.interpolate(gt_label_mask, scale_factor = h_p / ori_h, mode = 'nearest')
                            percentage_nonzero = (((x_tmp*cur_gt_label_mask).view(bs, channel, -1) != 0).sum(-1).sum(0) / (torch.clamp(cur_gt_label_mask.sum(), min=1)))
                            criterion_list.append(percentage_nonzero)

                    if len(self.deblocks) > 0:
                        out_tmp = x_tmp
                        for j, cur_layer in enumerate(self.deblocks[i]):
                            out_tmp = cur_layer(out_tmp)
                            if j == 2:
                                bs, channel, h_p, w_p = out_tmp.shape
                                cur_gt_label_mask = nn.functional.interpolate(gt_label_mask, scale_factor = h_p / ori_h, mode = 'nearest')
                                percentage_nonzero = (((out_tmp*cur_gt_label_mask).view(bs, channel, -1) != 0).sum(-1).sum(0) / (torch.clamp(cur_gt_label_mask.sum(), min=1)))
                                criterion_list.append(percentage_nonzero)

                    data_dict['criterion_list_2d'] = torch.cat(criterion_list)

            else:
                raise NotImplementedError



            x = self.blocks[i](x)

            stride = int(spatial_features.shape[2] / x.shape[2])
            ret_dict['spatial_features_%dx' % stride] = x
            if len(self.deblocks) > 0:
                ups.append(self.deblocks[i](x))
            else:
                ups.append(x)

        if len(ups) > 1:
            x = torch.cat(ups, dim=1)
        elif len(ups) == 1:
            x = ups[0]

        if len(self.deblocks) > len(self.blocks):
            x = self.deblocks[-1](x)

        data_dict['spatial_features_2d'] = x

        return data_dict
