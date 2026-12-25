import copy
from functools import partial

import torch
import torch.nn as nn
import numpy as np

from ...utils.spconv_utils import replace_feature, spconv, clone_sp_tensor
from pcdet.models.model_utils.efficientnet_utils import get_act_layer


def post_act_block(in_channels, out_channels, kernel_size, indice_key=None, stride=1, padding=0,
                   conv_type='subm', norm_fn=None, act_fn=nn.ReLU):

    if conv_type == 'subm':
        conv = spconv.SubMConv3d(in_channels, out_channels, kernel_size, bias=False, indice_key=indice_key)
    elif conv_type == 'spconv':
        conv = spconv.SparseConv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                   bias=False, indice_key=indice_key)
    elif conv_type == 'inverseconv':
        conv = spconv.SparseInverseConv3d(in_channels, out_channels, kernel_size, indice_key=indice_key, bias=False)
    else:
        raise NotImplementedError

    m = spconv.SparseSequential(
        conv,
        norm_fn(out_channels),
        act_fn(),
    )

    return m


class SparseBasicBlock(spconv.SparseModule):
    expansion = 1

    def __init__(self, inplanes, planes, use_bias, stride=1, norm_fn=None, downsample=None, indice_key=None, act_fn=nn.ReLU):
        super(SparseBasicBlock, self).__init__()

        assert norm_fn is not None
        # bias = norm_fn is not None
        self.conv1 = spconv.SubMConv3d(
            inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=use_bias, indice_key=indice_key
        )
        self.bn1 = norm_fn(planes)
        self.relu = act_fn()
        self.conv2 = spconv.SubMConv3d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=use_bias, indice_key=indice_key
        )
        self.bn2 = norm_fn(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = replace_feature(out, self.bn1(out.features))
        out = replace_feature(out, self.relu(out.features))

        out = self.conv2(out)
        out = replace_feature(out, self.bn2(out.features))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = replace_feature(out, out.features + identity.features)
        out = replace_feature(out, self.relu(out.features))

        return out


class SparseBasicBlock_pruning(spconv.SparseModule):
    expansion = 1

    def __init__(self, inplanes, planes, use_bias, stride=1, norm_fn=None, downsample=None, indice_key=None, act_fn=nn.ReLU):
        super(SparseBasicBlock_pruning, self).__init__()

        assert norm_fn is not None
        # bias = norm_fn is not None
        self.conv1 = spconv.SubMConv3d(
            inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=use_bias, indice_key=indice_key
        )
        self.bn1 = norm_fn(planes)
        self.relu = act_fn()
        self.conv2 = spconv.SubMConv3d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=use_bias, indice_key=indice_key
        )
        self.bn2 = norm_fn(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        if isinstance(x, tuple):
            x = x[0]

        identity = x

        out = self.conv1(x)
        out = replace_feature(out, self.bn1(out.features))
        out = replace_feature(out, self.relu(out.features))

        output_middle = copy.deepcopy(out)

        out = self.conv2(out)
        out = replace_feature(out, self.bn2(out.features))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = replace_feature(out, out.features + identity.features)
        out = replace_feature(out, self.relu(out.features))

        return out, output_middle

class VoxelBackBone8x_pruning(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        act_fn = get_act_layer(self.model_cfg.get('ACT_FN', 'ReLU'))

        self.sparse_shape = grid_size[::-1] + [1, 0, 0]

        if model_cfg.get('NUM_FILTERS', None):
            num_filters = model_cfg.NUM_FILTERS
        else:
            num_filters = [16, 16, 32, 64, 64, 128]

        if model_cfg.get('WIDTH', None):
            num_filters = (np.array(num_filters, dtype=np.int32) * model_cfg.WIDTH).astype(int)

        if model_cfg.get('LAYER_NUMS', None):
            layer_nums = model_cfg.LAYER_NUMS
        else:
            layer_nums = [1, 1, 3, 3, 3, 1]

        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(input_channels, num_filters[0], 3, padding=1, bias=False, indice_key='subm1'),
            norm_fn(num_filters[0]),
            act_fn(),
        )
        block = partial(post_act_block, act_fn=act_fn)

        conv1_list = [block(num_filters[0], num_filters[1], 3, norm_fn=norm_fn, indice_key='subm1')]
        for k in range(layer_nums[1] - 1):
            conv1_list.append(block(num_filters[1], num_filters[1], 3, norm_fn=norm_fn, indice_key='subm1'))
        self.conv1 = spconv.SparseSequential(*conv1_list)

        conv2_list = [
            # [1600, 1408, 41] <- [800, 704, 21]
            block(num_filters[1], num_filters[2], 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv2', conv_type='spconv'),
        ]
        for k in range(layer_nums[2] - 1):
            conv2_list.append(block(num_filters[2], num_filters[2], 3, norm_fn=norm_fn, indice_key='subm2'))
        self.conv2 = spconv.SparseSequential(*conv2_list)

        # conv3
        conv3_list = [
            # [800, 704, 21] <- [400, 352, 11]
            block(num_filters[2], num_filters[3], 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv3',
                  conv_type='spconv'),
        ]
        for k in range(layer_nums[3] - 1):
            conv3_list.append(block(num_filters[3], num_filters[3], 3, norm_fn=norm_fn, indice_key='subm3'))
        self.conv3 = spconv.SparseSequential(*conv3_list)

        # conv4
        conv4_list = [
            # [400, 352, 11] <- [200, 176, 5]
            block(num_filters[3], num_filters[4], 3, norm_fn=norm_fn, stride=2, padding=(0, 1, 1), indice_key='spconv4', conv_type='spconv'),
        ]
        for k in range(layer_nums[4] - 1):
            conv4_list.append(block(num_filters[4], num_filters[4], 3, norm_fn=norm_fn, indice_key='subm4'))
        self.conv4 = spconv.SparseSequential(*conv4_list)

        last_pad = 0
        last_pad = self.model_cfg.get('last_pad', last_pad)
        self.conv_out = spconv.SparseSequential(
            # [200, 150, 5] -> [200, 150, 2]
            spconv.SparseConv3d(num_filters[4], num_filters[5], (3, 1, 1), stride=(2, 1, 1), padding=last_pad,
                                bias=False, indice_key='spconv_down2'),
            norm_fn(num_filters[5]),
        )

        self.final_act = act_fn()


        self.num_point_features = num_filters[5]
        self.backbone_channels = {
            'x_conv1': num_filters[1],
            'x_conv2': num_filters[2],
            'x_conv3': num_filters[3],
            'x_conv4': num_filters[4]
        }

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                batch_size: int
                vfe_features: (num_voxels, C)
                voxel_coords: (num_voxels, 4), [batch_idx, z_idx, y_idx, x_idx]
        Returns:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        """
        voxel_features, voxel_coords = batch_dict['voxel_features'], batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']
        input_sp_tensor = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )
        
        if batch_dict['PRUNING_MODE'] == 'mfpr':
            if 'RUN_FOR_PRUNING' in batch_dict and batch_dict['RUN_FOR_PRUNING']:
                # TODO: added by zhanghn, for pruning calculation
                gt_label = batch_dict['target_dict']['box_cls_labels'].reshape(batch_dict['batch_size'], *batch_dict['spatial_features'].shape[2:], -1)
                gt_label_splat = gt_label.sum(-1)
                gt_label_mask = (gt_label_splat > 0).float().unsqueeze(1)
                ori_h = gt_label_mask.shape[-2]
                
                criterion_list = []
                x_tmp = input_sp_tensor
                # input layer
                x_tmp = self.conv_input(x_tmp)
                z_p, h_p, w_p = x_tmp.spatial_shape
                cur_gt_label_mask = nn.functional.interpolate(gt_label_mask, scale_factor = h_p / ori_h, mode = 'nearest').squeeze()
                cur_fea_select_mask = cur_gt_label_mask[x_tmp.indices[:, 0].long(), x_tmp.indices[:, 2].long(), x_tmp.indices[:, 3].long()]
                cur_fea_select = x_tmp.features[cur_fea_select_mask.bool()]
                percentage_nonzero = (cur_fea_select != 0).sum(0) / (cur_fea_select_mask.sum())
                criterion_list.append(percentage_nonzero)
                # layer 1
                for key, cur_layer in enumerate(self.conv1):
                    x_tmp = cur_layer(x_tmp)
                    z_p, h_p, w_p = x_tmp.spatial_shape
                    cur_gt_label_mask = nn.functional.interpolate(gt_label_mask, scale_factor = h_p / ori_h, mode = 'nearest').squeeze()
                    cur_fea_select_mask = cur_gt_label_mask[x_tmp.indices[:, 0].long(), x_tmp.indices[:, 2].long(), x_tmp.indices[:, 3].long()]
                    cur_fea_select = x_tmp.features[cur_fea_select_mask.bool()]
                    percentage_nonzero = (cur_fea_select != 0).sum(0) / (cur_fea_select_mask.sum())
                    criterion_list.append(percentage_nonzero)
                # layer 2
                for key, cur_layer in enumerate(self.conv2):
                    x_tmp = cur_layer(x_tmp)
                    z_p, h_p, w_p = x_tmp.spatial_shape
                    cur_gt_label_mask = nn.functional.interpolate(gt_label_mask, scale_factor = h_p / ori_h, mode = 'nearest').squeeze()
                    cur_fea_select_mask = cur_gt_label_mask[x_tmp.indices[:, 0].long(), x_tmp.indices[:, 2].long(), x_tmp.indices[:, 3].long()]
                    cur_fea_select = x_tmp.features[cur_fea_select_mask.bool()]
                    percentage_nonzero = (cur_fea_select != 0).sum(0) / (cur_fea_select_mask.sum())
                    criterion_list.append(percentage_nonzero)
                # layer 3
                for key, cur_layer in enumerate(self.conv3):
                    x_tmp = cur_layer(x_tmp)
                    z_p, h_p, w_p = x_tmp.spatial_shape
                    cur_gt_label_mask = nn.functional.interpolate(gt_label_mask, scale_factor = h_p / ori_h, mode = 'nearest').squeeze()
                    cur_fea_select_mask = cur_gt_label_mask[x_tmp.indices[:, 0].long(), x_tmp.indices[:, 2].long(), x_tmp.indices[:, 3].long()]
                    cur_fea_select = x_tmp.features[cur_fea_select_mask.bool()]
                    percentage_nonzero = (cur_fea_select != 0).sum(0) / (cur_fea_select_mask.sum())
                    criterion_list.append(percentage_nonzero)
                # layer 4
                for key, cur_layer in enumerate(self.conv4):
                    x_tmp = cur_layer(x_tmp)
                    z_p, h_p, w_p = x_tmp.spatial_shape
                    cur_gt_label_mask = nn.functional.interpolate(gt_label_mask, scale_factor = h_p / ori_h, mode = 'nearest').squeeze()
                    cur_fea_select_mask = cur_gt_label_mask[x_tmp.indices[:, 0].long(), x_tmp.indices[:, 2].long(), x_tmp.indices[:, 3].long()]
                    cur_fea_select = x_tmp.features[cur_fea_select_mask.bool()]
                    percentage_nonzero = (cur_fea_select != 0).sum(0) / (cur_fea_select_mask.sum())
                    criterion_list.append(percentage_nonzero)
                # output layer
                x_tmp = self.conv_out(x_tmp)
                x_tmp = replace_feature(x_tmp, self.final_act(x_tmp.features))
                z_p, h_p, w_p = x_tmp.spatial_shape
                cur_gt_label_mask = nn.functional.interpolate(gt_label_mask, scale_factor = h_p / ori_h, mode = 'nearest').squeeze()
                cur_fea_select_mask = cur_gt_label_mask[x_tmp.indices[:, 0].long(), x_tmp.indices[:, 2].long(), x_tmp.indices[:, 3].long()]
                cur_fea_select = x_tmp.features[cur_fea_select_mask.bool()]
                percentage_nonzero = (cur_fea_select != 0).sum(0) / (cur_fea_select_mask.sum())
                criterion_list.append(percentage_nonzero)

                batch_dict['criterion_list_3d'] = torch.cat(criterion_list)
        else:
            raise NotImplementedError
            
        x = self.conv_input(input_sp_tensor)
        x_conv1 = self.conv1(x)
        x_conv2 = self.conv2(x_conv1)
        x_conv3 = self.conv3(x_conv2)
        x_conv4 = self.conv4(x_conv3)

        # for detection head
        # [200, 176, 5] -> [200, 176, 2]
        out = self.conv_out(x_conv4)

        if getattr(self, 'is_teacher', None):
            pre_act_encoded_spconv_tensor = clone_sp_tensor(out, batch_size)
        out = replace_feature(out, self.final_act(out.features))


        batch_dict.update({
            'encoded_spconv_tensor': out,
            'encoded_spconv_tensor_stride': 8
        })
        batch_dict.update({
            'multi_scale_3d_features': {
                'x_conv1': x_conv1,
                'x_conv2': x_conv2,
                'x_conv3': x_conv3,
                'x_conv4': x_conv4,
            }
        })
        batch_dict.update({
            'multi_scale_3d_strides': {
                'x_conv1': 1,
                'x_conv2': 2,
                'x_conv3': 4,
                'x_conv4': 8,
            }
        })

        if getattr(self, 'is_teacher', None):
            batch_dict.update({
                'encoded_spconv_tensor_pre-act': pre_act_encoded_spconv_tensor
            })

        return batch_dict


class VoxelResBackBone8x_pruning(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        use_bias = self.model_cfg.get('USE_BIAS', None)
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        act_fn = get_act_layer(self.model_cfg.get('ACT_FN', 'ReLU'))

        self.sparse_shape = grid_size[::-1] + [1, 0, 0]

        if model_cfg.get('NUM_FILTERS', None):
            num_filters = model_cfg.NUM_FILTERS
        else:
            num_filters = [16, 16, 32, 64, 128, 128]

        if model_cfg.get('WIDTH', None):
            num_filters = (np.array(num_filters, dtype=np.int32) * model_cfg.WIDTH).astype(int)

        if model_cfg.get('LAYER_NUMS', None):
            layer_nums = model_cfg.LAYER_NUMS
        else:
            layer_nums = [1, 2, 3, 3, 3, 1]

        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(input_channels, num_filters[0], 3, padding=1, bias=False, indice_key='subm1'),
            norm_fn(num_filters[0]),
            act_fn(),
        )
        block = partial(post_act_block, act_fn=act_fn)

        # conv1
        conv1_list = [SparseBasicBlock_pruning(num_filters[0], num_filters[1], norm_fn=norm_fn, act_fn=act_fn, indice_key='res1', use_bias=use_bias)]
        for k in range(layer_nums[1] - 1):
            conv1_list.append(SparseBasicBlock_pruning(num_filters[1], num_filters[1], norm_fn=norm_fn, act_fn=act_fn, indice_key='res1', use_bias=use_bias))
        self.conv1 = spconv.SparseSequential(*conv1_list)

        # conv2
        conv2_list = [
            # [1600, 1408, 41] <- [800, 704, 21]
            block(num_filters[1], num_filters[2], 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv2', conv_type='spconv'),
        ]
        for k in range(layer_nums[2] - 1):
            conv2_list.append(SparseBasicBlock_pruning(num_filters[2], num_filters[2], norm_fn=norm_fn, act_fn=act_fn, indice_key='res2', use_bias=use_bias))
        self.conv2 = spconv.SparseSequential(*conv2_list)

        # conv3
        conv3_list = [
            # [800, 704, 21] <- [400, 352, 11]
            block(num_filters[2], num_filters[3], 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv3', conv_type='spconv'),
        ]
        for k in range(layer_nums[3] - 1):
            conv3_list.append(SparseBasicBlock_pruning(
                num_filters[3], num_filters[3], norm_fn=norm_fn, act_fn=act_fn, indice_key='res3', use_bias=use_bias
            ))
        self.conv3 = spconv.SparseSequential(*conv3_list)

        # conv4
        conv4_list = [
            # [400, 352, 11] <- [200, 176, 5]
            block(num_filters[3], num_filters[4], 3, norm_fn=norm_fn, stride=2, padding=(0, 1, 1), indice_key='spconv4', conv_type='spconv'),
        ]
        for k in range(layer_nums[4] - 1):
            conv4_list.append(SparseBasicBlock_pruning(
                num_filters[4], num_filters[4], norm_fn=norm_fn, act_fn=act_fn, indice_key='res4', use_bias=use_bias
            ))
        self.conv4 = spconv.SparseSequential(*conv4_list)

        last_pad = 0
        last_pad = self.model_cfg.get('last_pad', last_pad)
        self.conv_out = spconv.SparseSequential(
            # [200, 150, 5] -> [200, 150, 2]
            spconv.SparseConv3d(num_filters[4], num_filters[5], (3, 1, 1), stride=(2, 1, 1), padding=last_pad,
                                bias=False, indice_key='spconv_down2'),
            norm_fn(num_filters[5])
        )

        self.final_act = act_fn()

        self.num_point_features = num_filters[5]
        self.backbone_channels = {
            'x_conv1': num_filters[1],
            'x_conv2': num_filters[2],
            'x_conv3': num_filters[3],
            'x_conv4': num_filters[4]
        }

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                batch_size: int
                vfe_features: (num_voxels, C)
                voxel_coords: (num_voxels, 4), [batch_idx, z_idx, y_idx, x_idx]
        Returns:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        """
        voxel_features, voxel_coords = batch_dict['voxel_features'], batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']
        input_sp_tensor = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )

        if batch_dict['PRUNING_MODE'] == 'mfpr':
            # added by zhanghn, for pruning calculation
            if 'RUN_FOR_PRUNING' in batch_dict and batch_dict['RUN_FOR_PRUNING']:
                
                if isinstance(batch_dict['target_dict'], dict):
                    if 'heatmaps' in batch_dict['target_dict']:
                        gt_label = []
                        for c_hm in range(len(batch_dict['target_dict']['heatmaps'])):
                            gt_label.append(batch_dict['target_dict']['heatmaps'][c_hm])
                        gt_label = torch.cat(gt_label, dim=1).permute(0, 2, 3, 1)
                    elif 'box_cls_labels' in batch_dict['target_dict']:
                        gt_label = batch_dict['target_dict']['box_cls_labels'].reshape(batch_dict['batch_size'], *batch_dict['spatial_features'].shape[2:], -1)
                    else:
                        raise NotImplementedError

                else:
                    gt_label = batch_dict['target_dict']['box_cls_labels'].reshape(batch_dict['batch_size'], *batch_dict['spatial_features'].shape[2:], -1)
                
                gt_label_splat = gt_label.sum(-1)
                gt_label_mask = (gt_label_splat > 0).float().unsqueeze(1)
                ori_h = gt_label_mask.shape[-2]
                
                criterion_list = []
                x_tmp = input_sp_tensor
                # input layer
                x_tmp = self.conv_input(x_tmp)
                # layer 1
                for key, cur_layer in enumerate(self.conv1):
                    x_tmp, output_middle = cur_layer(x_tmp)
                    z_p, h_p, w_p  = output_middle.spatial_shape
                    cur_gt_label_mask = nn.functional.interpolate(gt_label_mask, scale_factor = h_p / ori_h, mode = 'nearest').squeeze(1)
                    cur_fea_select_mask = cur_gt_label_mask[output_middle.indices[:, 0].long(), output_middle.indices[:, 2].long(), output_middle.indices[:, 3].long()]
                    cur_fea_select = output_middle.features[cur_fea_select_mask.bool()]
                    percentage_nonzero = (cur_fea_select != 0).sum(0) / (torch.clamp(cur_fea_select_mask.sum(), min=1))
                    criterion_list.append(percentage_nonzero)
                # layer 2
                for key, cur_layer in enumerate(self.conv2):
                    if key == 0:
                        x_tmp = cur_layer(x_tmp)
                    else:
                        x_tmp, output_middle = cur_layer(x_tmp)
                        z_p, h_p, w_p = output_middle.spatial_shape
                        cur_gt_label_mask = nn.functional.interpolate(gt_label_mask, scale_factor = h_p / ori_h, mode = 'nearest').squeeze(1)
                        cur_fea_select_mask = cur_gt_label_mask[output_middle.indices[:, 0].long(), output_middle.indices[:, 2].long(), output_middle.indices[:, 3].long()]
                        cur_fea_select = output_middle.features[cur_fea_select_mask.bool()]
                        percentage_nonzero = (cur_fea_select != 0).sum(0) / (torch.clamp(cur_fea_select_mask.sum(), min=1))
                        criterion_list.append(percentage_nonzero)
                # layer 3
                for key, cur_layer in enumerate(self.conv3):
                    if key == 0:
                        x_tmp = cur_layer(x_tmp)
                    else:
                        x_tmp, output_middle = cur_layer(x_tmp)
                        z_p, h_p, w_p = output_middle.spatial_shape
                        cur_gt_label_mask = nn.functional.interpolate(gt_label_mask, scale_factor = h_p / ori_h, mode = 'nearest').squeeze(1)
                        cur_fea_select_mask = cur_gt_label_mask[output_middle.indices[:, 0].long(), output_middle.indices[:, 2].long(), output_middle.indices[:, 3].long()]
                        cur_fea_select = output_middle.features[cur_fea_select_mask.bool()]
                        percentage_nonzero = (cur_fea_select != 0).sum(0) / (torch.clamp(cur_fea_select_mask.sum(), min=1))
                        criterion_list.append(percentage_nonzero)
                # layer 4
                for key, cur_layer in enumerate(self.conv4):
                    if key == 0:
                        x_tmp = cur_layer(x_tmp)
                    else:
                        x_tmp, output_middle = cur_layer(x_tmp)
                        z_p, h_p, w_p = output_middle.spatial_shape
                        cur_gt_label_mask = nn.functional.interpolate(gt_label_mask, scale_factor = h_p / ori_h, mode = 'nearest').squeeze(1)
                        cur_fea_select_mask = cur_gt_label_mask[output_middle.indices[:, 0].long(), output_middle.indices[:, 2].long(), output_middle.indices[:, 3].long()]
                        cur_fea_select = output_middle.features[cur_fea_select_mask.bool()]
                        percentage_nonzero = (cur_fea_select != 0).sum(0) / (torch.clamp(cur_fea_select_mask.sum(), min=1))
                        criterion_list.append(percentage_nonzero)
                # output layer
                x_tmp = self.conv_out(x_tmp)
                x_tmp = replace_feature(x_tmp, self.final_act(x_tmp.features))
                z_p, h_p, w_p = x_tmp.spatial_shape
                cur_gt_label_mask = nn.functional.interpolate(gt_label_mask, scale_factor = h_p / ori_h, mode = 'nearest').squeeze(1)
                cur_fea_select_mask = cur_gt_label_mask[x_tmp.indices[:, 0].long(), x_tmp.indices[:, 2].long(), x_tmp.indices[:, 3].long()]
                cur_fea_select = x_tmp.features[cur_fea_select_mask.bool()]
                percentage_nonzero = (cur_fea_select != 0).sum(0) / (torch.clamp(cur_fea_select_mask.sum(), min=1))
                criterion_list.append(percentage_nonzero)

                batch_dict['criterion_list_3d'] = torch.cat(criterion_list)

        else:
            raise NotImplementedError
        
        
        x = self.conv_input(input_sp_tensor)
        x_conv1, _ = self.conv1(x)
        x_conv2, _ = self.conv2(x_conv1)
        x_conv3, _ = self.conv3(x_conv2)
        x_conv4, _ = self.conv4(x_conv3)

        # for detection head
        # [200, 176, 5] -> [200, 176, 2]
        out = self.conv_out(x_conv4)

        if getattr(self, 'is_teacher', None):
            pre_act_encoded_spconv_tensor = clone_sp_tensor(out, batch_size)
        out = replace_feature(out, self.final_act(out.features))

        batch_dict.update({
            'encoded_spconv_tensor': out,
            'encoded_spconv_tensor_stride': 8,
        })

        # comment to save memory
        batch_dict.update({
            'multi_scale_3d_features': {
                'x_conv1': x_conv1,
                'x_conv2': x_conv2,
                'x_conv3': x_conv3,
                'x_conv4': x_conv4,
            }
        })
        batch_dict.update({
            'multi_scale_3d_strides': {
                'x_conv1': 1,
                'x_conv2': 2,
                'x_conv3': 4,
                'x_conv4': 8,
            }
        })

        if getattr(self, 'is_teacher', None):
            batch_dict.update({
                'encoded_spconv_tensor_pre-act': pre_act_encoded_spconv_tensor
            })

        return batch_dict

