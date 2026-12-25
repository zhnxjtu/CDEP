import torch
import torch.nn.functional as F
from pcdet.models.kd_heads.kd_head import KDHeadTemplate

from pcdet.models.model_utils.rotated_roi_grid_pool import RotatedGridPool
from pcdet.utils import common_utils, loss_utils


class AnchorFeatureKDHead(KDHeadTemplate):
    def __init__(self, model_cfg, dense_head):
        super(AnchorFeatureKDHead, self).__init__(model_cfg, dense_head)
        if self.model_cfg.get('FEATURE_KD'):
            self._init_feature_kd_head(dense_head)

    def _init_feature_kd_head(self, dense_head):
        if self.model_cfg.FEATURE_KD.get('ROI_POOL', None) and self.model_cfg.FEATURE_KD.ROI_POOL.ENABLED:
            self.roi_pool_func = RotatedGridPool(
                dense_head.point_cloud_range, self.model_cfg.FEATURE_KD.ROI_POOL
            )

    def build_feature_kd_loss(self):
        if self.model_cfg.KD_LOSS.FEATURE_LOSS.type in ['SmoothL1Loss', 'MSELoss']:
            self.kd_feature_loss_func = getattr(torch.nn, self.model_cfg.KD_LOSS.FEATURE_LOSS.type)(reduction='none')
        elif self.model_cfg.KD_LOSS.FEATURE_LOSS.type in ['CosineLoss']:
            self.kd_feature_loss_func = getattr(loss_utils, self.model_cfg.KD_LOSS.FEATURE_LOSS.type)()
        else:
            raise NotImplementedError


    def get_feature_kd_loss(self, batch_dict, tb_dict, loss_cfg):
        if loss_cfg.mode == 'raw':
            kd_feature_loss = self.get_feature_kd_loss_raw(batch_dict, loss_cfg)
        elif loss_cfg.mode == 'rois':
            kd_feature_loss = self.get_feature_kd_loss_rois(batch_dict, loss_cfg)
        elif loss_cfg.mode == 'point':
            kd_feature_loss = self.get_feature_kd_loss_point(batch_dict, loss_cfg)
        elif loss_cfg.mode == 'point_distiller':
            kd_feature_loss = self.get_feature_kd_loss_point_distiller(batch_dict, loss_cfg)
        elif loss_cfg.mode == 'instkd':
            kd_feature_loss = self.get_feature_kd_loss_instkd(batch_dict, loss_cfg)
        elif loss_cfg.mode == 'bevdistill':
            kd_feature_loss = self.get_bevdistill(batch_dict,loss_cfg)
        elif loss_cfg.mode == 'former2anchor':
            kd_feature_loss = self.get_former2anchor(batch_dict, loss_cfg)
        elif loss_cfg.mode == 'cakd':
            kd_feature_loss = self.get_cakd(batch_dict,loss_cfg)
        else:
            raise NotImplementedError

        tb_dict['kd_feat_ls'] = kd_feature_loss if isinstance(kd_feature_loss, float) else kd_feature_loss.item()

        return kd_feature_loss, tb_dict

    def get_feature_kd_loss_raw(self, batch_dict, loss_cfg):
        """
        Args:
            batch_dict:
            loss_cfg
        Returns:

        """
        feature_name = self.model_cfg.FEATURE_KD.FEATURE_NAME
        feature_stu = batch_dict[feature_name]
        feature_name_tea = self.model_cfg.FEATURE_KD.get('FEATURE_NAME_TEA', feature_name)
        feature_tea = batch_dict[feature_name_tea + '_tea']

        if feature_stu.shape != feature_tea.shape and self.model_cfg.FEATURE_KD.get('ALIGN', None):
            feature_tea, feature_stu = self.align_feature_map(
                feature_tea, feature_stu, align_cfg=self.model_cfg.FEATURE_KD.ALIGN
            )

        # whole feature map mimicking
        bs, channel, height, width = feature_tea.shape
        feature_mask = torch.ones([bs, height, width], dtype=torch.float32).cuda()
        if loss_cfg.get('fg_mask', None):
            fg_mask = self.cal_fg_mask_from_gt_boxes_and_spatial_mask(
                batch_dict['gt_boxes'], batch_dict['spatial_mask_tea']
            )
            feature_mask *= fg_mask

        # import matplotlib.pyplot as plt
        # fig, ax = plt.subplots(1, 2)
        # ax[0].imshow(feature_mask[0].cpu().numpy(), vmin=0, vmax=1, interpolation='none')
        # ax[1].imshow(batch_dict['spatial_mask_tea'][0].cpu().numpy(), vmin=0, vmax=1, interpolation='none')
        # plt.show()
        kd_feature_loss_all = self.kd_feature_loss_func(feature_stu, feature_tea)
        kd_feature_loss = (kd_feature_loss_all * feature_mask.unsqueeze(1)).sum() / (feature_mask.sum() * channel + 1e-6)

        kd_feature_loss = kd_feature_loss * loss_cfg.weight
        # print(kd_feature_loss)
        # exit()

        return kd_feature_loss

    def get_feature_kd_loss_rois(self, batch_dict, loss_cfg):

        feature_name = self.model_cfg.FEATURE_KD.FEATURE_NAME
        feature_stu = batch_dict[feature_name]
        feature_name_tea = self.model_cfg.FEATURE_KD.get('FEATURE_NAME_TEA', feature_name)
        feature_tea = batch_dict[feature_name_tea + '_tea']

        feat_height = feature_stu.shape[2]
        feat_height_tea = feature_tea.shape[2]

        bs = feature_stu.shape[0]
        if self.model_cfg.FEATURE_KD.ROI_POOL.ROI == 'gt':
            rois = batch_dict['gt_boxes'].detach()
        elif self.model_cfg.FEATURE_KD.ROI_POOL.ROI == 'tea':
            rois = []
            for b_idx in range(bs):
                cur_pred_tea = batch_dict['decoded_pred_tea'][b_idx]
                pred_scores = cur_pred_tea['pred_scores']
                score_mask = pred_scores > self.model_cfg.FEATURE_KD.ROI_POOL.THRESH
                rois.append(cur_pred_tea['pred_boxes'][score_mask])
        else:
            raise NotImplementedError

        if feature_stu.shape[2] == feat_height_tea:
            voxel_size_stu = self.voxel_size_tea
            feature_map_stride_stu = self.feature_map_stride_tea
        elif feature_stu.shape[2] == feat_height:
            voxel_size_stu = self.voxel_size
            feature_map_stride_stu = self.feature_map_stride
        else:
            raise NotImplementedError

        if feature_tea.shape[2] == feat_height_tea:
            voxel_size_tea = self.voxel_size_tea
            feature_map_stride_tea = self.feature_map_stride_tea
        elif feature_tea.shape[2] == feat_height:
            voxel_size_tea = self.voxel_size
            feature_map_stride_tea = self.feature_map_stride
        else:
            raise NotImplementedError

        num_rois = 0
        for roi in rois:
            num_rois += roi.shape[0]

        if num_rois == 0:
            kd_feature_loss = 0.0
        else:
            roi_feats = self.roi_pool_func(
                feature_stu, rois, voxel_size_stu, feature_map_stride_stu
            )
            roi_feats_tea = self.roi_pool_func(
                feature_tea, rois, voxel_size_tea, feature_map_stride_tea
            )

            kd_feature_loss = loss_cfg.weight * self.kd_feature_loss_func(roi_feats, roi_feats_tea).mean()
            # print('a',kd_feature_loss)

            if loss_cfg.get('GID', None):
                cnt = 0
                kd_feat_rel_loss = 0
                for b_roi in rois:
                    num_roi = (b_roi[:, 3] != 0).sum()
                    cur_roi_feats = roi_feats[cnt:cnt + num_roi].view(num_roi, -1)
                    cur_roi_feats_tea = roi_feats_tea[cnt:cnt + num_roi].view(num_roi, -1)

                    rel_tea = common_utils.pair_distance_gpu(cur_roi_feats_tea, cur_roi_feats_tea)
                    rel_tea /= rel_tea.mean()
                    rel_stu = common_utils.pair_distance_gpu(cur_roi_feats, cur_roi_feats)
                    rel_stu /= rel_stu.mean()

                    kd_feat_rel_loss += torch.nn.functional.smooth_l1_loss(rel_tea, rel_stu)
                    cnt += num_roi

                # print('b',loss_cfg.GID.rel_weight * kd_feat_rel_loss / bs)
                kd_feature_loss += loss_cfg.GID.rel_weight * kd_feat_rel_loss / bs

        return kd_feature_loss

    # def get_feature_kd_loss_point(self, batch_dict, loss_cfg):

    #     # cls_preds_selected_tea = batch_dict['cls_preds_selected_tea']
    #     # cls_preds_selected_stu = batch_dict['cls_preds_selected_stu']

    #     cls_preds_selected_reverse_tea = batch_dict['cls_preds_selected_reverse_tea']
    #     cls_preds_selected_reverse_stu = batch_dict['cls_preds_selected_reverse_stu']
    #     # cls_preds_selected_reverse_3d_stu = batch_dict['cls_preds_selected_reverse_3d_stu']

    #     # print('a', loss_cfg.weight * self.kd_feature_loss_func(cls_preds_selected_stu, cls_preds_selected_tea).mean())
    #     # print('\n')
    #     # print('b', loss_cfg.weight_reverse * self.kd_feature_loss_func(cls_preds_selected_reverse_stu,
    #     #                                                                cls_preds_selected_reverse_tea).mean())
    #     # print('\n')

    #     # kd_feature_loss = loss_cfg.weight * \
    #     #                   self.kd_feature_loss_func(cls_preds_selected_stu, cls_preds_selected_tea).mean() + \
    #     #                   loss_cfg.weight_reverse * \
    #     #                   self.kd_feature_loss_func(cls_preds_selected_reverse_stu,
    #     #                                             cls_preds_selected_reverse_tea).mean()
    #     kd_feature_loss = loss_cfg.weight_reverse * \
    #                       (self.kd_feature_loss_func(cls_preds_selected_reverse_stu,
    #                                                 cls_preds_selected_reverse_tea).mean())

    def get_feature_kd_loss_point(self, batch_dict, loss_cfg):

        # cls_preds_selected_reverse_tea = batch_dict['tea_cls_preds_selected']
        # cls_preds_selected_reverse_stu = batch_dict['stu_cls_preds_selected']
        kd_feature_loss = 0.0
        c = 0
        for bs in range(batch_dict['batch_size']):
            for u,v in zip(batch_dict['tea_cls_preds_selected'][bs], batch_dict['stu_cls_preds_selected'][bs]):
                c += len(u)
                kd_feature_loss += self.kd_feature_loss_func(u, v).sum()                
        kd_feature_loss = kd_feature_loss / torch.clamp_min(torch.tensor(c), min=1.0)
        kd_feature_loss *= loss_cfg.weight_reverse
        # print(kd_feature_loss)

        return kd_feature_loss
    
    def get_former2anchor(self, batch_dict, loss_cfg):

        tea_encode_box = batch_dict['box_selected_tea']
        stu_encode_box = batch_dict['box_selected_stu']
        tea_kd_score = batch_dict['score_selected_tea']
        stu_kd_score = batch_dict['score_selected_stu']
        matched_gt = batch_dict['matched_gt']
        
        if tea_encode_box.numel() == 0:
            return tea_encode_box.sum() * 0
        assert stu_encode_box.size() == tea_encode_box.size()
        assert stu_encode_box.size() == matched_gt.size()
        
        test = stu_encode_box[:, 6:8] * tea_encode_box[:, 6:8]
        test = test.sum(-1).view(-1)
        tea_encode_box[:, 6:8][test < 0] = matched_gt[:, 6:8][test < 0]
        loss = torch.abs(stu_encode_box - tea_encode_box)
        loss *= torch.tensor(loss_cfg.code_weights).cuda()[None, :]

        kd_feature_loss = (loss.sum() / torch.clamp(torch.tensor(loss.shape[0]), min=1.0)) * loss_cfg.reg_weights
        
        if loss_cfg.get('use_cls', False) and loss_cfg.use_cls and loss_cfg.cls_weights > 0.0:
            cls_loss = torch.abs(stu_kd_score - tea_kd_score)
            cls_loss = (cls_loss * loss_cfg.cls_weights).sum() / max(tea_encode_box.shape[0], 1)
            kd_feature_loss += cls_loss

        return kd_feature_loss
    
    def get_cakd(self, batch_dict, loss_cfg):

        
        tea_kd_score = batch_dict['score_selected_tea']
        stu_kd_score = batch_dict['score_selected_stu']
        if 'mask_use_item' in batch_dict:
            mask = batch_dict['mask_use_item']
        else:
            mask = tea_kd_score > loss_cfg.thresh

        cls_loss = torch.abs(tea_kd_score - stu_kd_score) * mask
        kd_feature_loss = cls_loss.sum() / max(mask.sum(), 1)
        kd_feature_loss *= loss_cfg.cls_weights
        # print(kd_feature_loss)

        return kd_feature_loss
    
    def get_feature_kd_loss_point_distiller(self, batch_dict, loss_cfg):

        kd_feature_loss = loss_cfg.weight * batch_dict['kd_loss_point_distiller']
        # print(kd_feature_loss)

        return kd_feature_loss
    
    def get_feature_kd_loss_instkd(self, batch_dict, loss_cfg):

        if loss_cfg.rela_enable:
            if loss_cfg.rela_mode == 'dir':
                rela_feat_stu = batch_dict['rela_features_stu']
                rela_feat_tea = batch_dict['rela_features_tea']
                loss_rela = self.kd_feature_loss_func(rela_feat_stu, rela_feat_tea).mean()

            if loss_cfg.rela_mode == 'div':
                rela_intri_stu = batch_dict['rela_features_stu_intri']
                rela_inter_stu = batch_dict['rela_features_stu_inter']
                rela_intri_tea = batch_dict['rela_features_tea_intri']
                rela_inter_tea = batch_dict['rela_features_tea_inter']
                # print('a', self.kd_feature_loss_func(rela_intri_stu, rela_intri_tea).mean())
                # print('b', self.kd_feature_loss_func(rela_inter_stu, rela_inter_tea).mean())
                # exit()

                loss_rela = loss_cfg.intri_weight * self.kd_feature_loss_func(rela_intri_stu, rela_intri_tea).mean() \
                        + loss_cfg.inter_weight * self.kd_feature_loss_func(rela_inter_stu, rela_inter_tea).mean()

        if loss_cfg.fea_mode == 'dir':
            voxel_feat_tea_global = batch_dict['voxel_features_tea_global']
            voxel_feat_stu_global = batch_dict['voxel_features_stu_global']
            loss_fea = self.kd_feature_loss_func(voxel_feat_stu_global, voxel_feat_tea_global).mean()

        if loss_cfg.fea_mode == 'div':
            voxel_feat_tea_fg = batch_dict['voxel_features_tea_fg']
            voxel_feat_stu_fg = batch_dict['voxel_features_stu_fg']
            voxel_feat_tea_bg = batch_dict['voxel_features_tea_bg']
            voxel_feat_stu_bg = batch_dict['voxel_features_stu_bg']
            loss_fea = loss_cfg.fg_weight * self.kd_feature_loss_func(voxel_feat_stu_fg, voxel_feat_tea_fg).mean() + \
                           loss_cfg.bg_weight * self.kd_feature_loss_func(voxel_feat_stu_bg, voxel_feat_tea_bg).mean()

        # print('a', loss_cfg.fg_weight * self.kd_feature_loss_func(voxel_feat_stu_fg, voxel_feat_tea_fg).mean())
        # print('b', loss_cfg.bg_weight * self.kd_feature_loss_func(voxel_feat_stu_bg, voxel_feat_tea_bg).mean())
        # print('c', loss_rela)
        # print('d', loss_fea)
        # exit()


        if loss_cfg.rela_enable:
            kd_feature_loss = loss_cfg.weight * (loss_rela + loss_fea)
        else:
            kd_feature_loss = loss_cfg.weight * loss_fea


        return kd_feature_loss
    
    def get_bevdistill(self, batch_dict, loss_cfg):

        # TODO: feature kd (dense kd)
        tea_fea = batch_dict['spatial_features_2d_tea']
        stu_fea = batch_dict['spatial_features_2d']
        hm_mask = batch_dict['hm_mask_for_kd']
   
        bs, _, h, w = tea_fea.shape
        fea_loss = torch.abs(tea_fea - stu_fea) * hm_mask
        kd_feature_loss =  fea_loss.sum() / (max(hm_mask.sum(), 1.0))
        kd_feature_loss = loss_cfg.fea_weights * kd_feature_loss
        # print('c',kd_feature_loss)

        # TODO: logit kd (sparse kd)
        tea_encode_box = batch_dict['box_selected_tea']
        stu_encode_box = batch_dict['box_selected_stu']
        mix_weight = batch_dict['loss_weight_total']
        # print(tea_encode_box.shape)
        # exit()
        # print(stu_encode_box.shape)
        tea_kd_score = batch_dict['score_selected_tea']
        stu_kd_score = batch_dict['score_selected_stu']
        

        assert stu_encode_box.size() == tea_encode_box.size()
        box_loss = torch.abs(stu_encode_box - tea_encode_box)
        
        kd_box_loss = (mix_weight * box_loss * loss_cfg.reg_weights).sum() / torch.clamp_min(torch.tensor(tea_encode_box.shape[0]), min=1.0)
        kd_feature_loss += kd_box_loss
        # print('a',kd_box_loss)

        cls_loss = torch.abs(stu_kd_score - tea_kd_score)
        cls_loss = (mix_weight * cls_loss * loss_cfg.cls_weights).sum() / max(tea_encode_box.shape[0], 1)
        # print('b',cls_loss)
        kd_feature_loss += cls_loss

        return kd_feature_loss

