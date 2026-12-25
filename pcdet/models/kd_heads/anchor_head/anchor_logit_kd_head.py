import torch

from pcdet.models.kd_heads.kd_head import KDHeadTemplate
from pcdet.utils import loss_utils


class AnchorLogitKDHead(KDHeadTemplate):
    def __init__(self, model_cfg, dense_head):
        super(AnchorLogitKDHead, self).__init__(model_cfg, dense_head)

    def build_logit_kd_loss(self):
        # logit kd cls loss
        if self.model_cfg.KD_LOSS.HM_LOSS.type in ['FocalLoss']:
            self.kd_hm_loss_func = loss_utils.SigmoidFocalClassificationLoss(alpha=0.25, gamma=2.0)
        elif self.model_cfg.KD_LOSS.HM_LOSS.type in ['SmoothL1Loss', 'MSELoss']:
            self.kd_hm_loss_func = getattr(torch.nn, self.model_cfg.KD_LOSS.HM_LOSS.type)(reduction='none')
        else:
            raise NotImplementedError

        # logit kd regression loss
        if self.model_cfg.KD_LOSS.REG_LOSS.type == 'WeightedSmoothL1Loss':
            self.kd_reg_loss_func = getattr(loss_utils, self.model_cfg.KD_LOSS.REG_LOSS.type)(
                code_weights=self.model_cfg.KD_LOSS.REG_LOSS.code_weights
            )
        else:
            raise NotImplementedError

        # direction loss
        # self.kd_dir_loss_func = loss_utils.WeightedCrossEntropyLoss()

    def cal_anchor_weight(self, box_pred_tea):
        box_reg_targets = self.dense_head.forward_ret_dict['box_reg_targets']
        box_cls_labels = self.dense_head.forward_ret_dict['box_cls_labels']
        batch_size = int(box_pred_tea.shape[0])

        positives = box_cls_labels > 0
        reg_weights = positives.float()
        pos_normalizer = positives.sum(1, keepdim=True).float()
        reg_weights /= torch.clamp(pos_normalizer, min=1.0)

        box_preds_tea = box_pred_tea.view(batch_size, -1,
                                           box_pred_tea.shape[-1] // self.dense_head.num_anchors_per_location)

        box_preds_sin, reg_targets_sin = self.add_sin_difference(box_preds_tea, box_reg_targets)
        loc_loss_src = self.kd_reg_loss_func(box_preds_sin, reg_targets_sin, weights=reg_weights)  # [N, M]
        loc_loss_sum = loc_loss_src.sum(-1)
        loc_loss_exp = torch.sigmoid(1e5*loc_loss_sum)
        # loc_loss_exp = loc_loss_sum
        loc_loss_exp_max = loc_loss_exp.max(-1)[0].unsqueeze(-1).repeat(1, loc_loss_exp.shape[1])
        loc_loss_exp_norm = (loc_loss_exp - 0.5) / (loc_loss_exp_max - 0.5)
        # loc_loss_exp_norm = (loc_loss_exp) / (loc_loss_exp_max)
        weight = loc_loss_exp_norm
        weight = weight * positives.float()

        return weight
    
    def get_logit_kd_loss(self, batch_dict, tb_dict):
        if self.model_cfg.LOGIT_KD.MODE == 'raw_pred':
            kd_logit_loss, tb_dict = self.get_logit_kd_loss_raw(batch_dict, tb_dict)
        elif self.model_cfg.LOGIT_KD.MODE == 'raw_pred_for_hete':
            kd_logit_loss, tb_dict = self.get_kd_loss_with_raw_prediction_hete(batch_dict, tb_dict)
        else:
            raise NotImplementedError

        return kd_logit_loss, tb_dict
    

    def get_kd_loss_with_raw_prediction_hete(self, batch_dict, tb_dict):
        loss_cfg = self.model_cfg.KD_LOSS
        self.num_anchor = 6
        self.h = 188
        self.w = 188

        cls_pred_stu = batch_dict['batch_cls_preds']
        box_pred_stu = batch_dict['batch_box_preds']

        bs, _, cls_num = cls_pred_stu.shape
        cls_pred_stu = cls_pred_stu.reshape(bs, self.h, self.w, self.num_anchor, cls_num)
        _, _, code_num = box_pred_stu.shape
        box_pred_stu = box_pred_stu.reshape(bs, self.h, self.w, self.num_anchor, code_num)
        

        cls_pred_stu, idx_max_cls = cls_pred_stu.max(-2)
        idx_max_cls = idx_max_cls.unsqueeze(-1).expand(-1, -1, -1, -1, box_pred_stu.size(-1))
        box_pred_stu = torch.gather(box_pred_stu, dim=-2, index=idx_max_cls.permute(0, 1, 2, 3, 4))

        cls_pred_stu = cls_pred_stu.permute(0,3,1,2).view(bs, cls_num, -1)
        box_pred_stu = box_pred_stu.permute(3,0,4,1,2).view(cls_num, bs, code_num, -1)
        
        pred_tea = batch_dict['pred_tea']

        stu_hm_select = []
        tea_hm_select = []
        stu_box_select = []
        tea_box_select = []
        for b in range(bs):
            cur_cls_idx = pred_tea['top_proposals_class'][b]
            cur_pos_idx = pred_tea['top_proposals_index'][b]
            cur_stu_hm = cls_pred_stu[b][cur_cls_idx, cur_pos_idx].sigmoid()
            # cur_tea_hm = pred_tea['heatmap'][b][cur_cls_idx, torch.arange(pred_tea['heatmap'].shape[-1])].sigmoid()
            cur_tea_hm = batch_dict['final_box_dicts'][b]['pred_scores']
            # print(cur_tea_hm.min(), cur_tea_hm.max())
            # exit()
            stu_hm_select.append(cur_stu_hm[None, :])
            tea_hm_select.append(cur_tea_hm[None, :])

            cur_stu_box = box_pred_stu[cur_cls_idx, b, :, cur_pos_idx].t()
            
            # ['center', 'center_z', 'dim', 'rot', 'vel']
            # print(batch_dict['final_box_dicts'][0]['pred_boxes'].shape)
            cur_tea_box = batch_dict['final_box_dicts'][b]['pred_boxes'].t()
            # cur_tea_box = torch.cat(
            #     [pred_tea['center'][b], pred_tea['height'][b], 
            #     pred_tea['dim'][b], pred_tea['rot'][b][1, :][None, :], 
            #     pred_tea['rot'][b][0, :][None, :]], dim=0 
            # )
            stu_box_select.append(cur_stu_box[None, :])
            tea_box_select.append(cur_tea_box[None, :])

        stu_hm_select = torch.cat(stu_hm_select, dim=0).view(-1)
        tea_hm_select = torch.cat(tea_hm_select, dim=0).view(-1)


        if loss_cfg.HM_LOSS.thresh > 0.0:
            mask = tea_hm_select > loss_cfg.HM_LOSS.thresh
            stu_hm_select *= mask
            tea_hm_select *= mask
            kd_hm_loss_all = self.kd_hm_loss_func(stu_hm_select, tea_hm_select)
            kd_hm_loss_all = loss_cfg.HM_LOSS.weight * (kd_hm_loss_all.sum() / mask.sum())
        else:
            kd_hm_loss_all = self.kd_hm_loss_func(stu_hm_select, tea_hm_select)
            kd_hm_loss_all = loss_cfg.HM_LOSS.weight * (kd_hm_loss_all.sum() / len(stu_hm_select))

        if loss_cfg.REG_LOSS.weight == 0:
            # print(kd_hm_loss_all)
            tb_dict['kd_hm_ls'] = kd_hm_loss_all if isinstance(kd_hm_loss_all, float) else kd_hm_loss_all.item()

            return kd_hm_loss_all, tb_dict

        stu_box_select = torch.cat(stu_box_select, dim=0).permute(0, 2, 1)
        tea_box_select = torch.cat(tea_box_select, dim=0).permute(0, 2, 1)
        center = tea_box_select[:, :, :2]
        center_int = center.int()
        center_int_float = center_int.float()
        tea_box_select[:, :, :2] = tea_box_select[:, :, :2] - center_int_float

        if loss_cfg.HM_LOSS.thresh > 0.0:
            mask = mask.reshape(bs, -1).unsqueeze(-1)
            stu_box_select *= mask
            tea_box_select *= mask

        kd_reg_loss_raw = torch.abs(stu_box_select - tea_box_select)
        kd_reg_loss_raw = kd_reg_loss_raw.transpose(2, 0)
        kd_reg_loss_raw = torch.sum(kd_reg_loss_raw, dim=2)
        kd_reg_loss_raw = torch.sum(kd_reg_loss_raw, dim=1)
        if loss_cfg.HM_LOSS.thresh > 0.0:
            num = mask.sum()
        else:
            num = torch.tensor(stu_box_select.shape[0]*stu_box_select.shape[1])
        kd_reg_loss_raw = kd_reg_loss_raw / torch.clamp_min(num, min=1.0)
        kd_reg_loss_raw = (kd_reg_loss_raw * kd_reg_loss_raw.new_tensor(loss_cfg.REG_LOSS.code_weights)).sum()
        kd_reg_loss_all = loss_cfg.REG_LOSS.weight * kd_reg_loss_raw

        kd_loss = kd_hm_loss_all + kd_reg_loss_all

        tb_dict['kd_hm_ls'] = kd_hm_loss_all if isinstance(kd_hm_loss_all, float) else kd_hm_loss_all.item()
        tb_dict['kd_loc_ls'] = kd_reg_loss_all if isinstance(kd_reg_loss_all, float) else kd_reg_loss_all.item()
        # print(kd_hm_loss_all)
        # print(kd_reg_loss_all)

        kd_loss = kd_hm_loss_all + kd_reg_loss_all

        return kd_loss, tb_dict



    def get_logit_kd_loss_raw(self, batch_dict, tb_dict):
        loss_cfg = self.model_cfg.KD_LOSS
        cls_pred_stu = self.dense_head.forward_ret_dict['cls_preds']
        box_pred_stu = self.dense_head.forward_ret_dict['box_preds']
        # dir_pred_stu = self.dense_head.forward_ret_dict['dir_cls_preds']

        cls_pred_tea = batch_dict['cls_preds_tea']
        box_pred_tea = batch_dict['box_preds_tea']
        # dir_pred_tea = batch_dict['dir_cls_preds_tea']

        kd_hm_loss = 0
        kd_reg_loss = 0
        # kd_dir_loss = 0

        assert cls_pred_stu.shape == cls_pred_tea.shape

        bs, height, width, n_anchor = cls_pred_stu.shape

        # classification loss
        if loss_cfg.HM_LOSS.weight == 0:
            kd_hm_loss_raw = 0
        elif loss_cfg.HM_LOSS.type in ['SmoothL1Loss', 'MSELoss']:
            if loss_cfg.HM_LOSS.sigmoid:
                cls_pred_tea = self.sigmoid(cls_pred_tea)
                cls_pred_stu = self.sigmoid(cls_pred_stu)

            kd_hm_loss_all = self.kd_hm_loss_func(cls_pred_stu, cls_pred_tea)

            mask = torch.ones([bs, height, width], dtype=torch.float32).cuda()
            if loss_cfg.HM_LOSS.get('fg_mask_spatial', None):
                fg_mask_spatial = self.cal_fg_mask_from_gt_boxes_and_spatial_mask(
                    batch_dict['gt_boxes'], batch_dict['spatial_mask_tea']
                ).float()

                if loss_cfg.HM_LOSS.get('soft_mask', None):
                    fg_mask_spatial *= cls_pred_tea.max(dim=-1)[0]

                mask *= fg_mask_spatial

            if loss_cfg.HM_LOSS.get('fg_mask_anchor', None):
                fg_mask_anchor = self.cal_fg_mask_from_gt_anchors(
                    self.dense_head.forward_ret_dict['box_cls_labels'],
                    anchor_shape=cls_pred_stu.shape,
                    num_anchor=self.dense_head.num_anchors_per_location,
                    count_ignore=loss_cfg.HM_LOSS.count_ignore
                ).float()
                if loss_cfg.HM_LOSS.get('soft_mask', None):
                    fg_mask_anchor *= cls_pred_tea.max(dim=-1)[0]
                mask *= fg_mask_anchor

            if loss_cfg.HM_LOSS.get('tea_mask_anchor', None):
                tea_mask_anchor = (cls_pred_tea.max(dim=-1)[0] > loss_cfg.HM_LOSS.thresh).float()
                mask *= tea_mask_anchor

            kd_hm_loss_raw = (kd_hm_loss_all * mask.unsqueeze(3)).sum() / (mask.sum() + 1e-6)
        else:
            raise NotImplementedError

        kd_hm_loss += loss_cfg.HM_LOSS.weight * kd_hm_loss_raw

        # localization loss
        if loss_cfg.REG_LOSS.weight == 0:
            kd_reg_loss_raw = 0
        elif loss_cfg.REG_LOSS.type == 'WeightedSmoothL1Loss':
            kd_reg_loss_raw = self.cal_kd_reg_loss(box_pred_stu, box_pred_tea)
        else:
            raise NotImplementedError
        kd_reg_loss += loss_cfg.REG_LOSS.weight * kd_reg_loss_raw

        # TODO: dir loss

        tb_dict['kd_hm_ls'] = kd_hm_loss if isinstance(kd_hm_loss, float) else kd_hm_loss.item()
        tb_dict['kd_loc_ls'] = kd_reg_loss if isinstance(kd_reg_loss, float) else kd_reg_loss.item()

        kd_loss = kd_hm_loss + kd_reg_loss

        return kd_loss, tb_dict

    def cal_kd_reg_loss(self, box_preds_stu, box_preds_tea):
        #add
        # weight_reg_obj = self.cal_anchor_weight(box_preds_tea)

        box_cls_labels = self.dense_head.forward_ret_dict['box_cls_labels']
        batch_size = int(box_preds_stu.shape[0])

        positives = box_cls_labels > 0
        reg_weights = positives.float()
        pos_normalizer = positives.sum(1, keepdim=True).float()
        reg_weights /= torch.clamp(pos_normalizer, min=1.0)

        box_preds_stu = box_preds_stu.view(batch_size, -1,
                                           box_preds_stu.shape[-1] // self.dense_head.num_anchors_per_location)
        box_preds_tea = box_preds_tea.view(batch_size, -1,
                                           box_preds_tea.shape[-1] // self.dense_head.num_anchors_per_location)

        # sin(a - b) = sinacosb-cosasinb
        box_preds_stu_sin, box_preds_tea_sin = self.add_sin_difference(box_preds_stu, box_preds_tea)
        kd_reg_loss_raw = self.kd_reg_loss_func(box_preds_stu_sin, box_preds_tea_sin, weights= reg_weights)  # [N, M]

        kd_reg_loss_raw = kd_reg_loss_raw.sum() / batch_size

        return kd_reg_loss_raw
