# uncompyle6 version 3.9.3
# Python bytecode version base 3.8.0 (3413)
# Decompiled from: Python 3.12.7 | packaged by Anaconda, Inc. | (main, Oct  4 2024, 13:17:27) [MSC v.1929 64 bit (AMD64)]
# Embedded file name: D:\Paper_Project\DAMSDet\ppdet\modeling\architectures\damsdet.py
# Compiled at: 2025-05-19 21:00:25
# Size of source mod 2**32: 20379 bytes
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from tkinter.constants import SEL_FIRST
import matplotlib.pyplot as plt
import numpy as np
from paddle.vision import transforms
from paddle.vision.transforms import Resize, ToTensor
import paddle
import paddle.nn as nn
from Cython.Compiler.Naming import self_cname
from paddle.nn.initializer import Normal
from .meta_arch import BaseArch
from ppdet.core.workspace import register, create
from paddle_msssim import ssim, ms_ssim
import paddle.vision.transforms as T
from ..backbones.fusionnet import *
import paddle.nn.functional as F

__all__ = [
 "DAMSDet"]
from ..losses.fusion_loss import *
MSELoss = nn.MSELoss()
L1Loss = nn.L1Loss()
import paddle.nn as nn
import paddle
import paddle.nn as nn
import paddle.nn.functional as F


class LearnableFourierEnhance(nn.Layer):
    def __init__(self, in_channels):
        super(LearnableFourierEnhance, self).__init__()

        # 频域前的空间编码
        self.pre_conv = nn.Sequential(
            nn.Conv2D(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2D(in_channels),
            nn.ReLU()
        )

        # 对幅度谱生成可学习权重
        self.amp_conv = nn.Sequential(
            nn.Conv2D(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2D(in_channels),
            nn.ReLU(),
            nn.Conv2D(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

        # 逆变换后的细节整合
        self.post_conv = nn.Sequential(
            nn.Conv2D(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2D(in_channels),
            nn.ReLU()
        )

    def forward(self, x):
        """
        x: [B, C, H, W]
        """
        x_pre = self.pre_conv(x)

        # 2D FFT，转到频域
        fft_feat = paddle.fft.fft2(x_pre)   # complex tensor

        # 幅度和相位
        amp = paddle.abs(fft_feat)
        pha = paddle.angle(fft_feat)

        # 可学习频域权重
        amp_weight = self.amp_conv(amp)
        amp_enhanced = amp * amp_weight

        # 重建复数频谱
        real = amp_enhanced * paddle.cos(pha)
        imag = amp_enhanced * paddle.sin(pha)
        fft_enhanced = paddle.complex(real, imag)

        # 逆FFT回空间域
        ifft_feat = paddle.fft.ifft2(fft_enhanced)
        ifft_feat = paddle.real(ifft_feat)

        # 后处理卷积
        detail_feat = self.post_conv(ifft_feat)

        return detail_feat, amp_weight



class MutualInfoLoss(nn.Layer):

    def __init__(self, in_channels_list=[256, 256, 256], proj_dim=256, temperature=0.07):
        super(MutualInfoLoss, self).__init__()
        self.temperature = temperature

        self.fu_proj = nn.LayerList([
            nn.Sequential(
                nn.Conv2D(c, proj_dim, kernel_size=1),
                nn.BatchNorm2D(proj_dim),
                nn.ReLU()
            ) for c in in_channels_list
        ])

        self.fd_proj = nn.LayerList([
            nn.Sequential(
                nn.Conv2D(c, proj_dim, kernel_size=1),
                nn.BatchNorm2D(proj_dim),
                nn.ReLU()
            ) for c in in_channels_list
        ])

        self.avgpool = nn.AdaptiveAvgPool2D((1, 1))

    def _flatten_feat(self, x):
        # x: [B, C, H, W] -> [B, C]
        x = self.avgpool(x)
        x = paddle.flatten(x, start_axis=1)
        return x

    def _info_nce(self, fu, fd):
        fu = F.normalize(fu, axis=1)
        fd = F.normalize(fd, axis=1)

        logits = paddle.matmul(fu, fd, transpose_y=True) / self.temperature
        labels = paddle.arange(logits.shape[0], dtype='int64')

        loss_fu2fd = F.cross_entropy(logits, labels)
        loss_fd2fu = F.cross_entropy(logits.transpose([1, 0]), labels)

        return 0.5 * (loss_fu2fd + loss_fd2fu)


    def forward(self, fuse_feats, det_feats):
        """
        fuse_feats: list of feature maps, each [B, C, H, W]
        det_feats : list of feature maps, each [B, C, H, W]
        """
        assert len(fuse_feats) == len(det_feats), "fuse_feats and det_feats length must match"

        mi_loss = 0.0
        num_levels = len(fuse_feats)

        for i in range(num_levels):
            fu = self.fu_proj[i](fuse_feats[i])
            fd = self.fd_proj[i](det_feats[i])

            fu = self._flatten_feat(fu)
            fd = self._flatten_feat(fd)

            mi_loss += self._info_nce(fu, fd)

        mi_loss = mi_loss / num_levels
        return mi_loss


class FuseBackbone(nn.Layer):

    def __init__(self):
        super(FuseBackbone, self).__init__()
        self.conv1 = nn.Conv2D(in_channels=1,
          out_channels=64,
          kernel_size=3,
          stride=1,
          padding=1)
        self.bn1 = nn.BatchNorm2D(64)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2D(in_channels=64,
          out_channels=256,
          kernel_size=3,
          stride=1,
          padding=1)
        self.bn2 = nn.BatchNorm2D(256)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2D(in_channels=256,
          out_channels=512,
          kernel_size=3,
          stride=1,
          padding=1)
        self.bn3 = nn.BatchNorm2D(512)
        self.relu3 = nn.ReLU()
        self.conv4 = nn.Conv2D(in_channels=512,
          out_channels=1024,
          kernel_size=3,
          stride=1,
          padding=1)
        self.bn4 = nn.BatchNorm2D(1024)
        self.relu4 = nn.ReLU()
        self.conv5 = nn.Conv2D(in_channels=1024,
          out_channels=2048,
          kernel_size=3,
          stride=1,
          padding=1)
        self.bn5 = nn.BatchNorm2D(2048)
        self.relu5 = nn.ReLU()
        self.conv_fuse1 = nn.Sequential(self.conv1, self.bn1, self.relu1, self.conv2, self.bn2, self.relu2, self.conv3, self.bn3, self.relu3)
        self.conv_fuse2 = nn.Sequential(self.conv1, self.bn1, self.relu1, self.conv2, self.bn2, self.relu2, self.conv3, self.bn3, self.relu3, self.conv4, self.bn4, self.relu4)
        self.conv_fuse3 = nn.Sequential(self.conv1, self.bn1, self.relu1, self.conv2, self.bn2, self.relu2, self.conv3, self.bn3, self.relu3, self.conv4, self.bn4, self.relu4, self.conv5, self.bn5, self.relu5)
        self.global_attention = BaseFeatureExtraction(dim=512, num_heads=8)

    def forward(self, input_fu_backbone, input_ori_feature):
        x1 = self.conv_fuse1(input_fu_backbone[0])
        x2 = self.conv_fuse2(input_fu_backbone[1])
        x3 = self.conv_fuse3(input_fu_backbone[2])
        x = [x1, x2, x3]
        output = [x[i] + input_ori_feature[i] for i in range(len(x))]
        return output


class FuseNeck1(nn.Layer):

    def __init__(self):
        super(FuseNeck1, self).__init__()
        self.conv1 = nn.Conv2D(in_channels=1,
          out_channels=64,
          kernel_size=3,
          stride=1,
          padding=1)
        self.bn1 = nn.BatchNorm2D(64)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2D(in_channels=64,
          out_channels=256,
          kernel_size=3,
          stride=1,
          padding=1)
        self.bn2 = nn.BatchNorm2D(256)
        self.relu2 = nn.ReLU()
        self.conv_fuse1 = nn.Sequential(self.conv1, self.bn1, self.relu1, self.conv2, self.bn2, self.relu2)
        self.conv_fuse2 = nn.Sequential(self.conv1, self.bn1, self.relu1, self.conv2, self.bn2, self.relu2)
        self.conv_fuse3 = nn.Sequential(self.conv1, self.bn1, self.relu1, self.conv2, self.bn2, self.relu2)

    def forward(self, input_fu_list):
        x1 = self.conv_fuse1(input_fu_list[0])
        x2 = self.conv_fuse2(input_fu_list[1])
        x3 = self.conv_fuse3(input_fu_list[2])
        x = [x1, x2, x3]
        return x


class FuseNeck(nn.Layer):

    def __init__(self):
        super(FuseNeck, self).__init__()
        self.conv1 = nn.Conv2D(in_channels=1,
          out_channels=64,
          kernel_size=3,
          stride=1,
          padding=1)
        self.bn1 = nn.BatchNorm2D(64)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2D(in_channels=64,
          out_channels=256,
          kernel_size=3,
          stride=1,
          padding=1)
        self.bn2 = nn.BatchNorm2D(256)
        self.relu2 = nn.ReLU()
        self.conv_fuse1 = nn.Sequential(self.conv1, self.bn1, self.relu1, self.conv2, self.bn2, self.relu2)
        self.conv_fuse2 = nn.Sequential(self.conv1, self.bn1, self.relu1, self.conv2, self.bn2, self.relu2)
        self.conv_fuse3 = nn.Sequential(self.conv1, self.bn1, self.relu1, self.conv2, self.bn2, self.relu2)

    def forward(self, input_fu_list, input_ori_feature):
        x1 = self.conv_fuse1(input_fu_list[0])
        x2 = self.conv_fuse2(input_fu_list[1])
        x3 = self.conv_fuse3(input_fu_list[2])
        x = [x1, x2, x3]
        output = [x[i] + input_ori_feature[i] for i in range(len(x))]
        return output


class FeatureFusion(nn.Layer):

    def __init__(self, inchannel):
        super(FeatureFusion, self).__init__()
        self.fusion_1 = nn.Conv2D(inchannel, inchannel, 1)
        self.fusion_2 = nn.Conv2D(inchannel, inchannel, 1)
        self.fusion_3 = nn.Conv2D(inchannel * 2, 2, 1)

    def forward(self, x1, x2):
        fusion = F.softmax((self.fusion_3(paddle.concat([self.fusion_1(x1), self.fusion_1(x2)], axis=1))), axis=1)
        x1_weight, x2_weight = paddle.split(fusion, num_or_sections=[1, 1], axis=1)
        return x1 * x1_weight + x2 * x2_weight


class attention(nn.Layer):

    def __init__(self, inchannel):
        super(attention, self).__init__()
        self.conv_rgbatt_1 = nn.Conv2D(inchannel, (inchannel // 2), kernel_size=1, stride=1, padding=0, weight_attr=paddle.ParamAttr(initializer=Normal(mean=0.0, std=0.01)))
        self.bn_rgbatt_1 = nn.BatchNorm2D(inchannel // 2)
        self.conv_rgbatt_2 = nn.Conv2D((inchannel // 2), 1, kernel_size=1, stride=1, padding=0, weight_attr=paddle.ParamAttr(initializer=Normal(mean=0.0, std=0.01)))
        self.bn_rgbatt2 = nn.BatchNorm2D(1)
        self.Sigmoid1 = nn.Sigmoid()
        self.fusion_conv = nn.Conv2D((2 * inchannel), inchannel, kernel_size=1, stride=1, padding=0, weight_attr=paddle.ParamAttr(initializer=Normal(mean=0.0, std=0.01)))
        self.conv1 = nn.Conv2D(in_channels=inchannel,
          out_channels=128,
          kernel_size=1,
          stride=1,
          padding=0)
        self.conv2 = nn.Conv2D(in_channels=inchannel,
          out_channels=128,
          kernel_size=1,
          stride=1,
          padding=0)
        self.simam1 = SimAM(inchannel)
        self.simam2 = SimAM(inchannel)

    def forward(self, x1, x2):
        concat = paddle.concat([x1, x2], axis=1)
        concat = self.fusion_conv(concat)
        concat = F.relu(concat)
        fusion_r = x1 + concat
        fusion_i = x2 + concat
        att_vis, vis_body_feats = self.simam1(fusion_r)
        att_ir, ir_body_feats = self.simam2(fusion_i)
        return (
         att_vis, att_ir, vis_body_feats, ir_body_feats)


class attention_ir(nn.Layer):

    def __init__(self, inchannel):
        super(attention_ir, self).__init__()
        self.conv_rgbatt_1 = nn.Conv2D(inchannel, (inchannel // 2), kernel_size=1, stride=1, padding=0, weight_attr=paddle.ParamAttr(initializer=Normal(mean=0.0, std=0.01)))
        self.bn_rgbatt_1 = nn.BatchNorm2D(inchannel // 2)
        self.conv_rgbatt_2 = nn.Conv2D((inchannel // 2), 1, kernel_size=1, stride=1, padding=0, weight_attr=paddle.ParamAttr(initializer=Normal(mean=0.0, std=0.01)))
        self.bn_rgbatt2 = nn.BatchNorm2D(1)
        self.Sigmoid1 = nn.Sigmoid()

    def forward(self, x):
        xr_att = self.conv_rgbatt_1(x)
        xr_att = self.bn_rgbatt_1(xr_att)
        xr_att = F.relu(xr_att, inplace=True)
        xr_att = self.conv_rgbatt2(xr_att)
        xr_att = self.bn_rgbatt2(xr_att)
        xr_att = self.Sigmoid1(xr_att)
        return xr_att


@register
class DAMSDet(BaseArch):
    __category__ = "architecture"
    __inject__ = ["post_process"]
    __shared__ = ["with_mask", "exclude_post_process"]

    def __init__(self, backbone_vis, backbone_ir, transformer='DETRTransformer', detr_head='DETRHead', neck_vis=None, neck_ir=None, post_process='DETRPostProcess', with_mask=False, exclude_post_process=False, loss_balance='normalize', lambda_mi=0.1, dynamic_temp=1.0, min_task_weight=0.1, ema_momentum=0.9):
        super(DAMSDet, self).__init__()
        self.backbone_vis = backbone_vis
        self.backbone_ir = backbone_ir
        self.transformer = transformer
        self.detr_head = detr_head
        self.neck_vis = neck_vis
        self.neck_ir = neck_ir
        self.post_process = post_process
        self.with_mask = with_mask
        self.exclude_post_process = exclude_post_process
        self.fusion_loss = FusionLoss()
        self.BaseFuseLayer = BaseFeatureExtraction(dim=64, num_heads=8)
        self.DetailFuseLayer = DetailFeatureExtraction(num_layers=1)
        self.num = 0
        self.generator = Generator()
        self.w = self.create_parameter(shape=[1], default_initializer=(nn.initializer.Constant(0.3)))
        self.w.stop_gradient = False
        self.fuse_backbone = FuseBackbone()
        self.fuse_neck = FuseNeck()
        self.fuse_neck1 = FuseNeck1()
        self.feature_fusion = FeatureFusion(256)
        self.attention1 = attention(512)
        self.attention2 = attention(1024)
        self.attention3 = attention(2048)
        self.attention = [self.attention1, self.attention2, self.attention3]
        self.mi_loss_fn = MutualInfoLoss(in_channels_list=[256, 256, 256], proj_dim=256, temperature=0.07)
        self.lambda_mi = lambda_mi
        self.dynamic_temp = dynamic_temp
        self.min_task_weight = min_task_weight
        self.ema_momentum = ema_momentum
        self.eps = 1e-6
        self.prev_fusion_loss = None
        self.prev_det_loss = None
        self.loss_weight_logits = self.create_parameter(shape=[2], default_initializer=nn.initializer.Constant(0.0))
        self.loss_weight_logits.stop_gradient = False


    def build_det_semantic_feats(self, vis_body_feats, ir_body_feats):
        det_semantic_feats = []
        for i in range(len(vis_body_feats)):
            det_feat = 0.5 * (vis_body_feats[i] + ir_body_feats[i])
            det_semantic_feats.append(det_feat)
        return det_semantic_feats

    def compute_dynamic_weights(self, fusion_loss, det_loss):
        fusion_loss_detach = fusion_loss.detach()
        det_loss_detach = det_loss.detach()

        if self.prev_fusion_loss is None or self.prev_det_loss is None:
            self.prev_fusion_loss = fusion_loss_detach
            self.prev_det_loss = det_loss_detach
        else:
            m = self.ema_momentum
            self.prev_fusion_loss = m * self.prev_fusion_loss + (1.0 - m) * fusion_loss_detach
            self.prev_det_loss = m * self.prev_det_loss + (1.0 - m) * det_loss_detach

        # 用“当前/历史EMA”归一化后做softmax，避免长期卡在固定比例
        norm_fusion = paddle.squeeze(fusion_loss_detach / (self.prev_fusion_loss + self.eps))
        norm_det = paddle.squeeze(det_loss_detach / (self.prev_det_loss + self.eps))
        dynamic_logits = paddle.log(paddle.stack([norm_fusion, norm_det]) + self.eps) / max(self.dynamic_temp, self.eps)
        logits = dynamic_logits + self.loss_weight_logits
        weights = F.softmax(logits, axis=0)

        alpha_t = weights[0]
        beta_t = weights[1]

        # 轻度约束，避免极端情况下某一分支完全失去梯度
        alpha_t = paddle.clip(alpha_t, self.min_task_weight, 1.0 - self.min_task_weight)
        beta_t = paddle.clip(beta_t, self.min_task_weight, 1.0 - self.min_task_weight)
        norm = alpha_t + beta_t + self.eps
        alpha_t = alpha_t / norm
        beta_t = beta_t / norm
        return alpha_t, beta_t


    @classmethod
    def from_config(cls, cfg, *args, **kwargs):
        backbone_vis = create(cfg["backbone_vis"])
        backbone_ir = create(cfg["backbone_ir"])
        kwargs = {"input_shape": (backbone_vis.out_shape)}
        neck_vis = create((cfg["neck_vis"]), **kwargs) if cfg["neck_vis"] else None
        neck_ir = create((cfg["neck_ir"]), **kwargs) if cfg["neck_ir"] else None
        if neck_vis is not None:
            kwargs = {"input_shape": (neck_vis.out_shape)}
        transformer = create((cfg["transformer"]), **kwargs)
        kwargs = {'hidden_dim':transformer.hidden_dim,
         'nhead':transformer.nhead,
         'input_shape':backbone_vis.out_shape}
        detr_head = create((cfg["detr_head"]), **kwargs)
        return {
         'backbone_vis': backbone_vis,
         'backbone_ir': backbone_ir,
         'transformer': transformer,
         'detr_head': detr_head,
         'neck_vis': neck_vis,
         'neck_ir': neck_ir,
         'lambda_mi': cfg.get('lambda_mi', 0.1),
         'dynamic_temp': cfg.get('dynamic_temp', 1.0),
         'min_task_weight': cfg.get('min_task_weight', 0.1),
         'ema_momentum': cfg.get('ema_momentum', 0.9)}

    def show_muli_channel(self, feature_map, channel_idx):
        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        axes = axes.flatten()
        for i in range(channel_idx):
            selected_channel = feature_map[(0, i, None[:None], None[:None])]
            axes[i].imshow(selected_channel, cmap="viridis")
            axes[i].set_title(f"Channel {i}")
            axes[i].axis("off")
        else:
            plt.tight_layout()
            plt.show()

    def show_all_channel(self, feature_map, channel_idx):
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(16, 16, figsize=(16, 16))
        axes = axes.flatten()

        for i in range(channel_idx):
            selected_channel = feature_map[0, i, :, :]  # ✅ 正确取法
            selected_channel = selected_channel.detach().cpu().numpy()  # 如果是tensor

            axes[i].imshow(selected_channel, cmap="viridis")
            axes[i].axis("off")

        plt.tight_layout()
        plt.show()



    def RGB2YCrCb(self, input_im):
        r = input_im[:, 0:1, :, :]
        g = input_im[:, 1:2, :, :]
        b = input_im[:, 2:3, :, :]

        y = 0.299 * r + 0.587 * g + 0.114 * b
        return y


    def _forward(self):
        transforms_ir = T.Compose([
         T.Grayscale(1),
         T.ToTensor()])
        transforms_vis = T.Compose([
         T.ToTensor()])
        inputs_ir_fu_list = [
            paddle.unsqueeze(transforms_ir(self.inputs["ir_image"][i]), axis=0)
            for i in range(len(self.inputs["ir_image"]))
        ]

        inputs_vis_fu_list = [
            paddle.unsqueeze(transforms_vis(self.inputs["vis_image"][i]), axis=0)
            for i in range(len(self.inputs["vis_image"]))
        ]

        data_IR = paddle.concat(inputs_ir_fu_list, axis=0)
        data_VIS = paddle.concat(inputs_vis_fu_list, axis=0)
        data_VIS = self.RGB2YCrCb(data_VIS)
        vis_body_feats = self.backbone_vis(self.inputs, 1)
        ir_body_feats = self.backbone_ir(self.inputs, 2)
        h1, w1 = vis_body_feats[0].shape[2:]
        h2, w2 = vis_body_feats[1].shape[2:]
        h3, w3 = vis_body_feats[2].shape[2:]
        inp_vis_Y_1 = paddle.nn.functional.interpolate(data_VIS, size=[h1, w1], mode="nearest", align_corners=False)
        inp_vis_Y_2 = paddle.nn.functional.interpolate(data_VIS, size=[h2, w2], mode="nearest", align_corners=False)
        inp_vis_Y_3 = paddle.nn.functional.interpolate(data_VIS, size=[h3, w3], mode="nearest", align_corners=False)
        input_vis_fu_list = [inp_vis_Y_1, inp_vis_Y_2, inp_vis_Y_3]
        inp_ir_Y_1 = paddle.nn.functional.interpolate(data_IR, size=[h1, w1], mode="nearest", align_corners=False)
        inp_ir_Y_2 = paddle.nn.functional.interpolate(data_IR, size=[h2, w2], mode="nearest", align_corners=False)
        inp_ir_Y_3 = paddle.nn.functional.interpolate(data_IR, size=[h3, w3], mode="nearest", align_corners=False)
        input_ir_fu_list = [inp_ir_Y_1, inp_ir_Y_2, inp_ir_Y_3]
        fusion_loss = 0.0
        data_fuse_list = []
        vis_body_feats_2 = []
        ir_body_feats_2 = []
        for i in range(len(input_vis_fu_list)):
            att_vis, att_ir, vis_body, ir_body = self.attention[i](vis_body_feats[i], ir_body_feats[i])
            data_fuse = self.generator(input_vis_fu_list[i], input_ir_fu_list[i], att_vis, att_ir)
            data_fuse_list.append(data_fuse)
            grad_VIS_y, grad_VIS_x = spatial_gradient(input_vis_fu_list[i])
            grad_VIS_hat_y, grad_VIS_hat_x = spatial_gradient(data_fuse)
            grad_ir_y, grad_ir_x = spatial_gradient(input_ir_fu_list[i])
            grad_ir_hat_y, grad_ir_hat_x = spatial_gradient(data_fuse)
            Gradient_loss_y = F.l1_loss(grad_VIS_y, grad_VIS_hat_y)
            Gradient_loss_x = F.l1_loss(grad_VIS_x, grad_VIS_hat_x)
            Gradient_loss_vis = Gradient_loss_y + Gradient_loss_x
            Gradient_loss_y = F.l1_loss(grad_ir_y, grad_ir_hat_y)
            Gradient_loss_x = F.l1_loss(grad_ir_x, grad_ir_hat_x)
            Gradient_loss_ir = Gradient_loss_y + Gradient_loss_x
            Gradient_loss = Gradient_loss_vis + Gradient_loss_ir
            mse_loss_V = 5.0 * ssim(input_vis_fu_list[i], data_fuse) + MSELoss(input_vis_fu_list[i], data_fuse)
            mse_loss_I = 5.0 * ssim(input_ir_fu_list[i], data_fuse) + MSELoss(input_ir_fu_list[i], data_fuse)
            fuse_loss, _, _ = self.fusion_loss(input_vis_fu_list[i], input_ir_fu_list[i], data_fuse)
            fusion_loss += 1.0 * mse_loss_V + 1.0 * mse_loss_I + fuse_loss + 5.0 * Gradient_loss
            vis_body_feats_2.append(vis_body)
            ir_body_feats_2.append(ir_body)
        vis_body_feats_ = self.fuse_backbone(data_fuse_list, vis_body_feats_2)
        ir_body_feats_ = self.fuse_backbone(data_fuse_list, ir_body_feats_2)
        fusion_loss =  0.1*fusion_loss
        fusion_loss = fusion_loss.unsqueeze(0)
        if self.neck_vis is not None:
            vis_body_feats = self.neck_vis(vis_body_feats_)
            ir_body_feats = self.neck_ir(ir_body_feats_)

        pad_mask = self.inputs.get("pad_mask", None)
        data_fuse_list = self.fuse_neck1(data_fuse_list)
        out_transformer = self.transformer (data_fuse_list, vis_body_feats, ir_body_feats, pad_mask, self.inputs)
        if self.training:
            detr_losses = self.detr_head(out_transformer, None, self.inputs)
            det_loss = paddle.add_n([v for k, v in detr_losses.items() if "log" not in k])
            alpha_t, beta_t = self.compute_dynamic_weights(fusion_loss, det_loss)
            total_loss = alpha_t * fusion_loss + beta_t * det_loss
            detr_losses["fusion_loss"] = fusion_loss.reshape([1])
            detr_losses["alpha_t"] = alpha_t.reshape([1])
            detr_losses["beta_t"] = beta_t.reshape([1])
            detr_losses["det_loss"] = det_loss.reshape([1])
            detr_losses["loss"] = total_loss
            return detr_losses
        else:
            preds = self.detr_head(out_transformer, None)
            if self.exclude_post_process:
                bbox, bbox_num, mask = preds
            else:
                bbox, bbox_num, mask = self.post_process(
                    preds, self.inputs['im_shape'], self.inputs['scale_factor'],
                    paddle.shape(self.inputs['vis_image'])[2:])

            output = {'bbox': bbox, 'bbox_num': bbox_num}
            if self.with_mask:
                output['mask'] = mask
            return output

    def get_loss(self):
        return self._forward()

    def get_pred(self):
        return self._forward()
