# uncompyle6 version 3.9.3
# Python bytecode version base 3.8.0 (3413)
# Decompiled from: Python 3.12.7 | packaged by Anaconda, Inc. | (main, Oct  4 2024, 13:17:27) [MSC v.1929 64 bit (AMD64)]
# Embedded file name: D:\Paper_Project\DAMSDet\ppdet\modeling\backbones\fusionnet.py
# Compiled at: 2025-05-19 21:05:40
# Size of source mod 70.4_97.9_81.9**32: 21669 bytes
import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle import ParamAttr
import paddle
import paddle.nn as nn
from einops import rearrange
from ppdet.core.workspace import register, serializable
import time

paddle.set_device("gpu" if paddle.is_compiled_with_cuda() else "cpu")

class SimAM(nn.Layer):

    def __init__(self, in_channels, e_lambda=0.0001):
        super(SimAM, self).__init__()
        self.conv = nn.Conv2D(in_channels=in_channels,
          out_channels=128,
          kernel_size=1,
          stride=1,
          padding=0)
        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda

    def __repr__(self):
        s = self.__class__.__name__ + "("
        s += "lambda=%f)" % self.e_lambda
        return s

    @staticmethod
    def get_module_name():
        return "simam"

    def forward(self, x):
        b, c, h, w = x.shape
        n = w * h - 1
        x_minus_mu_square = (x - x.mean(axis=[2, 3], keepdim=True)).pow(2)
        y_1 = x_minus_mu_square / (4 * (x_minus_mu_square.sum(axis=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        y = x * self.activaton(y_1)
        att_y = self.activaton(self.conv(y_1))
        return (att_y, y)


class ModelWithCheckpoint(nn.Layer):

    def __init__(self):
        super(ModelWithCheckpoint, self).__init__()

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return x


def drop_path(x, drop_prob: float=0.0, training: bool=False):
    return drop_prob == 0.0 or training or x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1, ) * (x.ndim - 1)
    random_tensor = keep_prob + paddle.rand(shape, dtype=(x.dtype), device=(x.device))
    random_tensor.floor_()
    output = x / keep_prob * random_tensor
    return output


class DropPath(nn.Layer):

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class AttentionBase(nn.Layer):

    def __init__(self, dim, num_heads=8, qkv_bias=False):
        super(AttentionBase, self).__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = self.create_parameter(shape=[num_heads, 1, 1], default_initializer=(nn.initializer.Constant(1.0)))
        self.qkv1 = nn.Conv2D(in_channels=dim, out_channels=(dim * 3), kernel_size=1, bias_attr=qkv_bias)
        self.qkv2 = nn.Conv2D(in_channels=(dim * 3), out_channels=(dim * 3), kernel_size=3, padding=1, bias_attr=qkv_bias)
        self.proj = nn.Conv2D(in_channels=dim, out_channels=dim, kernel_size=1, bias_attr=qkv_bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv2(self.qkv1(x))
        q, k, v = paddle.split(qkv, num_or_sections=3, axis=1)
        q = paddle.reshape(q, shape=[b, self.num_heads, c // self.num_heads, h * w])
        k = paddle.reshape(k, shape=[b, self.num_heads, c // self.num_heads, h * w])
        v = paddle.reshape(v, shape=[b, self.num_heads, c // self.num_heads, h * w])
        q = F.normalize(q, axis=(-1))
        k = F.normalize(k, axis=(-1))
        attn = paddle.matmul(q, paddle.transpose(k, perm=[0, 1, 3, 2])) * self.scale
        attn = F.softmax(attn, axis=(-1))
        out = paddle.matmul(attn, v)
        out = paddle.reshape(out, shape=[b, self.num_heads * (c // self.num_heads), h, w])
        out = self.proj(out)
        return out


class Mlp(nn.Layer):

    def __init__(self, in_features, hidden_features=None, ffn_expansion_factor=2, bias=False):
        super(Mlp, self).__init__()
        hidden_features = int(in_features * ffn_expansion_factor)
        self.project_in = nn.Conv2D(in_channels=in_features, out_channels=(hidden_features * 2), kernel_size=1, bias_attr=bias)
        self.dwconv = nn.Conv2D(in_channels=(hidden_features * 2), out_channels=(hidden_features * 2), kernel_size=3, stride=1, padding=1, groups=hidden_features, bias_attr=bias)
        self.project_out = nn.Conv2D(in_channels=hidden_features, out_channels=(4 * in_features), kernel_size=1, bias_attr=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = paddle.chunk((self.dwconv(x)), 2, axis=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class BaseFeatureExtraction(nn.Layer):

    def __init__(self, dim, num_heads, ffn_expansion_factor=1.0, qkv_bias=False):
        super(BaseFeatureExtraction, self).__init__()
        self.norm1 = LayerNorm(dim, "WithBias")
        self.attn = AttentionBase(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = LayerNorm(dim, "WithBias")
        self.mlp = Mlp(in_features=dim, ffn_expansion_factor=ffn_expansion_factor)
        self.conv = nn.Conv2D(in_channels=32, out_channels=128, kernel_size=1, bias_attr=False)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = self.conv(x) + self.mlp(self.norm2(x))
        return x


class ReflectionPad2d(paddle.nn.Layer):

    def __init__(self, padding):
        super(ReflectionPad2d, self).__init__()
        self.padding = padding

    def forward(self, x):
        return F.pad(x, pad=([self.padding] * 4), mode="reflect")


class InvertedResidualBlock(nn.Layer):

    def __init__(self, inp, oup, expand_ratio):
        super(InvertedResidualBlock, self).__init__()
        hidden_dim = int(inp * expand_ratio)
        self.bottleneckBlock = nn.Sequential(nn.Conv2D(inp, hidden_dim, 1, bias_attr=False), nn.ReLU6(), ReflectionPad2d(1), nn.Conv2D(hidden_dim, hidden_dim, 3, groups=hidden_dim, bias_attr=False), nn.ReLU6(), nn.Conv2D(hidden_dim, oup, 1, bias_attr=False))

    def forward(self, x):
        return self.bottleneckBlock(x)


class OverlapPatchEmbed(nn.Layer):

    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()
        self.proj = nn.Conv2D(in_c, embed_dim, kernel_size=3, stride=1,
          padding=1,
          bias_attr=bias)

    def forward(self, x):
        x = self.proj(x)
        return x


class TransformerBlock(nn.Layer):

    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class DetailNode(nn.Layer):

    def __init__(self):
        super(DetailNode, self).__init__()
        self.theta_phi = InvertedResidualBlock(inp=32, oup=32, expand_ratio=2)
        self.theta_rho = InvertedResidualBlock(inp=32, oup=32, expand_ratio=2)
        self.theta_eta = InvertedResidualBlock(inp=32, oup=32, expand_ratio=2)
        self.shffleconv = nn.Conv2D(64, 64, kernel_size=1, stride=1, padding=0, bias_attr=True)

    def separateFeature(self, x):
        z1, z2 = paddle.split(x, num_or_sections=2, axis=1)
        return (z1, z2)

    def forward(self, z1, z2):
        z1, z2 = self.separateFeature(self.shffleconv(paddle.concat([z1, z2], axis=1)))
        z2 = z2 + self.theta_phi(z1)
        z1 = z1 * paddle.exp(self.theta_rho(z2)) + self.theta_eta(z2)
        return (
         z1, z2)


class DetailFeatureExtraction(nn.Layer):

    def __init__(self, num_layers=3):
        super(DetailFeatureExtraction, self).__init__()
        INNmodules = [DetailNode() for _ in range(num_layers)]
        self.net = (nn.Sequential)(*INNmodules)

    def forward(self, x):
        c = x.shape[1]
        z1, z2 = x[:, :c // 2], x[:, c // 2:]
        for layer in self.net:
            z1, z2 = layer(z1, z2)
        else:
            return paddle.concat([z1, z2], axis=1)


def to_3d(x):
    return rearrange(x, "b c h w -> b (h w) c")


def to_4d(x, h, w):
    return rearrange(x, "b (h w) c -> b c h w", h=h, w=w)


class BiasFree_LayerNorm(nn.Layer):

    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (
             normalized_shape,)
        self.weight = self.create_parameter(shape=[normalized_shape], dtype="float32", default_initializer=(nn.Initializer()))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = paddle.var(x, axis=(-1), keepdim=True, unbiased=False)
        return x / paddle.sqrt(sigma + 1e-05) * self.weight


class WithBias_LayerNorm(nn.Layer):

    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (
             normalized_shape,)
        self.normalized_shape = normalized_shape
        self.weight = self.create_parameter(shape=normalized_shape,
          dtype="float32",
          default_initializer=(nn.initializer.Constant(1.0)))
        self.bias = self.create_parameter(shape=normalized_shape,
          dtype="float32",
          default_initializer=(nn.initializer.Constant(0.0)))

    def forward(self, x):
        mu = paddle.mean(x, axis=(-1), keepdim=True)
        sigma = paddle.var(x, axis=(-1), keepdim=True, unbiased=False)
        return (x - mu) / paddle.sqrt(sigma + 1e-05) * self.weight + self.bias


class LayerNorm(nn.Layer):

    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == "BiasFree":
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class FeedForward(nn.Layer):

    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2D(in_channels=dim, out_channels=(hidden_features * 2), kernel_size=1, bias_attr=bias)
        self.dwconv = nn.Conv2D(in_channels=(hidden_features * 2), out_channels=(hidden_features * 2), kernel_size=3, stride=1,
          padding=1,
          groups=(hidden_features * 2),
          bias_attr=bias)
        self.project_out = nn.Conv2D(in_channels=hidden_features, out_channels=dim, kernel_size=1, bias_attr=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = paddle.chunk((self.dwconv(x)), 2, axis=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class Attention(nn.Layer):

    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = self.create_parameter(shape=[
         num_heads, 1, 1],
          dtype="float32",
          default_initializer=(nn.initializer.Constant(1.0)))
        self.qkv = nn.Conv2D(dim, (dim * 3), kernel_size=1, bias_attr=bias)
        self.qkv_dwconv = nn.Conv2D((dim * 3),
          (dim * 3), kernel_size=3, stride=1, padding=1, groups=(dim * 3), bias_attr=bias)
        self.project_out = nn.Conv2D(dim, dim, kernel_size=1, bias_attr=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, axis=1)
        q = paddle.reshape(q, [b, self.num_heads, c // self.num_heads, h * w])
        k = paddle.reshape(k, [b, self.num_heads, c // self.num_heads, h * w])
        v = paddle.reshape(v, [b, self.num_heads, c // self.num_heads, h * w])
        q = paddle.nn.functional.normalize(q, axis=(-1))
        k = paddle.nn.functional.normalize(k, axis=(-1))
        attn = paddle.matmul(q, paddle.transpose(k, [0, 1, 3, 2])) * self.temperature
        attn = paddle.nn.functional.softmax(attn, axis=(-1))
        out = paddle.matmul(attn, v)
        out = paddle.reshape(out, [b, c, h, w])
        out = self.project_out(out)
        return out


class h_sigmoid(nn.Layer):

    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()

    def forward(self, x):
        return F.relu6(x + 3) / 6


class h_swish(nn.Layer):

    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class SA_Enhance(nn.Layer):

    def __init__(self, kernel_size=7):
        super(SA_Enhance, self).__init__()
        assert kernel_size in (3, 7), "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2D(2, 1, kernel_size, padding=padding, bias_attr=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = paddle.max(x, axis=1, keepdim=True)
        mean_out = paddle.mean(x, axis=1, keepdim=True)
        x = paddle.concat([max_out, mean_out], axis=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class CoordAtt(nn.Layer):

    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2D((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2D((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2D(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2D(mip)
        self.act = h_swish()
        self.conv_h = nn.Conv2D(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2D(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_end = nn.Conv2D(oup, (oup // 2), kernel_size=1, stride=1, padding=0)
        self.self_SA_Enhance = SA_Enhance()

    def forward(self, rgb, depth):
        feature_map_list = []
        for i in range(len(rgb)):
            x = paddle.concat((rgb[i], depth[i]), axis=1)
            n, c, h, w = x.shape
            x_h = self.pool_h(x)
            x_w = self.pool_w(x).transpose([0, 1, 3, 2])
            y = paddle.concat([x_h, x_w], axis=2)
            y = self.conv1(y)
            y = self.bn1(y)
            y = self.act(y)
            x_h, x_w = paddle.split(y, num_or_sections=[h, w], axis=2)
            x_w = x_w.transpose([0, 1, 3, 2])
            a_h = self.conv_h(x_h).sigmoid()
            a_w = self.conv_w(x_w).sigmoid()
            out_ca = x * a_w * a_h
            out_sa = self.self_SA_Enhance(out_ca)
            out = x * out_sa
            out = self.conv_end(out)
            feature_map_list.append(out)
        else:
            return feature_map_list


class CoordAtt_single(nn.Layer):

    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt_single, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2D((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2D((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2D(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2D(mip)
        self.act = h_swish()
        self.conv_h = nn.Conv2D(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2D(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_end = nn.Conv2D(oup, (oup // 2), kernel_size=1, stride=1, padding=0)
        self.self_SA_Enhance = SA_Enhance()

    def forward(self, rgb, depth):
        x = paddle.concat((rgb, depth), axis=1)
        n, c, h, w = x.shape
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).transpose([0, 1, 3, 2])
        y = paddle.concat([x_h, x_w], axis=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        x_h, x_w = paddle.split(y, num_or_sections=[h, w], axis=2)
        x_w = x_w.transpose([0, 1, 3, 2])
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        out_ca = x * a_w * a_h
        out_sa = self.self_SA_Enhance(out_ca)
        out = x * out_sa
        out = self.conv_end(out)
        return out


import paddle
import paddle.nn as nn
import paddle.nn.functional as F

import paddle
import paddle.nn as nn
import paddle.nn.functional as F


class FourierDenseBlock(nn.Layer):
    def __init__(self, in_channels, out_channels):
        super(FourierDenseBlock, self).__init__()

        # 先把输入通道压到固定维度，便于频域处理
        self.pre_conv = nn.Sequential(
            nn.Conv2D(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2D(out_channels),
            nn.ReLU()
        )

        # 对频域幅度谱做可学习调制
        self.amp_conv = nn.Sequential(
            nn.Conv2D(out_channels, out_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2D(out_channels),
            nn.ReLU(),
            nn.Conv2D(out_channels, out_channels, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

        # 回到空间域后的细节整合
        self.post_conv = nn.Sequential(
            nn.Conv2D(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2D(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        """
        傅里叶编码-频域处理-傅里叶解码流程：
        x: [B, in_channels, H, W]
        return: [B, out_channels, H, W]
        """
        x = self.pre_conv(x)

        # ---------- 傅里叶编码：空间域 -> 频域 ----------
        fft_x = paddle.fft.fft2(x)

        # 幅度谱与相位谱
        amp = paddle.abs(fft_x)
        pha = paddle.angle(fft_x)

        # 频域可学习调制（仅改幅度，相位保留）
        amp_weight = self.amp_conv(amp)
        amp_enhanced = amp * amp_weight

        # 由幅度+相位重建复数频谱
        real = amp_enhanced * paddle.cos(pha)
        imag = amp_enhanced * paddle.sin(pha)
        fft_enhanced = paddle.complex(real, imag)

        # ---------- 傅里叶解码：频域 -> 空间域（IFFT 为 FFT 的逆变换） ----------
        ifft_x = paddle.fft.ifft2(fft_enhanced)
        ifft_x = paddle.real(ifft_x)

        # 空间域后处理
        out = self.post_conv(ifft_x)

        return out


class Generator(nn.Layer):
    __doc__ = "\n    Use to generate fused images.\n    ir + vi -> fus\n    "

    def __init__(self, dim=32, depth=3):
        super(Generator, self).__init__()

        self.depth = depth
        self.encoder_vis = nn.Sequential(nn.Conv2D(1, dim, 3, stride=1, padding=1), nn.BatchNorm2D(dim), nn.ReLU())
        self.encoder_ir = nn.Sequential(nn.Conv2D(1, dim, 3, stride=1, padding=1), nn.BatchNorm2D(dim), nn.ReLU())
        self.encoder_level1 = (nn.Sequential)(*[TransformerBlock(dim=dim, num_heads=8, ffn_expansion_factor=2, bias=False,
          LayerNorm_type="WithBias") for i in range(2)])
        self.encoder_level2 = (nn.Sequential)(*[TransformerBlock(dim=dim, num_heads=8, ffn_expansion_factor=2, bias=False,
          LayerNorm_type="WithBias") for i in range(2)])
        self.dense_vis = nn.LayerList([
            FourierDenseBlock(in_channels=dim * (i + 1), out_channels=dim)
            for i in range(depth)
        ])

        self.dense_ir = nn.LayerList([
            FourierDenseBlock(in_channels=dim * (i + 1), out_channels=dim)
            for i in range(depth)
        ])

        self.fuse = nn.Sequential(nn.Conv2D((dim * (depth + 1)), (dim * 4), 3, stride=1, padding=1), nn.ReLU(), nn.Conv2D((dim * 4), (dim * 2), 3, stride=1, padding=1), nn.BatchNorm2D(dim * 2), nn.ReLU(), nn.Conv2D((dim * 2), dim, 3, stride=1, padding=1), nn.BatchNorm2D(dim), nn.ReLU(), nn.Conv2D(dim, 1, 3, stride=1, padding=1), nn.Tanh())
        self.vis_global = nn.Sequential(
            BaseFeatureExtraction(dim=32, num_heads=8),
            nn.Conv2D(128, 32, 1),  # 把通道拉回 32，再进第二层
            BaseFeatureExtraction(dim=32, num_heads=8),
        )

        self.BaseFeatureExtraction_ir = BaseFeatureExtraction(dim=32, num_heads=8)
        self.CoordAtt = CoordAtt_single(256, 256)
        self.reduce_channel1 = nn.Conv2D((int(256)), (int(128)), kernel_size=1)
        self.reduce_channel2 = nn.Conv2D((int(256)), (int(128)), kernel_size=1)

    def forward(self, ir: paddle.Tensor, vi: paddle.Tensor, attention_vis, attention_ir) -> paddle.Tensor:
        vis_feat = self.encoder_vis(vi)
        vis_feat_detail = vis_feat
        for i in range(self.depth):
            t = self.dense_vis[i](vis_feat_detail)
            vis_feat_detail = paddle.concat([vis_feat_detail, t], axis=1)
        vis_feat_global = self.vis_global(vis_feat)
        vis_fuse = paddle.concat([vis_feat_global, vis_feat_detail], axis=1)
        vis_fuse = self.reduce_channel1(vis_fuse)
        vis_fuse = vis_fuse + vis_fuse * attention_vis

        # 红外分支使用独立的编码与频域块，保持与可见光分支结构对称
        ir_feat = self.encoder_ir(ir)
        ir_feat_detail = ir_feat
        for i in range(self.depth):
            t = self.dense_vis[i](ir_feat_detail)
            ir_feat_detail = paddle.concat([ir_feat_detail, t], axis=1)
        ir_feat_global = self.vis_global(ir_feat)

        ir_fuse = paddle.concat([ir_feat_global, ir_feat_detail], axis=1)
        ir_fuse = self.reduce_channel2(ir_fuse)
        ir_fuse = ir_fuse + ir_fuse * attention_ir

        x = self.CoordAtt(vis_fuse, ir_fuse)
        fus = self.fuse(x)
        return fus
