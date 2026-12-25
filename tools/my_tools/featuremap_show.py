import paddle
import paddle.nn as nn
import numpy as np
import os

from numpy.ma.core import repeat
import warnings
import logging
from ppdet.modeling.backbones import *
import cv2
import matplotlib.pyplot as plt

def image_read_cv2(path, mode='RGB'):
    img_BGR = cv2.imread(path).astype('float32')
    assert mode == 'RGB' or mode == 'GRAY' or mode == 'YCrCb', 'mode error'
    if mode == 'RGB':
        img = cv2.cvtColor(img_BGR, cv2.COLOR_BGR2RGB)
    elif mode == 'GRAY':
        img = np.round(cv2.cvtColor(img_BGR, cv2.COLOR_BGR2GRAY))
    elif mode == 'YCrCb':
        img = cv2.cvtColor(img_BGR, cv2.COLOR_BGR2YCrCb)
    return img

def show_one_channel(feature_map,channel_idx):
    selected_channel = feature_map[channel_idx, channel_idx, :, :]  # 选择第 0 个通道的 2D 特征图

    # 可视化该通道
    plt.imshow(selected_channel, cmap='viridis')  # 可以尝试不同的 colormap，如 'gray', 'hot', 'viridis'
    plt.colorbar()  # 显示颜色条
    plt.title(f"Feature Map - Channel {channel_idx}")
    plt.axis('off')  # 不显示坐标轴
    plt.show()

def show_muli_channel(feature_map, channel_idx):
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))  # 创建一个 4x4 的网格来显示
    axes = axes.flatten()  # 将二维网格展开为一维
    for i in range(channel_idx):
        selected_channel = feature_map[0, i, :, :]  # 选择第 i 个通道的 2D 特征图
        axes[i].imshow(selected_channel, cmap='viridis')  # 可视化该通道
        axes[i].set_title(f"Channel {i}")
        axes[i].axis('off')  # 不显示坐标轴
    plt.tight_layout()  # 自动调整子图之间的间距
    plt.show()

def show_all_channel(feature_map, channel_idx):
    fig, axes = plt.subplots(32, 16, figsize=(16, 32))
    axes = axes.flatten()

    for i in range(channel_idx):  # 512 个通道
        selected_channel = feature_map[0, i, :, :]
        axes[i].imshow(selected_channel, cmap='viridis')
        axes[i].axis('off')  # 不显示坐标轴
    plt.tight_layout()
    plt.show()


device = 'gpu' if paddle.is_compiled_with_cuda() else 'cpu'
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.CRITICAL)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
ckpt_path = (r"/home/zsp/Code/DAMSDet/output/FLIR/weights/0.488pretrainweights_my_own_0.488_0.861/best_model.pdparams")
checkpoint = paddle.load(ckpt_path)
backbone_vis = ResNet().to(device)
backbone_vis_params = {key.replace('backbone_vis.', ''): value for key, value in checkpoint.items() if key.startswith('backbone_vis')}
backbone_vis.set_state_dict(backbone_vis_params)
backbone_vis.eval()
# 打印部分权重进行验证
for name, param in backbone_vis.named_parameters():
    print(name, param)

# 打印 checkpoint 中的权重名称
for name in checkpoint.keys():
    print(name)  # 输出保存的权重名称
for dataset_name in ["FLIR"]:
    print("\n" * 2 + "=" * 80)
    model_name = "DAMSDet"
    print("The test result of " + dataset_name + ' :')
    test_folder = os.path.join('../../test_img_fusion', dataset_name)
    test_out_folder = os.path.join('../../test_result', dataset_name)
    device = 'gpu' if paddle.is_compiled_with_cuda() else 'cpu'
    checkpoint = paddle.load(ckpt_path)
    with paddle.no_grad():
        for img_name in os.listdir(os.path.join(test_folder, "ir")):
            data_IR = image_read_cv2(os.path.join(test_folder, "ir", img_name), mode='GRAY')[np.newaxis, np.newaxis, ...] / 255.0
            data_VIS = image_read_cv2(os.path.join(test_folder, "vi", img_name), mode='GRAY')[np.newaxis, np.newaxis, ...] / 255.0
            data_IR,data_VIS = paddle.to_tensor(data_IR, dtype=paddle.float32),paddle.to_tensor(data_VIS, dtype=paddle.float32)
            data_VIS, data_IR = data_VIS.cuda(), data_IR.cuda()
            data_VIS  = paddle.tile(data_VIS, repeat_times=[1,3,1,1])
            data_VIS_featuremap = backbone_vis(data_VIS,3)
            data_VIS_featuremap = backbone_vis(data_VIS,3)
            show_muli_channel(data_VIS_featuremap[0], channel_idx=256)

