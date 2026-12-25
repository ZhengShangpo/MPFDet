import paddle
import paddle.nn as nn
import numpy as np
import os
from utils.Evaluator import Evaluator
from utils.img_read_save import img_save, image_read_cv2
import warnings
import logging
from ppdet.modeling.backbones.fusionnet import *
from ppdet.modeling.backbones.resnet import ResNet
from ppdet.modeling.architectures.damsdet import attention
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
ckpt_path = (r"/home/zsp/Code/DAMSDet_v2/output/detection/FLIR/49.4_86.9_48.8/46.pdparams")

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.CRITICAL)

checkpoint  = paddle.load(ckpt_path)
device = 'gpu' if paddle.is_compiled_with_cuda() else 'cpu'
MSELoss = nn.MSELoss()
L1Loss = nn.L1Loss()

conv1 = nn.Conv2D(
            in_channels=512,
            out_channels=128,
            kernel_size=3,
            stride=1,
            padding=1,
        )

conv2 = nn.Conv2D(
    in_channels=1024,
    out_channels=128,
    kernel_size=3,
    stride=1,
    padding=1,
)

conv3 = nn.Conv2D(
    in_channels=2048,
    out_channels=128,
    kernel_size=3,
    stride=1,
    padding=1,
)
conv4 = nn.Conv2D(
    in_channels=512,
    out_channels=128,
    kernel_size=3,
    stride=1,
    padding=1,
)

conv5 = nn.Conv2D(
    in_channels=1024,
    out_channels=128,
    kernel_size=3,
    stride=1,
    padding=1,
)

conv6 = nn.Conv2D(
    in_channels=2048,
    out_channels=128,
    kernel_size=3,
    stride=1,
    padding=1,
)

backbone_vis = ResNet().to(device)
backbone_ir = ResNet().to(device)


backbone_vis_params = {key.replace('backbone_vis.', ""): value for key, value in checkpoint.items() if
                         key.startswith('backbone_vis')}
backbone_vis.set_state_dict(backbone_vis_params)

backbone_ir_params = {key.replace('backbone_ir.', ""): value for key, value in checkpoint.items() if
                         key.startswith('backbone_ir')}
backbone_ir.set_state_dict(backbone_ir_params)


conv1_params = {key.replace('conv1.', ''): value for key, value in checkpoint.items() if key.startswith('conv1')}
conv1.set_state_dict(conv1_params)

conv2_params = {key.replace('conv2.', ''): value for key, value in checkpoint.items() if key.startswith('conv2')}
conv2.set_state_dict(conv2_params)

conv3_params = {key.replace('conv3.', ''): value for key, value in checkpoint.items() if key.startswith('conv3')}
conv3.set_state_dict(conv3_params)

conv4_params = {key.replace('conv4.', ''): value for key, value in checkpoint.items() if key.startswith('conv4')}
conv4.set_state_dict(conv4_params)


conv5_params = {key.replace('conv5.', ''): value for key, value in checkpoint.items() if key.startswith('conv5')}
conv5.set_state_dict(conv5_params)

conv6_params = {key.replace('conv6.', ''): value for key, value in checkpoint.items() if key.startswith('conv6')}
conv6.set_state_dict(conv6_params)

conv_vis = [conv1,conv2,conv3]
conv_ir = [conv4, conv5, conv6]




generator = Generator().to(device)
generator_params = {key.replace('generator.', ''): value for key, value in checkpoint.items() if key.startswith('generator')}
generator.set_state_dict(generator_params)
generator.eval()


# for name, param in generator.named_parameters():
#     print(name, param)

for dataset_name in ["TNO"]:
    print("\n" * 2 + "=" * 80)
    model_name = "DAMSDet"
    print("The test result of " + dataset_name + ' :')
    test_folder = os.path.join('/home/zsp/Code/DAMSDet_v2/test_img_fusion', dataset_name)
    test_out_folder = os.path.join('/home/zsp/Code/DAMSDet_v2/test_result_fusion', dataset_name)
    with paddle.no_grad():
        for img_name in os.listdir(os.path.join(test_folder, "ir")):

            data_IR=image_read_cv2(os.path.join(test_folder,"ir",img_name),mode='GRAY')[np.newaxis,np.newaxis, ...]/255.0
            data_VIS = image_read_cv2(os.path.join(test_folder,"vi",img_name), mode='GRAY')[np.newaxis,np.newaxis, ...]/255.0
            data_IR,data_VIS = paddle.to_tensor(data_IR, dtype=paddle.float32),paddle.to_tensor(data_VIS, dtype=paddle.float32)
            data_VIS, data_IR = data_VIS.cuda(), data_IR.cuda()

            data_VIS_ = paddle.tile(data_VIS,repeat_times=[1,3,1,1])
            data_IR_ = paddle.tile(data_IR,repeat_times=[1,3,1,1])
            vis_body_feats = backbone_vis(data_VIS_, 3)
            ir_body_feats = backbone_ir(data_IR_, 3)
            vis_body_feats_ = [conv_vis[i](vis_body_feats[i]) for i in range(len(vis_body_feats))]
            ir_body_feats_ = [conv_ir[i](ir_body_feats[i]) for i in range(len(ir_body_feats))]

            h1, w1 = vis_body_feats[0].shape[2:]
            h2, w2 = vis_body_feats[1].shape[2:]
            h3, w3 = vis_body_feats[2].shape[2:]


            vis_body_feats_[0] = paddle.nn.functional.interpolate(vis_body_feats_[0], size=[h1, w1], mode='nearest', align_corners=False)
            vis_body_feats_[1] = paddle.nn.functional.interpolate(vis_body_feats_[1], size=[h2, w2], mode='nearest', align_corners=False)
            vis_body_feats_[2] = paddle.nn.functional.interpolate(vis_body_feats_[2], size=[h3, w3], mode='nearest', align_corners=False)
            ir_body_feats_[0] = paddle.nn.functional.interpolate(ir_body_feats_[0], size=[h1, w1], mode='nearest', align_corners=False)
            ir_body_feats_[1] = paddle.nn.functional.interpolate(ir_body_feats_[1], size=[h2, w2], mode='nearest', align_corners=False)
            ir_body_feats_[2] = paddle.nn.functional.interpolate(ir_body_feats_[2], size=[h3, w3], mode='nearest', align_corners=False)

            inp_vis_Y_1 = paddle.nn.functional.interpolate(data_VIS, size=[h1, w1], mode='nearest', align_corners=False)
            inp_vis_Y_2 = paddle.nn.functional.interpolate(data_VIS, size=[h2, w2], mode='nearest', align_corners=False)
            inp_vis_Y_3 = paddle.nn.functional.interpolate(data_VIS, size=[h3, w3], mode='nearest', align_corners=False)
            input_vis_fu_list = [inp_vis_Y_1, inp_vis_Y_2, inp_vis_Y_3]
            inp_ir_Y_1 = paddle.nn.functional.interpolate(data_IR, size=[h1, w1], mode='nearest', align_corners=False)
            inp_ir_Y_2 = paddle.nn.functional.interpolate(data_IR, size=[h2, w2], mode='nearest', align_corners=False)
            inp_ir_Y_3 = paddle.nn.functional.interpolate(data_IR, size=[h3, w3], mode='nearest', align_corners=False)
            input_ir_fu_list = [inp_ir_Y_1, inp_ir_Y_2, inp_ir_Y_3]

            data_Fuse = generator(input_vis_fu_list[0],input_ir_fu_list[0])



            # mse_loss_V = 5 * ssim(data_VIS, data_Fuse) + MSELoss(data_VIS, data_Fuse)
            # mse_loss_I = 5 * ssim(data_IR, data_Fuse) + MSELoss(data_IR, data_Fuse)
            # fuse_loss, _, _ = FusionLoss_1(data_VIS, data_IR, data_Fuse)
            # fusion_loss = 1. * mse_loss_V + 1. * mse_loss_I + fuse_loss
            # print("fusion_loss:", fusion_loss)

            data_Fuse=(data_Fuse- paddle.min(data_Fuse))/(paddle.max(data_Fuse)-paddle.min(data_Fuse))
            fi = np.squeeze((data_Fuse * 255).cpu().numpy())
            img_save(fi, img_name.split(sep='.')[0], test_out_folder)

    eval_folder = test_out_folder
    ori_img_folder = test_folder

    metric_result = np.zeros((8))
    for img_name in os.listdir(os.path.join(ori_img_folder, "ir")):
        ir = image_read_cv2(os.path.join(ori_img_folder, "ir", img_name), 'GRAY')
        vi = image_read_cv2(os.path.join(ori_img_folder, "vi", img_name), 'GRAY')
        fi = image_read_cv2(os.path.join(eval_folder, img_name.split('.')[0] + ".png"), 'GRAY')
        metric_result += np.array([Evaluator.EN(fi), Evaluator.SD(fi),
                                   Evaluator.SF(fi), Evaluator.MI(fi, ir, vi),
                                   Evaluator.SCD(fi, ir, vi), Evaluator.VIFF(fi, ir, vi),
                                   Evaluator.Qabf(fi, ir, vi), Evaluator.SSIM(fi, ir, vi)])


    metric_result /= len(os.listdir(eval_folder))
    print("\t\t EN\t SD\t SF\t MI\tSCD\tVIF\tQabf\tSSIM")
    print(model_name + '\t' + str(np.round(metric_result[0], 2)) + '\t'
          + str(np.round(metric_result[1], 2)) + '\t'
          + str(np.round(metric_result[2], 2)) + '\t'
          + str(np.round(metric_result[3], 2)) + '\t'
          + str(np.round(metric_result[4], 2)) + '\t'
          + str(np.round(metric_result[5], 2)) + '\t'
          + str(np.round(metric_result[6], 2)) + '\t'
          + str(np.round(metric_result[7], 2)))
    print("=" * 80)