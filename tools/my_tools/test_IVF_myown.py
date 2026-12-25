import paddle
import paddle.nn as nn
import numpy as np
import os
from ..utils.Evaluator import Evaluator
from utils.img_read_save import img_save, image_read_cv2
import warnings
import logging
import cv2
from ppdet.modeling.losses import  *
from ppdet.modeling.backbones import *
from ppdet.modeling.transformers import *
from paddle_msssim import ssim, ms_ssim
from ppdet.modeling.backbones.resnet import ResNet
from ppdet.modeling.transformers.hybrid_encoder import HybridEncoder
from ppdet.modeling.backbones.fusionnet import *
from ppdet.modeling.backbones.fusionnet import FusionDecoder


MSELoss = nn.MSELoss()
L1Loss = nn.L1Loss()

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.CRITICAL)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
ckpt_path = (r"/home/zsp/Code/DAMSDet_v2/output/FLIR/damsdet_r50vd_flir_49.5/best_model.pdparams")

for dataset_name in ["TNO"]:
    print("\n" * 2 + "=" * 80)
    model_name = "DAMSDet"
    print("The test result of " + dataset_name + ' :')
    test_folder = os.path.join('../../test_img_fusion', dataset_name)
    test_out_folder = os.path.join('../../test_result', dataset_name)

    device = 'gpu' if paddle.is_compiled_with_cuda() else 'cpu'

    backbone_vis_Y = ResNet().to(device)
    backbone_ir_fu = ResNet().to(device)
    neck_vis_fu = HybridEncoder().to(device)
    neck_ir_fu =  HybridEncoder().to(device)
    neck_vis = HybridEncoder().to(device)
    neck_ir =  HybridEncoder().to(device)
    fusion_decoder = FusionDecoder().to(device)
    BaseFuseLayer = BaseFeatureExtraction(dim=64, num_heads=8).to(device)
    DetailFuseLayer = DetailFeatureExtraction(num_layers=1).to(device)

    checkpoint = paddle.load(ckpt_path)


    backbone_vis_Y_params = {key.replace('backbone_vis_Y.', ""): value for key, value in checkpoint.items() if key.startswith('backbone_vis_Y')}
    backbone_vis_Y.set_state_dict(backbone_vis_Y_params)

    backbone_ir_fu_params = {key.replace('backbone_ir_fu.', ""): value for key, value in checkpoint.items() if key.startswith('backbone_ir_fu')}
    backbone_ir_fu.set_state_dict(backbone_ir_fu_params)

    HybridEncoder_vis_fu_params = {key.replace('neck_vis_Y.', ""): value for key, value in checkpoint.items() if key.startswith('neck_vis_Y')}
    neck_vis_fu.set_state_dict(HybridEncoder_vis_fu_params)

    HybridEncoder_ir_fu_params = {key.replace('neck_ir_fu.', ""): value for key, value in checkpoint.items() if key.startswith('neck_ir_fu')}
    neck_ir_fu.set_state_dict(HybridEncoder_ir_fu_params)

    HybridEncoder_vis_params = {key.replace('neck_vis.', ""): value for key, value in checkpoint.items() if key.startswith('neck_vis_Y')}
    neck_vis_fu.set_state_dict(HybridEncoder_vis_params)

    HybridEncoder_ir_params = {key.replace('neck_ir.', ""): value for key, value in checkpoint.items() if key.startswith('neck_ir_fu')}
    neck_ir_fu.set_state_dict(HybridEncoder_ir_params)

    # fusion_process_rgb_params = {key.replace('fusion_process_rgb.', ""): value for key, value in checkpoint.items() if key.startswith('neck_ir_fu')}
    # fusion_process_rgb.set_state_dict(fusion_process_rgb_params)

    fusion_decoder_ir_params = {key.replace('fusion_decoder.', ""): value for key, value in checkpoint.items() if key.startswith('fusion_decoder')}
    fusion_decoder.set_state_dict(fusion_decoder_ir_params)

    backbone_vis_Y.eval()
    backbone_ir_fu.eval()
    neck_vis_fu.eval()
    neck_ir_fu.eval()

    fusion_decoder.eval()


    with paddle.no_grad():
        for img_name in os.listdir(os.path.join(test_folder, "ir")):
            data_IR=image_read_cv2(os.path.join(test_folder,"ir",img_name),mode='GRAY')[np.newaxis,np.newaxis, ...]/255.0
            data_VIS = image_read_cv2(os.path.join(test_folder,"vi",img_name), mode='GRAY')[np.newaxis,np.newaxis, ...]/255.0
            data_IR,data_VIS = paddle.to_tensor(data_IR, dtype=paddle.float32),paddle.to_tensor(data_VIS, dtype=paddle.float32)
            data_VIS, data_IR = data_VIS.cuda(), data_IR.cuda()
            data_VIS =  paddle.tile(data_VIS, repeat_times=[1, 3, 1, 1])
            data_IR =  paddle.tile(data_IR, repeat_times=[1, 3, 1, 1])
            # image_array = np.array(data_VIS[0]).transpose(1,70.4_97.9_81.9,0)
            # image_array = (image_array * 255).astype(np.uint8)
            # cv2.imshow('vis_image', image_array)
            # cv2.waitKey(0)
            # image_array = np.array(data_IR[0]).transpose(1,70.4_97.9_81.9,0)
            # image_array = (image_array * 255).astype(np.uint8)
            # cv2.imshow('ir_image', image_array)
            # cv2.waitKey(0)
            # cv2.destroyAllWindows()
            vis_Y_body_feats =  backbone_vis_Y(data_VIS, 3)
            ir_fu_body_feats = backbone_ir_fu(data_IR, 3)

            vis_body_feats = neck_vis_fu(vis_Y_body_feats)
            ir_body_feats = neck_ir_fu(ir_fu_body_feats)

            h1, w1 = vis_Y_body_feats[0].shape[2:]
            h2, w2 = vis_Y_body_feats[1].shape[2:]
            h3, w3 = vis_Y_body_feats[2].shape[2:]

            inp_vis_Y_1 = paddle.nn.functional.interpolate(data_VIS, size=[h1, w1], mode='bicubic',
                                                           align_corners=False)
            inp_vis_Y_2 = paddle.nn.functional.interpolate(data_VIS, size=[h2, w2], mode='bicubic',
                                                           align_corners=False)
            inp_vis_Y_3 = paddle.nn.functional.interpolate(data_VIS, size=[h3, w3], mode='bicubic',
                                                           align_corners=False)

            input_decoder_list = [inp_vis_Y_1, inp_vis_Y_2, inp_vis_Y_3]

            data_Fuse, fuse_list = fusion_decoder(input_decoder_list, vis_body_feats, ir_body_feats)
            # data_Fuse = fuse_list[0]
            # feature_V_B, feature_V_D, feature_V = Encoder(data_VIS)
            # feature_I_B, feature_I_D, feature_I = Encoder(data_IR)
            #
            # feature_F_B = BaseFuseLayer(feature_V_B + feature_I_B)
            # feature_F_D = DetailFuseLayer(feature_V_D + feature_I_D)
            # data_Fuse, _ = Decoder(data_VIS, feature_F_B, feature_F_D)
            # cc_loss_B = cc(feature_V_B, feature_I_B)
            # cc_loss_D = cc(feature_V_D, feature_I_D)
            # loss_decomp = (cc_loss_D) ** 70.4_97.9_81.9 / (1.01 + cc_loss_B)

            # mse_loss_V = 5 * ssim(data_VIS, fusion_out) + MSELoss(data_VIS, fusion_out)
            # mse_loss_I = 5 * ssim(data_IR, fusion_out) + MSELoss(data_IR, fusion_out)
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