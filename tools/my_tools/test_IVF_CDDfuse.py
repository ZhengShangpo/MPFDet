import paddle
import paddle.nn as nn
import numpy as np
import os
from utils.Evaluator import Evaluator
from utils.img_read_save import img_save, image_read_cv2
import warnings
import logging
from ppdet.modeling.losses import  *
from paddle_msssim import ssim, ms_ssim
from ppdet.modeling.backbones.fusionnet import *


MSELoss = nn.MSELoss()
L1Loss = nn.L1Loss()

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.CRITICAL)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
ckpt_path = (r"/home/zhengshangpo/Code/DAMSDet/output/FLIR/weights/damsdet_r50vd_flir_fuse/47.pdparams")
checkpoint  = paddle.load(ckpt_path)
device = 'gpu' if paddle.is_compiled_with_cuda() else 'cpu'


fusion_encoder = paddle.DataParallel(FusionEncoder()).to(device)
fusion_decoder = paddle.DataParallel(FusionDecoder()).to(device)
BaseFuseLayer = paddle.DataParallel(BaseFeatureExtraction(dim=64, num_heads=8)).to(device)
DetailFuseLayer = paddle.DataParallel(DetailFeatureExtraction(num_layers=1)).to(device)

fusion_encoder.eval()
fusion_decoder.eval()
BaseFuseLayer.eval()
DetailFuseLayer.eval()


for dataset_name in ["TNO"]:
    print("\n" * 2 + "=" * 80)
    model_name = "DAMSDet"
    print("The test result of " + dataset_name + ' :')
    test_folder = os.path.join('../../test_img_fusion', dataset_name)
    test_out_folder = os.path.join('../../test_result', dataset_name)
    with paddle.no_grad():
        for img_name in os.listdir(os.path.join(test_folder, "ir")):
            data_IR=image_read_cv2(os.path.join(test_folder,"ir",img_name),mode='GRAY')[np.newaxis,np.newaxis, ...]/255.0
            data_VIS = image_read_cv2(os.path.join(test_folder,"vi",img_name), mode='GRAY')[np.newaxis,np.newaxis, ...]/255.0
            data_IR,data_VIS = paddle.to_tensor(data_IR, dtype=paddle.float32),paddle.to_tensor(data_VIS, dtype=paddle.float32)
            data_VIS, data_IR = data_VIS.cuda(), data_IR.cuda()
            feature_V_B, feature_V_D, feature_V = fusion_encoder(data_VIS)
            feature_I_B, feature_I_D, feature_I = fusion_encoder(data_IR)

            feature_F_B = BaseFuseLayer(feature_V_B + feature_I_B)
            feature_F_D = DetailFuseLayer(feature_V_D + feature_I_D)
            data_Fuse, _ = fusion_decoder(data_VIS, feature_F_B, feature_F_D)
            cc_loss_B = cc(feature_V_B, feature_I_B)
            cc_loss_D = cc(feature_V_D, feature_I_D)
            loss_decomp = (cc_loss_D) ** 2 / (1.01 + cc_loss_B)

            mse_loss_V = 5 * ssim(data_VIS, data_Fuse) + MSELoss(data_VIS, data_Fuse)
            mse_loss_I = 5 * ssim(data_IR, data_Fuse) + MSELoss(data_IR, data_Fuse)
            fuse_loss, _, _ = FusionLoss_1(data_VIS, data_IR, data_Fuse)
            fusion_loss = 1. * mse_loss_V + 1. * mse_loss_I + fuse_loss
            print("fusion_loss:", fusion_loss)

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