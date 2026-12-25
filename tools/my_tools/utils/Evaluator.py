import cv2
import numpy as np


class Evaluator:
    @staticmethod
    def _to_gray(img):
        img = np.asarray(img)
        img = np.squeeze(img)

        if img.ndim == 3:
            if img.shape[2] == 3:
                img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY)
            else:
                img = img[:, :, 0]

        return img.astype(np.float64)

    @staticmethod
    def _normalize(img):
        img = Evaluator._to_gray(img)
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())
        else:
            img = np.zeros_like(img, dtype=np.float64)
        return img

    @staticmethod
    def EN(img):
        """
        信息熵 Entropy
        """
        img = Evaluator._to_gray(img).astype(np.uint8)
        hist = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()
        prob = hist / (hist.sum() + 1e-12)
        prob = prob[prob > 0]
        return -np.sum(prob * np.log2(prob + 1e-12))

    @staticmethod
    def SD(img):
        """
        标准差
        """
        img = Evaluator._to_gray(img)
        return np.std(img)

    @staticmethod
    def SF(img):
        """
        空间频率 Spatial Frequency
        """
        img = Evaluator._to_gray(img)
        rf = np.diff(img, axis=0)
        cf = np.diff(img, axis=1)
        RF = np.sqrt(np.mean(rf ** 2))
        CF = np.sqrt(np.mean(cf ** 2))
        return np.sqrt(RF ** 2 + CF ** 2)

    @staticmethod
    def _mutual_information(x, y, bins=256):
        x = Evaluator._to_gray(x).ravel()
        y = Evaluator._to_gray(y).ravel()

        hist_2d, _, _ = np.histogram2d(x, y, bins=bins)
        pxy = hist_2d / (np.sum(hist_2d) + 1e-12)
        px = np.sum(pxy, axis=1)
        py = np.sum(pxy, axis=0)

        px_py = np.outer(px, py)
        nzs = pxy > 0
        mi = np.sum(pxy[nzs] * np.log2((pxy[nzs] + 1e-12) / (px_py[nzs] + 1e-12)))
        return mi

    @staticmethod
    def MI(fi, ir, vi):
        """
        互信息，常用定义：MI(F,IR)+MI(F,VI)
        """
        return Evaluator._mutual_information(fi, ir) + Evaluator._mutual_information(fi, vi)

    @staticmethod
    def _corr2(a, b):
        a = Evaluator._to_gray(a).ravel()
        b = Evaluator._to_gray(b).ravel()
        a_mean = a.mean()
        b_mean = b.mean()
        num = np.sum((a - a_mean) * (b - b_mean))
        den = np.sqrt(np.sum((a - a_mean) ** 2) * np.sum((b - b_mean) ** 2)) + 1e-12
        return num / den

    @staticmethod
    def SCD(fi, ir, vi):
        """
        Sum of correlations of differences
        """
        fi = Evaluator._to_gray(fi)
        ir = Evaluator._to_gray(ir)
        vi = Evaluator._to_gray(vi)
        return Evaluator._corr2(fi - vi, ir) + Evaluator._corr2(fi - ir, vi)

    @staticmethod
    def _gaussian_kernel(size=11, sigma=1.5):
        g = cv2.getGaussianKernel(size, sigma)
        return np.outer(g, g)

    @staticmethod
    def _filter2d(img, kernel):
        return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT)

    @staticmethod
    def _ssim_single(img1, img2):
        """
        单对图像 SSIM
        """
        img1 = Evaluator._to_gray(img1)
        img2 = Evaluator._to_gray(img2)

        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2

        kernel = Evaluator._gaussian_kernel(11, 1.5)

        mu1 = Evaluator._filter2d(img1, kernel)
        mu2 = Evaluator._filter2d(img2, kernel)

        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = Evaluator._filter2d(img1 * img1, kernel) - mu1_sq
        sigma2_sq = Evaluator._filter2d(img2 * img2, kernel) - mu2_sq
        sigma12 = Evaluator._filter2d(img1 * img2, kernel) - mu1_mu2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + 1e-12
        )
        return np.mean(ssim_map)

    @staticmethod
    def SSIM(fi, ir, vi):
        """
        融合评价里常用写法：0.5 * (SSIM(F,IR) + SSIM(F,VI))
        """
        return 0.5 * (Evaluator._ssim_single(fi, ir) + Evaluator._ssim_single(fi, vi))

    @staticmethod
    def _vifp_single(ref, dist):
        """
        单对图像 VIFP（简化稳定版实现）
        """
        ref = Evaluator._to_gray(ref)
        dist = Evaluator._to_gray(dist)

        sigma_nsq = 2.0
        num = 0.0
        den = 0.0

        for scale in range(4):
            N = 2 ** (4 - scale) + 1
            sd = N / 5.0
            kernel = Evaluator._gaussian_kernel(N, sd)

            if scale > 0:
                ref = cv2.resize(ref, (ref.shape[1] // 2, ref.shape[0] // 2), interpolation=cv2.INTER_AREA)
                dist = cv2.resize(dist, (dist.shape[1] // 2, dist.shape[0] // 2), interpolation=cv2.INTER_AREA)

            mu1 = Evaluator._filter2d(ref, kernel)
            mu2 = Evaluator._filter2d(dist, kernel)

            mu1_sq = mu1 * mu1
            mu2_sq = mu2 * mu2
            mu1_mu2 = mu1 * mu2

            sigma1_sq = Evaluator._filter2d(ref * ref, kernel) - mu1_sq
            sigma2_sq = Evaluator._filter2d(dist * dist, kernel) - mu2_sq
            sigma12 = Evaluator._filter2d(ref * dist, kernel) - mu1_mu2

            sigma1_sq = np.maximum(0.0, sigma1_sq)
            sigma2_sq = np.maximum(0.0, sigma2_sq)

            g = sigma12 / (sigma1_sq + 1e-12)
            sv_sq = sigma2_sq - g * sigma12

            g[sigma1_sq < 1e-12] = 0
            sv_sq[sigma1_sq < 1e-12] = sigma2_sq[sigma1_sq < 1e-12]
            sigma1_sq[sigma1_sq < 1e-12] = 0

            g[sigma2_sq < 1e-12] = 0
            sv_sq[sigma2_sq < 1e-12] = 0

            g[g < 0] = 0
            sv_sq[sv_sq <= 1e-12] = 1e-12

            num += np.sum(np.log10(1.0 + (g * g) * sigma1_sq / (sv_sq + sigma_nsq)))
            den += np.sum(np.log10(1.0 + sigma1_sq / sigma_nsq))

        return num / (den + 1e-12)

    @staticmethod
    def VIFF(fi, ir, vi):
        """
        融合图像常用 VIF 指标：VIF(F,IR) + VIF(F,VI)
        """
        return Evaluator._vifp_single(ir, fi) + Evaluator._vifp_single(vi, fi)

    @staticmethod
    def _sobel_grad_and_angle(img):
        img = Evaluator._to_gray(img)
        gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        g = np.sqrt(gx ** 2 + gy ** 2)
        a = np.arctan2(gy, gx)
        return g, a

    @staticmethod
    def _qabf_single(src, fused):
        """
        Qabf 单源版本，再对 IR 和 VI 求平均
        """
        gA, aA = Evaluator._sobel_grad_and_angle(src)
        gF, aF = Evaluator._sobel_grad_and_angle(fused)

        Tg = 0.9994
        kg = -15
        Dg = 0.5

        Ta = 0.9879
        ka = -22
        Da = 0.8

        gA_safe = gA.copy()
        gA_safe[gA_safe < 1e-12] = 1e-12
        gF_safe = gF.copy()
        gF_safe[gF_safe < 1e-12] = 1e-12

        GAF = np.where(gA > gF, gF_safe / gA_safe, gA_safe / gF_safe)
        AAF = 1 - np.abs(aA - aF) / (np.pi / 2)
        AAF = np.clip(AAF, 0, 1)

        Qg = Tg / (1 + np.exp(kg * (GAF - Dg)))
        Qa = Ta / (1 + np.exp(ka * (AAF - Da)))
        QAF = Qg * Qa

        return np.sum(QAF * gA) / (np.sum(gA) + 1e-12)

    @staticmethod
    def Qabf(fi, ir, vi):
        """
        常见融合评价写法：对两个源图分别计算，再取平均
        """
        q_ir = Evaluator._qabf_single(ir, fi)
        q_vi = Evaluator._qabf_single(vi, fi)
        return 0.5 * (q_ir + q_vi)