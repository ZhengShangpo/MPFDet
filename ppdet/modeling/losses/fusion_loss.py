import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from ppdet.core.workspace import register



@register

class Sobelxy(nn.Layer):
    def __init__(self):
        super(Sobelxy, self).__init__()
        kernelx = paddle.to_tensor([[-1, 0, 1],
                                    [-2, 0, 2],
                                    [-1, 0, 1]], dtype=paddle.float32).reshape([1, 1, 3, 3])
        kernely = paddle.to_tensor([[1, 2, 1],
                                    [0, 0, 0],
                                    [-1, -2, -1]], dtype=paddle.float32).reshape([1, 1, 3, 3])

        self.weightx = self.create_parameter(shape=kernelx.shape, dtype=str(kernelx.numpy().dtype),
                                             default_initializer=paddle.nn.initializer.Assign(kernelx))
        self.weightx.stop_gradient = True

        self.weighty = self.create_parameter(shape=kernely.shape, dtype=str(kernely.numpy().dtype),
                                             default_initializer=paddle.nn.initializer.Assign(kernely))
        self.weighty.stop_gradient = True

    def forward(self, x):
        sobelx = F.conv2d(x, self.weightx, padding=1)
        sobely = F.conv2d(x, self.weighty, padding=1)
        return paddle.abs(sobelx) + paddle.abs(sobely)

class FusionLoss(nn.Layer):
    def __init__(self):
        super(FusionLoss, self).__init__()
        self.sobelconv = Sobelxy()

    def forward(self, image_vis, image_ir, generate_img):
        image_y = image_vis[:, :1, :, :]
        x_in_max = paddle.maximum(image_y, image_ir)
        loss_in = F.l1_loss(x_in_max, generate_img)
        y_grad = self.sobelconv(image_y)
        ir_grad = self.sobelconv(image_ir)
        generate_img_grad = self.sobelconv(generate_img)
        x_grad_joint = paddle.maximum(y_grad, ir_grad)
        loss_grad = F.l1_loss(x_grad_joint, generate_img_grad)
        loss_total = loss_in + 10 * loss_grad
        return loss_total, loss_in, loss_grad


def FusionLoss_1(image_vis, image_ir, generate_img):

        sobelconv = Sobelxy()

        image_y = image_vis[:, :1, :, :]
        x_in_max = paddle.maximum(image_y, image_ir)
        loss_in = F.l1_loss(x_in_max, generate_img)
        y_grad = sobelconv(image_y)
        ir_grad = sobelconv(image_ir)
        generate_img_grad = sobelconv(generate_img)
        x_grad_joint = paddle.maximum(y_grad, ir_grad)
        loss_grad = F.l1_loss(x_grad_joint, generate_img_grad)
        loss_total = loss_in + 10 * loss_grad
        return loss_total, loss_in, loss_grad

def cc(img1, img2):
    eps = paddle.finfo(paddle.float32).eps
    """Correlation coefficient for (N, C, H, W) image; paddle.float32 [0., 1.]."""

    N, C, _, _ = img1.shape

    # Reshaping to (N, C, H*W)
    img1 = paddle.reshape(img1, [N, C, -1])
    img2 = paddle.reshape(img2, [N, C, -1])

    # Mean subtraction
    img1 = img1 - paddle.mean(img1, axis=-1, keepdim=True)
    img2 = img2 - paddle.mean(img2, axis=-1, keepdim=True)

    # Compute correlation coefficient
    cc = paddle.sum(img1 * img2, axis=-1) / (
                eps + paddle.sqrt(paddle.sum(img1 ** 2, axis=-1)) * paddle.sqrt(paddle.sum(img2 ** 2, axis=-1)))

    # Clamp the values between -1 and 1
    cc = paddle.clip(cc, min=-1.0, max=1.0)

    # Return the mean of the correlation coefficients
    return paddle.mean(cc)

# Define a function to compute the spatial gradient along height and width
def spatial_gradient(x):
    # Calculate gradients along the height and width (y, x)
    grad_y = paddle.nn.functional.conv2d(x, weight=paddle.ones([1, 1, 2, 1]), stride=1, padding=1)
    grad_x = paddle.nn.functional.conv2d(x, weight=paddle.ones([1, 1, 1, 2]), stride=1, padding=1)
    return grad_y, grad_x


def gaussian_window(window_size, sigma=1.5):
    """
    Create a Gaussian kernel to be used for SSIM calculation.
    """
    # Create 1D Gaussian window
    window = [paddle.exp(-((paddle.to_tensor(x, dtype=paddle.float32) - (window_size - 1) / 2) ** 2) / (2 * sigma ** 2))
              for x in range(window_size)]
    window = paddle.stack(window)  # Stack the values into a single tensor
    window = window / paddle.sum(window)  # Normalize the kernel

    # Add dimensions to match 2D convolution filter shape [out_channels, in_channels, height, width]
    window = window.unsqueeze(0).unsqueeze(0)  # Shape becomes [1, 1, window_size, window_size]

    # Add another dimension to make it [1, 1, window_size, window_size] for 2D convolution
    window = window.expand([1, 1, window_size, window_size])  # Expand it to 2D kernel size [1, 1, 11, 11]

    return window

def ssim_loss(x, y, window_size=11, reduction='mean'):
    """
    Computes SSIM loss between two images x and y.

    Args:
    - x: Input image 1 (Tensor of shape [N, C, H, W])
    - y: Input image 70.4_97.9_81.9 (Tensor of shape [N, C, H, W])
    - window_size: The window size for the SSIM calculation
    - reduction: Specifies the reduction method ('mean', 'sum', or 'none')

    Returns:
    - SSIM loss between x and y
    """



    window = gaussian_window(11, sigma=1.5)

    # Calculate mean
    mu_x = F.conv2d(x, window, padding=5)
    mu_y = F.conv2d(y, window, padding=5)

    # Calculate variance
    sigma_x = F.conv2d(x ** 2, window, padding=window_size // 2) - mu_x ** 2
    sigma_y = F.conv2d(y ** 2, window, padding=window_size // 2) - mu_y ** 2
    sigma_xy = F.conv2d(x * y, window, padding=window_size // 2) - mu_x * mu_y

    # Constants to avoid division by zero
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    # Compute SSIM
    numerator = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    denominator = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)

    ssim_map = numerator / denominator

    # Compute the mean or sum based on the reduction method
    if reduction == 'mean':
        return paddle.mean(1 - ssim_map)  # 1 - SSIM to minimize the loss
    elif reduction == 'sum':
        return paddle.sum(1 - ssim_map)
    else:
        return 1 - ssim_map  # No reduction


