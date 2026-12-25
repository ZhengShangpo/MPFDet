import os
import cv2
import numpy as np


def image_read_cv2(path, mode='GRAY'):
    """
    使用 cv2 读取图像，兼容中文路径。
    mode:
        'GRAY' -> 单通道灰度图
        'RGB'  -> 3通道RGB图
        'BGR'  -> 3通道BGR图
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")

    mode = mode.upper()
    if mode == 'GRAY':
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif mode == 'RGB':
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif mode == 'BGR':
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        raise ValueError("mode must be one of ['GRAY', 'RGB', 'BGR']")

    return img


def img_save(img, img_name, save_dir):
    """
    保存图像为 png，兼容中文路径。
    参数:
        img: numpy array
        img_name: 不带后缀的文件名
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)

    if not isinstance(img, np.ndarray):
        img = np.array(img)

    img = np.squeeze(img)

    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    save_path = os.path.join(save_dir, img_name + ".png")
    success, encoded_img = cv2.imencode(".png", img)
    if not success:
        raise ValueError(f"Failed to encode image for saving: {save_path}")

    encoded_img.tofile(save_path)