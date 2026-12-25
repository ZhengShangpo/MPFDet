import cv2
from pathlib import Path

# train.txt路径
TXT = Path("/home/zsp/Code/DAMSDet/dataset/coco_FLIR_align/train.txt")

# 原始图片路径
VISIBLE = Path("/home/zsp/Dataset/FLIR/visible")
THERMAL = Path("/home/zsp/Dataset/FLIR/thermal")

# 输出路径
ROOT = Path("/home/zsp/Code/DAMSDet/dataset/coco_FLIR_align/train_imgs")
OUT_VIS = ROOT / "vis_imgs"
OUT_IR = ROOT / "ir_imgs"

# 创建输出目录
OUT_VIS.mkdir(parents=True, exist_ok=True)
OUT_IR.mkdir(parents=True, exist_ok=True)

# 支持的图像格式
EXTS = [".jpg", ".jpeg", ".png"]

# 查找图像文件
def find_img(stem, folder):
    for ext in EXTS:
        p = folder / f"{stem}{ext}"
        if p.exists():
            return p
    return None

# 读取train.txt中的ID
ids = [i.strip() for i in TXT.read_text().splitlines() if i.strip()]

# 计数变量
count = 0

# 遍历所有ID，查找对应的可见光和红外图像
for name in ids:
    vis = find_img(name, VISIBLE)
    ir = find_img(name, THERMAL)

    # 如果缺少可见光或红外图像，跳过
    if vis is None or ir is None:
        print("missing:", name)
        continue

    # 读取图像
    vis_img = cv2.imread(str(vis))
    ir_img = cv2.imread(str(ir))

    # 如果读取失败，跳过
    if vis_img is None or ir_img is None:
        print("read error:", name)
        continue

    # 输出文件名
    vis_out = OUT_VIS / f"{name}.jpg"
    ir_out = OUT_IR / f"{name}.jpg"

    # 保存为jpg
    cv2.imwrite(str(vis_out), vis_img)
    cv2.imwrite(str(ir_out), ir_img)

    # 计数
    count += 1

# 打印完成的数量
print("finished:", count)