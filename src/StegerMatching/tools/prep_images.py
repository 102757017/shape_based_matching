#!/usr/bin/env python3
# ============================================================================
# prep_images.py - 测试数据准备: 将 JPEG/PNG 图像转换为 8 位灰度 BMP
#
# 项目核心 C++ 程序零依赖, 原生读取 BMP; 若你的相机输出 JPEG, 先用本脚本转换:
#   python3 tools/prep_images.py <输入文件或目录> <输出目录>
# ============================================================================
import os
import sys
from PIL import Image


def convert(path, out_dir):
    try:
        im = Image.open(path)
    except Exception as e:
        print(f"skip {path}: {e}")
        return
    if im.mode != "L":
        im = im.convert("L")
    name = os.path.splitext(os.path.basename(path))[0] + ".bmp"
    dst = os.path.join(out_dir, name)
    im.save(dst)
    print(f"{path} -> {dst}  size={im.size}")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        print("usage: python3 tools/prep_images.py <input file/dir> <output dir>")
        sys.exit(1)
    src, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    if os.path.isdir(src):
        for f in sorted(os.listdir(src)):
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
                convert(os.path.join(src, f), out_dir)
    else:
        convert(src, out_dir)


if __name__ == "__main__":
    main()
