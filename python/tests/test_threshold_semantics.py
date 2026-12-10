# -*- coding: utf-8 -*-
"""契约回归: 阈值职责分离 —— weak 只作用于匹配侧, strong 只作用于训练侧。

背景 (bug):
    某次 fusion 改造把"场景响应图"的梯度阈值接成了 strong_thresh,
    导致 weak_thresh 只在训练侧被引用, 调弱阈值对匹配完全没有影响。
    表现: 低对比度场景下调低 weak 无效, 必须调低 strong 才能找回目标,
    但调低 strong 又会改变模板特征点集 —— 与 API/文档语义正好相反。

契约:
    A. 同一图/ROI/strong, 不同 weak 训练出的模板特征点必须完全一致;
    B. 同一份模板, 不同 weak 的匹配得分必须不同 (weak 真的管场景侧)。
"""
import os
import sys
import shutil

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "python"))
from matcher import Matcher

SAVE_DIR = os.path.join(HERE, "输出_阈值语义")
ROI = (266, 146, 104, 92)   # test/case0/1.jpg 里的路牌区域
PARAMS = {
    "pyramid_levels": [4, 8], "feature_num": 100,
    "angle_start": 0.0, "angle_extent": 0.0, "angle_step": 10.0,
}


def pad16(img):
    ph = (16 - img.shape[0] % 16) % 16
    pw = (16 - img.shape[1] % 16) % 16
    if ph == 0 and pw == 0:
        return img
    return cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)


def train(photo, weak, strong, save_dir):
    shutil.rmtree(save_dir, ignore_errors=True)
    m = Matcher()
    p = dict(PARAMS)
    p["weak_thresh"] = float(weak)
    p["strong_thresh"] = float(strong)
    res = m.train(photo, ROI, "阈值语义", p, save_dir)
    # 特征点随 info.json 落盘, 用全新句柄加载后再读 (train 句柄不缓存这份元数据)
    m2 = Matcher()
    m2.add_template_class(res["info_path"])
    feats = [tuple(pt) for pt in m2.get_base_template_features("阈值语义")]
    return res, feats


def match_with_weak(info_path, scene, weak):
    m = Matcher()
    m.add_template_class(info_path, {"weak_thresh": float(weak)})
    out = m.match(pad16(scene), 0.0, use_refine=False)
    near = [r for r in out if abs(r["x"] - ROI[0]) < 25 and abs(r["y"] - ROI[1]) < 25]
    best = max((r["score"] for r in near), default=-1.0)
    return best, len(out)


def main():
    photo = cv2.imread(os.path.join(ROOT, "test", "case0", "1.jpg"))
    assert photo is not None, "缺少 test/case0/1.jpg"

    try:
        # ---- A. 训练侧只看 strong: 改 weak 不应改变任何特征点 ----
        res_a, feats_a = train(photo, weak=10, strong=60,
                               save_dir=os.path.join(SAVE_DIR, "weak10"))
        _, feats_b = train(photo, weak=40, strong=60,
                           save_dir=os.path.join(SAVE_DIR, "weak40"))
        assert feats_a and feats_a == feats_b, (
            "weak 不应影响训练选点, 但 weak=10 与 weak=40 的特征点不同: %d vs %d"
            % (len(feats_a), len(feats_b)))
        print("[A] weak 不影响训练选点: %d 个特征点完全一致" % len(feats_a))

        # ---- B. 匹配侧只看 weak: 同一模板, 弱阈值不同得分必须不同 ----
        score_low, hits_low = match_with_weak(res_a["info_path"], photo, weak=30)
        score_high, hits_high = match_with_weak(res_a["info_path"], photo, weak=80)
        print("[B] weak=30 -> score=%.2f hits=%d" % (score_low, hits_low))
        print("    weak=80 -> score=%.2f hits=%d" % (score_high, hits_high))
        assert score_low > 0, "weak=30 应能找到目标"
        assert score_low > score_high + 1.0, (
            "weak 必须作用于场景侧: weak=30 得分 %.2f 未明显高于 weak=80 的 %.2f"
            % (score_low, score_high))
        assert hits_low >= hits_high, (
            "弱阈值放宽后命中数不应减少: weak=30 命中 %d, weak=80 命中 %d"
            % (hits_low, hits_high))

        print("\n全部通过: weak 只管匹配侧, strong 只管训练侧")
    finally:
        shutil.rmtree(SAVE_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
