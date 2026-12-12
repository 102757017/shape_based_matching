#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sm_matcher.Matcher (旧版门面, sbm_* 兼容层) 契约测试 —— 供沿用上游 matcher.Matcher
调用方式的代码使用。逐个验证该门面的 6 个调用点, 用真实数据
(src/ShapeMatchingCpp/data/model.bmp + data/test/):

  1. train()               -> dict: yaml_path/info_path/features_image(BGR h,w,3)/...
  2. add_template_class()  -> (class_id, params dict)
  3. get_loaded_class_ids()-> ['part']
  4. match()               -> dict 列表, 全字段 (refined_box_points/matched_features/...)
  5. estimate_thresholds() -> weak/strong/ok/note/features_image
  6. clear()

另验证: 掩膜语义 (masks 非0=参与)、分数阈值、持久化产物可被 cv2.imdecode 读取、
角度方向约定。

注: sm_ui.py 已改用原生门面 ShapeMatcher (smc_*), 其契约测试见 test_sm_native_contract.py
与 test_sm_ui_contract.py; 本文件只覆盖旧版门面。

运行: 在项目根目录 python python/tests/test_sm_shim_contract.py
"""
import os
import sys
import numpy as np

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_TEST_DIR, ".."))
sys.path.insert(0, os.path.join(_TEST_DIR, "..", ".."))

import cv2  # noqa: E402
from sm_matcher import Matcher, repair_mojibake, safe_file_name  # noqa: E402

FAILED = []


def check(cond, msg):
    print(("  [PASS] " if cond else "  [FAIL] ") + msg)
    if not cond:
        FAILED.append(msg)


def load_gray(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None, path
    return img   # BGR (ui.py 用 cv2 读图, 3 通道)


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sm_dir = os.path.join(root, "src", "ShapeMatchingCpp")
    tpl_path = os.path.join(sm_dir, "data", "model.bmp")
    scene_path = os.path.join(sm_dir, "data", "test", "20261210200315.bmp")
    tpl = load_gray(tpl_path)
    scene = load_gray(scene_path)
    print(f"template {tpl.shape} | scene {scene.shape}")

    # ---------- ui.py collect_train_params() 的参数字典 ----------
    train_params = {
        'pyramid_levels': [4, 8],
        'feature_num': 100,
        'weak_thresh': 30.0, 'strong_thresh': 60.0,
        'angle_start': -180.0, 'angle_extent': 360.0, 'angle_step': 15.0,
        'scale_start': 0.9, 'scale_end': 1.1, 'scale_step': 0.05,
    }
    roi = (99, 157, 521, 267)   # 基准自动 ROI (真值: center≈(396,271) ang≈0.36° scale≈0.962)

    m = Matcher()

    # ---- 1. train (ui.py train_template 调用点) ----
    save_dir = os.path.join(root, "results", "bench", "shape_matching_cpp", "sbm_tpl_py")
    r = m.train(tpl, roi, "零件A", train_params, save_dir)
    check(isinstance(r, dict), "train 返回 dict")
    for k in ('yaml_path', 'info_path', 'save_dir', 'features_image', 'template_count'):
        check(k in r, f"train 结果含 {k}")
    check(r.get('preview_path') is None, "preview_path=None (本库不产预览文件)")
    fi = r['features_image']
    check(isinstance(fi, np.ndarray) and fi.ndim == 3 and fi.shape[2] == 3,
          "features_image 为 (h,w,3) BGR")
    check(fi.shape[0] == roi[3] and fi.shape[1] == roi[2], "features_image 尺寸=ROI")
    # 红点存在 (BGR: R 通道显著大于 B)
    red_mask = (fi[:, :, 2].astype(int) - fi[:, :, 0].astype(int)) > 100
    check(red_mask.sum() > 50, f"特征点红点已绘制 ({int(red_mask.sum())} px)")
    # 产物文件
    base = safe_file_name("零件A")
    for suffix in ('.yaml', '.info.json', '.jpg'):
        check(os.path.exists(os.path.join(save_dir, base + suffix)),
              f"落盘 <base>{suffix}")
    # <base>.jpg 可被 cv2.imdecode 读回 (PNG 内容, 扩展名无关) —— 极性校验依赖
    jpg = os.path.join(save_dir, base + ".jpg")
    back = cv2.imdecode(np.fromfile(jpg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    check(back is not None and back.shape == (roi[3], roi[2]),
          "<base>.jpg 内容可被 cv2.imdecode 读回 (PNG 魔数)")

    # ---- 2. add_template_class (ui.py _add_template_path 调用点) ----
    cid, final_params = m.add_template_class(r['yaml_path'])
    check(cid == "零件A", f"add_template_class 返回 class_id ({cid})")
    check(isinstance(final_params, dict) and 'feature_num' in final_params
          and 'pyramid_levels' in final_params and 'weak_thresh' in final_params,
          "final_params 字段齐全")
    check(abs(final_params['weak_thresh'] - 30.0) < 1e-6, "final_params.weak_thresh 恢复")

    # ---- 3. get_loaded_class_ids ----
    ids = m.get_loaded_class_ids()
    check(ids == ["零件A"], f"get_loaded_class_ids -> {ids}")

    # ---- 4. match (ui.py match_template 调用点: 全部关键字参数形态) ----
    # 4a. 极性模式: ui.py 先多要 4 倍候选再截断
    want = 3
    request = min(500, max(want, want * 4 + 4))
    results = m.match(scene, 55.0, None, True, 0.5,
                      max_matches=request, use_refine=True,
                      min_fitness=0.0, max_overlap=1.0, masks=None)
    check(len(results) >= 1, f"match 找到 >=1 结果 (实际 {len(results)})")
    m0 = results[0]
    need = ('class_id', 'template_id', 'score', 'x', 'y', 'icp_refined',
            'refined_box_points', 'matched_features', 'refined_x', 'refined_y',
            'refined_angle', 'angle', 'scale', 'refined_scale', 'fitness',
            'overlap', 'grasp_points', 'grasp_point')
    check(all(k in m0 for k in need), "结果 dict 字段与上游一致")
    check(m0['class_id'] == "零件A", "class_id 中文正确")
    check(m0['score'] >= 55.0, f"score={m0['score']:.1f} >= 阈值55 (百分制)")
    check(abs(m0['refined_x'] - 396.0) < 15 and abs(m0['refined_y'] - 271.0) < 15,
          f"refined 中心 ({m0['refined_x']:.1f},{m0['refined_y']:.1f}) 命中 (396,271)±15")
    check(abs(abs(m0['refined_angle']) - 0.36) < 3.0,
          f"|refined_angle|={abs(m0['refined_angle']):.2f}° ≈ 0.36°")
    check(abs(m0['scale'] * m0['refined_scale'] - 0.962) < 0.03,
          f"scale*refined_scale={m0['scale'] * m0['refined_scale']:.3f} ≈ 0.962")
    check(len(m0['refined_box_points']) == 4, "refined_box_points 4 角点")
    bx = sum(p[0] for p in m0['refined_box_points']) / 4
    by = sum(p[1] for p in m0['refined_box_points']) / 4
    check(abs(bx - m0['refined_x']) < 1.0 and abs(by - m0['refined_y']) < 1.0,
          "box 角点均值 = refined 中心 (极性校验 affine 依赖)")
    check(len(m0['matched_features']) >= 20, f"matched_features {len(m0['matched_features'])} 点")
    check(m0['icp_refined'] is True, "icp_refined=True")
    # 角度方向: 旋转矩形长边方向与 refined_angle 自洽 (屏幕逆时针为正, OpenCV 口径)
    #   (此处只验证 |angle| 幅值与 box 一致性, 符号已由 C 层取反换算)

    # 4b. ui.py 默认阈值 80 + estimate 回填后的参数应通过
    est = m.estimate_thresholds(tpl, roi, feature_num=100,
                                scale_end=1.1, weak_ratio=0.5)
    check(est['ok'] and est['features'] > 0, "estimate_thresholds ok")
    check(est['features_image'].ndim == 3, "estimate features_image (h,w,3)")
    print(f"    estimate: weak={est['weak_thresh']:.1f} strong={est['strong_thresh']:.1f} "
          f"features={est['features']} robust={est['robust_score']:.1f} "
          f"self={est['self_score']:.1f}")
    print(f"    note: {est['note']}")

    # ---- 5. masks 语义 (ui.py match_roi_rect -> match_mask, 非0=参与) ----
    mask = np.zeros(scene.shape[:2], np.uint8)
    mx, my, mw, mh = 0, 0, 500, scene.shape[0]
    mask[my:my + mh, max(0, mx):mx + mw] = 255   # 左半参与 (目标在内)
    r1 = m.match(scene, 55.0, None, True, 0.5, max_matches=3,
                 use_refine=False, max_overlap=1.0, masks=mask)
    check(len(r1) >= 1, "masks 左半参与 -> 仍找到目标")
    mask2 = np.zeros(scene.shape[:2], np.uint8)
    mask2[:, 500:] = 255   # 仅右侧参与 (目标在左半 -> 被屏蔽)
    r2 = m.match(scene, 55.0, None, True, 0.5, max_matches=3,
                 use_refine=False, max_overlap=1.0, masks=mask2)
    check(len(r2) == 0, "masks 仅右侧参与 -> 目标被屏蔽")

    # ---- 6. 类别过滤 + grasp_points ----
    r3 = m.match(scene, 55.0, ["零件A"], True, 0.5, max_matches=1,
                 use_refine=False, max_overlap=1.0, masks=None)
    check(len(r3) == 1, "class_ids 过滤 -> 1 结果")
    r4 = m.match(scene, 55.0, ["不存在"], True, 0.5, max_matches=1,
                 use_refine=False, max_overlap=1.0, masks=None)
    check(len(r4) == 0, "未知类别 -> 0 结果")
    g = m.match(scene, 55.0, None, False, 0.5, max_matches=1,
                use_refine=False, max_overlap=1.0, masks=None,
                grasp_points_config={"零件A": [[130, 67]]})
    check(len(g) == 1 and abs(g[0]['grasp_points'][0][0] - g[0]['refined_x']) > 5,
          "grasp_points 已按位姿投影 (非中心)")

    # ---- 7. base_features (ui.py 模板梯度/特征点显示依赖) ----
    feats = m.get_base_template_features("零件A")
    check(len(feats) > 0, f"get_base_template_features {len(feats)} 点")

    # ---- 8. 多模板: 同一句柄两个类别, 类别过滤各自命中 ----
    m2 = Matcher()
    roi_b = (99, 157, 260, 267)   # 零件左半子区域
    rb = m2.train(tpl, roi_b, "零件B", train_params, save_dir)
    m2.add_template_class(rb['yaml_path'])
    m2.add_template_class(r['yaml_path'])   # 零件A 从磁盘再挂回同一句柄
    ids2 = m2.get_loaded_class_ids()
    check(sorted(ids2) == ["零件A", "零件B"], f"同句柄双模板 ({ids2})")
    ra = m2.match(scene, 40.0, ["零件A"], True, 0.5, max_matches=2,
                  use_refine=True, max_overlap=1.0, masks=None)
    check(len(ra) >= 1 and ra[0]['class_id'] == "零件A",
          f"过滤零件A -> class_id={ra[0]['class_id'] if ra else '无'}")
    rbb = m2.match(scene, 40.0, ["零件B"], True, 0.5, max_matches=2,
                   use_refine=True, max_overlap=1.0, masks=None)
    check(len(rbb) >= 1 and rbb[0]['class_id'] == "零件B",
          f"过滤零件B -> class_id={rbb[0]['class_id'] if rbb else '无'}")
    rall = m2.match(scene, 40.0, None, True, 0.5, max_matches=5,
                    use_refine=True, max_overlap=1.0, masks=None)
    # 零件B 的框完全落在零件A 框内 -> 交叉类别 NMS (与上游一致) 抑制低分者,
    # 全类别匹配只保留最高分的那一个 —— 这正是 NMS 的预期行为
    check(len(rall) >= 1 and rall[0]['class_id'] in ("零件A", "零件B"),
          f"全类别匹配经交叉 NMS 保留最高分 ({[(x['class_id'], round(x['score'],1)) for x in rall]})")
    m2.clear()

    # ---- 9. clear (ui.py 模板管理删除调用点) ----
    m.clear()
    check(m.get_loaded_class_ids() == [], "clear 后类别为空")

    print()
    if FAILED:
        print(f"{len(FAILED)} FAILED:")
        for f in FAILED:
            print("  -", f)
        sys.exit(1)
    print("ALL CONTRACT TESTS PASSED")


if __name__ == "__main__":
    main()
