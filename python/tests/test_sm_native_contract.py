#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ShapeMatcher 原生门面 (smc_* C ABI v2) 契约测试 —— StegerUI.py 经此门面调用内核。

用真实数据 (src/StegerMatching/data/model.bmp + data/test/) 验证:

  1. 参数归属: 位姿范围与极性只在训练参数; 匹配参数只有搜索行为参数,
     已移除的匹配参数 (angle_start / use_scale / threads ...) 传入即报错
  2. 训练 -> 落盘 -> 清空 -> 加载: 模板信息与匹配结果逐位一致
     (回归: 旧版门面重载时丢失步长, 重载后的模板与训练时不等价, 导致原图自匹配失败)
  3. 原图自匹配能命中
  4. 极性 (相同 / 任意 / 相反) x 正常 / 反转场景, 以及每条结果的极性判定
  5. 自动参数报告 / 不搜索旋转 / 不搜索缩放
  6. 模板掩膜 (涂抹 + 排除区); 搜索区域 (masks: 只限定结果中心) 与屏蔽区域 (shield_mask: 只降分)
  7. 旧版门面 (sbm_*) 模板导入
  8. 参数校验 / 同名重训 = 替换 / remove / clear

运行: 在项目根目录 python python/tests/test_sm_native_contract.py
训练产物落在 results/bench/steger_matching/smc_tpl_py (git 忽略)。
"""
import json
import os
import shutil
import sys

import numpy as np

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_TEST_DIR, ".."))
sys.path.insert(0, os.path.join(_TEST_DIR, "..", ".."))

import cv2  # noqa: E402
import StegerMatcher  # noqa: E402
from StegerMatcher import (MATCH_KEYS, POLARITY_IGNORE, POLARITY_OPPOSITE, POLARITY_SAME,  # noqa: E402
                           TRAIN_KEYS, ShapeMatcher)

FAILED = []


def check(cond, msg):
    print(("  [PASS] " if cond else "  [FAIL] ") + msg)
    if not cond:
        FAILED.append(msg)


def load_bgr(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None, path
    return img   # BGR


def strip(results):
    """去掉跨加载不稳定的字段: 内核模板 id 同一句柄内递增, 重新加载后会变。"""
    return [{k: v for k, v in r.items() if k != 'template_id'} for r in results]


def pose(results):
    return [(round(r['score'], 4), round(r['x'], 2), round(r['y'], 2), round(r['angle'], 3),
             round(r['scale'], 4), r['polarity'], round(r['polarity_agreement'], 3)) for r in results]


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sm_dir = os.path.join(root, "src", "StegerMatching")
    tpl = load_bgr(os.path.join(sm_dir, "data", "model.bmp"))
    scene = load_bgr(os.path.join(sm_dir, "data", "test", "20261210200315.bmp"))
    save_dir = os.path.join(root, "results", "bench", "steger_matching", "smc_tpl_py")
    shutil.rmtree(save_dir, ignore_errors=True)
    print(f"template {tpl.shape} | scene {scene.shape}")
    roi = (99, 157, 521, 267)   # 基准 ROI (真值: center≈(396,271) ang≈0.36° scale≈0.962)

    # ---------- 1. 参数归属 ----------
    print("\n[1] 参数归属")
    check(set(MATCH_KEYS) == {'min_score', 'max_matches', 'max_overlap', 'use_icp', 'icp_max_iter',
                              'icp_max_corr_dist', 'icp_min_fitness', 'verify_ncc', 'search_min_contrast'},
          f"匹配参数只含搜索行为参数 (含 v3 新增的 search_min_contrast): {', '.join(MATCH_KEYS)}")
    check({'angle_start', 'angle_extent', 'angle_step', 'use_scale', 'scale_min', 'scale_max',
           'scale_step', 'polarity'} <= set(TRAIN_KEYS), "位姿范围与极性属于训练参数")
    check('search_min_contrast' not in TRAIN_KEYS,
          "搜索侧最小对比度已从训练参数移除 (归匹配参数, ADR-0003)")
    check(not ({'angle_start', 'angle_extent', 'use_scale', 'scale_min', 'scale_max', 'threads'}
               & set(MATCH_KEYS)), "threads 不再作为匹配参数暴露 (固定取硬件逻辑核数)")

    m = ShapeMatcher()
    for bad in ({'angle_start': 0.0}, {'angle_extent': 10.0}, {'use_scale': False},
                {'scale_min': 0.9}, {'scale_max': 1.1}, {'threads': 4}):
        try:
            m.match(scene, **bad)
            check(False, f"match 不接受已移除的匹配参数 {bad}")
        except TypeError:
            check(True, f"match({bad}) -> TypeError (已移除)")
    try:
        m.train(tpl, roi, "x", {"search_min_contrast": 2.0})
        check(False, "训练参数不应再接受 search_min_contrast")
    except TypeError:
        check(True, "train(search_min_contrast) -> TypeError (已移到匹配参数)")

    # ---------- 2. 结构体布局与 DLL 版本自检 ----------
    print("\n[2] DLL / 结构体布局")
    buf = StegerMatcher.C.create_string_buffer(64)
    StegerMatcher._lib.smc_version(buf, 64)
    ver = buf.value.decode("ascii")
    check(f"steger_match_c {StegerMatcher.SMC_API_VERSION}." in ver, f"版本串 {ver} 与门面 API v{StegerMatcher.SMC_API_VERSION} 一致")
    r = m.train(tpl, roi, "零件A")
    info = r['info']
    print("    info:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()})
    # 布局错位时这些字段不可能是合理值
    check(1 <= info['levels'] <= 7 and 20 <= info['diameter'] <= 4 * max(roi[2:]),
          "SmcTplInfo 布局自检 (层数 1~7, 模型直径与 ROI 尺寸相当)")
    check(info['points_l0'] > 0 and info['points_l0'] <= info['max_points_l0'],
          "SmcTplInfo 布局自检 (特征点数 <= 上限)")
    check(0 <= info['suggest_min_score'] <= 1 and info['robust_score'] >= -1,
          "SmcTplInfo 布局自检 (建议分数 [0,1])")
    check(0 <= info['origin_x'] <= roi[2] and 0 <= info['origin_y'] <= roi[3],
          "SmcTplInfo 旋转中心落在 ROI 内")
    check(info['search_min_contrast'] == 1.5,
          f"训练后未匹配: 搜索侧实际阈值 = 训练期内部回退 1.5 (实际 {info['search_min_contrast']})")
    check(info['min_contrast_auto'] is True and info['min_edge_len_auto'] is True,
          "自动标志: min_contrast_auto / min_edge_len_auto 正确 (默认全为自动)")

    # ---------- 3. 训练即登记 + 原图自匹配 ----------
    print("\n[3] 原图自匹配")
    check(m.get_loaded_class_ids() == ["零件A"], "train() 后模板已在句柄中, 无需再加载文件")
    check("path" not in r, "未给 save_dir 时不落盘")
    fi = r['features_image']
    red = (fi[:, :, 2].astype(int) - fi[:, :, 0].astype(int)) > 100
    check(fi.shape == (roi[3], roi[2], 3) and red.sum() > 50, "features_image: ROI 尺寸 BGR + 特征点红点")
    self_res = m.match(tpl, max_matches=3)
    print("    self-match:", pose(self_res))
    check(len(self_res) >= 1 and self_res[0]['score'] > 0.99, "原图自匹配 score > 0.99")
    cx, cy = roi[0] + roi[2] / 2.0, roi[1] + roi[3] / 2.0
    check(abs(self_res[0]['x'] - cx) < 0.3 and abs(self_res[0]['y'] - cy) < 0.3,
          f"自匹配中心 ({self_res[0]['x']:.2f},{self_res[0]['y']:.2f}) = ROI 中心 ({cx},{cy})")
    box = np.array(self_res[0]['box_points'])
    corners = [[roi[0], roi[1]], [roi[0] + roi[2], roi[1]], [roi[0] + roi[2], roi[1] + roi[3]],
               [roi[0], roi[1] + roi[3]]]
    # 容差 0.5px: 亚像素角度残差 (~0.06°) 在距中心 ~292px 的角点上产生 ~0.3px 的偏移
    check(np.allclose(box, corners, atol=0.5), "box_points = ROI 四角 (亚像素残差容差内)")
    check(np.allclose(box.mean(axis=0), [self_res[0]['x'], self_res[0]['y']], atol=1e-6),
          "box_points 中心 = (x, y)")
    feats = np.array(self_res[0]['matched_features'])
    check(feats.shape == (len(m.get_base_template_features("零件A")), 2), "matched_features = 模板特征点投影")

    scene_res = m.match(scene, max_matches=3)
    print("    scene:", pose(scene_res))
    check(len(scene_res) >= 1 and scene_res[0]['score'] > 0.6, "场景匹配 score > 0.6")
    check(abs(scene_res[0]['x'] - 396) < 2 and abs(scene_res[0]['y'] - 271) < 2
          and abs(abs(scene_res[0]['angle']) - 0.36) < 1.0 and abs(scene_res[0]['scale'] - 0.962) < 0.02,
          f"场景位姿 ≈ (396,271) 0.36° 0.962 (实际 {scene_res[0]['x']:.1f},{scene_res[0]['y']:.1f} "
          f"{scene_res[0]['angle']:.2f}° {scene_res[0]['scale']:.3f})")
    r0 = scene_res[0]
    check(r0['ncc'] == -2 and r0['icp_fitness'] == -1 and r0['icp_applied'] is False,
          "未开 ICP / NCC: ncc=-2, icp_fitness=-1")
    icp = m.match(scene, use_icp=True, verify_ncc=True)[0]
    check(icp['ncc'] > -1.5 and icp['icp_fitness'] >= 0, "开 ICP / NCC: 字段有效")

    # ---------- 4. 落盘 -> 清空 -> 加载: 逐位一致 ----------
    print("\n[4] 落盘 / 加载等价")
    r2 = m.train(tpl, roi, "零件A", save_dir=save_dir)
    base = os.path.basename(r2['path'])
    check(sorted(os.listdir(save_dir)) == [base, base.replace(".tpl.json", ".tpl.png")],
          f"落盘 {base} + .tpl.png")
    with open(r2['path'], encoding="utf-8") as f:
        manifest = json.load(f)
    check(manifest['train_params'] == m.get_train_params("零件A"), "清单记录完整训练参数")
    check('search_min_contrast' in manifest['auto'] and manifest['auto']['search_min_contrast'] == 1.5,
          "清单 auto 段含搜索侧阈值快照 (训练后未匹配时 = 内部回退 1.5)")
    m.clear()
    check(m.get_loaded_class_ids() == [] and m.match(scene) == [], "clear 后无模板, match 返回空")
    cid = m.load(r2['path'])
    check(cid == "零件A", "load 返回 class_id")
    check(strip(m.match(scene, max_matches=3)) == strip(scene_res), "加载后场景匹配结果与训练时逐位一致")
    check(strip(m.match(tpl, max_matches=3)) == strip(self_res), "加载后自匹配结果与训练时逐位一致")
    i2 = m.get_template_info("零件A")
    # volatile: roi (训练图坐标 vs 加载裁剪图坐标); search_min_contrast (最近一次搜索
    # 实际采用的搜索侧阈值, 匹配后会被更新, 属环境依赖快照而非模板属性)
    volatile = ('template_id', 'roi', 'search_min_contrast')
    check({k: v for k, v in i2.items() if k not in volatile} ==
          {k: v for k, v in info.items() if k not in volatile}, "加载后模板信息 (自动参数) 一致")
    check(m.get_train_params("零件A") == r['train_params'], "加载后训练参数一致")

    # ---------- 5. 极性 ----------
    print("\n[5] 极性")
    inv = 255 - scene
    same_normal = None
    for pol, name in ((POLARITY_SAME, "相同"), (POLARITY_IGNORE, "任意"), (POLARITY_OPPOSITE, "相反")):
        pm = ShapeMatcher()
        pi = pm.train(tpl, roi, "p", {"polarity": pol})['info']
        a = pm.match(scene, max_matches=1)
        b = pm.match(inv, max_matches=1)
        print(f"    {name}: 正常 {pose(a)} | 反转 {pose(b)}")
        check(pi['polarity'] == pol, f"{name}: info.polarity = {pol}")
        if pol == POLARITY_SAME:
            same_normal = a
            check(len(a) == 1 and a[0]['polarity'] == 1, "相同: 正常场景命中, polarity=+1")
            check(not any(x['score'] >= 0.5 for x in b), "相同: 反转场景不命中")
        elif pol == POLARITY_OPPOSITE:
            check(not any(x['score'] >= 0.5 for x in a), "相反: 正常场景不命中")
            check(len(b) == 1 and b[0]['polarity'] == -1, "相反: 反转场景命中, polarity=-1")
            keep = lambda L: [{k: v for k, v in x.items() if k not in ('polarity', 'polarity_agreement')}
                              for x in L]
            check(keep(b) == keep(same_normal), "相反×反转场景 与 相同×正常场景 位姿/得分逐位一致")
        else:
            check(len(a) == 1 and a[0]['polarity'] == 1 and a[0]['polarity_agreement'] > 0.8,
                  "任意: 正常场景命中, polarity=+1")
            check(len(b) == 1 and b[0]['polarity'] == -1 and b[0]['polarity_agreement'] < 0.2,
                  "任意: 反转场景命中, polarity=-1")
    for bad in (-1, 3, 9):
        try:
            m.train(tpl, roi, "x", {"polarity": bad})
            check(False, f"非法 polarity={bad} 应报错")
        except ValueError:
            check(True, f"非法 polarity={bad} -> ValueError")

    # ---------- 6. 自动参数 / 角度范围 / 缩放开关 ----------
    print("\n[6] 自动参数与位姿范围")
    am = ShapeMatcher()
    ai = am.train(tpl, roi, "auto")['info']
    check(ai['angle_start'] == -180.0 and ai['angle_extent'] == 360.0, "默认: 全角度 (-180, 360)")
    check(ai['min_contrast'] > 0 and ai['min_edge_len'] > 0 and ai['levels'] >= 2
          and ai['angle_step0'] > 0 and ai['scale_step0'] > 0, "自动项均有推导结果")
    fi_ = am.train(tpl, roi, "fast", {"precise": False})['info']
    check(fi_['max_points_l0'] == 1200 and ai['max_points_l0'] == 2200, "特征点上限: 高精度 2200 / 快速 1200")
    manual = am.train(tpl, roi, "manual", {"num_levels": 3, "min_contrast": 20.0, "min_edge_len": 6,
                                           "max_points": 800, "angle_step": 1.0})['info']
    check(manual['levels'] == 3 and manual['min_contrast'] == 20.0 and manual['min_edge_len'] == 6
          and manual['max_points_l0'] == 800 and abs(manual['angle_step0'] - 1.0) < 1e-9,
          "手动指定的层数 / 对比度 / 边缘段 / 点数 / 角度步长被采用")
    check(manual['min_contrast_auto'] is False and manual['min_edge_len_auto'] is False,
          "手动指定后自动标志为 False")
    ni = am.train(tpl, roi, "noRot", {"angle_extent": 0.0, "angle_start": 0.0})['info']
    check(ni['angle_extent'] == 0.0 and ni['angle_start'] == 0.0, "angle_extent=0: 不搜索旋转")
    a = am.match(tpl, class_ids_to_match=["noRot"], max_matches=1)
    check(len(a) == 1 and a[0]['score'] > 0.99 and a[0]['angle'] == 0.0, "不搜索旋转: 原图自匹配命中, 角度 0")
    M = cv2.getRotationMatrix2D((scene.shape[1] / 2, scene.shape[0] / 2), 30.0, 1.0)
    rot = cv2.warpAffine(scene, M, (scene.shape[1], scene.shape[0]))
    check(am.match(rot, class_ids_to_match=["noRot"], max_matches=1) == [], "不搜索旋转: 30° 旋转场景不命中")
    ci = am.train(tpl, roi, "custom", {"angle_start": -10.0, "angle_extent": 20.0})['info']
    check(ci['angle_start'] == -10.0 and ci['angle_extent'] == 20.0, "自定义角度范围 (-10, 20)")
    si = am.train(tpl, roi, "noScale", {"use_scale": False})['info']
    check(si['scale_min'] == 1.0 and si['scale_max'] == 1.0, "不搜索缩放: 范围记为 (1, 1)")
    s1 = am.match(tpl, class_ids_to_match=["noScale"], max_matches=1)
    check(len(s1) == 1 and s1[0]['scale'] == 1.0, "不搜索缩放: scale=1.0")
    check(am.train(tpl, roi, "noRobust", {"robust_check": False})['info']['robust_score'] == -1,
          "关闭鲁棒性自检: robust_score=-1")
    ms = am.match(scene, class_ids_to_match=["auto", "noScale"], max_matches=2,
                  min_score=0.5, max_overlap=0.0)
    check(all(x['score'] >= 0.5 for x in ms), "min_score 过滤生效")

    # ---------- 6.1 搜索侧最小对比度: 匹配参数 + 按图自动推导 (ADR-0003) ----------
    print("\n[6.1] 搜索侧阈值归匹配参数与自动推导")
    thr_auto = am.get_template_info("auto")['search_min_contrast']
    thr_noscale = am.get_template_info("noScale")['search_min_contrast']
    check(1.0 <= thr_auto <= 4.0,
          f"匹配期自动推导值落在夹取区间 [1.0, 4.0] (实际 {thr_auto:.2f})")
    check(thr_auto == thr_noscale,
          f"同一帧的所有模板共享一次推导结果 ({thr_auto:.2f} == {thr_noscale:.2f})")
    check(thr_auto != 1.5, f"自动推导不再固定为 1.5 (本图实际 {thr_auto:.2f})")
    a_manual = am.match(scene, class_ids_to_match=["auto"], max_matches=1, search_min_contrast=2.5)
    check(am.get_template_info("auto")['search_min_contrast'] == 2.5,
          "手动值 (>0) 优先于自动推导, 并作为实际采用值回填到模板信息")
    check(am.match(scene, class_ids_to_match=["auto"], max_matches=1) and
          abs(am.get_template_info("auto")['search_min_contrast'] - thr_auto) < 1e-9,
          "再次自动匹配后回退到按图推导值")
    check(len(a_manual) == 1 and abs(a_manual[0]['x'] - 396) < 2 and abs(a_manual[0]['y'] - 271) < 2,
          "手动搜索阈值下场景匹配仍命中")

    # ---------- 7. 掩膜 ----------
    print("\n[7] 掩膜")
    neg = np.zeros((roi[3], roi[2]), np.uint8)
    neg[:, int(roi[2] * 0.6):] = 255
    m.train(tpl, roi, "掩膜件", save_dir=save_dir, negative_mask=neg)
    files = sorted(os.listdir(save_dir))
    check("掩膜件.tpl.mask.png" in files, "带掩膜的模板落盘 .tpl.mask.png")
    rm_ = m.match(scene, class_ids_to_match=["掩膜件"], max_matches=2)
    print("    masked:", pose(rm_))
    check(abs(rm_[0]['x'] - 396) < 2, "涂抹排除区后仍命中场景目标")
    m.clear()
    m.load(os.path.join(save_dir, "掩膜件.tpl.json"))
    check(strip(m.match(scene, max_matches=2)) == strip(rm_), "带掩膜模板加载后结果逐位一致")
    mm_ = m.get_template_image("掩膜件")[1]
    check(mm_ is not None and mm_.shape == (roi[3], roi[2]) and (mm_[:, int(roi[2] * 0.6):] == 0).all(),
          "get_template_image 返回掩膜 (排除区为 0)")
    pos = np.zeros((roi[3], roi[2]), np.uint8)
    pos[:, :int(roi[2] * 0.4)] = 255
    rp = m.train(tpl, roi, "识别件", positive_mask=pos)
    check(rp['info']['points_l0'] > 0, "正向涂抹 (只取左侧 40%) 训练成功")
    re_ = m.train(tpl, roi, "排除件", exclusion_zones=[
        {"type": "exclude_rect", "rect": [0, 0, 120, 80]},
        {"type": "exclude_ellipse", "rect": [300, 100, 120, 90]}])
    rx = m.match(tpl, class_ids_to_match=["排除件"], max_matches=1)
    check(len(rx) == 1 and rx[0]['score'] > 0.99, "排除区 (矩形 + 椭圆) 模板自匹配命中")

    # 掩膜贯穿自动推导 (issue 03): 同一训练图、同一训练参数, 识别区 / 排除区不同 ->
    # 自动推导的模板侧阈值 / 建议最小分数发生可预期变化; 无掩膜时与改动前行为一致。
    # (统一关闭鲁棒自检, 排除鲁棒下调对建议分的干扰, 只比较区分度推导本身)
    full_i = m.train(tpl, roi, "无掩膜基线", {"robust_check": False})['info']
    again_i = m.train(tpl, roi, "无掩膜基线2", {"robust_check": False})['info']
    check({k: full_i[k] for k in ('min_contrast', 'points_l0', 'suggest_min_score', 'diameter',
                                  'origin_x', 'origin_y')} ==
          {k: again_i[k] for k in ('min_contrast', 'points_l0', 'suggest_min_score', 'diameter',
                                   'origin_x', 'origin_y')},
          "无掩膜重复训练结果确定一致 (回归保护)")
    pos_i = m.train(tpl, roi, "识别件2", {"robust_check": False}, positive_mask=pos)['info']
    excl_i = m.train(tpl, roi, "排除件2", {"robust_check": False}, exclusion_zones=[
        {"type": "exclude_rect", "rect": [0, 0, 120, 80]},
        {"type": "exclude_ellipse", "rect": [300, 100, 120, 90]}])['info']
    check(pos_i['min_contrast'] != full_i['min_contrast'],
          f"识别区改变模板侧自动对比度 (掩膜内 {pos_i['min_contrast']:.1f} vs 全图 {full_i['min_contrast']:.1f})")
    # 建议分被夹在 [0.30, 0.60] 且本图基线已在 0.30 下限, 噪声变化不可观察;
    # 掩膜感知的可观察证据用模板侧自动对比度 (P90 分位数只取掩膜内像素)
    check(excl_i['min_contrast'] != full_i['min_contrast'],
          f"排除区改变模板侧自动对比度 ({excl_i['min_contrast']:.1f} vs 全图 {full_i['min_contrast']:.1f})")
    print(f"    min_contrast: full={full_i['min_contrast']:.1f} pos40={pos_i['min_contrast']:.1f} "
          f"excl={excl_i['min_contrast']:.1f} | suggest: full={full_i['suggest_min_score']:.3f} "
          f"excl={excl_i['suggest_min_score']:.3f}")
    # 搜索区域 (masks, 非 0 = 可搜索): 只保留 ROI 中心落在区域内的结果, 不屏蔽梯度
    m.train(tpl, roi, "零件A")
    full = m.match(scene, class_ids_to_match=["零件A"], max_matches=3)
    h, w = scene.shape[:2]
    block = np.zeros((h, w), np.uint8)
    block[200:340, 320:480] = 255              # 只包住目标中心的一小块 (远小于目标本体)
    in_region = m.match(scene, class_ids_to_match=["零件A"], masks=block, max_matches=3)
    print("    region(only target block):", pose(in_region))
    check(len(in_region) == 1 and abs(in_region[0]['x'] - 396) < 2 and abs(in_region[0]['y'] - 271) < 2,
          "搜索区域只含目标中心: 仍命中 (目标本体跨出区域不影响)")
    check(strip(in_region)[0] == strip(full)[0], "搜索区域不屏蔽梯度: 位姿 / 得分与不限定区域时逐位一致")
    check(all(200 <= r['y'] < 340 and 320 <= r['x'] < 480 for r in in_region), "结果中心全部落在搜索区域内")
    block[:] = 255
    block[200:340, 320:480] = 0                # 恰好把目标中心排除
    out_region = m.match(scene, class_ids_to_match=["零件A"], masks=block, max_matches=3)
    print("    region(exclude target block):", pose(out_region))
    check(not any(abs(x['x'] - 396) < 2 and abs(x['y'] - 271) < 2 for x in out_region),
          "目标中心被排除在搜索区域外: 不在原位命中")
    check(all(not (200 <= r['y'] < 340 and 320 <= r['x'] < 480) for r in out_region),
          "结果中心全部落在搜索区域内 (被排除块内无结果)")
    far = np.zeros((h, w), np.uint8)
    far[:200, :200] = 255
    check(m.match(scene, class_ids_to_match=["零件A"], masks=far, max_matches=3) == [],
          "搜索区域远离目标: 无结果")
    # 屏蔽区域 (shield_mask, 0 = 屏蔽): 只清零梯度降低得分, 不限制位置
    shield = np.full((h, w), 255, np.uint8)
    shield[:, 500:] = 0
    sh = m.match(scene, class_ids_to_match=["零件A"], shield_mask=shield, max_matches=3)
    print("    shield(right half):", pose(sh))
    check(sh == [] or sh[0]['score'] < full[0]['score'], "屏蔽区域覆盖大半个目标: 得分下降或不命中")
    try:
        m.match(scene, class_ids_to_match=["零件A"], masks=block, shield_mask=shield)
        check(False, "masks 与 shield_mask 同时给应报错")
    except ValueError:
        check(True, "masks 与 shield_mask 不能同时指定")
    try:
        m.match(scene, class_ids_to_match=["零件A"], masks=np.zeros((h // 2, w), np.uint8))
        check(False, "掩膜尺寸不符应报错")
    except ValueError:
        check(True, "掩膜尺寸与搜索图不一致 -> ValueError")

    # ---------- 8. 旧版门面模板导入 ----------
    print("\n[8] 旧版门面模板导入")
    legacy_dir = os.path.join(save_dir, "legacy")
    shutil.rmtree(legacy_dir, ignore_errors=True)
    os.makedirs(legacy_dir, exist_ok=True)
    # 直接构造旧版门面的落盘产物 (.info.json + .jpg), 不再依赖已移除的 sbm_* 门面
    x0, y0, rw, rh = roi
    crop = cv2.cvtColor(tpl[y0:y0 + rh, x0:x0 + rw], cv2.COLOR_BGR2GRAY)
    stem = os.path.join(legacy_dir, "旧模板")
    with open(stem + ".info.json", "w", encoding="utf-8") as f:
        json.dump({
            "class_id": "旧模板",
            "training_params": {"feature_num": 128, "weak_thresh": 30.0, "strong_thresh": 60.0},
            "sm_angle_range": [-180.0, 360.0],
            "sm_scale_range": [0.9, 1.1],
        }, f, ensure_ascii=False)
    ok, buf = cv2.imencode(".png", crop)
    assert ok
    with open(stem + ".jpg", "wb") as f:   # 旧版门面用 .jpg 扩展名写 PNG 内容
        f.write(buf.tobytes())
    cid = m.load(stem + ".info.json")
    li = m.get_template_info(cid)
    lres = m.match(scene, class_ids_to_match=[cid], max_matches=1)
    print("    legacy import:", pose(lres), {k: li[k] for k in ('levels', 'min_contrast', 'points_l0')})
    check(cid == "旧模板" and len(lres) == 1 and abs(lres[0]['x'] - 396) < 2, "旧版 yaml 模板导入后可匹配")
    check(li['min_contrast'] == 60.0 / 4.0 and li['max_points_l0'] == 128,
          "旧参数按兼容层同一规则换算 (强阈值/4 -> 最小对比度, 特征数 -> 点数上限)")

    # ---------- 9. 参数校验 / 同名重训 / remove ----------
    print("\n[9] 参数校验与模板管理")
    for bad, exc in (({"nonsense": 1}, TypeError), ({"angle_extent": -2.0}, ValueError),
                     ({"use_scale": True, "scale_min": 1.2, "scale_max": 1.0}, ValueError)):
        try:
            m.train(tpl, roi, "x", bad)
            check(False, f"训练参数 {bad} 应报错")
        except exc:
            check(True, f"train({bad}) -> {exc.__name__}")
    try:
        m.match(scene, nonsense=1)
        check(False, "未知匹配参数应报错")
    except TypeError:
        check(True, "match(未知参数) -> TypeError")
    try:
        m.train(tpl, (10, 10, 12, 12), "x")
        check(False, "过小 ROI 应报错")
    except ValueError:
        check(True, "过小 ROI -> ValueError")
    ids_before = list(m.get_loaded_class_ids())
    info_a = m.get_template_info("零件A")
    try:
        m.train(tpl, roi, "零件A", {"min_contrast": 250.0})
        check(False, "对比度过高应训练失败")
    except RuntimeError:
        check(True, "训练失败 -> RuntimeError")
    check(m.get_loaded_class_ids() == ids_before and m.get_template_info("零件A") == info_a,
          "训练失败的模板不残留, 同名旧模板保持不变")
    try:
        m.get_template_info("不存在")
        check(False, "不存在的类别应报错")
    except KeyError:
        check(True, "不存在的类别 -> KeyError")
    check(strip(m.match(tpl, class_ids_to_match=["零件A", "未加载"], max_matches=3)) == strip(self_res),
          "class_ids 含未加载类别时自动忽略")
    m.train(tpl, roi, "零件A")
    m.train(tpl, roi, "零件A")
    check(m.get_loaded_class_ids().count("零件A") == 1, "同名重训 = 替换, 类别不重复")
    check(strip(m.match(tpl, class_ids_to_match=["零件A"], max_matches=3)) == strip(self_res),
          "重训后结果与首次训练逐位一致")
    m.remove("零件A")
    check("零件A" not in m.get_loaded_class_ids(), "remove 生效")
    m.clear()
    check(m.get_loaded_class_ids() == [], "clear 生效")

    print()
    if FAILED:
        print(f"{len(FAILED)} FAILED:")
        for f in FAILED:
            print("  -", f)
        sys.exit(1)
    print("ALL NATIVE CONTRACT TESTS PASSED")


if __name__ == "__main__":
    main()
