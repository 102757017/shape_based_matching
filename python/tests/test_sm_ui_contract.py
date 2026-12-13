#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""StegerUI.py 契约测试 (离屏, 无需显示器) —— 逐个复刻界面上的完整操作流。

背景: 旧界面经 sbm_* 兼容层训练后总是用"重新加载的模板"替换刚训练的模板, 而重载会丢步长,
导致"训练成功, 但用原图自匹配匹配不到任何对象"。本测试把这条路径固化为回归用例。

覆盖 (数据: src/StegerMatching/data/model.bmp + data/test/):
  1. 训练页默认值 = 内核默认值; 「自动 / 不搜索旋转 / 缩放开关」联动
  2. 训练: 训练即登记 (模板直接进句柄, 不再二次加载), 落盘, 模板信息卡片
  3. 用训练原图当测试图自匹配能命中 (回归)
  4. 场景匹配 + 结果表 (含极性列)
  5. 匹配 ROI = 搜索区域: 只保留中心落在区域内的目标
  6. 参数应用到选中: 立即重训并同步落盘; 任意极性在反转场景判定为 -1
  7. 从文件载入 -> 参数回填 -> 改参重训 -> 仍可匹配
  8. 删除 / 清空; 画布显示测试图时不允许画训练 ROI

未安装 PySide6 时跳过。运行: 在项目根目录 python python/tests/test_sm_ui_contract.py
"""
import json
import os
import shutil
import sys

import numpy as np

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_TEST_DIR, ".."))
sys.path.insert(0, os.path.join(_TEST_DIR, "..", ".."))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # 必须在创建 QApplication 之前

import cv2  # noqa: E402

try:
    from PySide6.QtCore import QRect  # noqa: E402
    from PySide6.QtWidgets import QApplication  # noqa: E402
    import StegerUI  # noqa: E402
except ImportError as exc:                              # pragma: no cover
    print(f"SKIP: 需要 PySide6 ({exc})")
    sys.exit(0)

FAILED = []


def check(cond, msg):
    print(("  [PASS] " if cond else "  [FAIL] ") + msg)
    if not cond:
        FAILED.append(msg)


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sm_dir = os.path.join(root, "src", "StegerMatching")
    tpl_path = os.path.join(sm_dir, "data", "model.bmp")
    scene_path = os.path.join(sm_dir, "data", "test", "20261210200315.bmp")
    save_dir = os.path.join(root, "results", "bench", "steger_matching", "smc_tpl_ui")
    shutil.rmtree(save_dir, ignore_errors=True)
    roi = (99, 157, 521, 267)   # 基准 ROI (真值: center≈(396,271) ang≈0.36° scale≈0.962)

    app = QApplication.instance() or QApplication(sys.argv)
    win = StegerUI.TemplateMatchingApp()
    win.resize(1440, 900)
    win.show()
    app.processEvents()
    matcher = win.matcher

    # ---------- 1. 默认值与联动 ----------
    print("\n[1] 训练页默认值")
    d = win.collect_train_params()
    check(d == {"num_levels": 0, "angle_start": 0.0, "angle_extent": -1.0, "angle_step": 0.0,
                "use_scale": True, "scale_min": 0.9, "scale_max": 1.1, "scale_step": 0.0,
                "polarity": 0, "min_contrast": 0.0, "min_edge_len": 0,
                "max_points": 0, "precise": True, "robust_check": True},
          "默认 = 内核默认 (全角度 / 缩放 0.9~1.1 / 极性相同 / 数值项自动; 无搜索侧阈值)")
    check(win.collect_match_params() == {"search_min_contrast": 0.0},
          "搜索侧最小对比度在匹配页且默认自动 (0 = 自动按测试图推导, ADR-0003)")
    check(not hasattr(win, "train_search_min_contrast"),
          "训练页不再有搜索侧最小对比度控件")
    check(not win.train_angle_start.isEnabled() and not win.train_angle_extent.isEnabled(),
          "全角度: 起始角 / 角度范围置灰")
    win.train_angle_mode.setCurrentIndex(1)
    check(win.train_angle_start.isEnabled() and not win.train_angle_extent.isEnabled()
          and win.collect_train_params()["angle_extent"] == 0.0, "不搜索旋转: 只可编辑起始角")
    win.train_angle_mode.setCurrentIndex(2)
    check(win.train_angle_extent.isEnabled(), "自定义范围: 起始角 / 角度范围可编辑")
    win.train_angle_mode.setCurrentIndex(0)
    win.train_scale_enable.setChecked(False)
    check(not win.train_scale_min.isEnabled() and not win.collect_train_params()["use_scale"],
          "缩放开关: 关闭后范围置灰")
    win.train_scale_enable.setChecked(True)
    p = {"num_levels": 4, "angle_start": -15.0, "angle_extent": 30.0, "angle_step": 1.5, "use_scale": True,
         "scale_min": 0.8, "scale_max": 1.2, "scale_step": 0.02, "polarity": 2, "min_contrast": 12.0,
         "min_edge_len": 8, "max_points": 1500, "precise": False,
         "robust_check": False}
    win.set_train_params(p)
    check(win.collect_train_params() == p, "set_train_params -> collect_train_params 往返一致")
    win.set_train_params(d)
    check(win.search_score.value() == 0 and win.search_num_matches.value() == 1
          and abs(win.max_overlap_spinbox.value() - 0.25) < 1e-9 and not win.enable_icp_checkbox.isChecked(),
          "匹配页默认 = 内核默认 (最小分数自动 / 1 个 / 重叠 0.25 / ICP 关)")

    # ---------- 2. 训练 ----------
    print("\n[2] 训练")
    win._load_image_path(tpl_path, "train")
    check(win.tabs.currentIndex() == 0 and win.canvas_kind == "train", "加载训练图后切到训练页")
    win.set_main_roi(QRect(*roi))
    win.class_id_input.setText("零件A")
    win.save_dir_input.setText(save_dir)
    win.train_template()
    check(win.status_pill.text() == "PASS", f"训练状态 PASS ({win.status_msg.text()})")
    check(matcher.get_loaded_class_ids() == ["零件A"], "训练即登记: 模板直接在句柄中")
    check(win.template_list_widget.count() == 1, "模板自动进入模板管理列表")
    base = os.path.join(save_dir, "零件A.tpl.json")
    check(os.path.exists(base) and os.path.exists(base.replace(".tpl.json", ".tpl.png")),
          "落盘 零件A.tpl.json + .tpl.png")
    check("角度步长" in win.train_report.text() and "鲁棒分" in win.train_report.text(),
          "⑥ 模板信息显示内核自动参数")
    info_a = matcher.get_template_info("零件A")
    got = (win.train_levels.derived_text(), win.train_min_contrast.derived_text(),
           win.train_min_edge_len.derived_text(), win.train_max_points.derived_text(),
           win.search_score.derived_text(), win.search_min_contrast.derived_text())
    want = (str(info_a['levels']), f"{info_a['min_contrast']:.1f}",
            str(info_a['min_edge_len']), str(info_a['max_points_l0']),
            f"{info_a['suggest_min_score'] * 100.0:.0f}",
            f"{info_a['search_min_contrast']:.2f}")
    check(all(g == w for g, w in zip(got, want)),
          f"训练成功后推导值回填数值框: 层数='{got[0]}' 对比度='{got[1]}' 边缘段='{got[2]}' "
          f"点上限='{got[3]}' 建议分='{got[4]}' 搜索阈值='{got[5]}' (期望 {want})")
    check(win.train_levels.auto_check.isChecked() and win.train_min_contrast.auto_check.isChecked()
          and win.search_min_contrast.auto_check.isChecked(),
          "推导值回填不改变「自动」勾选状态 (0 仍表示自动)")
    check(not win.train_min_contrast.spin.isEnabled() and not win.search_min_contrast.spin.isEnabled(),
          "自动状态下数值框禁用但显示推导值 (取消勾选后可直接微调)")
    check(win.collect_train_params()["min_contrast"] == 0.0 and win.collect_match_params()["search_min_contrast"] == 0.0,
          "回填后 collect 与原值往返一致 (自动项仍为 0)")

    # ---------- 3. 回归: 原图自匹配 ----------
    print("\n[3] 原图自匹配 (用户报告的缺陷)")
    win._load_image_path(tpl_path, "test")        # 把训练原图当测试图
    win.match_template()
    app.processEvents()
    r = win.match_results
    print(f"    status: {win.status_msg.text()} | results: "
          f"{[(x['class_id'], round(x['score'], 4), round(x['x'], 2), round(x['y'], 2)) for x in r]}")
    check(len(r) >= 1 and r[0]["score"] > 0.99, "用原图自匹配能命中 (score > 0.99)")
    check(abs(r[0]["x"] - (roi[0] + roi[2] / 2)) < 0.3 and abs(r[0]["y"] - (roi[1] + roi[3] / 2)) < 0.3,
          "自匹配位置 = ROI 中心")
    check(win.results_table.rowCount() == len(r), "结果表行数 = 结果数")

    # ---------- 4. 场景匹配 + 结果表 ----------
    print("\n[4] 场景匹配")
    win._load_image_path(scene_path, "test")
    win.enable_icp_checkbox.setChecked(True)
    win.enable_ncc_checkbox.setChecked(True)
    win.match_template()
    app.processEvents()
    r = win.match_results
    check(len(r) == 1 and r[0]["score"] > 0.6, f"场景匹配命中 ({win.status_msg.text()})")
    scene_score = r[0]["score"]
    thr_after = matcher.get_template_info("零件A")["search_min_contrast"]
    check(1.0 <= thr_after <= 4.0,
          f"匹配后搜索侧阈值显示为本次实际推导值 (实际 {thr_after:.2f}, 在 [1,4] 内)")
    check(win.search_min_contrast.derived_text() == f"{thr_after:.2f}",
          f"匹配完成后推导值数值框同步刷新 ('{win.search_min_contrast.derived_text()}')")
    headers = [win.results_table.horizontalHeaderItem(c).text()
               for c in range(win.results_table.columnCount())]
    check("极性" in headers and "极性一致率" in headers and "ICP内点率" in headers and "NCC" in headers,
          f"结果表列: {headers}")
    cells = [win.results_table.item(0, c).text() for c in range(len(headers))]
    check(cells[1] == "零件A" and cells[7].startswith("+1") and cells[9] != "--" and cells[10] != "--",
          f"结果表一行: {cells}")
    check(r[0]["polarity"] == 1 and r[0]["icp_applied"] and r[0]["ncc"] > -1.5, "结果字段: 极性 / ICP / NCC 有效")
    win.enable_icp_checkbox.setChecked(False)
    win.enable_ncc_checkbox.setChecked(False)

    # ---------- 5. 匹配 ROI = 搜索区域 ----------
    print("\n[5] 匹配 ROI (搜索区域)")
    x0, y0 = int(r[0]["x"]), int(r[0]["y"])
    win.set_match_roi(QRect(x0 - 40, y0 - 30, 80, 60))          # 只包住目标中心的一小块
    win.match_template()
    r_in = win.match_results
    check(len(r_in) == 1 and abs(r_in[0]["x"] - r[0]["x"]) < 2,
          "匹配 ROI 只含目标中心: 仍命中 (目标本体可以跨出区域)")
    check(abs(r_in[0]["score"] - scene_score) < 1e-6,
          "搜索区域不屏蔽梯度: 得分与不限定区域时一致")
    win.set_match_roi(QRect(0, 0, 150, 150))                    # 远离目标
    win.match_template()
    check(win.match_results == [], "匹配 ROI 远离目标: 无结果")
    win.set_match_roi(QRect(200, 200, 500, 200))                # 含目标
    win.match_template()
    check(all(200 <= x["y"] < 400 and 200 <= x["x"] < 700 for x in win.match_results),
          "结果中心全部落在匹配 ROI 内")
    win.clear_match_roi()

    # ---------- 6. 参数应用到选中 ----------
    print("\n[6] 参数应用 (不搜索旋转 + 任意极性)")
    win.template_list_widget.item(0).setSelected(True)
    win.train_angle_mode.setCurrentIndex(1)
    win.train_polarity.setCurrentIndex(1)
    win.apply_params_to_selected()
    info = matcher.get_template_info("零件A")
    check(win.status_pill.text() == "PASS" and info["angle_extent"] == 0.0 and info["polarity"] == 1,
          f"应用后模板已按新参数重训 ({win.status_msg.text()})")
    with open(base, encoding="utf-8") as f:
        manifest = json.load(f)
    check(manifest["train_params"]["angle_extent"] == 0.0 and manifest["train_params"]["polarity"] == 1,
          "落盘清单同步新参数")
    scene = cv2.imdecode(np.fromfile(scene_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    inv_path = os.path.join(save_dir, "scene_inverted.png")
    cv2.imencode(".png", 255 - scene)[1].tofile(inv_path)
    win._load_image_path(inv_path, "test")
    win.match_template()
    r = win.match_results
    check(len(r) == 1 and r[0]["polarity"] == -1, "任意极性: 反转场景命中且判定为 -1")
    check(win.results_table.item(0, 7).text().startswith("-1"), "结果表极性列显示 -1 相反")

    # ---------- 7. 载入 -> 回填 -> 改参重训 ----------
    print("\n[7] 载入 / 回填 / 改参")
    win.reuse_selected_template_params()
    check(win.tabs.currentIndex() == 0 and win.canvas_kind == "train"
          and win.roi_rect.getRect() == roi and win.collect_train_params()["polarity"] == 1,
          "参数回填: 回到训练页, ROI 与参数 = 该模板的")
    check(win.train_min_contrast.derived_text() != "" and win.search_min_contrast.derived_text() != "",
          "参数回填后推导值数值框刷新")
    win.delete_selected_templates()
    check(matcher.get_loaded_class_ids() == [] and win.template_list_widget.count() == 0,
          "删除选中: 句柄与列表同步清空")
    check(win.train_levels.derived_text() == "" and win.search_min_contrast.derived_text() == "",
          "无选中模板时推导值数值框恢复默认 (derived_text 为空)")
    cid = win._load_template_file(base)
    win.template_list_widget.item(0).setSelected(True)
    check(cid == "零件A" and matcher.get_loaded_class_ids() == ["零件A"], "从 tpl.json 载入模板")
    check(win.train_min_contrast.derived_text() != "" and win.search_min_contrast.derived_text() == "1.50",
          "加载模板后推导值数值框刷新 (搜索侧阈值 = 训练后未匹配的内部回退 1.5)")
    win.reuse_selected_template_params()
    h, w = win.train_image.shape[:2]
    check((w, h) == (roi[2], roi[3]) and win.roi_rect.getRect() == (0, 0, roi[2], roi[3]),
          "回填: 载入的模板以 ROI 图为训练图")
    win.train_precise.setCurrentIndex(1)                       # 快速匹配
    win.apply_params_to_selected()
    check(matcher.get_template_info("零件A")["max_points_l0"] == 1200, "载入的模板也能改参重训 (快速 1200 点)")
    win._load_image_path(scene_path, "test")
    win.match_template()
    check(len(win.match_results) == 1 and win.match_results[0]["score"] > 0.6, "重训后的模板仍能匹配场景")

    # ---------- 8. 画布保护 / 清空 ----------
    print("\n[8] 画布保护 / 清空")
    win.set_drawing_mode("none")
    win.set_drawing_mode("roi")
    check(win.image_label.drawing_mode == "none" and win.status_pill.text() == "FAIL",
          "画布显示测试图时不允许画训练 ROI")
    win._load_image_path(tpl_path, "train")
    win.set_drawing_mode("roi")
    check(win.image_label.drawing_mode == "roi", "画布显示训练图时可进入 ROI 模式")
    win.set_drawing_mode("none")
    win.clear_all_templates()
    check(matcher.get_loaded_class_ids() == [] and win.template_entries == [], "清空所有模板")
    win.close()

    print()
    if FAILED:
        print(f"{len(FAILED)} FAILED:")
        for f in FAILED:
            print("  -", f)
        sys.exit(1)
    print("ALL UI CONTRACT TESTS PASSED")


if __name__ == "__main__":
    main()
