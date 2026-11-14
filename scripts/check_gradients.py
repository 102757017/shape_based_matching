#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_gradients.py —— dx_/dy_ 梯度级逐位等价性回归。

check_result.bat 只校验精修位姿(2px/0.5° 容差), 看不到梯度级偏差; 而本仓库的
性能纪律要求 fusion 链改动"数值逐位一致"。本工具在两个匹配模式下分别跑 match,
直读 pybind 暴露的 Detector.dx_/dy_ 做逐位比较, 报告差异数/最大幅度/处理区边界
环(1px)内外分类。语义约定(docs/agents/fusion-internals.md 推论二): 旧路径内部
tile 缓冲延伸出图像, 边界环上的梯度是"部分卷积核虚拟值" —— 二段式补算方案在环上
与之不同是已文档化的行为(off-ring 差异则一律视为缺陷)。

模式在各自子进程中运行(环境变量标志在首次 match() 时缓存, 单进程无法切换):
  default  无环境变量(全图前缀)
  fast     SBM_SKIP_FINE_LEVEL=1 + SBM_ICP_SCENE_ROI=1
  fast_b1  fast + SBM_FAST_DXY_ROI=1 (opt-in ROI 补算)

用法(仓库根目录运行, 由 check_gradients.bat 调用):
  check_gradients.py                              # 默认: default vs fast, --runs 2
  check_gradients.py --ref default --cmp fast_b1 --runs 2 --allow-ring
  check_gradients.py --list

--runs N: 每模式连跑 N 次, 比较最后一次的梯度 —— 用于跨帧门控收敛后的状态
(如 fast_b1 在大覆盖场景第 2 帧起自动回退全图路径, 逐位一致)。

退出码: 0 = PASS, 1 = FAIL。stdout 保持 ASCII(GBK 控制台安全, 与 check_abi.py 约定一致)。
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys

# 各模式的差异环境变量; worker 会先清掉外层所有 SBM_* 再套用本表, 保证模式纯净。
MODES = {
    "default": {},
    "fast": {"SBM_SKIP_FINE_LEVEL": "1", "SBM_ICP_SCENE_ROI": "1"},
    "fast_b1": {"SBM_SKIP_FINE_LEVEL": "1", "SBM_ICP_SCENE_ROI": "1",
                "SBM_FAST_DXY_ROI": "1"},
}


def run_worker(args):
    """主流程: 为 ref/cmp 两个模式各派一个子进程 dump 梯度, 然后逐位比较。"""
    out_dir = os.path.abspath(args.out)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    for mode in (args.ref, args.cmp):
        if mode not in MODES:
            print("[FAIL] check_gradients: unknown mode '%s' (known: %s)"
                  % (mode, ", ".join(sorted(MODES))))
            return 1
        cmd = [sys.executable, os.path.abspath(__file__), "--worker",
               "--config", args.config, "--mode", mode,
               "--runs", str(args.runs), "--out", out_dir]
        env = dict(os.environ)
        env.update(MODES[mode])
        proc = subprocess.run(cmd, env=env, cwd=os.getcwd())
        if proc.returncode != 0:
            print("[FAIL] check_gradients: worker for mode '%s' failed" % mode)
            return 1
    return compare(out_dir, args)


def worker(args):
    """子流程: 在指定模式下加载模板并连跑 N 次 match, 存最后一次的 dx_/dy_。"""
    os.environ.update(MODES[args.mode])
    for key in [k for k in os.environ if k.startswith("SBM_")]:
        if key not in MODES[args.mode]:
            del os.environ[key]

    sys.path.insert(0, os.path.join("build", "bindings", "python"))
    import cv2  # noqa: E402
    import numpy as np  # noqa: E402
    import shape_based_matching_py as sbmpy  # noqa: E402

    with open(args.config, "r") as f:
        cfg = json.load(f)
    class_id = cfg["class_id"]
    yaml_path = os.path.join(cfg["save_dir"], class_id + ".yaml")
    if not os.path.exists(yaml_path):
        print("[FAIL] check_gradients: trained templates not found: %s"
              % yaml_path)
        print("       run scripts\\check_result.bat or bench_json first.")
        return 1

    det = sbmpy.Detector()
    det.readClasses([class_id], yaml_path)
    img = cv2.imread(cfg["match"]["scene"])
    if img is None:
        print("[FAIL] check_gradients: cannot read scene %s"
              % cfg["match"]["scene"])
        return 1

    m = cfg["match"]
    p = sbmpy.MatchParams()
    p.class_ids = [class_id]
    p.min_confidence = float(m["score_threshold"])
    p.nms = bool(m["use_nms"])
    p.nms_overlap = float(m["nms_threshold"])
    p.max_matches = int(m["max_matches"])
    p.use_refine = bool(m["use_refine"])
    p.min_fitness = float(m["min_fitness"])
    p.max_overlap = float(m["max_overlap"])

    ms = []
    for _ in range(args.runs):
        ms = det.match(img, p)

    mode_dir = os.path.join(args.out, args.mode)
    os.makedirs(mode_dir, exist_ok=True)
    np.save(os.path.join(mode_dir, "dx.npy"), det.dx_)
    np.save(os.path.join(mode_dir, "dy.npy"), det.dy_)
    with open(os.path.join(mode_dir, "matches.json"), "w") as f:
        json.dump([{"x": m0.x, "y": m0.y, "width": m0.width, "height": m0.height,
                    "similarity": m0.similarity, "angle": m0.angle,
                    "fitness": m0.fitness} for m0 in ms], f)
    print("[grad] worker mode=%s runs=%d matches=%d" % (args.mode, args.runs, len(ms)))
    return 0


def compare(out_dir, args):
    """读两份 dump, 逐位比较并按处理区边界环分类。"""
    import numpy as np

    with open(args.config, "r") as f:
        cfg = json.load(f)
    # 处理区 = 图像尺寸向下取 T 层最小公倍数的倍数(low-level match 的 biggest_img)
    lcm = math.lcm(*[int(t) for t in cfg["train"]["pyramid_levels"]])

    ok = True
    for name in ("dx", "dy"):
        a = np.load(os.path.join(out_dir, args.ref, name + ".npy"))
        b = np.load(os.path.join(out_dir, args.cmp, name + ".npy"))
        if a.shape != b.shape or a.dtype != b.dtype:
            print("[FAIL] check_gradients: %s shape/dtype mismatch: %s/%s vs %s/%s"
                  % (name, a.shape, a.dtype, b.shape, b.dtype))
            ok = False
            continue
        diff = a != b
        ndiff = int(diff.sum())
        if ndiff == 0:
            print("[grad] %s: bit-identical" % name)
            continue
        ys, xs = diff.nonzero()
        H, W = a.shape
        rows, cols = H // lcm * lcm, W // lcm * lcm
        # 边界环 = 处理区最外 1px(行 0/R-1, 列 0/C-1); 区外像素两种模式都不写,
        # 出现差异说明有越界写或池错位, 同样按缺陷处理。
        in_region = (ys < rows) & (xs < cols)
        on_ring = np.isin(xs, [0, cols - 1]) | np.isin(ys, [0, rows - 1])
        off_ring = int((in_region & ~on_ring).sum())
        outside = int((~in_region).sum())
        print("[grad] %s: ndiff=%d max_abs=%d off_ring=%d outside=%d "
              "(T lcm=%d, region %dx%d of %dx%d)"
              % (name, ndiff, int(np.abs(a - b).max()), off_ring, outside,
                 lcm, rows, cols, H, W))
        if off_ring or outside:
            print("[FAIL] check_gradients: %s has off-ring differences "
                  "(see dumps in %s)" % (name, out_dir))
            ok = False
        elif not args.allow_ring:
            print("[FAIL] check_gradients: %s differs on the boundary ring; "
                  "pass --allow-ring to accept the documented ring semantics "
                  "(dumps in %s)" % (name, out_dir))
            ok = False
        else:
            print("[grad] %s: ring-only deviation (accepted via --allow-ring)" % name)
    if ok:
        print("[PASS] check_gradients: %s vs %s" % (args.ref, args.cmp))
        return 0
    return 1


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--config", default="bench/bench.json")
    ap.add_argument("--ref", default="default")
    ap.add_argument("--cmp", default="fast")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--allow-ring", action="store_true",
                    help="accept deviations confined to the 1px boundary ring")
    ap.add_argument("--out", default=os.path.join(os.environ.get("TEMP", "."),
                                                  "sbm_check_gradients"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--mode", default="default", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.list:
        for name, env in sorted(MODES.items()):
            print("%-8s %s" % (name, env))
        return 0
    if args.worker:
        return worker(args)
    return run_worker(args)


if __name__ == "__main__":
    sys.exit(main())
