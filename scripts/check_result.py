#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_result.py —— bench_json 结果行的语义级回归断言。

对比三份 bench_json 的 stdout 日志, 机械捕获两类缺陷:

1) 模式一致性: 默认链路 vs 快速模式(SBM_SKIP_FINE_LEVEL=1 + SBM_ICP_SCENE_ROI=1)
   必须都有命中, 且精修位姿一致(位置差 <= 2px, 角度差 <= 0.5 度)。
   (捕获示例: 快速模式返回的粗层坐标未做 L0 层级映射 -> ICP 飞掉 -> 0 匹配)

2) 场景平移 staleness: 场景平移 (dx,dy) 后, 精修位置必须同步平移(<= 8px)。
   (捕获示例: ICP 场景缓存的旧"数据指针相同=内容相同"判据缺陷 —— 平移帧的
    精修位置会被旧边缘点云拖回原位)

用法:
    check_result.py default.log fast.log shifted.log --shift 64 64

日志即 bench_json 的 stdout 重定向; 任一断言失败打印 FAIL 并退出非 0。
"""
import argparse
import re
import sys

# [result] #0 score=96.51 x=267.00 y=31.00 angle=333.000 scale=1.0000 refined=(884.95,467.78,333.413) fitness=1.000 tpl=111
RESULT_RE = re.compile(
    r"\[result\] #0 .*refined=\(([-0-9.eE+]+),([-0-9.eE+]+),([-0-9.eE+]+)\)")


def parse_top(log_path):
    """取日志里第一条 [result] #0 的精修位姿; 0 匹配/无结果行返回 None。"""
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = RESULT_RE.search(line)
            if m:
                x, y, a = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
                return (x, y, a)
    return None


def dist(ax, ay, bx, by):
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def angle_diff(a, b):
    """角度差, 归一到 [-180, 180)。"""
    return (a - b + 180.0) % 360.0 - 180.0


def main():
    ap = argparse.ArgumentParser(description="bench_json 结果语义回归断言")
    ap.add_argument("default_log", help="默认链路日志")
    ap.add_argument("fast_log", help="快速模式(SBM_SKIP_FINE_LEVEL=1 + SBM_ICP_SCENE_ROI=1)日志")
    ap.add_argument("shifted_log", help="默认链路 + --shift 的日志")
    ap.add_argument("--shift", nargs=2, type=float, required=True, metavar=("DX", "DY"))
    ap.add_argument("--pair", nargs=3, action="append", default=[],
                    metavar=("NAME", "DEFAULT_LOG", "FAST_LOG"),
                    help="额外的模式一致性检查(只断言默认 vs 快速, 不做平移), 可重复")
    ap.add_argument("--pos-tol", type=float, default=2.0, help="模式一致性位置容差(px)")
    ap.add_argument("--angle-tol", type=float, default=0.5, help="模式一致性角度容差(度)")
    ap.add_argument("--shift-tol", type=float, default=8.0, help="平移同步容差(px)")
    args = ap.parse_args()

    logs = {}
    for name, path in (("default", args.default_log), ("fast", args.fast_log),
                       ("shifted", args.shifted_log)):
        logs[name] = parse_top(path)
        if logs[name] is None:
            print(f"[FAIL] check_result: no [result] #0 refined pose in {name} log"
                  f" (0 matches or run failed): {path}")
            return 1

    dx, dy, da = logs["default"]
    fx, fy, fa = logs["fast"]
    sx, sy, sa = logs["shifted"]

    # 1) 模式一致性
    mode_pos = dist(dx, dy, fx, fy)
    mode_ang = abs(angle_diff(da, fa))
    print(f"[check] mode equivalence: default=({dx:.2f},{dy:.2f},{da:.3f}) "
          f"fast=({fx:.2f},{fy:.2f},{fa:.3f}) dpos={mode_pos:.2f}px dangle={mode_ang:.3f}deg")
    if mode_pos > args.pos_tol or mode_ang > args.angle_tol:
        print(f"[FAIL] check_result: fast-mode refined pose differs from default path"
              f" (tolerance pos<={args.pos_tol}px angle<={args.angle_tol}deg)")
        return 1

    # 2) 场景平移 staleness: shifted 应 = default + (dx,dy)
    ex, ey = dx + args.shift[0], dy + args.shift[1]
    shift_pos = dist(ex, ey, sx, sy)
    print(f"[check] shift sync: shifted=({sx:.2f},{sy:.2f}) expected=({ex:.2f},{ey:.2f}) "
          f"dpos={shift_pos:.2f}px")
    if shift_pos > args.shift_tol:
        print(f"[FAIL] check_result: refined position did not follow the scene shift"
              f" - possible ICP scene-cache staleness (tolerance<={args.shift_tol}px)")
        return 1

    # 3) 额外的模式一致性检查(--pair, 如 case1)
    for name, d_log, f_log in args.pair:
        p = parse_top(d_log)
        q = parse_top(f_log)
        if p is None or q is None:
            print(f"[FAIL] check_result: pair '{name}' missing [result] #0 pose"
                  f" in {'default' if p is None else 'fast'} log")
            return 1
        p_pos = dist(p[0], p[1], q[0], q[1])
        p_ang = abs(angle_diff(p[2], q[2]))
        print(f"[check] mode equivalence [{name}]: dpos={p_pos:.2f}px dangle={p_ang:.3f}deg")
        if p_pos > args.pos_tol or p_ang > args.angle_tol:
            print(f"[FAIL] check_result: pair '{name}' fast-mode pose differs from default"
                  f" (tolerance pos<={args.pos_tol}px angle<={args.angle_tol}deg)")
            return 1

    print("[PASS] check_result: mode equivalence + shift sync")
    return 0


if __name__ == "__main__":
    sys.exit(main())
