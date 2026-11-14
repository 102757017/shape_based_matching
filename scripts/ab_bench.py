#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ab_bench.py —— 噪声机器上的交替 A/B 计时协议。

背景: 开发机热噪声可达 ±20%, 单边计时先后跑 A 再跑 B 会把频率漂移/后台任务
混进结论(本会话曾因此先后得出"无收益"和"收益消失"两次错误结论)。本脚本把
会话内沉淀的测量协议固化成可执行文件: 两命令**交替**运行, 逐图报告 median
与相对变化。

stdout 一律 ASCII(GBK 控制台约定, 见 check_result.py 头部), 中文只放注释。

用法:
    python scripts/ab_bench.py ^
        --cmd-a "build/apps/ellipse/aamed_bench.exe {img} --iters 5" ^
        --cmd-b "build/apps/ellipse/aamed_bench.exe {img} --iters 5" ^
        --env-b "SBM_AAMED_TILED_TRACE=1" ^
        --images test/case0/1.jpg test/case3/test.png ^
        --rounds 3

    --cmd-a / --cmd-b  命令模板, 必须含 {img} 占位符
    --env-a / --env-b  各自的额外环境变量, "K=V" 形式, 可重复
    --rounds           交替轮数(每轮 A、B 各跑全部图像一遍), 取各图 median
"""
import argparse
import os
import re
import shlex
import subprocess
import sys

MEDIAN_RE = re.compile(r"median\s+([0-9.]+)\s+ms")


def parse_cmd(template, img):
    """展开 {img} 占位符并切成参数列表; Windows 路径反斜杠用 posix=False 保住。"""
    argv = shlex.split(template.format(img=img), posix=False)
    return [tok.strip('"') for tok in argv]


def run_one(cmd_argv, env_over, rounds, img):
    """跑一轮, 返回 median(ms); 解析不到输出 None。"""
    env = dict(os.environ)
    env.update(env_over)
    try:
        proc = subprocess.run(cmd_argv, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace")
    except FileNotFoundError as e:
        sys.exit("[ERROR] ab_bench: cannot launch command: %s (%s)" % (cmd_argv[0], e))
    m = MEDIAN_RE.search(proc.stdout or "")
    return float(m.group(1)) if m else None


def median_of(values):
    v = sorted(values)
    n = len(v)
    if n == 0:
        return None
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def main():
    ap = argparse.ArgumentParser(description="interleaved A/B timing harness")
    ap.add_argument("--cmd-a", required=True, help='command template A, must contain "{img}"')
    ap.add_argument("--cmd-b", required=True, help='command template B, must contain "{img}"')
    ap.add_argument("--images", nargs="+", required=True, help="test images")
    ap.add_argument("--env-a", action="append", default=[], metavar="K=V")
    ap.add_argument("--env-b", action="append", default=[], metavar="K=V")
    ap.add_argument("--rounds", type=int, default=3, help="interleaved rounds (default 3)")
    args = ap.parse_args()

    if "{img}" not in args.cmd_a or "{img}" not in args.cmd_b:
        sys.exit("[ERROR] ab_bench: --cmd-a/--cmd-b must contain {img}")

    def to_env(pairs):
        out = {}
        for kv in pairs:
            k, _, v = kv.partition("=")
            out[k] = v
        return out

    env_a, env_b = to_env(args.env_a), to_env(args.env_b)
    samples = {img: {"a": [], "b": []} for img in args.images}

    for rnd in range(1, args.rounds + 1):
        for img in args.images:
            for tag, tmpl, env in (("A", args.cmd_a, env_a), ("B", args.cmd_b, env_b)):
                ms = run_one(parse_cmd(tmpl, img), env, args.rounds, img)
                if ms is None:
                    sys.exit("[ERROR] ab_bench: no 'median ... ms' in output of %s on %s"
                             % (tag, img))
                samples[img][tag.lower()].append(ms)

    print("interleaved A/B, %d rounds x %d images" % (args.rounds, len(args.images)))
    if args.rounds < 3:
        print("[WARN] rounds < 3: machine noise on laptops reaches +-20%, medians unstable")
    for img in args.images:
        a = median_of(samples[img]["a"])
        b = median_of(samples[img]["b"])
        delta = (b - a) / a * 100.0 if a else float("nan")
        print("  %-28s A=%8.2f ms  B=%8.2f ms  delta=%+7.1f%%"
              % (img, a, b, delta))
    print("note: use medians across rounds; single-run numbers on laptops are noise-dominated")


if __name__ == "__main__":
    main()
