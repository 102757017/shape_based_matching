#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_ellipse.py —— 椭圆双路(standard / AAMED)的回归断言。

本仓库 smoke 的匹配路线有 check_result(语义级) + check_gradients(逐位级) 两层
兜底, 椭圆路线此前一行检查都没有 —— 而 AAMED 管线对浮点舍入是混沌的
(docs/ellipse_compare_report.md 9.2 节: "数值等价"的改动实测造成 4 度级偏移),
恰恰最需要逐位守护。本脚本补上, 全部输出 ASCII(GBK 控制台约定)。

四条断言:
1) standard 路线程数自洽: num_threads 自动 vs 单线程, 输出签名必须逐位一致。
   (parallelFor 的结果按索引序合并是有意设计, 合并顺序回归会被它抓住)
2) AAMED 串行确定性: 两次运行签名必须逐位一致。(捕获非确定性回归)
3) AAMED tile 并行确定性: SBM_AAMED_TILED_TRACE=1 下两次运行签名必须逐位一致。
   (tile 并行非位等价但必须确定 —— 同输入逐字节同输出, 见报告 9.5 节)
4) golden 签名: 双路串行输出与 scripts/ellipse_golden.txt 逐位比对。
   golden 锁住逐位浮点行为; 换 OpenCV 版本(Canny 边缘会漂)后属预期漂移,
   确认改动有意后用 --update 重生成并随代码一起提交。

用法:
    check_ellipse.py --std-exe <ellipse_bench.exe> --aamed-exe <aamed_bench.exe> ...
    --update 重新生成 golden(仅在与代码改动一起提交时使用)
"""
import argparse
import os
import re
import subprocess
import sys

SIG_RE = re.compile(r"^\s*sig:\s*(.*)$")
DEFAULT_GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ellipse_golden.txt")


def run_sig(argv, env_over, tag):
    """跑一次 bench, 返回签名串(第一个 'sig:' 行的载荷); 没有即失败。"""
    env = dict(os.environ)
    env.update(env_over)
    proc = subprocess.run(argv, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace")
    for line in (proc.stdout or "").splitlines():
        m = SIG_RE.match(line)
        if m:
            return m.group(1).strip()
    sys.exit("[ERROR] check_ellipse: no 'sig:' line in output (%s, exit=%d)\n%s"
             % (tag, proc.returncode, (proc.stdout or "")[-2000:]))


def load_golden(path):
    golden = {}
    if not os.path.exists(path):
        return golden
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 3:
                golden[(parts[0], parts[1])] = parts[2]
    return golden


def main():
    ap = argparse.ArgumentParser(description="ellipse routes regression assertions")
    ap.add_argument("--std-exe", required=True, help="ellipse_bench.exe path")
    ap.add_argument("--aamed-exe", required=True, help="aamed_bench.exe path")
    ap.add_argument("--image", action="append", default=[], required=True,
                    help="test image, repeatable (must contain detectable ellipses)")
    ap.add_argument("--golden", default=DEFAULT_GOLDEN)
    ap.add_argument("--update", action="store_true",
                    help="rewrite golden file from this run instead of asserting")
    args = ap.parse_args()

    failures = []
    golden = load_golden(args.golden)
    new_golden = []

    # golden 键统一 normpath: bat 用反斜杠、直调用正斜杠, 不归一则键不一致
    # 会把"全部 missing"误报成回归
    images = [os.path.normpath(img) for img in args.image]

    for img in images:
        # 1) standard 路线程数自洽
        sig_auto = run_sig([args.std_exe, img, "--iters", "1", "--threads", "0"], {}, "std auto")
        sig_one = run_sig([args.std_exe, img, "--iters", "1", "--threads", "1"], {}, "std single")
        if sig_auto != sig_one:
            failures.append("threading self-consistency broken on %s "
                            "(auto vs single-thread sigs differ)" % img)
        new_golden.append((img, "std", sig_auto))

        # 2) AAMED 串行确定性
        sig_a1 = run_sig([args.aamed_exe, img, "--iters", "1"], {}, "aamed run1")
        sig_a2 = run_sig([args.aamed_exe, img, "--iters", "1"], {}, "aamed run2")
        if sig_a1 != sig_a2:
            failures.append("AAMED serial determinism broken on %s" % img)
        new_golden.append((img, "aamed", sig_a1))

        # 3) AAMED tile 并行确定性
        tiled_env = {"SBM_AAMED_TILED_TRACE": "1"}
        sig_t1 = run_sig([args.aamed_exe, img, "--iters", "1"], tiled_env, "aamed tiled run1")
        sig_t2 = run_sig([args.aamed_exe, img, "--iters", "1"], tiled_env, "aamed tiled run2")
        if sig_t1 != sig_t2:
            failures.append("AAMED tiled determinism broken on %s" % img)

        # 4) golden 比对(双路串行)
        for kind, sig in (("std", sig_auto), ("aamed", sig_a1)):
            want = golden.get((img, kind))
            if want is None:
                failures.append("golden missing: %s %s (run --update and commit)" % (img, kind))
            elif want != sig:
                failures.append("golden mismatch: %s %s "
                                "(unexpected FP/output drift; if intentional, run --update)"
                                % (img, kind))
        if not sig_auto or not sig_a1:
            failures.append("empty sig on %s: chosen image has no detectable ellipses" % img)

    if args.update:
        with open(args.golden, "w", encoding="utf-8", newline="\n") as f:
            for img, kind, sig in new_golden:
                f.write("%s\t%s\t%s\n" % (img, kind, sig))
        print("[OK] check_ellipse: golden rewritten -> %s" % args.golden)
        return

    for msg in failures:
        print("[FAIL] check_ellipse: %s" % msg)
    if failures:
        sys.exit(1)
    print("[PASS] check_ellipse: threading self-consistency + determinism (serial/tiled)"
          " + golden (%d images x std/aamed)" % len(args.image))


if __name__ == "__main__":
    main()
