#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_pybind.py —— python 绑定(.pyd)冒烟检查。

smoke.bat 会编译出 shape_based_matching_py.cp311-win_amd64.pyd 但从不运行它,
python 路径坏掉（导入失败 / 类型转换崩 / 加载模板崩）不会被任何现有检查发现。
本脚本补上这条盲区: import -> 加载模板 -> 一次最小匹配 -> 断言有结果。

在仓库根目录运行 (路径相对 CWD); 由 check_result.bat 调用。
stdout 保持 ASCII (GBK 控制台安全, 与 check_abi.py 约定一致)。
"""
import os
import sys

sys.path.insert(0, os.path.join("build", "bindings", "python"))
import cv2  # noqa: E402

import shape_based_matching_py as sbmpy  # noqa: E402


def main():
    m = sbmpy.PyMatcher()
    m.add_template_class(os.path.join("results", "bench", "test_c1", "test.yaml"))
    img = cv2.imread(os.path.join("test", "case1", "test.png"))
    if img is None:
        print("[FAIL] check_pybind: cannot read test/case1/test.png")
        return 1
    res = m.match(img, 90.0)
    if len(res) < 1:
        print("[FAIL] check_pybind: match returned 0 results")
        return 1
    print("[PASS] check_pybind: import + template load + match, %d result(s)"
          % len(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
