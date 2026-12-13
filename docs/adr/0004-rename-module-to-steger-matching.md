---
status: accepted
---

# 将 vendored 模块改名为 StegerMatching

外部并入的连续梯度形状匹配模块原名 `ShapeMatchingCpp`，产物 `shape_match.dll`。它与仓库主线的
`shape_based_matching`（icp_refined）实现名字过近，代码、脚本、文档与产物文件名都容易混淆。
我们决定把模块统一改名为 **StegerMatching**（算法作者 C. Steger），并把产物、构建开关/目标、
脚本、结果目录与所有文档同步改名。

## 决策

- 目录：`src/ShapeMatchingCpp/` → `src/StegerMatching/`。
- CMake 开关：`USE_SHAPE_MATCHING_CPP` → `USE_STEGER_MATCHING`（仍默认 ON）。
- CMake 目标：`shape_match` → `steger_match`，`shape_match_shared` → `steger_match_shared`，
  `shape_match_bench` → `steger_match_bench`。
- 产物：`shape_match.dll` → `steger_match.dll`（Linux `libsteger_match.so`，macOS
  `libsteger_match.dylib`）；静态库 `libshape_match.a` → `libsteger_match.a`。
- 脚本：`bench_shape_matching_cpp.bat` → `bench_steger_matching.bat`，
  `train_pgo_shape_matching_cpp.bat` → `train_pgo_steger_matching.bat`；
  bench 结果目录 `results/bench/shape_matching_cpp/` → `results/bench/steger_matching/`。
- ADR 0001 / 0002 文件名同步改名，旧引用全部指向新路径。
- Python 门面：`python/sm_matcher.py` → `python/StegerMatcher.py`，
  `python/sm_ui.py` → `python/StegerUI.py`；测试与文档中的 import / 路径同步更新。

## 明确不改的边界

改名只影响产品名与路径，**不改任何跨边界契约**：

- `smc_*` / `sbm_*` C ABI 的导出名、结构体布局、调用约定全部保留；
  `shape_based_matching_c.dll` 的主线 C# 消费端契约（见 `docs/agents/consumer.md`）不受影响。
- 模板清单的 `"format": "shape_match_cpp.template"`、旧版 yaml 的
  `"format": "shape_match_cpp_sbmc_v1"` 与 info.json 的 `"engine": "shape_match_cpp"`
  是**已落盘数据的格式标识**，保持原值，确保旧模板仍可导入。
- Python 门面类名 `ShapeMatcher` 与契约测试文件名保留；门面模块文件名已改为
  `python/StegerMatcher.py` / `python/StegerUI.py`，UI 与测试的 import 已同步更新。

## Consequences

- 旧 DLL 路径 `build/bin/shape_match.dll` 不再被门面查找；升级后需重新构建并按新名部署。
- 环境变量 `SBM_SHAPE_MATCH_DLL` 更名为 `STEGER_MATCH_DLL`；`SBM_COMPAT_LIB` 仍作为兼容别名保留。
- 历史 ADR 0001 / 0002 的正文已随改名更新（而非另写"当时叫 X"的历史叙述），保持现行文档一致。
