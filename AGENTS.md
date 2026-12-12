# AGENTS.md

面向在本仓库工作的 AI 编程智能体的指引。

## 语言约定

本仓库所有面向人的文档（AGENTS.md、CLAUDE.md、GLOSSARY.md、docs/ 下的说明）、提交信息、以及代码注释中的说明性文字，统一使用中文撰写。仅保留无法翻译的标识符原文：GitHub 标签名（如 `needs-triage`）、命令（如 `gh`）、文件路径、API / 符号名。后续新增文档默认沿用中文。

## Agent skills

### Issue tracker（问题追踪器）

本仓库的 issue 与 spec 都以 GitHub issues 形式存在，相关技能使用 `gh` CLI 进行操作。详见 `docs/agents/issue-tracker.md`。

### Triage 标签

采用五个规范的 triage 角色，标签字符串与其名称一致（`needs-triage`、`needs-info`、`ready-for-agent`、`ready-for-human`、`wontfix`）。详见 `docs/agents/triage-labels.md`。

### Domain docs（域文档）

单上下文布局：仓库根目录一个 `GLOSSARY.md`，外加 `docs/adr/`。详见 `docs/agents/domain.md`。

## 构建环境

本仓库依赖 VS（MSVC）、OpenCV、Eigen、Python；各机器路径不同，故**不写死绝对路径**：VS/cmake/ninja 由 `vswhere` 自动定位，依赖位置由各机器通过环境变量或 `scripts/configure.local.bat`（git 忽略）注入。可移植构建命令、关键坑（OpenCV_RUNTIME=vc16、USE_CUDA 默认 OFF、SBM_SIMD_LEVEL 跨机器注意）、本地偏离项见 `docs/agents/build.md`。

## C# 消费端（ABI 契约）

本仓库产出的 `shape_based_matching_c.dll` 被一个**独立的 C# 工程**经 P/Invoke 调用，
两者是跨仓库契约（导出名 / 跨边界结构体字段 / 调用约定 / 位数必须同步），且**消费端路径
每台机器不同**（写在各机的 `scripts/configure.local.bat` 里，不进仓库）。契约内容与校验
方法见 `docs/agents/consumer.md`。**触发：涉及 C API 改动、DLL 部署、C# 报加载 / 入口点
错误，或"接口是不是被改了"的怀疑时查阅。**

## ShapeMatchingCpp 兼容模块

`src/ShapeMatchingCpp/` 是整套并入的第二套形状匹配实现，开关 `USE_SHAPE_MATCHING_CPP` 默认 ON，产物 `shape_match.dll` 与 C# 消费端使用的 DLL 并存。**触发：涉及该模块的构建、bench（`scripts/bench_shape_matching_cpp.bat`）、Python 门面（`python/sm_matcher.py` / `sm_ui.py`）或 `sbm_*` 符号冲突时查阅** `docs/adr/0001-vendor-shape-matching-cpp.md` 与 `GLOSSARY.md`。

该模块的参数归属有硬性约定：**位姿搜索范围（角度 / 缩放范围与步长）与极性只在模板训练参数里指定，匹配参数只描述搜索行为（含搜索侧最小对比度）**；`smc_*` 是 C ABI v3，`sbm_*` 的结构体布局不得改动（C# 消费端契约）。**触发：改动该模块的内核参数、极性、搜索区域 / 屏蔽区域、`smc_*` / `sbm_*` C ABI 或两套 Python 门面时查阅** `docs/adr/0002-shape-matching-cpp-template-params-polarity.md` 与 `docs/adr/0003-auto-param-inference-and-region-aware.md`（搜索阈值归属、自动推导与区域对齐、推导值回填）；改动后跑三个契约测试 `python/tests/test_sm_native_contract.py`、`test_sm_ui_contract.py`、`test_sm_shim_contract.py`（在仓库根目录运行）与 `src/ShapeMatchingCpp/tools/test_sbm_compat.c`。

## 报告与文档指针

- `OPTIMIZATION_REPORT.md`（根目录，本文件即指针）→ `docs/OPTIMIZATION_REPORT.md`：性能优化结论、加速比、已修复缺陷根因、bench_json 与 `SBM_*` 环境变量用法。**触发：性能 / 回归 / 缺陷根因相关时查阅。**
- `docs/ellipse_compare_report.md`：椭圆双路（standard/AAMED）的热点剖析、bench 工具（`apps/ellipse/ellipse_bench`、`aamed_bench`）、opt-in 开关（`ELLIPSE_BENCH_PROFILE`、`SBM_AAMED_TILED_TRACE`）与等价性教训（第 9.2 节：AAMED 对浮点舍入混沌，优化须逐位复现原算术）。**触发：椭圆检测性能 / 回归 / 结果漂移相关时查阅；第 5 节旧结论已被第 9 节实测推翻。**
- 基准配置已集中到 `bench/`（`bench/bench.json` 等），由 `apps/matching/bench_json.cpp` 读取；训练产物落在 `results/bench/<变体>/`（git 忽略），不要在仓库根目录新建散落的输出目录。
