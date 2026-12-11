---
status: accepted
---

# 整套并入 ShapeMatchingCpp 并默认开启

为引入连续梯度形状匹配算法，我们决定把外部的 ShapeMatchingCpp 整套源码并入 `src/ShapeMatchingCpp/`，由默认开启的 `USE_SHAPE_MATCHING_CPP` 开关接入构建；它保留自己的 `sbm_*` / `smc_*` C ABI 与 Python ctypes 门面，作为与现有 `shape_based_matching_c.dll` 并存的独立动态库，而不替换现有实现。理由是这两套算法实现差异很大，先并存再比较，比直接改现有匹配主线风险更低。

## Considered options

- 只移植核心算法为独立可选模块：被否决，需求是整套并入、保留原库全部接口与示例。
- 作为可切换第二后端接入 `MatcherCore`：被否决，会连带改动 C API、Python 绑定与独立 C# 消费端。
- 整套并入并保持独立产物：采纳。

## Consequences

- `shape_match.dll` 与 `shape_based_matching_c.dll` 都导出 `sbm_*`；二者不互相链接，消费端按 DLL 文件名分别加载。
- 移植只做可移植性与构建修补（MSVC 文件枚举、计时、`M_PI`、导出宏、bench 链接以及中文 UTF-8 路径读写），算法算术保持不变；源库基准快照保留在 vendored `results/`。
- Python 门面改名为 `python/sm_matcher.py` 与 `python/sm_ui.py`，不覆盖现有 `matcher.py` / `ui.py`。
