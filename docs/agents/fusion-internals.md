# fusion 流水线内部机制（匹配链）

适用：改动 `src/matching/fusion.h` 的节点 / `ProcessManager` / `line2Dup.cpp` 的链组装，
或需要论证「数值与旧实现逐位一致」的任何工作。优化史与各轮结论见
`docs/OPTIMIZATION_REPORT.md`；本文件只讲机制事实。

## 链的结构

- 每层金字塔调用 ProcessManager 两次。前缀：`BGR2GRAY?` → `Gauss1x5` →
  `Gauss5x1withPyrdown`（→ `Sobel1x3` → `Sobel3x1WithDxy`，后者经 special headers
  顺带产出 ICP 用的 `dx_/dy_`）。后缀：`MagPhaseQuant` → `Hist3x3` → `Spread1xn` →
  `Spreadnx1` → `ResponseLinearizeTxT`（linear memory，直接写全局缓冲）。
- 最粗层一条 PM 一次跑完前缀+后缀；细层前缀先全图跑，后缀按候选 tile 补跑。

## 阈值来源（weak / strong 职责分离）

- 后缀首节点 `MagPhaseQuant1x1Node_16S_8U` 的 `mag_thresh_l2` 来自
  `Detector::res_map_mag_thresh`，即构造时的 `weak_thresh`（场景侧阈值）。
- `strong_thresh` 只在训练侧 `ColorGradientPyramid::extractTemplate` 选特征点时使用，
  不参与场景响应图。
- 两处必须保持这个分工：若把场景阈值接成 `strong_thresh`，`weak_thresh` 就会退化成
  训练侧的死参数，低对比度场景下调 weak 完全无效（历史回归，见
  `python/tests/test_threshold_semantics.py`）。

## tile 语义（一切等价性论证的基础）

- tile 起点恒为 `tileRows(32)`/`tileCols(256)` 的倍数，区域过滤只删 tile 不挪起点 →
  linearize 依赖的 `start_c % T == 0` 与 pyrdown 的偶数起点约束天然保持。
- 每 tile 三步：① 把 `in_v` 拷进线程私有 tile 缓冲，halo = 从该节点到链尾的算子半径
  累积（`padded[i] = padded[i+1] + op[i]/2`），图像外补零（`copyToWith0Bound`）；
  ② 逐节点 ping-pong（`which_buffer = i % 2`），节点 i 的 `out_headers` = 节点 i+1 的
  `in_headers`；③ 链尾直写 `out_v(cur_roi)`（`writes_global_memory()` 为 true 的节点
  改为下发全局坐标 `cur_row/cur_col`）。
- 节点 update 范围 = `in_headers` 尺寸 − 自身半径，输出写 `(r - op_row/2, c - op_col/2)`
  —— 恰好铺满下游需要的范围。节点内是逐像素确定性整型运算。

## 推论一：区域子集 = 逐位一致的子集

同一张输入图，只跑网格的一个 tile 子集与跑全图，覆盖到的输出逐位一致（每 tile 的
计算只依赖 `in_v` 与网格，不依赖其它 tile 的写）。细层响应图 ROI 裁剪与
`SBM_FAST_DXY_ROI` 的 dxy 补算都以此为正确性依据。

## 推论二（例外）：边界环是「部分卷积核虚拟值」

内部 tile 缓冲带 halo **延伸出图像**，节点在全缓冲范围上计算 —— 处理区边界环
（第 0/最后一行、列）上的中间值与梯度来自「部分卷积核对图像内像素」的非零虚拟值。
任何「把中间结果沉积为图像尺寸的 Mat 再喂给第二条链」的二段式方案，新链在环上只能
补零 → 环上梯度必然与单链不同（**环内仍逐位一致**）。这是 `SBM_FAST_DXY_ROI` 的
1px 环语义差异的根源；要消除需给 node/PM 加全局坐标偏移契约，或 pass-2 从源图重算
整条链（有经济盈亏点，见报告六轮）。

量化分类工具：`scripts/check_gradients.py` —— off-ring 差异一律视为缺陷。

## process(in_v, out_v) 契约

- `in_v` 匹配首节点的 `input_type/input_num`；`out_v` 匹配链尾的
  `output_type/output_num`。
- `out_v` 不得与 `in_v` 别名（跨 tile 的写会污染其它 tile 尚未读取的输入）。
- 死输出也要给真实 Mat（process 有非空断言）；快速模式用 `sobel_b[0]/sobel_sink_`
  接住无人读的 Sxy/Syy 平面。
- special headers：`have_special_headers` 的节点经 `link_special_header(cur_roi)`
  追加额外输出头，坐标严格按 `cur_roi` 对齐 —— 不支持全局偏移（扩展网格方案需先改
  此协议）。

## 跨帧缓冲池与缓存语义

`lm_pool_/sobel_pool_*/pyrdown_pool_/dxy_pool_` 跨帧复用，同尺寸 `create()` 为
no-op；未被本帧覆盖的区域保留旧帧内容。ICP 场景缓存的 memcmp 内容比对依赖
「内容相同则点云相同」，不依赖全图被重写 —— 部分覆盖的 `dx_/dy_` 与它兼容。

## 调试手段

- `SBM_FUSION_TRACE=1`：每 tile/每节点 stderr 轨迹；`SBM_FUSION_PROFILE=ON`
  （编译期开关）：逐节点耗时（探针本身有开销，采终值前关掉）。
- `SBM_ROI_VERBOSE=1`：tile 覆盖率 / 候选数 / 场景点云构建。
- pybind 暴露 `Detector.dx_/dy_`；`scripts/check_gradients.py` 做双模式梯度逐位比较。
