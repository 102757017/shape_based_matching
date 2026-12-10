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

## 自动探测阈值（`src/matching/auto_threshold.cpp`）

- 目标函数是**退化场景上的真实自匹配**，不是"候选点数"。训练图按 `kDegradeLevels`
  合成 3 档"离焦模糊（σ=1.2/2.2/3.2）+ 暗光降对比（×0.75/0.50/0.35）"副本当场景，
  每个候选阈值真跑一遍 `addTemplate` + `match`，取**真值位置（模板 `tl_x/tl_y`）附近**
  的最低置信度为 `robust`。只看真值位置：模板若过拟合到某块高光，它会在高光上到处高分，
  那是误报而不是"还认得出目标"。
- 选阈值：先取候选里最好的 `robust`（`best_robust`），再在
  `robust >= max(robust_floor, best_robust - robust_margin)` 的候选里取**强阈值最大**的那个；
  全都到不了这条线时取 `robust` 最高的并写进 `note`。强阈值越大特征点越硬，但只有扛得住
  退化才算数 —— 这一条是修 `case4`（亮红零件模板 vs 暗光离焦现场）的关键。
  用相对最优的容差（默认 10 分）而不是单一绝对下限，是因为不同图的鲁棒分上限差很多：
  干净合成件能到 90+，草地纹理这类只能到 30 上下，固定下限要么形同虚设要么永远不可达。
  `robust_floor`（默认 40）只做兜底与"这块模板扛不住退化"的警告线。
- 历史教训：旧口径（梯度分位数 + "候选点约为期望特征点 3 倍"）完全不看场景，对重尾
  梯度分布（高光/反光）会一路顶到 `strong_max`。实测 case4 给出 弱 127.5 / 强 255，
  5 张场景图得分 0~9；case3/case5 同样被顶到 200 以上。根因是强阈值越高、
  `selectScatteredFeatures` 的初始间距 `distance = 候选数/特征数 + 1` 越小，
  特征点会挤在少数几条极端锐利的边缘上，而这正是离焦最先抹掉的东西。
- `weak = weak_ratio * strong` 只是候选之间的比例约定（内部夹到 `weak < strong`），
  仍由 `robust` 判定哪一组可用。
- padding 必须与 `MatcherCore::train` 同式（`(diag*max_scale - min(w,h))/2 + 60`）。
  旧式 `diag*1.5 + 50` 对扁长 ROI 会开出数倍面积，既拖慢探测，又让旧版"自检 4M 像素
  上限"被触发 —— 恰好 case3/case4/case5 这批大模板拿不到任何自检保护。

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
