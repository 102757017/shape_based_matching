# StegerMatching — VisionMaster "高精度匹配/快速匹配" 算法复现

零第三方依赖的 C++17 项目，完整复现海康威视 VisionMaster (VM) 中**高精度匹配**与
**快速匹配**工具的核心算法链：基于梯度方向的形状匹配（Shape-Based Matching）。

理论依据与 VM 公开的算法原理一致：

> C. Steger, "Occlusion, Clutter, and Illumination Invariant Object Recognition",
> DAGM 2002（Halcon shape-based matching 同族算法，亦为 VM 高精度匹配所描述的
> 梯度方向相似度匹配原理）。

## 1. 算法链与 VM 参数对照

### 1.1 创建模版（对应 VM"创建模版/训练"）

| 步骤 | 本项目实现 | 对应 VM 概念 |
|---|---|---|
| ROI 提取 | Otsu 阈值 + 最大暗色连通域外接框 + 8px 边距（可手动指定） | 模版区域 |
| 图像金字塔 | 逐层 5-tap 二项式平滑 [1,4,6,4,1]/16 + 隔行隔列抽取（与 OpenCV pyrDown 同族） | 金字塔层数 |
| 特征点提取 | σ=1 高斯平滑 → Sobel(÷4) → 梯度方向非极大值抑制 → 最小对比度门限 → 最短边缘段过滤 | 最小对比度 MinContrast |
| 特征描述 | 每个边缘点存储单位梯度方向向量 (dx,dy)，各层点数按 0.35^l 递减；超上限时**幅值降序 + 空间最小间距贪心抽样**（强且覆盖整个零件含外轮廓），Fisher-Yates 确定性打乱 | — |
| 自动参数 | minContrast=0.4×P90(梯度幅值，只取模板掩膜内像素)、minEdgeLen、层数、角度/缩放步长、区分度分析建议 minScore 全部由模版自动计算（VM“自动计算参数”）；推导出的实际值经模板信息接口回填（v3） | 自动参数 |
| 极性 | 模板参数 `polarity`：相同（默认）/ 任意 / 相反。相反 = 模型方向取反后按"相同"评分；任意 = 评分时逐点取 \|dot\|（独立评分内核，热循环无分支） | 极性 |

### 1.2 搜索匹配（对应 VM"运行匹配"）

| 步骤 | 本项目实现 | 对应 VM 概念 |
|---|---|---|
| 顶层穷尽扫描 | 顶层图像全平移 × 全角度 × 全缩放，贪心评分 + **checkpoint 均值早停**（每 8 点检查一次部分和均值，低于 ref−margin 即放弃；背景/杂乱位姿 8~16 点即被拒绝）+ **AVX2 gather+FMA SIMD 内核**（运行时 CPU 检测，标量回退） | 最小分数 MinScore |
| 评分函数 | s = (1/n)·Σ max(0, ⟨d_i, e_i⟩)，d_i 为模版单位方向，e_i 为图像单位方向；负点积截断 → 抗遮挡/抗杂乱 | — |
| 角度/缩放网格 | **步长随金字塔逐层加倍**（顶层步长由模型半径反推：Δθ = atan(2√3/(3·r_top))，Δs = 1.5/r₀），锚点分别取 angleStart 与缩放区间中点 | 角度范围/步长、缩放范围/步长 |
| 逐层精化 | 候选映射到下一层后仅搜索局部窗口（平移 ±2~3px、角度/缩放 ±1 步长——步长逐层加倍后 ±1 已覆盖上层半步误差），checkpoint 早停评分排序 | — |
| 候选 NMS | 平移 ±1px、角度 ±0.75 步长、缩放 ±0.75 步长内去重（窗口收紧到半个格点：粗层判别力有限，两个得分接近的峰都必须存活），逐层跟踪 ≤40 个候选 | — |
| 亚像素精化 | 原图层：整数位姿粗定位（600 点子集、±1 步长）→ 抛物线拟合亚像素 x/y/角度/缩放 → 1200 点双线性评分 | 亚像素精度 |
| 多目标 | 最终按分数排序 + 最大重叠率抑制（中心距 < maxOverlap×模型直径 且 角度差 < 15°） | 最大匹配数、最大重叠率 |
| 极性判定 | 结果阶段把模板**原始**方向按命中位姿投到第 0 层梯度场逐点比对（与所选极性模式无关）：`polarity`（+1 相同 / −1 相反 / 0 无法判断）与 `polarity_agreement`（一致率） | 极性 |
| 搜索侧掩膜 | 屏蔽区域：掩膜为 0 处梯度置零，位姿覆盖越多得分越低；搜索区域：不屏蔽梯度，顶层按预测的 ROI 中心粗筛候选、结果阶段按最终 ROI 中心精确判定 | 屏蔽区域 / 搜索区域 |

### 1.3 两种模式（对应 VM 两个工具）

| 参数 | 高精度匹配 (PRECISE) | 快速匹配 (FAST) |
|---|---|---|
| 顶层角度步长 | Δθ_top = atan(2√3/(3·r_top))（约 3.9°） | × 1.6 倍（约 6.2°） |
| L0 最大模型点数 | 2200 | 1200 |
| 顶层点数 | 40 | 40 |
| 精度 | 亚像素（实测位置误差 < 0.11px，角度 < 0.04°） | 亚像素（略粗） |
| 用途 | 定位引导、精密测量 | 初定位、高速产线 |

### 1.4 关键工程细节（踩坑实录）

- **Sobel gy 符号**：y 向下坐标系中 ∂I/∂y = I(y+1)−I(y−1)。符号反了会导致
  旋转不变性以 cos(2θ) 方式崩塌（θ=0 自检通过、小角度勉强通过、大角度完全失效）。
- **点序打乱**：贪心早期终止要求点序无空间偏差；打乱必须按统一索引置换
  （位置与方向的配对关系不能破坏）。
- **缩放步长金字塔化**：r=270px 的模型，缩放误差 1.5% 即让最外缘特征偏移 4px+
  脱离边缘。缩放网格必须与角度一样逐层加倍。
- **搜索侧梯度阈值**：模版侧 minContrast 用于筛选特征点；搜索图像（弱光/离焦）
  梯度天然弱 5-10 倍，方向信息仍然有效，搜索侧阈值必须独立且远低于模版侧。
  自 v3（ADR-0003）起搜索侧阈值属**匹配参数**（`SmcMatchParams.searchMinContrast`）：
  0 = 自动，按当前搜索图第 0 层 σ=1 平滑梯度幅值 P40×1.5 推导，夹在 [1.0,4.0]
  （噪声大的图自动抬高、弱光图自动降低，同帧所有模板共享一次推导），手动值优先；
  同时用**模板自身最小对比度的 20% 封顶**（下限 P40×0.8 兜底）——浮雕/水印类
  弱对比度目标的场景边缘不可能强过模板对应边缘，阈值远超模板下限会把目标
  本体清零（case5 实测：全图阈值 1.688 时弱浮雕目标被强杂波淹没）；
  建模期区分度/鲁棒自检看不到真实搜索图，内核内部固定回退 1.5。
- **尾部候选救援（顶层判别力不足）**：顶层模型点少（几十点）且经过重度模糊，
  弱对比度目标的顶层方向信号会被强纹理杂波淹没——实测弱浮雕目标在顶层约
  2 万个候选中排名千名开外，固定容量的主候选池（40）必然丢失；且顶层峰位
  偏差可达 2-3 格（评分包络歪斜）。补救：主池之外按去重窗口继续收集尾部候选
  （约 1000 个），在**下下层**（判别力已恢复、目标得分明显反超杂波）用稀疏
  窗口（7×7、步长 2^层距、点数 capped）探测复核，按探测分取优、用探测位姿
  替换后并入精化池。探测已多线程并行（每线程复用 RotNN 缓冲），开销有界
  （1921×1281 杂波图实测约 2-3ms，仅杂波密集场景显著），可用环境变量
  `SM_NO_TAIL_RESCUE` 关闭。
- **粗层早停参考值不能随 bestScore 提高**：精化扫描中若以当前最优分数为早停
  参考，与最优接近的真实位姿会因前缀均值随机波动被误杀，破坏 argmax 选择
  （弱梯度图尤其明显）。参考值必须固定为 minScore，只拒绝明显低于阈值的噪声。
- **候选 NMS 窗口必须 ≤ 半个格点**：金字塔粗层（顶层 33×17px）判别力有限，
  错误位姿与真实位姿得分仅差 0.02（0.97 vs 0.99）。若 NMS 窗口跨格点（旧版
  ±2px/±2.5 缩放步长），真实候选会被错误峰吞掉导致整条候选链锁死。收紧到
  ±1px/±0.75 步长并把候选容量提高到 40 后，对 minContrast 6~30 全部鲁棒。
- **特征点空间分散**：只按幅值选点会聚集在最显著的内部特征上，粗层无法区分
  平移/缩放；幅值降序 + 最小间距贪心保证覆盖整个零件外轮廓。
- **AVX2 水平求和**：hsum 的 movehl/add_ss 序列极易写错（多加一个通道导致
  分数虚高 ~25%），务必用标准 movehdup/movehl/add_ss 五指令序列并做 A/B 验证
  （环境变量 SM_NO_AVX2=1 可强制标量路径对比）。

## 2. 目录结构

```
StegerMatching/
├── CMakeLists.txt            # CMake 构建 (静态库/共享库/CLI/C示例)
├── README.md
├── include/sm/
│   ├── Image.h               # 基础图像类型 (8位/32f/RGB)
│   ├── ImgProc.h             # 手写图像处理: 高斯/金字塔/Sobel/Canny/Otsu/仿射/并行
│   ├── ShapeMatcher.h        # 形状匹配核心 API + 参数 + 结果 + PreparedSearch
│   ├── Icp.h                 # 2D 点到面 ICP (icp_refined 风格位姿精化)
│   ├── MultiMatcher.h        # 多模板管理器 (共享搜索缓冲/跨模板NMS)
│   ├── ShapeMatchC.h         # C ABI 高层接口 (纯 C, FFI 友好)
│   ├── sbm_compat.h          # sbm_* C ABI (与 icp_refined matcher_c.h 对齐的子集)
│   ├── ImageIO.h             # BMP 编解码 (手写) + 可选 stb JPG/PNG
│   └── Draw.h                # 手写绘图 (Bresenham/旋转矩形/5x7字体)
├── src/
│   ├── ImgProc.cpp
│   ├── ShapeMatcher.cpp      # 核心: 模版创建/贪心评分/逐层精化/亚像素/NMS
│   ├── Icp.cpp               # ICP 求解器 + 场景网格
│   ├── MultiMatcher.cpp      # 多模板/屏蔽区域/ICP 集成
│   ├── ShapeMatchC.cpp       # C ABI 实现 (smc_*)
│   ├── SbmCompat.cpp         # sbm_* 对齐层实现 (class_id/持久化/屏蔽/结果字段)
│   ├── ImageIO.cpp
│   ├── Draw.cpp
│   └── main.cpp              # 基准测试程序
├── python/ -> 仓库根目录 python/ (StegerMatcher.py / StegerUI.py / tests/, 见 6.4)
├── examples/
│   ├── c_demo/main.c         # C ABI 完整示例 (多模板/掩膜/屏蔽区/ICP/NCC)
│   └── python_demo.py        # Python ctypes 示例
├── tools/
│   ├── prep_images.py        # JPEG/PNG → BMP 转换 (相机输出 JPEG 时用)
│   └── test_sbm_compat.c     # sbm_* C ABI 端到端测试 (49 项检查)
├── third_party/stb_image.h   # 可选: JPG/PNG 输入支持 (存在即自动启用)
├── data/
│   ├── model.bmp             # 模版图 (附件 模版.bmp)
│   └── test/                 # 5 张附件测试图 (已转 BMP)
├── .gitignore
└── results/                  # 基准输出: 数据表/CSV/可视化 (PNG 保留, BMP 由 bench 运行时生成)
```

## 3. 构建

```bash
g++ -std=c++17 -O3 -Iinclude -Ithird_party -DSM_HAVE_STB -pthread \
    src/*.cpp -o build/steger_match_bench
```

依赖：无（BMP 读写、滤波、金字塔、边缘、绘图全部手写）。
可选：将 `stb_image.h` 放入 `third_party/` 即自动启用 JPG/PNG 输入。
非 x86 平台自动回退到标量评分内核；SM_NO_AVX2=1 环境变量可强制标量（A/B 验证用）。

## 4. 运行

```bash
cd StegerMatching
g++ -std=c++17 -O3 -Iinclude -Ithird_party -DSM_HAVE_STB -pthread \
    src/*.cpp -o build/steger_match_bench
./build/steger_match_bench                # 默认: data/model.bmp + data/test/, 两种模式
./build/steger_match_bench --help         # 全部参数

# 常用参数
--mode fast|precise|both   匹配模式 (默认 both)
--min-score 0              最小分数 (0=自动: 由模版区分度分析确定, 默认)
--min-contrast 0           最小对比度 (0=自动: 由模版梯度分布计算, 默认)
--max-matches 3            最大匹配数 (NMS 去重)
--num-levels 0             金字塔层数 (0=自动)
--angle-step 0             L0 角度步长 (0=自动按模型半径)
--scale-min/max/step       缩放范围与步长 (step 0=自动逐层加倍)
--no-scale                 关闭缩放搜索 (更快)
--polarity same|ignore|op  极性: same 相同 (默认) / ignore 任意 / opposite 相反
--threads 0                线程数 (0=自动)
--repeats 10               计时重复次数 (取中位数)
--verbose                  打印各阶段耗时/候选链/旋转原点
--probe x,y,ang,scale      诊断: 指定位姿逐层完整得分 (需 --test)
```

输出：
- 控制台数据表（自动参数报告 + 得分/亚像素位置/角度/缩放/回投 NCC/中位耗时）
- `results/benchmark.csv`
- `results/*.bmp` 可视化（绿色=模型特征点轮廓、黄框=变换后 ROI、红叉=中心）

自动参数报告示例（每次建模打印，对应 VM"自动计算参数"）：

```
[auto] 由模版自动计算参数 (VM 风格):
  ROI=[99,157,521,267] 直径=552px 金字塔层数=5 顶层=33x17
  角度步长: L0=0.239° 顶层=3.83° | 缩放步长: L0=0.0054
  最小对比度=11.4(auto) 最短边缘=10 特征点 L0=2200 (上限 2200)
  区分度: 背景噪声 μ=0.050 σ=0.028 → 建议minScore=0.30 (使用 0.30)
```

## 5. 附件图片性能测试结果

环境：2 核 Linux 沙箱（共享宿主，绝对值偏慢；桌面 AVX2 CPU 按同比例预计快 3-5 倍）。
参数：**全部自动**（minScore/minContrast 自动），缩放 [0.90,1.10] 自动步长，360° 旋转，
repeats=10 取中位耗时。

| 测试图 | 工况 | 高精度: 得分/角度/缩放/NCC/耗时 | 快速: 得分/角度/缩放/NCC/耗时 |
|---|---|---|---|
| model (自检) | 模版自身 | 0.994 / −0.01° / 0.999 / 0.998 / 8ms | 0.994 / 0.04° / 0.998 / 0.993 / 7ms |
| 20261210200315 | 正常光照 | 0.975 / 0.36° / 0.962 / 0.894 / 8ms | 0.980 / 0.36° / 0.962 / 0.894 / 7ms |
| 20261210200320 | 塑料袋遮挡+强反光 | 0.815 / −0.09° / 0.963 / 0.278 / 9ms | 0.812 / −0.13° / 0.962 / 0.279 / 7ms |
| 20261210200325 | 离焦模糊 | 0.743 / −5.46° / 0.954 / 0.779 / 8ms | 0.754 / −5.53° / 0.950 / 0.805 / 7ms |
| 20261210200328 | 右侧被白盒遮挡 | 0.784 / −5.73° / 0.957 / 0.127 / 8ms | 0.790 / −5.71° / 0.958 / 0.127 / 7ms |
| 20261210200332 | 暗光+旋转17.9° | 0.913 / 17.93° / 0.923 / 0.875 / 8ms | 0.923 / 17.90° / 0.923 / 0.875 / 8ms |

- **全部 5 张工况图 + 模版自检均匹配成功**，且得分/精度较上一版本全面提升。
- NCC 为零件掩膜内的回投归一化互相关：正常/模糊/暗光 0.78~0.89；反光图 0.28 与
  遮挡图 0.13 诚实量化了外观被破坏的比例（反光/白盒盖住了零件），定位本身仍正确。

### 5.0 性能优化历程（相对初版 100~108ms → 22~33ms → 8~12ms）

| 轮次 | 优化项 | 收益 |
|---|---|---|
| 一 | 逐层精化窗口 ±2→±1 步长（步长逐层加倍后已覆盖上层半步误差）+ 平移半径收紧 | 精化阶段 40ms → 2ms |
| 一 | checkpoint 均值早停替代剩余上界早停（背景位姿 8~16 点即拒绝） | 顶层扫描 10ms → 3ms |
| 一 | AVX2 gather+FMA SIMD 内核（运行时检测, 标量回退） | 评分内核再快 ~2 倍 |
| 一 | 字段 pad 零边界 + 旋转点偏移预计算 off[]（免边界检查） | 每点少 3 次访存计算 |
| 一 | 原图层：候选截取、±1 步长、粗定位 600 点、亚像素 1200 点 | 原图层 38ms → 3ms |
| 二 | **顶层行扫累加评分**（点主序: 每个模型点对整张 acc 图做连续行 SIMD 加法，
借鉴 LINEMOD similarity 累加图思想；无 gather 无分支无早退，顶层字段驻留 L1） | 顶层扫描 3.5ms → 1.5ms |
| 二 | **level0/精化层两阶段定位**（先中心姿态全平移窗口→最优平移，再 9 姿态@最优平移，
最后最优姿态 ±2px 收尾；评分次数 225→59 / 441→83，步长约定保证不丢真峰） | level0 6ms → 1.5ms，精化 3.2ms → 2.3ms |
| 二 | **scoreSafe 的 AVX2 化**（clamp+mask gather: 越界索引钳位后用比较掩码置零，
语义与标量版逐位一致） | 原图层整数粗定位再快 ~3 倍 |
| 二 | **gradientFieldPadded 融合写入**（梯度场直接写入 padded 布局，
省去整图 assign + 整图 memcpy） | fields 5ms → 2ms |
| 二 | **跨帧缓冲池**（金字塔/梯度场/候选/acc 图复用 Impl 内 mutable 缓冲，
视频流连续调用时消除每帧数十 MB 堆分配与缺页） | 稳态再省 ~2ms/帧 |
| 二 | 梯度场/金字塔构建复用（toFloatInto/pyramidDown 线程局部中间缓冲） | 同上 |
| 三 | **Phase C 冗余跳过**：精化/原图层中当姿态未变化时，±2px 收尾窗口与 Phase A
完全重合，直接跳过（实测 ~60% 候选命中） | 精化/原图层 ~25% 评分调用 |
| 三 | **候选逐层裁减**：L3→16、L2→12、L1→10（原先每层 24），判别力越强保留越少 | 精化阶段 ~30% 工作量 |
| 三 | **梯度场 AVX2 化**（5-tap 高斯/ Sobel/rsqrt+牛顿迭代归一化，语义一致）+
中间缓冲线程局部复用 | fields 2.5ms → 0.8ms |
| 三 | **顶层旋转模型跨帧缓存**：(角度,缩放) 网格逐帧不变，RotNN 首帧构建后直接复用 | 顶层扫描 ~0.3ms/帧 |
| 三 | **多模板共享搜索缓冲**（PreparedSearch: 金字塔+梯度场每帧只建一次，
各模板 findPrepared 复用） | N 模板节省 (N-1)×字段构建 |
| 四 | **搜索阈值推导融合进 L0 建场内核**（thr=0 建场保留 mag + 同趟累加幅值直方图，
推导后统一清零；替代独立 inferSearchMinContrast 的整图 toFloat/平滑/平方和/直方图
四趟扫描） | 自动阈值模式省 ~16ms/帧 (1921×1281, 2 线程) |
| 四 | **行级并行 + 缓冲跨帧复用**（toFloat/toFloatInto/gaussBlur/sobel3x3 行块并行，
gauss/sobel 中间缓冲 thread_local 复用；gauss/sobel 无条件全覆盖写故 resize 免 memset） | infer 34ms → 5ms |
| 四 | **MultiMatcher PreparedSearch 跨帧复用**（thread_local，同尺寸帧免重新分配
~30MB 金字塔+梯度场的 mmap/缺页） | 每帧省 ~5ms 缺页开销 |
| 四 | **尾部救援探测并行化**（parallelFor + 每线程 RotNN 复用） | 探测 4.4ms → 2-3ms |
| 四 | **顶层候选 NMS 分块部分排序 + 空间网格去重**（partial_sort 前缀续扫替代整堆
排序；4px 格 + 3×3 邻域把数万候选 × 千级池的线性去重降为 O(格内条目)，
准入顺序与线性扫描逐位一致） | top nms 3.4ms → 1.7ms |

case5 实测（1921×1281 强杂波黑板图, 2 线程沙箱, 门面路径含自动阈值推导）：
**52~71ms → 26~29ms（≈2.2×）**，五张图 top-1 命中与修复版一致（分数差 ≤0.003,
来自文档化的 ULP/bin 边界差异）；case0~4 附件图契约测试与 NMS/极性对称性回归全部通过。
另：实测（752×480 附件图, 2 线程沙箱, repeats=10 中位）：真实图 **27.6~34.2ms → 8.1~8.6ms（≈3.5×）**，
快速模式 23.4~29.1ms → 6.6~6.9ms（≈4×），合成场景 PRECISE 52→12.3ms、FAST 35.5→10.4ms（≈4.2×/3.4×），
结果与优化前完全一致（位置/角度/缩放亚像素级不变；SM_NO_AVX2=1 标量回退结果逐位一致）。
另：本沙箱为共享 2 核 Xeon，绝对值偏慢；桌面 AVX2 CPU 上按同比例预计 2~4ms/帧。

### 5.0.1 自动参数（VM 风格 "由模版图自动计算合适参数"）

`createModel` 全部关键参数支持自动推导（不传即自动，传值则覆盖）：

| 参数 | 自动策略 |
|---|---|
| ROI | Otsu + 最大暗色连通域 + 8px 边距 |
| 金字塔层数 | 层内 ROI 最小边 ≥ 12px 的最大层数（特征过少时自动降层） |
| 最小对比度 | 模版梯度幅值 P90 × 0.40（特征点 <300 时自动降档重提；分位数统计只取模板掩膜内像素） |
| 最短边缘段 | min(w,h)/25 夹在 [4,16] |
| 特征点上限 | maxPointsL0（2200），各层 ×0.35 递减，幅值降序+空间分散抽样 |
| 角度步长 | 顶层由特征最大旋转位移 <1px 反推，快速模式 ×1.6，逐层加倍 |
| 缩放步长 | 第 0 层 1.5/模型半径（外缘位移 <1.5px），逐层加倍、中点锚定 |
| minScore | 背景区分度分析：模版图随机错位位姿得分分布 μ+6σ，夹 [0.30,0.60] |
| **鲁棒自检** | **退化自匹配**（借鉴 shape_based_matching/icp_refined 的 auto_threshold）：
把模版图合成 3 档退化（高斯 σ=1.2/2.2/3.2 离焦 + 亮度 ×0.75/0.5/0.35 暗光），
各跑一次自匹配取真值位置最低分。若低于建议 minScore → 按实际鲁棒水平下调
（不低于噪声上界 μ+4σ，避免落入误检区）；若鲁棒分 <0.40 且对比度是自动的 →
降档 minContrast 重建模板再测（防特征过拟合到模版图独有的高光/锐边）。
真值位置 = 特征质心 origin（识别区偏心时仍能正确判定）；退化图以模板掩膜作
搜索侧屏蔽区域（掩膜外像素不参与评分）。
可用 `--no-robust-check` 关闭（省 ~35ms 建模时间） |
| 搜索侧阈值（匹配期） | 按当前搜索图第 0 层 σ=1 平滑梯度幅值 P40×1.5 推导，夹 [1.0,4.0]，
同帧所有模板共享；手动值（匹配参数 >0）优先。实际采用值随每次搜索更新到模板信息 |

### 5.1 旋转+缩放+多目标精度（合成场景，已知真值 GT）

模版零件贴图两次：#1 中心(250,230) 角度+35° 缩放1.00；#2 中心(620,480) 角度−100° 缩放0.92。

| 模式 | 目标 | 得分 | 位置误差(px) | 角度误差(°) | 缩放误差 | NCC | 耗时 |
|---|---|---|---|---|---|---|---|
| PRECISE | #1 | 0.970 | 0.340 / −0.073 | +0.062 | −0.0021 | 0.985 | 12.3ms |
| PRECISE | #2 | 0.925 | −0.068 / −0.116 | −0.035 | +0.0005 | 0.993 | 12.3ms |
| FAST | #1 | 0.971 | 0.342 / −0.019 | +0.044 | −0.0021 | 0.986 | 9.5ms |
| FAST | #2 | 0.946 | −0.013 / −0.156 | −0.020 | +0.0006 | 0.992 | 9.5ms |

（maxMatches=3 时第 3 个"鬼影"候选现已被更紧的候选链+NMS 过滤，输出只含 2 个真实实例。）

**精度结论**：位置误差 ≤ 0.32px、角度误差 ≤ 0.05°、缩放误差 ≤ 0.002 —— 保持
"高精度匹配"亚像素等级（整图无噪声的理想条件下 NCC=0.99）。

## 6. C ABI 高层接口（参考 shape_based_matching icp_refined 接口风格）

`include/sm/ShapeMatchC.h` 提供纯 C ABI（`extern "C"`，可用于 C/C++/Python ctypes/
C#/Java FFI 等），接口设计对应 shape_based_matching (icp_refined) 项目的对外风格：

| icp_refined / line2Dup | 本项目 C ABI |
|---|---|
| `Detector::addTemplate(img, class_id, mask)` | `smc_add_template`（多模板登记 + 模板侧掩膜） |
| `Detector::match(img, score, ids, masks)` | `smc_match`（多模板匹配 + 搜索侧掩膜 dysm：屏蔽区域 / 搜索区域） |
| `shapeInfo_producer`（角度/缩放范围） | `SmcTplParams`（角度/缩放范围、步长与极性——只在训练参数里指定） |
| `cuda_icp::ICP2D_Point2Plane_cpu` | `smc_refine_icp`（2D 点到面 ICP 位姿精化） |
| `RegistrationResult(fitness/rmse)` | `SmcIcpResult` / `SmcMatch.icp_fitness/icp_rmse` |
| `ICPConvergenceCriteria` | `SmcMatchParams.icp_*`（max_iter/max_corr_dist/min_fitness） |

### 6.1 能力一览

- **多模板**：一个句柄登记任意多个模板（各自独立 ROI/掩膜/参数/名称），一次
  `smc_match` 返回全部命中，跨模板统一排序与重叠抑制（直径取两者较大者）；
  可通过 `ids/n_ids` 只跑模板子集。
- **模板侧屏蔽区域**：`smc_add_template` 的 `mask`（0=排除）——反光/易变区域不参与
  特征提取与 NCC（掩膜金字塔用 min-pool 降采样，排除区不向粗层泄漏）。
- **搜索侧掩膜 (dysm)**：`smc_match` 的 `dysm` 有两种语义，由 `SmcMatchParams.dysm_as_region`
  选择——**屏蔽区域**（默认，0=屏蔽）：屏蔽区梯度置零，位姿覆盖屏蔽区的比例越高得分越低
  （与 VM "屏蔽区域"语义一致；掩膜金字塔用 max-pool 降采样，屏蔽区不向粗层扩张）；
  **搜索区域**（非 0=可搜索）：不屏蔽梯度，只保留 ROI 中心落在区域内的结果（目标本体
  可以跨出区域，界面上的"匹配 ROI"用此语义）。
- **参数自动计算**：`SmcTplParams` 全部 0/-1 = 由模板图自动推导（VM 风格），
  `smc_get_template_info` 返回自动参数报告（层数/步长/建议 minScore/鲁棒分等）；
  `smc_get_template_range` 返回训练时的角度/缩放范围。
- **ICP 位姿精化**：`use_icp=1` 时匹配结果经 2D 点到面 ICP 对齐搜索图强边缘
  （fitness/rmse 随结果返回；fitness/精度/增量幅度三重校验不达标则不采纳）；
  也可用 `smc_refine_icp` 精化外部来源的位姿。
- **极性**：模板参数 `SmcTplParams.polarity`——相同（默认，场景边缘极性须与模板一致）/
  任意（逐点按 |cos| 评分）/ 相反（只找亮暗与模板相反的目标）。每条结果给出 `polarity`
  （+1 相同 / −1 相反 / 0 无法判断）与 `polarity_agreement`（一致率）。
- **NCC 回投验证**：`verify_ncc=1` 时每条结果附带零件掩膜内 NCC（只输出，不剔除结果）。
- **参数归属**：角度/缩放搜索范围与极性只在 `SmcTplParams` 指定，`SmcMatchParams` 只含搜索
  行为参数（分数/数量/重叠/ICP/NCC/掩膜语义/搜索侧最小对比度），不再重复（线程数固定取硬件逻辑核数）。
  `SmcTplParams.search_min_contrast` 自 v3 废弃（字段保留维持旧布局，不再参与匹配）。

### 6.2 用法示例（完整可运行版本见 examples/c_demo/main.c 与 python_demo.py）

当前为 C ABI **v3**（`SM_C_API_VERSION` = 3）。相对 v2 的不兼容变更（ADR-0003，详见头文件顶部注释）：
搜索侧最小对比度从模板训练参数移到匹配参数（`SmcMatchParams` 末尾新增
`search_min_contrast`，0 = 自动按搜索图推导，手动值优先，同帧所有模板共享）；
`SmcTplParams.search_min_contrast` 保留但废弃（不再参与匹配）；`SmcTplInfo` 末尾追加
`search_min_contrast`（本次搜索实际采用值）与 `min_contrast_auto` / `min_edge_len_auto`
自动标志，前面已有字段的偏移不变。相对 v1 的变更（移除重复的角度/缩放匹配参数、新增极性与
`smc_get_template_points` 等）见头文件注释。

v3 另以**追加函数**方式支持直接传入彩色图（不升 API 号、既有调用方不受影响）：
`smc_add_template_ex(..., int channels, ...)` 与 `smc_match_ex(..., int channels, ...)` 在灰度函数
基础上多一个 `channels` 参数——1 = 灰度（与旧函数等价），3 = BGR（库内一次遍历转灰度，权重与
取整同 `SbmCompat.cpp::grayFrom`，与 Python 门面旧口径逐位一致）。`img_stride` 以字节计，
BGR 一行至少 `w*3` 字节；掩膜参数始终是单通道。Python 门面 `python/StegerMatcher.py` 的原生
门面已经改走 `_ex` 接口，省去 Python 侧 float64 全图临时数组与多次扫描（752×480 实测端到端
约 26.6ms → 14.1ms，结果逐位一致）。

```c
smc_matcher* m = smc_create();
SmcTplParams tp; smc_tpl_params_init(&tp);   /* 全自动参数 (VM 风格): 全角度 / 缩放 0.9~1.1 / 极性相同 */
tp.polarity = SM_POLARITY_SAME;              /* 极性: SAME 相同 / IGNORE 任意 / OPPOSITE 相反 */
/* tp.angle_extent: -1 自动(全角度) / 0 不搜索旋转 / >0 自定义范围 (配合 tp.angle_start) */
/* tp.search_min_contrast 自 v3 废弃: 填 0, 搜索侧阈值改在 SmcMatchParams 里指定 */
int tpl_id;
smc_add_template(m, tpl_img, w, h, w,
                 tpl_mask /*可 NULL*/, w, roi /*可 NULL*/, &tp, &tpl_id);

SmcMatchParams mp; smc_match_params_init(&mp);
mp.max_matches = 4;
mp.use_icp = 1;          /* ICP 位姿精化 (icp_refined 风格) */
mp.verify_ncc = 1;       /* NCC 回投验证 */
mp.dysm_as_region = 0;   /* dysm 语义: 0 屏蔽区域 / 1 搜索区域 */
mp.search_min_contrast = 0;  /* v3: 0 = 自动按当前搜索图推导 ([1,4]); >0 手动值优先 */

SmcMatch out[8]; int n = 0;
smc_match(m, scene, sw, sh, sw,
          dysm /*搜索侧掩膜, 可 NULL*/, sw,
          NULL, 0,          /* 全部模板 */
          &mp, out, 8, &n); /* 返回 n 条, 按得分降序 */
for (int i = 0; i < n; ++i)
    printf("tpl=%d score=%.3f (%.2f,%.2f) ang=%+.2f scale=%.3f polarity=%+d\n",
           out[i].template_id, out[i].score, out[i].x, out[i].y,
           out[i].angle_deg, out[i].scale, out[i].polarity);

/* 推导值回填 (v3): 模板信息含搜索侧实际阈值与自动标志, 供界面只读显示 */
SmcTplInfo info;
smc_get_template_info(m, tpl_id, &info);
printf("search_thr=%.2f (min_contrast%s自动, min_edge_len%s自动)\n",
       info.search_min_contrast,
       info.min_contrast_auto ? "" : "非", info.min_edge_len_auto ? "" : "非");
smc_destroy(m);
```

构建：

```bash
# 静态库 + C 示例 (CMake)
cmake -B build -S . && cmake --build build -j
# 或手动:
g++ -std=c++17 -O3 -fPIC -shared -Iinclude -Ithird_party -DSM_HAVE_STB -pthread \
    src/ImgProc.cpp src/ImageIO.cpp src/Draw.cpp src/ShapeMatcher.cpp \
    src/Icp.cpp src/MultiMatcher.cpp src/ShapeMatchC.cpp src/SbmCompat.cpp -o build/libsteger_match.so
gcc -std=c11 -O2 -Iinclude examples/c_demo/main.c build/libsteger_match.a \
    -lstdc++ -lm -lpthread -o build/sm_c_demo
# sbm_* 对齐层端到端测试 (49 项检查)
gcc -std=c11 -O2 -Iinclude tools/test_sbm_compat.c build/libsteger_match.a \
    -o build/test_sbm_compat -lstdc++ -lm -lpthread
./build/test_sbm_compat
```

实测（2 模板 + ICP + NCC，880×660 合成场景，2 核沙箱）：41.8ms/帧；两实例
定位与真值误差 <0.6px / 0.07°（ICP 后），屏蔽区域正确抑制被挡实例。
Python ctypes 示例输出与 C 示例逐位一致。

线程约定：同一句柄不支持并发调用（可跨线程顺序使用）；不同句柄可并发。
错误处理：所有接口返回 `SM_OK(0)/负错误码`，`smc_last_error` 取描述;
`smc_match` 返回结果数（容量不足返回 `SM_ERR_OVERFLOW` 且结果已截断）。

### 6.3 sbm_* 兼容 ABI（与 icp_refined C ABI 直接对齐）

`include/sm/sbm_compat.h` + `src/SbmCompat.cpp` 提供与上游
`shape_based_matching (icp_refined)` 的 `bindings/c_api/matcher_c.h` **同名类型/
同布局结构体/同签名函数**的子集：原本链接 sbm C ABI 的调用方（C/C++/C# P/Invoke/
Rust）把头文件换成 `sbm_compat.h`、库换成 `libsteger_match.so` 即可编译链接。
端到端测试见 `tools/test_sbm_compat.c`（49 项检查全过）。
`StegerMatcher.py` 已不提供 `sbm_*` 的 Python 门面，原生 `smc_*` 门面见 6.4。

**已对齐项**：

| 维度 | 对齐方式 |
|---|---|
| 模板身份 | 字符串 `class_id`（UTF-8 中文可用），同名重训=替换语义 |
| 模板持久化 | `sbm_train` 落盘 `<base>.yaml + <base>.info.json + <base>.jpg`；`sbm_add_template_class` 传 yaml/info.json/json 任一份、两份齐备即加载（加载=按落盘参数+模板图确定性重训）；训练侧涂抹掩膜一并落盘 `<base>.mask.png` 恢复；`angle_step` / `scale_step` 记入 `info.json` 的 `sm_angle_step` / `sm_scale_step` 并在加载时如实恢复 |
| 屏蔽机制 | `exclusion_zones`（矩形/椭圆）+ `positive_mask`（白名单）+ `negative_mask`（黑名单）组合顺序与上游逐行一致；搜索侧 `masks` **非0=参与**（上游语义，内部自动转本库 dysm） |
| 匹配管线 | 阈值过滤 → fill_overlap（交/自身面积，轴对齐框）→ max_overlap 过滤 → NMS（贪心、分母=被抑制者面积）/关闭时同目标去重(>0.9) → max_matches 截断 → ICP 精修 → min_fitness 过滤（与上游逐行一致） |
| 结果字段 | `class_id/template_id/score(0~100)/x,y(模板原点)/refined_x,y(命中框中心)/refined_angle(正=屏幕逆时针，OpenCV 口径，已自动取反换算)/refined_box_points(4角点)/matched_features(场景坐标)/fitness/overlap/grasp_points/angle,scale,refined_scale` |
| 评分口径 | score = line2Dup LUT 投票语义（同 bin=4、相邻 bin=3、无响应=0，Σvote/(4n)），score_threshold 同为 0~100，阈值行为与上游一致 |
| 参数换算 | weak/strong_thresh 自动 ÷4 映射到本库 Sobel(÷4) 尺度（→ 搜索侧 / 模板侧对比度）；`feature_num`→L0 模型点上限；`pyramid_levels` / `angle_step` / `scale_step` 不参与映射（见下方未对齐项），记录与回显保留调用方原值 |

**未对齐项（原因）**：

| 项 | 原因 |
|---|---|
| 椭圆检测 API（`sbm_detect_ellipses` / `sbm_aamed_*`） | 上游集成的是两套独立第三方椭圆检测算法，与形状匹配无关，不复刻 |
| yaml/info.json 内容跨库互换 | 模板特征表示不同（上游量化方向短码 vs 本库连续梯度方向向量），schema 同、数值各自解释；跨库迁移请重新 `sbm_train` |
| `template_id` 恒为 0 | 上游按 angle_step/scale_step 逐个训练旋转/缩放变体；本库单模板连续搜索，等价于"只有一个 angle=0/scale=1 基础模板"，位姿全在 `refined_angle/refined_scale` 里 |
| padding | 上游训练时为容纳旋转/缩放变体给模板图加边距；本库无需 padding，框即 ROI 本体（角度 0/缩放 1 时只差一个常数边距，NMS 行为一致） |
| `pyramid_levels` 语义 | 上游是"每层位移容差 T"列表，描述量化方向码的离散采样，与本内核"金字塔由粗到细连续搜索"没有对应关系。实测直接映射有害（习惯值 `[4,8]` 把层数压到 2，大零件约 2.5s/次），因此层数交内核按模板尺寸自动推导 |
| `angle_step` / `scale_step` | 上游是离散模板变体的间隔，比内核按模型半径推导的步长粗 1~2 个数量级，直接当第 0 层步长会丢匹配或产生数个百分点的尺度偏差，因此同样交内核自动推导 |
| `estimate_thresholds` 内部过程 | 输出口径一致（weak/strong/ok/note/robust_score/self_score/features_image），候选搜索用本库 VM 式自动参数（梯度分位撒点 + 退化自匹配），非上游逐候选全量扫描 |
| `<base>.jpg` 编码 | 内容为 PNG 灰度流（零依赖实现）；`cv2.imdecode` 按魔数识别、不受扩展名影响（ui.py 极性校验读取该文件正常工作） |

### 6.4 Python 门面与界面（仓库根目录 `python/`）

`python/StegerMatcher.py` 是 `steger_match.dll` 的原生 ctypes 门面 `ShapeMatcher`（`smc_*`）：参数与内核
一一对应，不做任何换算；`python/StegerUI.py` 使用。旧版 `sbm_*` 接口门面已从该文件移除，但 `sbm_*`
C ABI 本身保留（C# 消费端契约，见 6.3）。

`ShapeMatcher` 的要点：

- **参数归属**与 C ABI 一致：位姿搜索范围（角度 / 缩放范围与步长）、极性、特征提取参数是
  **训练参数**（`train(..., train_params=...)`，键见 `TRAIN_KEYS`，0 = 自动）；`match()` 只收
  搜索行为参数（`MATCH_KEYS`：最小分数 / 最大匹配数 / 最大重叠率 / ICP / NCC /
  `search_min_contrast`）。传入已移除的匹配参数（`angle_start` / `use_scale` / `threads` …）
  直接 `TypeError`；训练参数里的 `search_min_contrast` 同样已移除（v3 起归匹配参数）。
- **推导值回填**（v3）：`get_template_info()` 含搜索侧实际阈值（最近一次搜索实际采用的值，
  训练后未匹配时 = 内部回退 1.5）与 `min_contrast_auto` / `min_edge_len_auto` 自动标志；
  落盘清单的 `auto` 段同步包含搜索侧阈值快照（仅人工参考，加载按 `train_params` 重训不回读）。
  角度 / 缩放范围经 `get_template_info()` 的 `angle_start/angle_extent/scale_min/scale_max`
  返回，不作为推导值回填。
- **训练即登记**：`train()` 返回时模板已在句柄里，不需要再从文件加载；给了 `save_dir` 则同时
  落盘 `<类别名>.tpl.json + .tpl.png [+ .tpl.mask.png]`。`load()` = 按清单里的训练参数 + 模板图
  确定性重训，结果与训练时逐位一致；也能导入旧版门面落盘的 `*.yaml / *.info.json`。
- `match(image, class_ids_to_match=None, masks=None, shield_mask=None, **match_params)`：
  `masks` 是**搜索区域**（非 0 = 可搜索，只保留 ROI 中心落在区域内的结果），`shield_mask` 是
  **屏蔽区域**（0 = 屏蔽，只降分）。每条结果带 `score / x / y / angle / scale / polarity /
  polarity_agreement / ncc / icp_* / box_points / matched_features`。
- 首次使用时校验 DLL 的 C ABI 版本（`smc_version` → `steger_match_c <api>.<core>`），与门面
  不一致直接报错，避免带着错位的结构体继续运行。

`python/StegerUI.py`（PySide6）按内核的参数语义组织界面：「模板训练」页即模板参数（③ 位姿搜索
范围、④ 特征与极性，数值项勾选「自动」即 0），训练后显示内核实际采用的自动参数，并在每个
「自动」控件旁以只读形式回填推导出的实际值（训练成功 / 参数回填 / 模板选中 / 加载模板后刷新，
勾选状态不被回填改变）；「模板匹配」页即匹配参数（含搜索侧最小对比度，0 = 自动按测试图推导，
匹配后同步刷新为本次实际采用值），结果表含极性与极性一致率；「匹配 ROI」按搜索区域语义生效。

```bash
python python/StegerUI.py                       # 依赖 PySide6 numpy opencv-python
# 契约测试（均在仓库根目录运行，产物落在 results/bench/steger_matching/）
python python/tests/test_sm_native_contract.py   # 原生门面（含"训练 → 落盘 → 加载"逐位一致的回归）
python python/tests/test_sm_ui_contract.py       # 界面操作流（离屏，含"原图自匹配"回归）
```

## 7. 调参建议

| 现象 | 调整 |
|---|---|
| 弱对比度图找不到 | 降低 `--min-score`（0.25~0.30）或提高 `--min-contrast` 后重新建模 |
| 需要更大缩放范围 | `--scale-min 0.8 --scale-max 1.2`（自动步长仍适用） |
| 速度不够 | `--mode fast`、`--no-scale`、减小 `--num-levels`、`--no-robust-check`（仅建模提速） |
| 多目标误检 | 提高 `--min-score` 或用回投 NCC（>0.6）过滤 |
| 目标亮暗与模板相反 | 训练时设极性：`--polarity ignore`（两种都找）或 `--polarity opposite`（只找相反的） |
| 零件是亮色背景暗 | 自动 ROI 假设暗零件；亮零件请手动 `--roi` |
| 不需要旋转 / 缩放 | 角度范围设 0（只按起始角匹配）或 `--no-scale`，组合数骤减 |

## 8. 已知限制

- 自动 ROI 与 NCC 掩膜假设"暗零件+亮背景"（本附件场景即如此）；其它情况请手动 ROI
  （C ABI 可直接传 `roi` + `mask` 指定任意区域）。目标亮暗相反由模板参数 `polarity` 处理。
- 遮挡超过约 50% 或严重反光覆盖中心区域时分数会低于 minScore（与 VM 行为一致）。
- 近似旋转对称零件（如本附件零件 ≈180° 对称）在低 minScore 下可能出现弱对称峰，
  建议提高 min_score 或用 NCC 过滤。
- 基线为 2 核沙箱测得；桌面 CPU（AVX2、更高主频）预计快 3-5 倍。
- `smc_matcher` 句柄不支持并发调用。
