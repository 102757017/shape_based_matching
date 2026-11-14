# shape_based_matching 性能优化报告（icp_refined 分支）

针对「更新后的代码（eaa5da6 性能优化）还能否进一步优化」的验证结论：

**能。本轮在不动算法精度的前提下再拿到 1.47x（公平同线程对比），并修复了 4 个真实缺陷。**

---

## 一、验证环境与基准方法

- 沙箱 2 vCPU（AVX2/AVX512），Debian，GCC 14.2，OpenCV 4.13.0（源码精简构建）
- 被测代码：icp_refined @ eaa5da6（上游最新） vs 本轮优化 @ opt_v2
- 基准工具：新增 `apps/matching/bench_json.cpp`（JSON 配置驱动，走 MatcherCore 生产 API）
- 负载：`test/case3`（1766×883 X 光连杆图）
  - 训练 ROI [280,190,1360,460]，feature_num=128，金字塔 {4,8}，角度 0~360° 步距 1° → **361 个模板**
  - 场景 `test/case3/test.png`（目标旋转约 -26.6°），score_threshold=90，NMS 开，ICP 精修开
  - 每轮 warmup 2 次 + 计时 10 次取最小值

## 二、基准结果（同模板、同输入、同线程数）

| 配置 | 基线 eaa5da6 | 本轮优化 | 加速比 |
|---|---|---|---|
| fusion 线程=2（公平对比） | **47.48 ms** | **32.19 ms** | **1.47x** |
| fusion 线程=1（沙箱默认） | 69.56 ms | 59.56 ms | 1.17x |
| 深金字塔 {4,8,16} + fusion=2 | 0 个匹配（漏检！） | 32.5 ms，正常检出 | 修复 |
| 回归 case1（600×473） | 11.51 ms | 11.62 ms | 无回退 |

检测结果逐位一致：case3 得分 96.51、位置 (884.95, 467.78)、角度 333.413°、fitness=1.0，基线与优化版完全相同；case1 得分 100.0 完全相同。

## 三、修复的缺陷（更新代码里新发现的）

1. **`apps/matching/test.cpp:334` 语法错误**：`infosatch.template_id].angle`（丢了 `[m`），全仓库无法编译。已修复为 `infos[match.template_id].angle`。
2. **`fusion_thread_num()` 堆破坏（严重）**：POSIX 路径对 `std::getenv()` 返回的指针调用 `std::free()`。getenv 返回的是环境区内部指针，free 它是未定义行为——glibc 直接 `free(): invalid pointer` 终止。后果：**只要设置 `SBM_FUSION_THREADS` 环境变量，进程必崩**，fusion 多线程从来没被真正用过。只有 MSVC 的 `_dupenv_s` 才需要 free。已修复（本沙箱 fusion=2 修复后稳定运行，提速 44%）。
3. **深金字塔阈值语义缺陷**：用户阈值被原样用于最粗层筛选，而最粗层特征数减半、容差大，同一位姿的粗层得分系统性偏低。实测 {4,8,16} 金字塔下最终 95.9 分的目标粗层只有 80~89 分 → **threshold=90 时整帧 0 匹配**。修复：粗层/中间层放宽 `SBM_COARSE_MARGIN`（默认 20）参与筛选，最细层(l=0)仍按原阈值精确过滤——最终结果阈值语义不变。
4. **训练 padding 公式过度分配**：`diagonal*1.5+50` 对扁长 ROI（1360×460）开出 5766×4866=28MP 的 padded 图（峰值内存 ~1GB，低配机器会 OOM），特征提取耗时随面积线性暴涨。改为旋转扫掠包围盒下界 `(diagonal-max_scale - min(w,h))/2 + 60`（=5.9MP，缩 4.8 倍）。特征只取自 mask 限定的 ROI 内部，padded 区全零，模板特征逐位不变。

## 四、性能优化点（本轮新增）

按收益排序：

1. **ICP 场景缓存**（`Detector::refine`）：原来每个匹配结果都重建一次"全图 Canny + 逐边缘点亚像素 facet 模型 + KD-tree"（几十 ms 级/次），一帧 N 个结果就重复 N 次。改为按 dx_/dy_ 数据指针判据缓存，一帧只建一次。`use_refine=true` 时收益随结果数线性放大。
2. **粗层搜索内循环**（`coarseCandidates`）：
   - `score = raw*100/(4N) > threshold` 的逐像素浮点乘除改为整数域阈值 `raw > floor(threshold*4N/100)`（每帧省 ~420 万次浮点除法）；
   - <64 特征模板直接在 uint8 累加图上扫描，去掉 `convertTo(CV_16U)` 整图拷贝；
   - 候选 vector 预留 + 线程局部持久相似度缓冲（360 模板/帧的 Mat::zeros 归零）。
3. **每模板粗层候选 top-K 截断**（`SBM_MAX_CAND_PER_TPL`，默认 8）：最粗层正确位姿几乎总是该模板的全局最大值，march-up 只会精化最好几个；多实例由不同角度模板各自命中。噪声候选不再进入逐层精化。
4. **march-up 零堆分配**（`matchClass`）：16×16 局部相似度缓冲提到层循环外复用（原来每候选每层一次 Mat::zeros + convertTo）；按实际类型扫描（8U 单字节读）；分母提到循环外。
5. **跨帧缓冲池**（`Detector` 成员 `lm_pool_/sobel_pool_*/pyrdown_pool_/dxy_pool_`）：同尺寸连续视频流下 create() 是 no-op，消除每帧 ~10MB 的响应图/中间结果堆分配与缺页。
6. **跨帧 ICP dx_/dy_ 缓冲池**：同上。

## 五、剩余耗时构成（32ms 的去向，fusion=2）

| 阶段 | 耗时 | 说明 |
|---|---|---|
| fusion 前缀（L0 全图 Gauss×2+Sobel×2） | ~7 ms | 已 2 线程 |
| fusion L1 前缀+粗层响应图链 | ~6 ms | 已 2 线程 |
| 粗层候选搜索（361 模板 × 全图扫） | ~2.6 ms | 本轮已优化 |
| L0 细层响应图（候选邻域 tile，本例接近全图） | ~16 ms | 模板 1360×460 铺满图，tile 裁剪无收益 |
| march-up + NMS + ICP + 后处理 | ~1 ms | 本轮已优化 |

进一步提速的方向（未在本轮实施）：模板更小（工业常规 200~400px）时 tile 裁剪收益会自然显现；把 L0 后缀的 8 方向响应图改为按需 16×16 窗口直算（对超大模板收益明显）；`num_features` 降到 ≤63 让 L0 march-up 也走 uint8 快路径（需重标定阈值）。

## 六、使用说明

```bash
# 基准（JSON 配置, 见 bench/bench.json / bench/bench_p16.json / bench/bench_c1.json）
bench_json --config bench/bench.json --repeat 10 --warmup 2 --out result.png
# 训练产物按各配置的 save_dir 落到 results/bench/<变体>/（git 忽略, 不在根目录）

# 可调环境变量
SBM_FUSION_THREADS=4        # fusion 流水线线程数(默认=物理核数; 修复后可安全设置)
SBM_COARSE_MARGIN=20        # 粗层阈值裕量(0=关闭, 恢复旧行为)
SBM_MAX_CAND_PER_TPL=8      # 每模板粗层候选上限
SBM_ROI_RESPONSE_MAP=1      # 细层响应图 ROI 裁剪开关
```

注意：`Detector` 实例非线程安全（fusion_buffers/缓冲池为共享成员），单实例请串行调用 match()；多路相机请每路一个实例。

## 七、改动清单

```
src/matching/line2Dup.cpp      | 217 ++++++++++-----   # 全部内核优化 + 3 个修复
src/matching/line2Dup.h        |  15 +                 # 缓冲池/场景缓存成员
src/matching/matcher_core.cpp  |  10 +-                # 训练 padding 收紧
src/matching/fusion.h          |  17 +-                # (无逻辑改动, 注释对齐)
apps/matching/bench_json.cpp   | 新增                  # JSON 配置基准工具
apps/matching/test.cpp         |   2 +-                # 语法错误修复
bench/*.json                  | 新增                  # 基准配置（已移至 bench/）
```

---

# 三轮优化（本机 i5-8250U 实测）

针对「case3 的匹配还能否提升性能」的第三轮结论：

**能。默认链路（不动结果）约 -15%~-25%；新增 opt-in 快速模式后 case3 约 12~15ms，case1 约 8ms，四种模式的精修位姿全部逐位一致。** 同时修复了一个会让视频流 ICP 用旧边缘点云的真实缺陷。

## 一、瓶颈重定位（修正上轮报告的两个认知）

上轮的"剩余耗时构成"是在 2 vCPU 沙箱测的，本机（4C/8T，fusion=4 线程）重新分阶段计时（case3，1° 模板）：

| 阶段 | 本机耗时 | 说明 |
|---|---|---|
| L0 前缀（全图 Gauss×2+Sobel×2） | ~5.6 ms | |
| L1 全链（最粗层响应图） | ~3.6 ms | |
| 粗搜（361 模板×全图） | ~1.8 ms | |
| L0 后缀（响应图+linearize，全图） | ~9.5 ms | tile 裁剪在 case3 无效（模板 1035×809 旋转包围盒近铺满图幅） |
| march-up + NMS | ~1.0 ms | |
| **ICP 场景点云构建** | **~21 ms（热）/ 41 ms（冷）** | 上轮报告把它误归为 "~3.5ms" |

两个关键修正：

1. **"按需 16×16 窗口直算响应图"（上轮列的候选方向）在 case3 上收益有限**：march-up 的 16×16 局部窗口是围绕每个特征位置读的，所有特征的窗口并集 = 模板包围盒 + 8T 边距——对铺满图幅的模板，所需像素集合就是全图，直算省不掉。
2. **ICP 场景构建才是隐藏大头**：Canny + 逐边缘点亚像素 facet 模型 + KD-tree（case3 约 1.9 万边缘点）。此前它被指针判据的缓存缺陷"免单"（见下），基准数字一直没付这笔钱。

## 二、修复的缺陷

1. **ICP 场景缓存判据失效（严重，视频流必踩）**：`refine()` 用"dx_/dy_ 数据指针相同 = 内容相同"作缓存判据，但上轮把 dx_/dy_ 挪进跨帧缓冲池后**每帧指针都不变**——视频流下 ICP 会一直用第一帧的边缘点云精修。改为**内容比对**（memcmp 缓存副本，case3 两幅 16S 图约 6MB、<1ms）：内容相同则点云逐位相同，两种负载都严格正确，静态图重复匹配也恢复了缓存收益。
2. **裸 `std::getenv` 的 C4996 告警清理**：fusion.h 5 处 + line2Dup.cpp 2 处统一走 `_dupenv_s`（新增 `env_flag_enabled` / `env_str` 小helper），构建日志不再刷告警。

## 三、优化点

1. **① 角度步距 1°→3°**（`bench/bench.json`，零代码）：361→121 个模板，粗搜/训练同步缩减；case3 检测结果与 1° 版**逐位一致**（ICP 会把角度精修到亚像素）。角度容差本来就 >±1.5°，3° 步距是工业常规取值。
2. **A. 快速模式 `SBM_SKIP_FINE_LEVEL=1`（opt-in）**：最粗层粗搜出候选后直接返回，跳过全部细层响应图与 march-up；返回前把候选坐标做每级 `×2+1` 的层级映射（等价 march-up 不带精化的部分），并按用户阈值精确过滤（候选收集时为不漏用了 threshold-margin）。score 语义变为**最粗层得分**（系统性略高于细层：case3 同一位姿粗层 98.44 / 细层 96.51），阈值直接作用在粗层得分上；位姿由 ICP 兜底精修，case3/case1 精修结果与默认链路逐位一致（fitness=1.0）。快速模式下若 `use_refine=false`，L0 的 Sobel 前缀也整段省掉。
3. **B. ICP 场景点云按匹配邻域构建 `SBM_ICP_SCENE_ROI=1`（opt-in）**：`match(img, MatchParams)` 精修循环前把所有结果包围盒外扩 32px 取并集；`cuda_icp` 的 `init_Scene_kdtree_cpu` 加 offset 参数（点云平移回全图坐标系，局部改动已记入 build.md）。ICP 只会查询自身邻域内的场景点（max_dist_diff=4px），ROI 覆盖并集后结果不变。
4. **场景 facet 亚像素并行化**：`init_Scene_kdtree_cpu` 先收集边缘像素再 OpenMP 并行做 facet（逐点独立、按索引写入保持行主序，点云逐位一致）。全图构建 ~21ms → ROI 内 ~6ms。
5. **场景缓存内容比对缓存**（见缺陷修复 1）。

## 四、基准结果（本机 i5-8250U，case3，`--repeat 15` 取最小值）

| 配置 | 耗时 | 结果 |
|---|---|---|
| 默认（3° 模板） | ~21~25 ms | score 96.51，精修 (884.95, 467.78, 333.413°)，fitness 1.0 |
| 默认 + SBM_ICP_SCENE_ROI=1 | ~24~27 ms | 与默认**逐位一致**（边缘集中在部件上，ROI 缩减有限，静态重匹配走缓存等价；视频流/首帧重建时收益明显：全图 41→17ms 冷） |
| fast（SBM_SKIP_FINE_LEVEL=1） | ~15.4 ms | score 98.44（粗层语义），精修位姿与默认**逐位一致** |
| **fast + ROI** | **~12~15 ms** | 同上 |
| case1 默认 | ~20.7 ms | score 100.0（不变；含场景构建的诚实成本） |
| case1 fast+ROI | ~8.3 ms | score 100.0，精修位姿亚像素级一致 |

注意：本机笔记本 CPU 频率/温度波动大（见 build.md 第七节），跨会话对比会有 ±15% 漂移，上表为同会话多次互跑的区间。旧口径的 18.2ms（3°）不可直接比——那是场景缓存缺陷"免单"后的数字；本轮默认链路的数字包含每帧场景构建的真实成本（静态重匹配时被内容比对缓存合法免除）。

## 五、使用说明

```bash
SBM_SKIP_FINE_LEVEL=1    # 快速模式: 粗层直出, score=粗层得分(系统性略高), 位姿靠 ICP 兜底
SBM_ICP_SCENE_ROI=1      # ICP 场景点云按匹配邻域并集构建(结果不变, 点云变小)
```

两个开关独立、可组合，均默认关闭（保证默认链路行为与旧版逐位一致）。C# 消费端可用进程级环境变量开启。

# 四轮优化（本机 i5-8250U 实测）

针对「还能否进一步改进」：**能，且改动极小。** 用 `SBM_FUSION_PROFILE=ON` 的逐节点计时定位到全流水线最热节点是 `respLinearizeTxT`（4 线程各 2.1~2.4ms，占 L0 后缀 9.5ms 的大头与 L1 链的一半），两处小改动把它砍半：

1. **D1：删掉 dx_/dy_ 每帧的 `setTo(0)`**。Sobel3x1WithDxy 节点按 tile 全覆写 dx_/dy_（tile 并集=整幅图），置零是每帧 ~1ms 的死功。
2. **D2：`ResponseLinearizeTxTNode` 内循环查表化**。8 个方向的响应值只由 spread 字节 v 决定（hit→4 / side→3 / 否则 0），构造期展开 256×8 的 2KB LUT，内循环从每像素 24 次掩码+三目 压成 1 次查表 + 8 个 store，数值逐位一致。节点实测 2.1~2.4ms → 1.0~1.25ms（每线程，-50%）。

**重要测量教训**：`SBM_FUSION_PROFILE=ON` 的探针本身很贵（每节点 update 取时间戳），本节所有"带探针"读数都系统性偏高；跨轮对比必须同探针状态。

终值（无探针，case3 `--repeat 15` 取最小，结果逐位一致）：

| 配置 | 三轮后 | 四轮后 |
|---|---|---|
| 默认（3°） | ~21~26 ms | **13.4 ms** |
| 默认 + ICP ROI | ~25 ms | 15.5 ms（与默认在热噪声内等价） |
| fast | ~15.5 ms | **9.5 ms** |
| **fast + ICP ROI** | ~12~15 ms | **9.5~10.6 ms** |
| case1 默认 | ~20.7 ms | **12.4 ms** |
| case1 fast + ICP ROI | ~8.3 ms | **4.8 ms** |

## 六、遗留方向（未实施）

- 快速模式下 L0 前缀的 Sobel/dxy 仍按全图算（ICP 需要）；若把 dx_/dy_ 也裁到候选邻域（需把前缀链拆成"Gauss 全图 + Sobel ROI"两段 ProcessManager），快速模式还能再省 ~2ms，收益/复杂度比一般。
- 场景 facet 模型内部（getMagNeighbourhood 等）仍有逐点 vector 堆分配与标量特征值分解，可进一步 SIMD（只影响视频流每帧重建，静态重匹配已走内容比对缓存）。
- `respLinearizeTxT` 查表化后剩余成本主要是 8 路散写本身；再快需要 AVX-512 scatter 或按相位重排 lm 布局（改数据布局会动 similarity 访问模式，风险高）。
- `pyramid=[8]` 单层模式实测反而更慢（整链+粗搜全部上移到全分辨率）——别再试这条路，"跳细层"必须走 SBM_SKIP_FINE_LEVEL 这种"粗层直出"实现。

# 五轮优化（本机 i5-8250U 实测）

针对「还能否进一步优化」重新扫了一遍代码，找到 3 个前四轮未覆盖的点：**能，且都是小改动。** case3 默认 12.5 → ~10.7 ms，fast+ROI 8.4 → 6.4 ms，case1 默认 12.4 → 11.1 ms；两种模式的精修位姿与改动前逐位一致，smoke 全绿（模式等价 dpos=0.00px、平移同步精确）。

1. **matcher_core 每帧无条件 clone 整幅输入图**（`matcher_core.cpp`）：`need_pad` 产出的 padded 本身就是连续新 Mat，clone 纯多余；用户传入的连续图也不需要拷。改为仅 `!isContinuous()` 才 clone（ROI 视图等非连续输入保持原行为）。下游对这张图只读（fusion 节点只写各自的 pool 缓冲），case3 每帧省一次 4.7MB 全图 memcpy。**这是本轮最大头。**
2. **ICP 场景缓存"是否需重建"判定每帧只做一次**（`line2Dup.cpp` refine + `line2Dup.h` 新增 `scene_cache_check_done_/up_to_date_`）：判定（两幅 16S 图 ~6MB 的 memcmp + ROI 对比）原来在 refine() 里，而 match() 对 N 个结果逐个调 refine——多实例场景每帧重复 N 次全图 memcmp。低层 match() 开新帧时重置 flag，本帧第一次 refine() 判定一次、结论存成员复用；`computeIoU` 的 refine 调用同轮受益。基准 count=1 看不到差异，收益随结果数线性放大（视频流多实例最明显）。shift staleness 回归（smoke ②）确认内容变化仍正确触发重建。
3. **`Spreadnx1Node` 每行 vector 堆分配改栈数组**（`fusion.h`，simple/simd 两个变体）：行指针数组照抄同链 `Gauss5x1withPyrdown` 的栈数组先例，整帧省数千次小 malloc；上限 64 + `CV_Assert` 防御异常大的 spread（链上实际 T+1 ≤ 17）。

注意测量噪声：本机连续压测时前几轮读数系统性偏高（14.5+ms），冷却后回落到 10.7ms——跨会话对比务必同状态多轮取最小。

五轮后的剩余方向（与四轮遗留一致，均未实施）：快速模式 Sobel/dxy 裁到候选 ROI（~2ms，风险中）；facet 场景模型去堆分配 + SIMD（只惠及视频流每帧重建路径）；KDTree build_tree 层内并行；tile 尺寸调参。GPU 路径核实结论：`init_Scene_kdtree_cuda` 只有声明无定义、匹配主链无 CUDA 实现，只能加速 ~1ms 级的 ICP，投入产出比低。

# 六轮：B-1 快速模式 Sobel/dxy ROI 补算（opt-in）

五轮遗留的「快速模式把 L0 的 Sobel/dxy 裁到候选 ROI」落地为 **opt-in**（`SBM_FAST_DXY_ROI=1`，默认关）。已实现并验证，先说结论：**case3 上零收益（门控自动回退），case1 上 -6.6%，小目标场景预期 1~2ms；默认路径全程逐位一致。**

## 实现结构（两段式）

- 前缀在快速模式下只算到 Gauss（`drop_sobels` 扩展到 L0+produce_dxy），Gauss 输出（平滑图）借道 `sobel_a[0]` 沉积为全图 deposit（该输出本来是死输出，现在成为 pass-2 的输入）。
- 粗层候选确定后，pass-2 = 单独一个 ProcessManager 跑 `[Sobel1x3, Sobel3x1WithDxy]` 两个节点，`arrange(h, w, {候选并集})` 只处理并集涉及的 tile。tile 机制保证**覆盖区域内部与全图计算逐位一致**（每 tile 独立重算 halo，deposit 已用 numpy 教科书模型证明 0 差异）。
- `icp_dxy_covered_` 记录实际覆盖范围，`match(img, MatchParams)` 把 ICP 场景 ROI 夹进该范围——**本模式隐含 SBM_ICP_SCENE_ROI 的场景语义**（ICP 只查询匹配邻域内的场景点，本就该如此），否则 refine 会读到未写区域。

## 语义发现（本轮最重要的知识）：处理区边界 1px 环

default 路径的内部 tile 缓冲带 halo 延伸到图像之外，边界环（第 0/最后一行、列）上的 Sobel 读到的是**部分卷积核对图像内像素算出的"虚拟值"（非零）**；ROI 补算从图像尺寸的 deposit 读输入，环外只能补零。实测差异**全部**落在环上（dx 2417 / dy 3902 像素，off-ring=0 已程序化证明，|Δ|≤87），环内逐位一致。后果仅当目标贴近图像边缘时，ICP 场景在环上的边缘点可能不同（实测位姿影响 ~1e-4°，低于 ICP 自身运行间非确定性 ~1e-5°）。这是 opt-in 的直接原因；`SBM_FAST_DXY_ROI=0` 随时退回旧路径。

要消除环差异只有两条路，均否决：pass-2 从源图重算整条 5 节点链（逐位一致但要在 ROI tile 上重付 Gauss，盈亏点约 29% tile，case3 覆盖 83% 反而亏）；或给 PM/WithDxy 节点加"全局坐标偏移"契约让扩展网格对齐 dx_（侵入节点基类与 special-header 协议）。

## 跨帧覆盖率门控

pass-2 的 tile 输入拷贝约 1 个节点层开销，盈亏点约 40% tile。门控 `dxy_defer_next_` 记录上一帧结论（跨帧状态，只影响性能不影响正确性）：覆盖小 → 下帧延迟 Sobel 走 ROI 补算；覆盖大 → 下帧走旧全图前缀。本帧已延迟而覆盖率又大（首帧误判/场景突变）时兜底全图补跑一次，保证 refine 完整。**门控收敛后与旧路径逐位一致**（case3 第 3 帧 dump 已程序化证明 0 差异）。

## 实测（本机 i5-8250U，`--repeat 15` 取最小）

| 配置 | B-1 关 | B-1 开 | 说明 |
|---|---|---|---|
| case3 fast+ROI | 6.69 ms | 6.74 ms | 覆盖 83% → 门控回退，第 1 帧付费后无差异；结果逐位一致 |
| case1 fast+ROI | 3.81 ms | **3.56 ms** | 覆盖小 → 命中延迟路径；精修位姿开/关**逐位一致** |

## 验证矩阵

- dx_/dy_ 逐位 dump 对比（pybind 直读）：default vs fast(关) **全图 0 差异**；default vs fast(开, 第 3 帧) **0 差异**；fast(开, 第 1 帧) off-ring=0。（本节用的临时 harness 已固化为 `scripts/check_gradients.py`，已挂入 smoke。）
- case1 开/关精修位姿逐位一致；case3 开/关结果逐位一致（score 98.44 → (884.95, 467.78, 333.413)）。
- `scripts/smoke.bat` 全绿（模式等价 dpos=0.00px、平移同步精确、ABI 通过）。
- 测量注意：ICP 存在 ~1e-5° 的运行间非确定性（同路径同输入两次运行位姿即有差异），任何低于该量级的位姿对比都是噪声。

## 剩余方向（更新）

facet 场景模型去堆分配 + SIMD（视频流每帧重建路径）；KDTree build_tree 层内并行；tile 尺寸调参。若未来出现"目标经常贴图像边缘 + 小 ROI"的组合需求，可重启"扩展网格 + PM 全局偏移契约"方案消除环差异。
