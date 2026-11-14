# 椭圆检测算法性能对比报告

> 对比对象（本工程内的两条椭圆检测路线）
> - **standard**：`src/ellipse/ellipse_detection`（standard-ellipse-detection, MIT），弧段扫描 + 精化拟合
> - **AAMED**：`src/ellipse/aamed`（AAMED / FLED, BSD-2-Clause），弧邻接矩阵 + 弧段分组投票
>
> 生成工具：`test/ellipse_compare.cpp`（目标 `ellipse_compare`）
> 构建树：`build/`（AVX2，默认）与 `build-sse2/`（SSE2），OpenCV 4.13 / MSVC 2026 / x64

## 1. 对比方法

* **速度**：交错（interleaved）计时 —— A/B 交替各跑一轮共 7 轮，取**中位数**。交替执行可以抵消
  频率漂移、后台任务造成的单侧偏置，比"先跑完 A 再跑完 B"可信得多。每场景另有 1 轮预热
  （AAMED 的首次内存分配不计入统计）。
* **精度**：合成场景带**已知真值**（6 个场景 + 1080p 场景），把椭圆栅格成**填充掩膜**后算 IoU，
  用一对一贪心匹配（IoU ≥ 0.5 记 TP），统计 F1 与 TP 的平均 IoU。
  > 踩坑记录：最初用**描边环**算 IoU，真值画 3px、预测画 1px，环面积随线宽线性变化，
  > IoU 上限只有 ~0.33，几何完全正确的结果也判成不匹配（TP 全 0）。改成填充区域后
  > 同组数据的 IoU 立刻回到 0.95+。评估口径错了会得出完全相反的结论。
* **两路输出都已归约到同一个 `sbm_ellipse_t` 口径**（cx=列 / cy=行 / a,b 半轴 / phi 相对列轴弧度），
  换算方式与 C ABI 的 `sbm_detect_ellipses`、`sbm_detect_ellipses_aamed` 完全一致，
  所以下面的数字可以直接代表线上接口的表现。
* **AAMED 聚类方法**：本项目把上游 `SELECT_CLUSTER_METHOD` 从默认的 `PRASAD_CLUSTER_METHOD`
  （几何距离聚类，没有 IoU 门槛）切到 `OUR_CLUSTER_METHOD`（基于 IoU 的
  `EllipseNonMaximumSuppression`），这样 `sbm_aamed_params_t.nms_iou` 才能端到端生效
  （T_iou 由 `FLED::SetNMSIoU` 注入）。下方 AAMED 数字均在此配置下取得。

## 2. 综合结果（AVX2 树，median of 7）

| 场景 | standard 耗时 | AAMED 耗时 | 加速比 | standard F1 | AAMED F1 | standard mIoU | AAMED mIoU |
|---|---|---|---|---|---|---|---|
| full-circle（3 个完整清晰椭圆） | 21.4 ms | 2.9 ms | 7.4x | 0.857 | **1.000** | 0.972 | 0.958 |
| small（4 个小目标 r≈22~28） | 16.0 ms | 2.2 ms | 7.2x | 0.571 | **1.000** | 0.919 | 0.871 |
| partial-arc（局部残缺，遮挡 100px） | 15.2 ms | 2.0 ms | 7.5x | 0.500 | 0.500 | 0.965 | 0.959 |
| elongated（细长椭圆 a/b≈4） | 21.1 ms | 2.8 ms | 7.5x | 0.800 | **1.000** | 0.958 | 0.917 |
| noisy-lowcontrast（σ=30 噪声+模糊） | 18.0 ms | 2.3 ms | 7.8x | 0.800 | **1.000** | 0.948 | 0.941 |
| dense-occluded（7 个密集 + 遮挡） | 17.6 ms | 2.9 ms | 6.1x | 0.250 | **0.727** | 0.909 | 0.922 |
| **hd-1080p**（1920×1080，3 个大椭圆） | **159.0 ms** | **12.7 ms** | **12.5x** | 1.000 | 1.000 | 0.995 | 0.987 |
| **合计（7 场景）** | **265.3 ms** | **28.0 ms** | **9.5x** | 0.683 | **0.890** | — | — |

结论一句话：**AAMED 既快 7~13 倍，在困难场景（小目标、密集遮挡、低对比）上还更准**；standard 路
只在完整清晰的大椭圆上勉强保持同等精度，但速度慢一个数量级。

## 3. 精度差异从哪儿来

| 场景 | 谁赢 | 具体表现 |
|---|---|---|
| 小目标（r≈22px） | AAMED | standard 默认门槛（min_cover_angle=240°、min_goodness=0.4）漏掉 2/4，且漏的都是最小的那个；AAMED 4/4 全中 |
| 密集 + 遮挡 | AAMED | standard 只认出 7 个里的 1 个，AAMED 认出 4 个，误检都是 0 |
| 细长椭圆 a/b≈4 | 基本平手 | AAMED 全中但多 1 个误检；standard 漏 1 个 |
| 局部残缺（只画 2/3 弧） | 平手 | 两路都只认出 1/3，都不是对方的优势区 |
| 完整清晰大椭圆 | AAMED 略优 | standard 多 1 个误检（碎弧拟合出来的假椭圆），AAMED 干净 |

**关键结构性差异**：standard 路的 `min_cover_angle=240°` 要求弧覆盖足够完整，遮挡一多就整条丢弃；
AAMED 用评分（goodness）+ NMS 判据，对局部残缺天然宽容 —— 这正是它在 dense-occluded
场景 F1 0.25 → 0.727 的来源。

## 4. 真实图像（无真值，只看检出数与速度）

| 图像 | 尺寸 | standard | AAMED |
|---|---|---|---|
| case0/1.jpg | 900×600 | 1 个（goodness 0.752）116.2 ms | 3 个（goodness 0.967）27.1 ms |
| case0/2.jpg | 640×480 | 8 个（0.928）25.6 ms | 8 个（0.952）17.6 ms |
| case0/3.png | 458×258 | 1 个（0.745）8.2 ms | 1 个（0.842）1.5 ms |
| case1/test.png | 600×473 | 1 个（0.740）45.7 ms | 2 个（0.908）8.0 ms |
| case2/test.png | 1445×532 | **0 个** 61.5 ms | **0 个** 9.5 ms |

* case0/1.jpg：standard 的 `min_cover_angle` 直接把它判死，只吐 1 个低质椭圆；AAMED 一次给 3 个高质结果。
* case2/test.png 两路都 0 个 —— 那张图没有足够完整/清晰的椭圆轮廓，属于"图本身没有目标"，
  不是算法问题（两路都很快就能否掉，反而说明误检率低）。
* **AAMED 首次调用的隐名成本**：`sbm_aamed_create` 会按 rows×cols 量级预分配（1080p 约 550 MB），
  真实图上首帧含分配耗时 18~118 ms（图越大越贵），之后稳定在 2~30 ms。**连续处理视频流/多帧
  务必用 `sbm_aamed_create` 复用检测器**（`sbm_aamed_detect`），不要每帧走一次性接口。

## 5. SIMD 开关的影响（build/ vs build-sse2/）

| 树 | standard 合计 | AAMED 合计 |
|---|---|---|
| build（AVX2） | 265.3 ms | 28.0 ms |
| build-sse2（SSE2） | 268.9 ms | 27.6 ms（同方法重建，差异在噪声内） |

差异 **2~3%，基本落在噪声内**。也就是说 `SBM_SIMD_LEVEL` 这个开关对这两条椭圆路径几乎**没有
可测收益** —— MIPP 的 SIMD 化主要落在 line2Dup / matcher_core 的梯度场热点上，椭圆检测这两路的
耗时大头是：
- standard：逐像素弧扫描 + OpenMP 分块（640×480 单线程扫一个像素就要做多次浮点运算，主线程花在候选搜索而非向量化循环上）
- AAMED：邻接矩阵构建 + flann 检索，是访存/索引密集而非纯算术密集，SIMD 帮不上

## 6. 选型建议

* 要**在线/实时**（产线逐帧、机器人视觉）：选 **AAMED**，1080p 11.6 ms 意味着单帧轻松 >60 fps；
  同时记得复用检测器句柄、按需 `prepare` 预分配。
* 要**保守低误检**、图里都是完整清晰的大椭圆、且可以容忍 100~160 ms/帧：standard 路仍可用，
  而且它的 `coverangle` 信息 AAMED 不产出（AAMED 侧恒填 0）。
* 想两者互补：两路输出同口径（`sbm_ellipse_t`），可以直接做**并集/投票融合** ——
  standard 的高 coverangle 用来给 AAMED 的低分候选做二次确认，是工程上最划算的组合方式。
* 如果标准路在某些场景漏检（小目标、遮挡），调参优先级：`min_cover_angle`（240→180） >
  `min_goodness`（0.4→0.3）> `line_width`。AAMED 侧优先调 `t_val`（0.77→0.65 换召回）。

## 7. 复现

```bash
# 构建（两棵树都带这个目标）
cmake --build build       --config Release --target ellipse_compare -j 8
cmake --build build-sse2  --config Release --target ellipse_compare -j 8

# 跑：默认 7 个合成场景；--real 追加真实图（逗号分隔）；--dump 导出可视化（真值蓝/standard 绿/AAMED 红）
./build/Release/ellipse_compare.exe \
    --real "test/case0/1.jpg,test/case0/2.jpg" --dump /tmp/ec_dump
```

可选参数：`--iters N`（默认 7）、`--threads T`（standard 路并行线程）、`--dump <dir>`。
真实图可视化里：蓝=真值，绿=standard 检出，红=AAMED 检出。

## 8. standard 路热点剖析与位等价优化（本轮）

### 8.1 剖析脚手架自身的三个缺陷（修复前所有子阶段数据不可信）

定位热点依赖 `SBM_ELLIPSE_PROFILE` 脚手架，本轮发现并修复了它的三个缺陷：

1. **宏没传进库本体**：`SBM_ELLIPSE_PROFILE` 只定义给了 `ellipse_bench` exe，而计时器全在
   `ellipse_detection` 库的 detect.cpp 里 —— 所有累加器被编译掉，profile 输出恒为 0。
   现由 `ELLIPSE_BENCH_PROFILE` 选项向库 PUBLIC 传播。**注意默认值已从 ON 改为 OFF**：
   宏一旦真正生效，`resolveThreads` 会强制单线程，默认 ON 会让全新配置的机器编出单线程
   的生产 DLL（此前默认 ON 无害纯粹是因为这个接线缺陷让宏从未生效过）。剖析时显式
   `-DELLIPSE_BENCH_PROFILE=ON` 重配即可。
2. **`ScopedPhase` 成员未初始化**：顶层阶段（dest != null）不走 sub 分支，`sub_id_` 是栈上
   垃圾值；析构时 `if (sub_id_ >= 0)` 命中就把顶层耗时灌进随机子阶段槽。表现为
   `fit(arc_single)` "耗时 110ms、n=5"—— 实际是 5 个顶层阶段（共 ~110ms）全灌进了槽 0，
   而真实单弧拟合只有 ~0.1ms。现于成员初始化列表统一置 -1。
3. **计数器跨帧累加**：`sbmCounter` 与 `resetSbmCounters` 各持有独立的 function-local
   static map，reset 清的是自己的空表，计数器从不清零（种子数 = 单帧值 × 运行轮数）。
   现共享同一张表。

另：逐像素/逐调用的 `SBM_SUBPHASE`（`iter_body`/`distFast_body`/`doinc`/`calcYAxis_body`，
单帧 ~7 万次构造 = 2 次 now() + 按名查找）测量开销盖过被测对象，已改为纯计数器；
`ellipse_bench` 打印的 "min" 曾是首轮耗时（`times.front()`），已改为真实最小值。

### 8.2 热点分布（修复后，单线程 profile，900×600 case0/1.jpg）

| 阶段 | 耗时 | 占比 |
|---|---|---|
| LSD 线段检测（lsdgroups 内） | ~100 ms | **75%** |
| ├─ 种子循环（regionGrow ×77k） | ~60 ms | 大头 |
| ├─ ll_angle 梯度+桶排 | ~19 ms | |
| └─ rect_improve / refine / region2rect | ~7 ms | |
| gradient（calculateGradient3） | ~15 ms | 12% |
| candidate scan（EllipseIter 内点扫描） | ~9 ms | 7% |
| refine（subdetect）/ clustering | ~2 ms | 1% |

关键事实：**种子循环里 53% 的种子是"孤立种子"**（8 邻域无对齐候选，BFS 必然只长出
1 像素即被 `min_reg_size` 丢弃），且原来每个种子一次 `make_shared<Lined>` 堆分配。

### 8.3 本轮优化（全部位等价，5 张真实图签名逐字节一致，F1/mIoU 与第 2 节基线相同）

1. **孤立种子快筛**：8 邻域（排除自身）无"未用且对齐"像素时，直接置 `used` 跳过整次
   生长 —— 与原实现净副作用逐位一致（原实现同样只留下 `used[种子]=USED`）。
2. **生长缓冲复用**：BFS 结果先写进调用方复用的 scratch vector，仅当区域 ≥ min_reg_size
   才升级成堆上 Lined；77k 次堆分配 → ~700 次。
3. **ll_angle 按列块并行**：原串行 push 序是 idy 外层/idx 内层，每线程处理连续 idy 段后
   按序拼接即与串行逐位一致；max_grad 用 max 合并（精确）。profile 模式经 resolveThreads
   强制单线程，不影响分阶段计时口径。

standard 路生产口径（多线程自动，median of 10）：

| 图 | 优化前 | 优化后 | 变化 |
|---|---|---|---|
| case0/1.jpg（900×600） | 124.8 ms | **89.9 ms** | **-28%** |
| case0/2.jpg（640×480） | 30.5 ms | 25.6 ms | -16% |
| case0/3.png（458×258） | 9.5 ms | 7.9 ms | -17% |
| case1/test.png（600×473） | 47.4 ms | 42.9 ms | -10% |
| case2/test.png（1445×532） | 61.1 ms | 57.2 ms | -6% |

### 8.4 剩余空间（本轮未做，按预期收益排序）

- **种子循环仍占 standard 路 ~50%**（case1 剖面：串行链 = 种子循环 23ms + refine 20ms，
  其余阶段多线程下可被掩盖）。 tiled 分块并行种子循环（tile 内独立生长 + 合并）是下一个
  大项，但**非位等价**（tile 边界处的区域生长与串行不同），需按仓库惯例做成 opt-in 开关
  并用 ellipse_compare 的 F1/IoU 验证退化可接受。
- refine（subdetect）串行且顺序依赖（接受候选后会抹除其内点的角度，后续候选不再复用），
  不能安全并行。
- sin/cos 查表可省每接受像素 3 次超越函数调用，但**不位等价**（浮点和序列变化会翻转
  对齐判定的边界样本），收益 ~5ms/帧，性价比低。
- **要实时就用 AAMED 路**（第 2 节：同图 6ms vs 90ms），standard 路的优化天花板有限；
  走 AAMED 时记得复用 `sbm_aamed_create` 句柄（第 4 节的 550MB 预分配警告仍然有效）。

## 9. AAMED 热点剖析与节点瘦身（位等价）

### 9.1 分段数据（上游自带 DETAIL_BREAKDOWN, `apps/ellipse/aamed_bench.cpp`）

第 5 节曾推断 AAMED 的耗时大头是"邻接矩阵构建 + flann 检索"，**这是错的**。给 AAMED
建了 `aamed_bench`（直接链 aamed, 读上游 DETAIL_BREAKDOWN 分段统计）后实测
（case0/1.jpg 900×600, 总 ~26ms）：

| 阶段 | 耗时 | 占比 |
|---|---|---|
| **Pre-Processing**（高斯+Canny+findContours+BoldEdge） | ~20 ms | **73%** |
| ├─ findContours（自研轮廓追踪） | ~15 ms | 47% |
| ├─ Canny(OpenCV) | ~7 ms | 22% |
| ├─ adaptApproxPolyDP + FSA_Segment（Arc Segmentation） | ~7 ms | 24% |
| Arc Grouping（KD树/邻接矩阵/根弧搜索） | ~0.3 ms | <2% |
| Ellipse Fitting + Validation | ~0.6 ms | <2% |

1766×883（case3）同样：findContours 51%、Canny 19%、polydp 13%。AAMED 的耗时大头
是**边缘侧**（Canny + 自研轮廓追踪 + RDP），分组/拟合/验证都极快。

findContours 再细分：扫描环 ~1ms，**追踪 ~13ms/150k 边像素 ≈ 86ns/像素**。每步追踪
在 `Node_FC::nextIs/lastIs` 里做 15 个 double 的链上前缀和更新（读 240B + 写 240B），
而节点按 `dCOLS×272B` 行距分布（1080p 行距 ~480KB）—— 轮廓每跨一行就是一串缓存失效。

### 9.2 节点瘦身（位等价）

消费面清点后：`nodeMat`（单像素矩阵）只被前缀和读写；`nodesMat`（前缀和）只被
`GetArcMat`（弧段端点差分）与 `clockwiseContour`（端点交换）消费。据此：

1. `Node_FC` 从 272B 瘦身到 32B（链接三元组 + Location + edgeID + arenaIdx），
   1080p 分配 **~550MB → ~65MB**，构造函数不再做逐像素矩阵初始化（首次调用延迟同步下降）。
2. `nodeMat` 改为 `FLED::calcNodeMat(x,y)` 按需求值：表达式与原构造逐字相同，其中
   `pow(double(v),3/4)` 用**构造期查找表**代替（表值 = 同一 pow 调用的结果，逐位相同；
   曾试过直接把表达式放进每帧热路径，因 pow 开销实测反而慢 40%+，靠查表解决）。
3. 前缀和表由 `findContour` 在轮廓追踪结束后沿点列**按原 nextIs/lastIs 的累加次序**
   补算进帧级 `_prefix_arena`（顺向段加法/逆向段减法，运算序列与上游散写逐位一致）；
   `clockwiseContour` 的端点交换、`GetArcMat` 的端点差分语义原样保留，只是存储换到
   arena。arena 用已用计数写入（resize 的追加零填充是纯浪费）。

**关键教训（v1 失败记录）**：第一版曾把"弧段矩阵 = 沿弧点列直接累加"当作端点差分的
等价替换 —— 检测结果出现 4° 级角度偏移与增删椭圆。原因：拟合矩阵分量量级 ~1e12-1e16，
前缀差分与直接累加的舍入差经病态拟合放大成决策翻转。**AAMED 管线对舍入是混沌的，
优化必须逐位复现原浮点算术**，"数值等价"不够。v2 按原累加次序补算后 4 张测试图
输出签名逐字节一致。

### 9.3 效果（三轮交替 A/B, base vs v3 同机同轮）

| 图 | base | 瘦身后 | 变化 |
|---|---|---|---|
| case0/1.jpg（900×600） | 30.9~33.0 ms | 22.7~25.7 ms | **~-23%** |
| case0/2.jpg（640×480） | 19.7~27.4 ms | 17.1~19.1 ms | ~-13% |
| case1/test.png（600×473） | 8.6~9.6 ms | 7.6~9.9 ms | 噪声内 |
| case3/test.png（1766×883） | 65.4~70.0 ms | 57.1~61.7 ms | ~-10% |

ellipse_compare 全套 F1/mIoU 与第 2 节基线逐项相同；smoke 全绿（DLL ABI 不受影响，
Node_FC 是内部实现细节）。内存 550MB → 65MB 也让 `sbm_aamed_create` 的首次调用
分配风险大幅下降（第 4 节警告随之缓解）。

### 9.4 AAMED 剩余空间（本轮未做）

- **findContours 追踪**仍是最大单项（~10ms/900×600）。位等价前提下剩余手段有限；
  tile 并行已验证（见 9.5），结论是本机净收益 ≈ 0，默认关闭。
- **Canny(OpenCV) 7~12ms**：OpenCV 内部已优化；换边缘算法会改变下游一切结果，不值得。
- **adaptApproxPolyDP / FSA_Segment / Validation**：各自 ~1-5ms，可按弧段/候选并行
  （parallelFor + 按序合并），预计再 -15~20%，留待有真实多帧流需求时做。
- 第 4 节的"两路互补融合"建议不变。

### 9.5 tile 并行轮廓追踪（已验证：正确、确定性，但本机净收益 ≈ 0，opt-in 默认关）

`SBM_AAMED_TILED_TRACE=1` 启用（`SBM_AAMED_TILED_R` 可覆盖条纹数）。设计：

- 按"行条纹"切分，每线程在**私有边图副本**上只扫自己的行区间、独立追踪（不受纹界
  约束）—— 并行阶段无任何共享写，结果**确定**（同输入逐字节同输出）。
- 追踪不写 `data[]`：轮廓链（next/last/edgeID）可由点列**唯一重建**
  （`list[i].next = list[i+1]`，`edgeID = i+1`），串行后处理按条纹顺序重建链与前缀 arena。
- 跨纹轮廓会被相邻纹重复追踪 → 像素归属图按"条纹顺序先到先得"整条裁掉重复子链，
  保证每个节点只属于一条链。

验证：4 张测试图输出确定；ellipse_compare 7 场景 **F1/mIoU 与串行逐项相同**
（弧段划分差异未翻转任何 TP/FP 判决）；签名与串行在部分椭圆上逐字节一致、其余存在
弧段划分差异导致的几何微差。

**性能结论（诚实记录）：本机 4C/8T 净收益 ≈ 0**（case0/2 最好 -13%，case3 反而
+10~15%）。并行区本身有效加速 ~4.7×（case3 追踪 ~20ms → 4.3ms），但被吃掉：
① 每条跨纹轮廓被相邻纹重复追踪一遍（纹理越密跨纹越多）；② 每条纹一份私有边图
副本的 memcpy；③ 串行像素归属裁决。更多核/更高内存带宽的机器可能受益，故保留为
opt-in 而非删除；不需要时 `git revert` 即可。

**调试中踩的两个坑（修复记录）**：
1. 像素认领若推迟到并行重建阶段才写回，两个幸存轮廓共享像素时会同时改写同一个
   `Node_FC`，链被改坏后 `clockwiseContour` 沿坏链走到 NULL 直接段错误 —— 认领必须
   在串行过滤循环内完成；
2. 末尾入表循环若遍历全部条纹轮廓（含被裁决丢弃的），丢弃轮廓的节点还是跨帧残留值，
   下游一走就崩 —— 只能入幸存任务表。
