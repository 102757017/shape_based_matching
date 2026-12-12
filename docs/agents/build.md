# 构建环境（跨机器可移植）

本仓库依赖 Visual Studio（MSVC）、OpenCV、Eigen、Python（pybind11 绑定）。
各机器路径不同，因此**仓库不写死任何绝对路径**：VS/cmake/ninja 用 `vswhere`
自动定位，依赖位置由各机器通过**环境变量**或**被 git 忽略的本地文件**注入。

## 一、快速开始

```bat
cd shape_based_matching
REM 1) 准备本机依赖路径（每台机器做一次）
copy scripts\configure.local.bat.example scripts\configure.local.bat
REM   然后编辑 configure.local.bat，填入本机的 OpenCV_DIR / EIGEN3_ROOT / PYTHON_EXECUTABLE
REM   注意：configure.local.bat 必须纯 ASCII（cmd 按系统代码页解析，中文注释会被
REM   撕碎成乱码命令）——与 configure.bat 头部的同一约定一致。所有 .bat 同理，
REM   且必须 CRLF 行尾（LF-only 文件的多行 if 块会解析失败）、块内 echo/REM 行
REM   不出现括号（会被当成块结束符，configure.bat 头部有同一警告）。
REM   scripts 下 python 脚本的 stdout 一律 ASCII 英文（check_abi.py /
REM   check_result.py 先例）：GBK 控制台打印 UTF-8 中文会变乱码，中文只放源码注释。

REM 2) 配置 + 构建（VS/cmake/ninja 由脚本自动定位，无需手动加 PATH）
scripts\configure.bat
scripts\build.bat
```

产物在 `build/` 下（exe / dll / pyd 等）。

单目标增量构建（改了某个文件后快速重编验证用，不必全量 build.bat）：

```bat
scripts\build_target.bat shape_based_matching_bench_json
REM 默认树是 build\；要编 VS CMakeSettings 生成的树则传第二个参数，例如：
scripts\build_target.bat shape_based_matching_c build\vs\x64-Debug
```

> 本机已配置好的构建树看哪个目录下有 `CMakeCache.txt`（脚本官方树是根
> `build\`，VS"打开文件夹"的树在 `build\vs\<配置>\`——CMakeSettings.json 的
> buildRoot 已从旧的 out\build 改过来，out\build 已废弃删除；两棵树互不共享缓存）。

## 二、依赖注入的两种方式（任选其一，脚本优先读本地文件）

| 变量 | 含义 | 示例 |
|------|------|------|
| `OpenCV_DIR` | OpenCV 的 `build` 目录，须含 `OpenCVConfig.cmake` | `E:/ToolChain/opencv4/build` |
| `EIGEN3_ROOT` | Eigen 根目录，须含 `Eigen/Core`（header-only） | `E:/ToolChain/eigen-3.4.0` |
| `PYTHON_EXECUTABLE` | Python 解释器，用于 pybind11 绑定 | `E:/python311/python.exe` |

- **方式 A（推荐，最省事）**：复制 `scripts/configure.local.bat.example` 为
  `scripts/configure.local.bat`（已被 `.gitignore` 忽略），在里面对应 `set`
  三个变量。`configure.bat` 会自动 `call` 它。
- **方式 B（CI / 临时）**：在调用前直接设环境变量，例如
  `set OpenCV_DIR=...` 后再跑 `configure.bat`。

> 注意：CMake 自身也有回退逻辑（`-DOpenCV_DIR` → 环境变量 `OpenCV_DIR` →
> 本机默认路径），但**本仓库要求显式提供**，缺失时脚本会给出明确报错而非静默失败。

## 三、关键坑（跨机器必读）

1. **OpenCV 运行时必须是 `vc16`**：官方 Windows 预编译包都是 `vc16`，脚本已固定
   传 `-DOpenCV_ARCH=x64 -DOpenCV_RUNTIME=vc16`。原因：OpenCV 4.x 的 cmake
   只识别到 VS2022(MSVC193x)，VS2026(MSVC1950) 会让 `OpenCV_RUNTIME` 为空而报
   “no binaries compatible”。换机器只要 OpenCV 是官方 Windows 包即可，无需改。
2. **`USE_CUDA` 默认 `OFF`**：无 CUDA 工具链的机器也能编（`.cu` 会被排除，走 CPU
   分支）；有 GPU 的机器在 configure 时追加 `-DUSE_CUDA=ON` 即可启用。
3. **`SBM_SIMD_LEVEL` 默认 `AVX2`**（针对本机 i5-8250U）：若目标机器 CPU 不支持
   AVX2，运行期可能 `SIGILL`。这种机器 configure 时追加 `-DSBM_SIMD_LEVEL=SSE2`
   （或 `NONE` 退回 SSE2 基线）。
4. **编出的 DLL 与消费端 OpenCV 版本必须一致**（最容易在"换机器重编后部署"时踩）：
   链接期就把 `opencv_world4XXX.dll` 版本写死进 DLL；C# 工程部署目录里必须放**同一
   版本**的运行时，否则加载即报"找不到指定的模块" / `DllNotFoundException`。**唯一
   的版本真相源是本机 `scripts/configure.local.bat` 的 `OpenCV_DIR`**——它指向哪个
   OpenCV `build`，编出的 DLL 就绑定哪个 world 版本。换版本 = 改 `OpenCV_DIR` 后清
   `build/` 重配重编。C 侧 ↔ C# 侧的完整 ABI 契约（导出名 / 结构体 / 调用约定 / 位数）
   及消费端路径的"每台机器不同"配置，见 `docs/agents/consumer.md`；换完版本跑
   `scripts/check_abi.bat`（已挂在 `smoke.bat` 末尾）即可自动校验。
5. **Visual Studio 升级后构建报 `CreateProcess failed`**：VS 工具集升级会替换 `cl.exe`
   所在目录（如 `VC\Tools\MSVC\14.51.36231\` → `14.52.37025\`），而
   `build\CMakeCache.txt` 里记的是旧路径。此时重跑 `scripts\configure.bat` **不会**换掉
   编译器（CMake 沿用缓存里的路径），必须二选一：删掉 `build\` 全量重配；或在
   `vcvars64.bat` 环境下带 `-DCMAKE_C_COMPILER / -DCMAKE_CXX_COMPILER /
   -DCMAKE_LINKER / -DCMAKE_AR=<新工具集路径>` 重新 configure（保留缓存里的其它
   选项）。两棵构建树（`build\` 与 `build\vs\<配置>\`）各自独立，需分别处理。

## 四、本地偏离上游的改动（换机器 / 拉取上游时需留意）

- `src/cuda_icp/CMakeLists.txt`：本机无 CUDA 工具链，已将 `USE_CUDA=OFF` 时
  的库改为**只编 `.cpp`、排除 `.cu`**（原上游无条件把 `.cu` 编入库，会在无 nvcc
  的机器上 configure 失败）。CUDA 入口都由 `#ifdef CUDA_ON` 守卫，OFF 走 CPU 分支。
  装了 CUDA Toolkit 的机器可恢复为原行为并开 `USE_CUDA=ON`。
- `src/cuda_icp/scene/kdtree_scene/kdtree_scene.{h,cpp}`：`init_Scene_kdtree_cpu`
  追加了带默认值的 `offset_x/offset_y` 参数（dx/dy 是大图的 ROI 视图时把点云坐标
  平移回全图坐标系），并把亚像素 facet 循环 OpenMP 并行化（逐点独立、按索引写入，
  结果与串行逐位一致）。供 ICP 场景 ROI 裁剪（`SBM_ICP_SCENE_ROI`）使用；
  默认参数下行为与上游一致。
- `src/ShapeMatchingCpp/`（MSVC 兼容与性能）：上游 SIMD 内核用 GCC 专有的
  `__x86_64__/__i386__` 检测、`__attribute__((target(...)))` 与 `__builtin_cpu_*`，
  MSVC 下整段 AVX2 内核被 `#if` 剔除、退回标量，导致模板匹配变慢。新增
  `include/sm/x86_compat.h` 统一跨编译器的 x86 检测 / 函数级 ISA 属性 / CPU 能力查询
  （MSVC 走 `__cpuid` + `/arch:AVX2`）；`CMakeLists.txt` 的 MSVC 分支补齐
  `/GL`+`/LTCG`、`/fp:fast`、`/Gy /Gw /Zc:inline`、`/OPT:REF /OPT:ICF` 等全套优化
  （共享库因 `WINDOWS_EXPORT_ALL_SYMBOLS` 限制保留 `/GL-`）。GCC/Clang 侧仍走原有
  `-O3 -march=native` 路径；`SM_NO_AVX2=1` 仍可强制标量路径做 A/B 验证。
  另提供 MSVC PGO 三态开关 `-DSM_PGO=TRAIN|USE|OFF`（默认 OFF）与
  `scripts\train_pgo_shape_matching_cpp.bat` 一键完成插桩构建 → 真实负载训练 →
  优化构建；两阶段共用 `build/lib/shape_match_bench.pgd`，训练产生的 `.pgc`
  由链接器落在 `build/bin/`。仅在 bench 目标启用（静态库只需 `/GL` 保留 IR，
  共享库因 `/GL-` 无法 PGO）。实测本 workload 收益在噪声级——热点已手写 AVX2，
  留给编译器的可优化分支不多；复杂分支更多的工作负载可再跑训练脚本对比。
  `src/ImgProc.cpp` 的 `pyramidDown`：原实现对整图逐像素做水平 5-tap 存入临时
  缓冲、再隔行隔列抽样，75% 平滑结果被丢弃。改为只算抽样命中的像素（内层
  `i=-2..2` 次序不变，命中像素逐位一致），并为 h2>=64 的层按行并行，省掉
  临时缓冲与 4 倍卷积；单图 PRECISE 耗时约 16.6ms → 14.7ms。
  `include/sm/ImgProc.h` 的 `parallelFor` 改为 thread_local 可复用线程池
  （`ParallelPool`，epoch 版本 barrier + `std::function` 按值复制，每个调用线程
  独立池以兼容"不同句柄可并发"约定），消除一帧十余次、每次 8 线程的创建/销毁。
  全量 bench：PRECISE 15.6ms → 9.4ms、FAST 13.4ms → 8.2ms，结果逐位一致。
  试过但回退：`scoreBilinear` 的 AVX2 gather 版（8 点/批，标量顺序累加保证逐位
  一致）——结果一致但耗时无改善甚至略慢（模型点随机分布使 gather 延迟主导，
  且亚像素阶段仅占全帧约 10%），勿重复此方向。

## 五、本机（开发机 A）示例路径（仅作格式参考，非通用值）

```
OpenCV_DIR        = E:/ToolChain/opencv4_13/build   (OpenCV 4.13.0；版本随本机 configure.local.bat 而定，勿据此判断版本)
EIGEN3_ROOT       = E:/ToolChain/eigen-3.4.0        (Eigen 3.4.0, header-only)
PYTHON_EXECUTABLE = E:/python311/python.exe         (Python 3.11 + numpy + pybind11)
```

> OpenCV 版本**不要**写死判断：它取决于你本机 `configure.local.bat` 里的 `OpenCV_DIR`。
> 上面 4.13.0 是当前开发机的取值；换机器/换版本以你自己的 `configure.local.bat` 为准。
> 编出的 DLL 链接哪个 `opencv_world4XXX.dll` 由它决定，必须与消费端运行时一致
> （见 `docs/agents/consumer.md`）。

> 早期会话里临时放在 `E:/ToolChain/configure_sbm.bat`、`build_sbm.bat` 的脚本已被
> 本仓库的 `scripts/configure.bat`、`scripts/build.bat` 取代，请改用后者。

## 六、冒烟检查（smoke test，仓库的轻量 guardrail）

`scripts/smoke.bat` 把「配置 → 构建 → 运行 demo → 断言通过」串成**一个可执行检查**，
是仓库目前唯一的自动化兜底（无 CI、无 pre-commit）：

```bat
scripts\smoke.bat
```

- 它依次调用 `configure.bat`、`build.bat`（均为增量，已配置/已构建时很快），
  再以 `--no-view` 非交互方式运行 `shape_based_matching_test --case case1`。
- 断言三条：程序退出码为 0，且输出含完成标记 `test end`；
  `check_result.bat`（bench_json 驱动的**语义级回归**）——① 默认链路与快速模式
  （`SBM_SKIP_FINE_LEVEL=1 + SBM_ICP_SCENE_ROI=1`）精修位姿一致（≤2px/≤0.5°，
  case3 与 case1 各查一对），② 场景平移（`--shift 64 48`）后精修位置同步平移
  （≤8px），后者是 ICP 场景缓存 staleness 的回归（旧的"数据指针相同=内容相同"
  判据缺陷会被它机械捕获），③ python 绑定冒烟（.pyd 导入 + 加载模板 + 一次匹配）；
  `check_gradients.bat`（**梯度级逐位回归**：default vs fast 的 dx_/dy_ 必须全图
  0 差异——捕获位姿断言看不到的 fusion 链偏差；边界环差异的语义见
  `docs/agents/fusion-internals.md`，需接受时给脚本传 `--allow-ring`）；
  `check_ellipse.bat`（**椭圆双路回归**：standard 路线程数自洽、AAMED 串行/tile
  确定性、golden 签名逐位比对——AAMED 对舍入混沌，见
  `docs/ellipse_compare_report.md` 第 9 节；换 OpenCV 版本属预期漂移，确认有意后
  `check_ellipse.bat --update` 重生成并随代码提交）；
  最后是可选的 ABI 契约检查 `check_abi.bat`。
- 任一项不满足即打印 `[FAIL]` 并退出非 0，同时把程序输出 dump 出来便于排查
  （check_result 的日志在 `%TEMP%\sbm_check_result\`）。
- 未来要上 CI，直接加一个 job 调这一个文件即可，无需另写逻辑。

> 注：它覆盖的是「demo 能编译并跑通自洽测试」这一基本回归；不覆盖 ICP 开关、
> 训练参数等其它路径（见上面「本地偏离」与 `apps/matching/test.cpp` 的命令行参数）。

## 七、性能剖析与调优开关

匹配耗时几乎全部在 `Detector::match` 内部的"响应图构建"上（fusion 流水线，逐像素
算梯度方向直方图 + 量化 + 线性化），模板相似度计算只占很小一部分。**改动 fusion
节点 / ProcessManager / 链组装，或需要论证数值逐位一致时，先读
`docs/agents/fusion-internals.md`（tile 语义、缓冲布局、边界环虚拟值、等价性论证依据）**。
定位耗时时按下面的顺序开开关：

```bat
REM 1) 分层看：每层金字塔的响应图构建 vs 模板匹配的耗时
cmake -S . -B build -DSBM_DEBUG_MATCH_TIME=ON
REM 2) 再往下钻：fusion 每个算子、每个线程的耗时（输出噪声较大）
cmake -S . -B build -DSBM_FUSION_PROFILE=ON
REM 3) 椭圆检测路（standard）的分阶段计时（LSD/拟合/候选扫描），
REM    会强制单线程，测完务必重配回 OFF，见 docs/ellipse_compare_report.md 第 8 节
cmake -S . -B build -DELLIPSE_BENCH_PROFILE=ON
```

匹配内部的观测 / 行为开关（环境变量，详见 `docs/OPTIMIZATION_REPORT.md`）：

| 变量 | 作用 |
|---|---|
| `SBM_SKIP_FINE_LEVEL=1` | 快速模式：最粗层粗搜出候选后直接返回（score=粗层得分，系统性略高），位姿由 ICP 兜底；case3 实测 24ms → 15ms |
| `SBM_AAMED_TILED_TRACE=1` | AAMED 轮廓追踪 tile 并行（opt-in，默认关）：非位等价但确定性、F1/IoU 与串行逐项相同；并行区加速 ~4.7× 被跨纹重复追踪吃掉，本机净收益≈0，多核机器可试；`SBM_AAMED_TILED_R` 覆盖条纹数。详见 `docs/ellipse_compare_report.md` 9.5 节 |
| `SBM_ICP_SCENE_ROI=1` | ICP 场景点云按匹配邻域并集构建（结果不变）；配合 facet 并行化，场景构建 21ms → 6ms |
| `SBM_FAST_DXY_ROI=1` | （opt-in，默认关）快速模式下 L0 的 Sobel/dxy 只按候选邻域 tile 补算。边界环 1px 的梯度语义与旧路径不同（环内逐位一致），且隐含场景 ROI 语义；含跨帧覆盖率门控（约 40% tile 为盈亏点），case1 实测 -6.6%，详见报告六轮章节 |
| `SBM_ROI_VERBOSE=1` | 打印每层 tile 覆盖率、粗层候选数与场景点云构建耗时 |

两个开关默认都是 `OFF`。关掉时既不打印，也不再为每次节点 update 取时间戳。

测量本身要注意几点：

- **用 `--repeat N` 取最小值。** 笔记本 CPU 有频率/温度波动，单次计时能差出 50%：
  ```bat
  shape_based_matching_test.exe --case case3 --data test/ --no-view --repeat 15
  ```
  输出里的 `match time: X ms (min of 15)` 才是可比的数。
- **`SBM_FUSION_THREADS` 控制 fusion 的并行线程数**，默认取"逻辑核数 / 2"（即物理核数）。
  想要更多并行（例如确认 SMT 是否有收益）可以临时覆盖：
  ```bat
  set SBM_FUSION_THREADS=8
  ```
  这个值原来写死是 4，在 6 核以上的机器上会浪费算力。
- **`SBM_FUSION_PROFILE=ON` 的探针本身有可观测开销**（每次节点 update 取时间戳），
  开着它测出的所有数字都系统性偏高。定位完热点后务必关掉再采终值，
  且跨轮对比必须同探针状态。

## 八、本仓库已做过的性能优化（避免重复劳动 / 回退）

在 `case3`（1766x883 场景图 + 69 个角度模板）上，下列改动把 `match()` 从约 33ms
降到约 21ms（同一台机、`--repeat 15` 取最小值）：

1. **`Hist3x3Node` 改为 SWAR 实现**：原来的 `votes_of_ori[8]` 动态下标只能落栈，
   每像素 9 次读改写 + 扫 8 项；改成 8 个 4bit 计数器塞进一个 32 位字 + 查表累加，
   单线程耗时 6.4ms → 1.4ms。该算子已用随机数据与原实现做过逐位等价性验证。
2. **`copyToWith0Bound` 改为逐行 memcpy/memset**：原来逐像素判越界，而 level 0 的
   输入常是 3 通道 BGR，这一步占了 Level-0 近 1/4 的时间。
3. **fusion 线程数 4 → 物理核数**（见上）。流水线是纯 tile 并行，基本线性换算力。
4. **fusion 的耗时打印改为编译期开关**：原来每次 `process()` 都无条件构造
   stringstream + 打印，且每次节点 update 都取时间戳。

5. **细层响应图按候选区域裁剪**：level 0（全分辨率）的响应图只服务于"在 level 1 候选点
   附近做 16x16 局部精化"，原先无论有没有候选都算整幅图。现在把 fusion 链拆成
   "全图前缀（灰度→两次高斯→两个 Sobel，顺带产出下一层输入图和 ICP 用的 dx_/dy_）"
   与"按需后缀（量化→投票→spread→响应图→linearize）"，先用最粗层粗搜出全部候选，
   再按候选覆盖的 tile 补算细层后缀。数值与原来整条链连续跑一致。

   注意实现的是 **tile 级选择**而不是单一外接矩形：多个目标分散在图上时，并集外接矩形
   会退化成整幅图，而按 tile 标记只算真正命中的块。最粗层仍全图粗搜，且保持单条完整链，
   避免为它多启动一次流水线。

   调优 / 观测开关：

   - `SBM_ROI_RESPONSE_MAP=0`：关掉裁剪，退回每层全图算，用于 A/B 对比。
   - `SBM_ROI_VERBOSE=1`：打印每层实际参与计算的 tile 数 / 总数与候选矩形数。
   - `Detector::enable_roi_response_map`：C++ 侧的等效开关。

   候选覆盖 >=85% 的 tile 时会自动退回全图，避免白付裁剪的调度开销。实测（`--repeat 15`
   取最小值）case3 的 `match()` 从 27.7ms 降到 23.6ms（约 -15%），case1 从 8.5ms 降到
   8.0ms；开关前后的匹配结果逐项一致（ICP 角度仅有 1e-8 量级差异）。

6. **（三轮）角度步距 1°→3°**（`bench/bench.json`）：case3 的 361→121 个模板，粗搜/训练
   同步缩减，检测结果与 1° 版逐位一致（ICP 把角度精修到亚像素）。
7. **（三轮）ICP 场景点云三项**：① `init_Scene_kdtree_cpu` 的亚像素 facet 循环
   OpenMP 并行化（逐点独立，点云逐位一致）；② `SBM_ICP_SCENE_ROI=1` 按匹配邻域并集
   构建（`cuda_icp` 加 offset 参数，见第四节）；③ 场景缓存判据从"数据指针相同"改为
   **内容比对**——缓冲池复用后每帧指针不变，旧判据在视频流下会让 ICP 一直用第一帧的
   边缘点云（真实缺陷）。全图场景构建 21ms → ROI 内约 6ms，静态重匹配走比对快路径。
8. **（三轮）快速模式 `SBM_SKIP_FINE_LEVEL=1`**：最粗层粗搜出候选后直接返回（返回前做
   每级 ×2+1 的层级映射），跳过全部细层响应图与 march-up，位姿由 ICP 兜底。score 语义
   变为粗层得分（系统性略高于细层），opt-in 不改默认。case3 24ms → 15ms，case1 20ms → 8ms，
   精修位姿与默认链路逐位一致。详见 `docs/OPTIMIZATION_REPORT.md` 三轮章节。
9. **（四轮）`respLinearizeTxT` 节点查表化**：profiler 实测它是全流水线最热节点
   （4 线程各 2.1~2.4ms）。8 个方向的响应值只由 spread 字节决定，构造期展开 256x8 LUT，
   内循环 24 次掩码+三目 → 1 次查表 + 8 个 store，节点耗时减半，数值逐位一致。
   同轮还删掉了 dx_/dy_ 每帧的 `setTo(0)`（Sobel 节点按 tile 全覆写，置零是死功）。
   case3 默认 21~26ms → **13.4ms**，fast+ROI → **~10ms**，case1 fast+ROI → **4.8ms**。
10. **（五轮）三处小改动**（详见 `docs/OPTIMIZATION_REPORT.md` 五轮章节）：①
   `matcher_core` 只对非连续输入 clone（原来每帧无条件深拷整幅图，case3 4.7MB）；②
   ICP 场景缓存"是否需重建"判定（memcmp 内容比对）每帧只做一次——原来 N 个结果
   逐个 refine 就重复 N 次；③ `Spreadnx1Node` 每行 vector 改栈数组。case3 默认
   12.5 → **~10.7ms**，fast+ROI 8.4 → **6.4ms**，结果逐位一致，smoke 全绿。
11. **（六轮）B-1 快速模式 Sobel/dxy ROI 补算**（opt-in `SBM_FAST_DXY_ROI=1`，默认关，
    详见报告六轮章节）：前缀只算到 Gauss，候选确定后按候选并集 tile 补跑两个
    Sobel 节点，`icp_dxy_covered_` 夹持场景 ROI。处理区边界 1px 环的梯度语义与
    旧路径不同（环内逐位一致），故 opt-in；跨帧覆盖率门控（盈亏点 ~40% tile）
    使大覆盖场景自动回退旧路径（门控收敛后逐位一致）。case1 fast -6.6%，
    case3 无收益无回退。

试过但**没有收益**、别再重复的方向（都实测过）：

- 把 `response1x1` 与 `linearizeTxT` 合并成一个算子：那 8 张中间响应图本来就在
  tile 缓冲里、是缓存命中的，合并反而多了一次查表，实测略慢。
- 改 `tileRows/tileCols`（32x256 → 64x256 / 64x512 / 96x384 / 128x256）：
  差异在噪声范围内，结论是 halo 重复计算不是瓶颈。
- 重排 `linearizeTxT` 的循环（按行相位一次读完，输入流量降到 1/T）：读写总量不变，
  瓶颈在 1 字节散写造成的 cache line RFO，实测无改善。
- **`pyramid=[8]` 单层模式**（"删掉细层"式跳 L0）：整条链和粗搜全部上移到全分辨率，
  反而比双层慢。"跳细层"必须走 `SBM_SKIP_FINE_LEVEL` 的"粗层直出"实现。
- 把 L0 细层响应图改成"按需 16×16 窗口直算"：march-up 的窗口围绕每个特征位置读，
  所有特征的并集就是模板包围盒——模板铺满图幅时（case3 的 1035×809）所需像素就是全图，
  省不掉。
