cmake_minimum_required(VERSION 3.10)
project(StegerMatching CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# 可选: stb_image 支持 JPG/PNG 输入 (将 stb_image.h 放入 third_party/ 即自动启用)
# SM_NATIVE: -march=native (本地部署建议开; 分发 .so 时保持 OFF, SIMD 内核自带运行时检测)
option(SM_NATIVE "Enable -march=native optimization" OFF)

# MSVC 按配置优化 (PGO) 三态:
#   OFF   - 不启用 (默认)
#   TRAIN - 插桩构建, 运行 bench 产生 .pgc 训练数据
#   USE   - 用 .pgc 数据做优化构建 (视觉算法分支预测收益明显)
# 完整流程见 scripts\train_pgo_steger_matching.bat
set(SM_PGO "OFF" CACHE STRING "MSVC PGO mode: OFF / TRAIN / USE")
set_property(CACHE SM_PGO PROPERTY STRINGS "OFF" "TRAIN" "USE")
message(STATUS "PGO mode: ${SM_PGO}")

find_package(Threads REQUIRED)

# 作为主工程子目录时产物统一放到 build/bin 与 build/lib, 便于 bench 脚本和
# Python ctypes 门面按固定路径查找; 独立构建时与原来的 build 根目录等价。
set(SM_RUNTIME_OUTPUT "${CMAKE_BINARY_DIR}/bin")
set(SM_ARCHIVE_OUTPUT "${CMAKE_BINARY_DIR}/lib")

# ---------------- 核心库 (静态) ----------------
set(SM_LIB_SOURCES
    src/ImgProc.cpp
    src/ImageIO.cpp
    src/Draw.cpp
    src/ShapeMatcher.cpp
    src/Icp.cpp
    src/MultiMatcher.cpp
    src/ShapeMatchC.cpp
    src/SbmCompat.cpp
)
add_library(steger_match STATIC ${SM_LIB_SOURCES})
target_include_directories(steger_match PUBLIC include PRIVATE third_party)
# 静态链接时 sbm_* 不能按 dllimport 声明, 否则 MSVC 拒绝给出函数定义。
target_compile_definitions(steger_match PUBLIC SBM_STATIC)
set_target_properties(steger_match PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${SM_ARCHIVE_OUTPUT}")

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb_image.h")
    target_compile_definitions(steger_match PRIVATE SM_HAVE_STB)
    message(STATUS "stb_image found: JPG/PNG input enabled")
else()
    message(STATUS "stb_image NOT found: BMP-only input (use tools/prep_images.py to convert)")
endif()

target_link_libraries(steger_match PUBLIC Threads::Threads)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(steger_match PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
    if(SM_NATIVE)
        target_compile_options(steger_match PRIVATE -march=native)
    endif()
elseif(MSVC)
    # MSVC 全套优化，对齐 GCC 分支的 -O3 -march=native 并额外启用 LTCG。
    # /O2          最大速度；/Ot 显式声明速度优先；/Ob2 激进内联（/O2 已含，写出便于核对）
    # /GL          全程序优化，链接期 /LTCG 落地，跨 TU 内联
    # /fp:fast     快速浮点；内核本身用 rsqrt+牛顿迭代，末位精度不敏感
    # /arch:AVX2   AVX2/FMA 指令，与根 CMake 的 SBM_SIMD_LEVEL=AVX2 一致
    # /openmp      启用 OpenMP 编译开关
    # /Gy /Gw      函数级链接 + 全局数据合并，配合 /OPT:REF /OPT:ICF
    # /Zc:inline   丢弃未引用 COMDAT，改善 I-cache / 链接体积
    # /MP          多进程编译（仅加速构建）
    # PGO 的插桩/优化在链接期完成（见下方 bench 目标），静态库只需 /GL 保留中间表示。
    target_compile_options(steger_match PRIVATE /O2 /Ot /Ob2 /GL /fp:fast /arch:AVX2 /openmp /Gy /Gw /Zc:inline /MP)
    set_target_properties(steger_match PROPERTIES LINK_FLAGS_RELEASE "/LTCG")
endif()

# ---------------- 共享库 (C ABI 分发用) ----------------
add_library(steger_match_shared SHARED ${SM_LIB_SOURCES})
target_include_directories(steger_match_shared PUBLIC include PRIVATE third_party)
# SBM_BUILD 让 sbm_* 在 Windows 上走 dllexport; smc_* 头文件没有导出宏,
# 用 WINDOWS_EXPORT_ALL_SYMBOLS 补齐导出, 不影响静态库。
target_compile_definitions(steger_match_shared PRIVATE SM_HAVE_STB SBM_BUILD)
set_target_properties(steger_match_shared PROPERTIES
    OUTPUT_NAME steger_match
    RUNTIME_OUTPUT_DIRECTORY "${SM_RUNTIME_OUTPUT}"
    LIBRARY_OUTPUT_DIRECTORY "${SM_RUNTIME_OUTPUT}"
    WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_link_libraries(steger_match_shared PUBLIC Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(steger_match_shared PRIVATE -O3)
    if(SM_NATIVE)
        target_compile_options(steger_match_shared PRIVATE -march=native)
    endif()
elseif(MSVC)
    # WINDOWS_EXPORT_ALL_SYMBOLS 需要扫描 COFF 对象生成 .def, /GL 会让扫描失败,
    # 因此仅对共享库关闭全程序优化; 其余 MSVC 优化全部启用。
    target_compile_options(steger_match_shared PRIVATE /O2 /GL- /fp:fast /arch:AVX2 /openmp /Gy /Gw /Zc:inline /MP)
    set_target_properties(steger_match_shared PROPERTIES
        LINK_FLAGS_RELEASE "/OPT:REF /OPT:ICF /INCREMENTAL:NO")
endif()

# ---------------- 基准测试 CLI ----------------
add_executable(steger_match_bench src/main.cpp)
target_include_directories(steger_match_bench PRIVATE include third_party)
target_compile_definitions(steger_match_bench PRIVATE SM_HAVE_STB)
# 原上游工程漏了链接 steger_match, 这里补上, 否则 bench 无法解析算法符号。
target_link_libraries(steger_match_bench PRIVATE steger_match Threads::Threads)
set_target_properties(steger_match_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SM_RUNTIME_OUTPUT}")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(steger_match_bench PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
    if(SM_NATIVE)
        target_compile_options(steger_match_bench PRIVATE -march=native)
    endif()
elseif(MSVC)
    target_compile_options(steger_match_bench PRIVATE /O2 /Ot /Ob2 /fp:fast /arch:AVX2 /openmp /Gy /Gw /Zc:inline /MP)
    # PGO: TRAIN 用 /LTCG:PGINSTRUMENT 生成插桩程序, 运行后产出 .pgc;
    #      USE   用 /LTCG:PGOPTIMIZE 读取 .pgc 做分支/内联优化。
    # 两阶段必须用同一 PGD 路径, 否则 USE 找不到训练数据。
    set(SM_PGD "${CMAKE_BINARY_DIR}/lib/steger_match_bench.pgd")
    if(SM_PGO STREQUAL "TRAIN")
        set(SM_BENCH_LTCG "/LTCG:PGINSTRUMENT /PGD:${SM_PGD}")
    elseif(SM_PGO STREQUAL "USE")
        set(SM_BENCH_LTCG "/LTCG:PGOPTIMIZE /PGD:${SM_PGD}")
    else()
        set(SM_BENCH_LTCG "/LTCG")
    endif()
    set_target_properties(steger_match_bench PROPERTIES
        LINK_FLAGS_RELEASE "${SM_BENCH_LTCG} /OPT:REF /OPT:ICF /INCREMENTAL:NO")
endif()

# ---------------- C ABI 示例 (纯 C 编译, 验证接口可用性) ----------------
add_executable(sm_c_demo examples/c_demo/main.c)
target_include_directories(sm_c_demo PRIVATE include)
target_link_libraries(sm_c_demo PRIVATE steger_match)
if(NOT MSVC)
    target_link_libraries(sm_c_demo PRIVATE m)
endif()
set_target_properties(sm_c_demo PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SM_RUNTIME_OUTPUT}")
