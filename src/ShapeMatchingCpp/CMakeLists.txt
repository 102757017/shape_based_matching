cmake_minimum_required(VERSION 3.10)
project(ShapeMatchingCpp CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# 可选: stb_image 支持 JPG/PNG 输入 (将 stb_image.h 放入 third_party/ 即自动启用)
# SM_NATIVE: -march=native (本地部署建议开; 分发 .so 时保持 OFF, SIMD 内核自带运行时检测)
option(SM_NATIVE "Enable -march=native optimization" OFF)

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
add_library(shape_match STATIC ${SM_LIB_SOURCES})
target_include_directories(shape_match PUBLIC include PRIVATE third_party)
# 静态链接时 sbm_* 不能按 dllimport 声明, 否则 MSVC 拒绝给出函数定义。
target_compile_definitions(shape_match PUBLIC SBM_STATIC)
set_target_properties(shape_match PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${SM_ARCHIVE_OUTPUT}")

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb_image.h")
    target_compile_definitions(shape_match PRIVATE SM_HAVE_STB)
    message(STATUS "stb_image found: JPG/PNG input enabled")
else()
    message(STATUS "stb_image NOT found: BMP-only input (use tools/prep_images.py to convert)")
endif()

target_link_libraries(shape_match PUBLIC Threads::Threads)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(shape_match PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
    if(SM_NATIVE)
        target_compile_options(shape_match PRIVATE -march=native)
    endif()
elseif(MSVC)
    target_compile_options(shape_match PRIVATE /O2)
endif()

# ---------------- 共享库 (C ABI 分发用) ----------------
add_library(shape_match_shared SHARED ${SM_LIB_SOURCES})
target_include_directories(shape_match_shared PUBLIC include PRIVATE third_party)
# SBM_BUILD 让 sbm_* 在 Windows 上走 dllexport; smc_* 头文件没有导出宏,
# 用 WINDOWS_EXPORT_ALL_SYMBOLS 补齐导出, 不影响静态库。
target_compile_definitions(shape_match_shared PRIVATE SM_HAVE_STB SBM_BUILD)
set_target_properties(shape_match_shared PROPERTIES
    OUTPUT_NAME shape_match
    RUNTIME_OUTPUT_DIRECTORY "${SM_RUNTIME_OUTPUT}"
    LIBRARY_OUTPUT_DIRECTORY "${SM_RUNTIME_OUTPUT}"
    WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_link_libraries(shape_match_shared PUBLIC Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(shape_match_shared PRIVATE -O3)
    if(SM_NATIVE)
        target_compile_options(shape_match_shared PRIVATE -march=native)
    endif()
elseif(MSVC)
    # WINDOWS_EXPORT_ALL_SYMBOLS 需要扫描 COFF 对象生成 .def, /GL 会让扫描失败,
    # 因此仅对共享库关闭全程序优化; 静态库与 bench 仍保留 /GL。
    target_compile_options(shape_match_shared PRIVATE /O2 /GL-)
endif()

# ---------------- 基准测试 CLI ----------------
add_executable(shape_match_bench src/main.cpp)
target_include_directories(shape_match_bench PRIVATE include third_party)
target_compile_definitions(shape_match_bench PRIVATE SM_HAVE_STB)
# 原上游工程漏了链接 shape_match, 这里补上, 否则 bench 无法解析算法符号。
target_link_libraries(shape_match_bench PRIVATE shape_match Threads::Threads)
set_target_properties(shape_match_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SM_RUNTIME_OUTPUT}")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(shape_match_bench PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
    if(SM_NATIVE)
        target_compile_options(shape_match_bench PRIVATE -march=native)
    endif()
elseif(MSVC)
    target_compile_options(shape_match_bench PRIVATE /O2)
endif()

# ---------------- C ABI 示例 (纯 C 编译, 验证接口可用性) ----------------
add_executable(sm_c_demo examples/c_demo/main.c)
target_include_directories(sm_c_demo PRIVATE include)
target_link_libraries(sm_c_demo PRIVATE shape_match)
if(NOT MSVC)
    target_link_libraries(sm_c_demo PRIVATE m)
endif()
set_target_properties(sm_c_demo PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SM_RUNTIME_OUTPUT}")
