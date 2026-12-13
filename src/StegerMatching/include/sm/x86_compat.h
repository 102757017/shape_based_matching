// ============================================================================
// x86_compat.h —— SIMD 内核的跨编译器兼容层
//
// 上游源码用 GCC/Clang 专有语法启用 AVX2 内核：
//   __x86_64__/__i386__ 检测、__attribute__((target(...))) 函数级 ISA、
//   __builtin_cpu_init/supports 运行时检测。
// MSVC 不定义这些宏/内建，导致整个 AVX2 分支被 #if 剔除、退回标量实现
// （模板匹配速度显著下降）。本头统一提供：
//   - SM_X86 / IP_X86                  : x86 目标检测（GCC/Clang + MSVC）
//   - SM_TARGET_SSE3 / SM_TARGET_AVX2  : 函数级 ISA 属性
//   - sm::detail::cpuHasAVX2FMA()      : 运行时 CPU 检测
// ============================================================================
#pragma once

// 浮点收缩控制: GCC/Clang 默认 fp-contract=fast, 会把显式 mul+add intrinsics
// 融合成 FMA, 与无 FMA 的基线路径末位差 1ulp; 需要逐位一致的内核用它关闭收缩。
// MSVC 在 /fp:fast 下也会收缩, 但改用源码级 #pragma fp_contract(off) 统一关闭
// (见 ImgProc.cpp 顶部), 故该宏在 MSVC 上为空。
#if defined(_MSC_VER)
#  define SM_NO_FP_CONTRACT
#else
#  define SM_NO_FP_CONTRACT __attribute__((optimize("-ffp-contract=off")))
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#  ifndef SM_X86
#    define SM_X86 1
#  endif
#  ifndef IP_X86
#    define IP_X86 1
#  endif
// MSVC 没有函数级 target 属性；ISA 由编译开关 /arch:AVX2 全局启用。
#  define SM_TARGET_SSE3
#  define SM_TARGET_AVX2
#  include <intrin.h>
namespace sm {
namespace detail {
inline bool cpuHasAVX2FMA() {
    int r[4] = {0, 0, 0, 0};
    __cpuid(r, 0);
    if (r[0] < 7) return false;                 // 不支持 leaf 7
    __cpuidex(r, 1, 0);
    if (!(r[2] & (1 << 27))) return false;       // OSXSAVE
    if (!(r[2] & (1 << 28))) return false;       // AVX
    __cpuidex(r, 7, 0);
    if (!(r[1] & (1 << 5))) return false;        // AVX2
    if (!(r[1] & (1 << 12))) return false;       // FMA
    return (_xgetbv(0) & 0x6u) == 0x6u;          // OS 已保存 XMM/YMM 状态
}
}  // namespace detail
}  // namespace sm

#elif defined(__x86_64__) || defined(__i386__)
#  ifndef SM_X86
#    define SM_X86 1
#  endif
#  ifndef IP_X86
#    define IP_X86 1
#  endif
#  define SM_TARGET_SSE3 __attribute__((target("sse3")))
#  define SM_TARGET_AVX2 __attribute__((target("avx2,fma")))
namespace sm {
namespace detail {
inline bool cpuHasAVX2FMA() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
}  // namespace detail
}  // namespace sm

#else
#  define SM_TARGET_SSE3
#  define SM_TARGET_AVX2
#endif
