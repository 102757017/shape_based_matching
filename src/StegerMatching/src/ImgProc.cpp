// ============================================================================
// ImgProc.cpp - 手写图像处理原语实现
// ============================================================================
// MSVC 的 <cmath> 默认不定义 M_PI; 必须在包含任何 CRT 头之前打开该宏。
#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif
#include "sm/ImgProc.h"
#include "sm/x86_compat.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <thread>

#if defined(_MSC_VER)
// MSVC /fp:fast 默认开启浮点收缩; 关闭以匹配 GCC 内核的 -ffp-contract=off,
// 保证 AVX2 mul+add 内核与无 FMA 基线路径逐位一致。显式 _mm256_fmadd_* 不受影响。
#pragma fp_contract(off)
#endif

namespace sm {

// ---------------- AVX2 内核前置声明 (定义在下方 IP_X86 区块) ----------------
#if defined(IP_X86)
static bool ipHasAVX2();
SM_TARGET_AVX2
static void gauss5H(const float* __restrict row, float* __restrict trow, int w, const float* k5);
// 水平 5-tap 逐位一致版前置声明 (gaussBlur 用; gauss5H 保留 fmadd 版供金字塔用)
SM_TARGET_AVX2 SM_NO_FP_CONTRACT
static void gauss5HExact(const float* __restrict row, float* __restrict trow, int w, const float* k5);
// 垂直 5-tap: rows5[0..4] = clamp(y-2..y+2) 的行指针, 跨 x 向量化 (每 8 列一批)
SM_TARGET_AVX2 SM_NO_FP_CONTRACT
static void gauss5V(const float* const* __restrict rows5, float* __restrict drow, int w, const float* k5);
// 原始 Sobel/4 (不归一化): 运算顺序与标量版左结合顺序逐位一致
SM_TARGET_AVX2 SM_NO_FP_CONTRACT
static void sobel3x3RowAVX2(const float* __restrict r0, const float* __restrict r1,
                            const float* __restrict r2, float* __restrict dxr,
                            float* __restrict dyr, int w);
// Sobel+归一化的幅值直方图专用内核 (自动阈值推导): 与 sobelNormMagRowAVX2
// 同一 gx/gy/mag2/sqrt 算术链与分箱, 但不写 dx/dy/mag 数组 —— L0 幅值直方图
// 趟省掉全部场写入 (见 magHistogramL0)
SM_TARGET_AVX2
static void sobelMagHistRowAVX2(const float* __restrict r0, const float* __restrict r1,
                                const float* __restrict r2, int w, uint32_t* __restrict hist);
#endif

// ---------------- 基本转换 ----------------
// 行级并行调度: 大图按硬件线程数分块, 小图 (h<64) 串行 (同步开销大于收益)。
// 各行独立 => 结果与串行逐位一致。
static inline int rowThreadCount(int h) {
    return (h >= 64) ? std::max(1, (int)std::thread::hardware_concurrency()) : 1;
}
Image32f toFloat(const Image8& im) {
    Image32f out(im.w, im.h);
    toFloatInto(im, out);
    return out;
}
void toFloatInto(const Image8& im, Image32f& out) {
    out.w = im.w; out.h = im.h;
    out.data.resize(im.data.size());
    // 搜索/建模路径每次调用热点 (金字塔建塔/搜索阈值推导), 大图行块并行
    const int h = im.h, w = im.w;
    const int nth = rowThreadCount(h);
    parallelFor(nth, nth, [&](int tid, int) {
        const int chunk = (h + nth - 1) / nth;
        const int y0 = std::min(h, tid * chunk), y1 = std::min(h, y0 + chunk);
        for (int y = y0; y < y1; ++y) {
            const uint8_t* s = &im.data[(size_t)y * w];
            float* d = &out.data[(size_t)y * w];
            for (int x = 0; x < w; ++x) d[x] = (float)s[x];
        }
    });
}

Image8 toGray8(const Image32f& im) {
    Image8 out(im.w, im.h);
    for (size_t i = 0; i < im.data.size(); ++i) {
        float v = im.data[i];
        v = v < 0.f ? 0.f : (v > 255.f ? 255.f : v);
        out.data[i] = (uint8_t)(v + 0.5f);
    }
    return out;
}

// ---------------- 滤波 ----------------
void gaussBlur(const Image32f& src, Image32f& dst, float sigma) {
    const int w = src.w, h = src.h;
    // sigma=1 时使用 5-tap 二项式核 [1,4,6,4,1]/16 (方差=4×0.25=1, 精确 σ=1,
    // 与金字塔平滑一致且更快); 其它 sigma 用高斯核
    std::vector<float> k;
    int r = 0;
    if (std::fabs(sigma - 1.0f) < 1e-3f) {
        static const float b5[5] = {1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
        k.assign(b5, b5 + 5);
        r = 2;
    } else {
        r = std::max(1, (int)std::ceil(3.0f * sigma));
        k.resize(2 * r + 1);
        double s2 = 2.0 * sigma * sigma, sum = 0;
        for (int i = -r; i <= r; ++i) {
            double v = std::exp(-(double)(i * i) / s2);
            k[i + r] = (float)v; sum += v;
        }
        for (auto& v : k) v = (float)(v / sum);
    }

    dst.w = w; dst.h = h;
    // 垂直遍历无条件写满 dst 每个像素 => resize 免 assign 的全图 memset;
    // 调用方传跨帧复用缓冲时 (同尺寸) 不会重新分配/缺页。
    // 注意: 禁止 src 与 dst 传同一缓冲 (代码库内无此用法)。
    dst.data.resize((size_t)w * h);
#if defined(IP_X86)
    // σ=1 (5-tap) 是搜索/建模路径的每次调用热点: 水平用逐位一致版 gauss5HExact,
    // 垂直用跨 x 向量化的 gauss5V (行钳制不破坏向量化, 只影响取哪一行)。
    // 运算顺序与标量版一致 (i 升序 mul+add), 逐位一致; SM_NO_AVX2 可强制回退标量。
    static const bool kAVX2Env = std::getenv("SM_NO_AVX2") == nullptr;
    const bool useAVX2 = (r == 2) && kAVX2Env && ipHasAVX2();
#else
    const bool useAVX2 = false;
#endif
    // 水平方向 (各行独立, 行块并行)
    // 中间缓冲按线程复用 (同尺寸连续调用避免每帧堆分配/缺页, 同 gradientField 先例)
#if defined(IP_X86)
    static thread_local Image32f tmpReuse;
    if (tmpReuse.w != w || tmpReuse.h != h) tmpReuse = Image32f(w, h);
    Image32f& tmp = tmpReuse;
#else
    Image32f tmp(w, h);
#endif
    const int nth = rowThreadCount(h);
    parallelFor(nth, nth, [&](int tid, int) {
        const int chunk = (h + nth - 1) / nth;
        const int y0 = std::min(h, tid * chunk), y1 = std::min(h, y0 + chunk);
        for (int y = y0; y < y1; ++y) {
            const float* row = &src.data[(size_t)y * w];
            float* trow = &tmp.data[(size_t)y * w];
#if defined(IP_X86)
            if (useAVX2) { gauss5HExact(row, trow, w, k.data()); continue; }
#endif
            for (int x = 0; x < w; ++x) {
                float acc = 0.f;
                for (int i = -r; i <= r; ++i) {
                    int xx = std::min(w - 1, std::max(0, x + i));
                    acc += k[i + r] * row[xx];
                }
                trow[x] = acc;
            }
        }
    });
    // 垂直方向 (各行独立, 行块并行)
    parallelFor(nth, nth, [&](int tid, int) {
        const int chunk = (h + nth - 1) / nth;
        const int y0 = std::min(h, tid * chunk), y1 = std::min(h, y0 + chunk);
        for (int y = y0; y < y1; ++y) {
            float* drow = &dst.data[(size_t)y * w];
#if defined(IP_X86)
            if (useAVX2) {
                const float* rows5[5] = {
                    &tmp.data[(size_t)std::max(0, y - 2) * w],
                    &tmp.data[(size_t)std::max(0, y - 1) * w],
                    &tmp.data[(size_t)y * w],
                    &tmp.data[(size_t)std::min(h - 1, y + 1) * w],
                    &tmp.data[(size_t)std::min(h - 1, y + 2) * w],
                };
                gauss5V(rows5, drow, w, k.data());
                continue;
            }
#endif
            for (int x = 0; x < w; ++x) {
                float acc = 0.f;
                for (int i = -r; i <= r; ++i) {
                    int yy = std::min(h - 1, std::max(0, y + i));
                    acc += k[i + r] * tmp.data[(size_t)yy * w + x];
                }
                drow[x] = acc;
            }
        }
    });
}

void pyramidDown(const Image32f& src, Image32f& dst) {
    const int w = src.w, h = src.h;
    // 5-tap 二项式核 [1,4,6,4,1]/16 (与 OpenCV pyrDown 一致)
    static const float k5[5] = {1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
    const int w2 = (w + 1) / 2, h2 = (h + 1) / 2;
    dst.w = w2; dst.h = h2;
    dst.data.resize((size_t)w2 * h2);
    // 原实现先对整图每行做水平 5-tap 写入临时缓冲、再隔行隔列抽样,
    // 75% 的平滑结果被丢弃。这里直接只算抽样命中的 (sy=2y, sx=2x) 像素,
    // 内层次序 i=-2..2 不变 => 命中像素逐位一致, 省 4 倍卷积 + 整个 tmp 缓冲。
    // 各行独立 => 按行块并行; 小图(顶层 h2 仅数十行)线程创建开销大于收益, 退回串行。
    const int nth = (h2 >= 64) ? std::min(h2, std::max(1, (int)std::thread::hardware_concurrency())) : 1;
    parallelFor(nth, nth, [&](int tid, int) {
        const int chunk = (h2 + nth - 1) / nth;
        const int y0 = std::min(h2, tid * chunk), y1 = std::min(h2, y0 + chunk);
        for (int y = y0; y < y1; ++y) {
            const int sy = std::min(h - 1, 2 * y);
            const float* srow = &src.data[(size_t)sy * w];
            float* drow = &dst.data[(size_t)y * w2];
            for (int x = 0; x < w2; ++x) {
                const int sx = std::min(w - 1, 2 * x);
                float acc = 0.f;
                for (int i = -2; i <= 2; ++i) {
                    const int xx = std::min(w - 1, std::max(0, sx + i));
                    acc += k5[i + 2] * srow[xx];
                }
                drow[x] = acc;
            }
        }
    });
}

void buildPyramid(const Image8& base, std::vector<Image32f>& pyr, int levels) {
    // 复用已有层级缓冲 (调用方跨帧传入同一 vector 时避免反复堆分配/缺页)
    if ((int)pyr.size() < levels) pyr.resize(levels);
    toFloatInto(base, pyr[0]);
    for (int l = 1; l < levels; ++l)
        pyramidDown(pyr[l - 1], pyr[l]);
}

// ---------------- 梯度 ----------------
void sobel3x3(const Image32f& img, Image32f& dx, Image32f& dy) {
    const int w = img.w, h = img.h;
    // 标量/AVX2 两条路径均无条件写满 dx/dy 全部像素 => resize 免重建全零缓冲;
    // 调用方传跨帧复用缓冲时不会重新分配/缺页。禁止 dx/dy 与 img 同缓冲。
    dx.w = w; dx.h = h; dx.data.resize((size_t)w * h);
    dy.w = w; dy.h = h; dy.data.resize((size_t)w * h);
#if defined(IP_X86)
    static const bool useAVX2 = std::getenv("SM_NO_AVX2") == nullptr && ipHasAVX2();
#else
    const bool useAVX2 = false;
#endif
    const int nth = rowThreadCount(h);
    parallelFor(nth, nth, [&](int tid, int) {
        const int chunk = (h + nth - 1) / nth;
        const int y0 = std::min(h, tid * chunk), y1 = std::min(h, y0 + chunk);
        for (int y = y0; y < y1; ++y) {
            const int ya = std::max(0, y - 1), yb = std::min(h - 1, y + 1);
            const float* r0 = &img.data[(size_t)ya * w];
            const float* r1 = &img.data[(size_t)y * w];
            const float* r2 = &img.data[(size_t)yb * w];
            float* dxr = &dx.data[(size_t)y * w];
            float* dyr = &dy.data[(size_t)y * w];
#if defined(IP_X86)
            if (useAVX2) { sobel3x3RowAVX2(r0, r1, r2, dxr, dyr, w); continue; }
#endif
            for (int x = 0; x < w; ++x) {
                const int x0 = std::max(0, x - 1), x1 = std::min(w - 1, x + 1);
                // Sobel X: [-1 0 1; -2 0 2; -1 0 1] / 4  ->  dI/dx (像素级)
                float gx = (r0[x1] + 2.f * r1[x1] + r2[x1] - r0[x0] - 2.f * r1[x0] - r2[x0]) * 0.25f;
                // Sobel Y: [ -1 -2 -1; 0 0 0; +1 +2 +1 ] / 4 -> dI/dy (y 向下, 行号增大方向)
                float gy = (r2[x0] + 2.f * r2[x] + r2[x1] - r0[x0] - 2.f * r0[x] - r0[x1]) * 0.25f;
                dxr[x] = gx;
                dyr[x] = gy;
            }
        }
    });
}

void smoothedGradients(const Image32f& img, Image32f& gx, Image32f& gy) {
    // 中间平滑缓冲按线程复用 (inferSearchMinContrast/鲁棒自检每帧热点)
#if defined(IP_X86)
    static thread_local Image32f smReuse;
    if (smReuse.w != img.w || smReuse.h != img.h) smReuse = Image32f(img.w, img.h);
    gaussBlur(img, smReuse, 1.0f);
    sobel3x3(smReuse, gx, gy);
#else
    Image32f sm;
    gaussBlur(img, sm, 1.0f);
    sobel3x3(sm, gx, gy);
#endif
}

// ---------------- AVX2 梯度场内核 (运行时检测, 与标量结果数值一致到 ~1e-6) ----------------
#if defined(IP_X86)
static bool ipHasAVX2() { return detail::cpuHasAVX2FMA(); }
// 水平 5-tap 二项式 (行内连续, 8 像素/迭代)
SM_TARGET_AVX2
static void gauss5H(const float* __restrict row, float* __restrict trow, int w, const float* k5) {
    const __m256 k0 = _mm256_set1_ps(k5[0]), k1 = _mm256_set1_ps(k5[1]), k2 = _mm256_set1_ps(k5[2]);
    const __m256 k3 = _mm256_set1_ps(k5[3]), k4 = _mm256_set1_ps(k5[4]);
    for (int x = 0; x < 2 && x < w; ++x) {
        float acc = 0.f;
        for (int i = -2; i <= 2; ++i) { int xx = std::min(w - 1, std::max(0, x + i)); acc += k5[i + 2] * row[xx]; }
        trow[x] = acc;
    }
    int x = 2;
    for (; x + 8 <= w - 2; x += 8) {
        __m256 a = _mm256_mul_ps(k0, _mm256_loadu_ps(row + x - 2));
        a = _mm256_fmadd_ps(k1, _mm256_loadu_ps(row + x - 1), a);
        a = _mm256_fmadd_ps(k2, _mm256_loadu_ps(row + x), a);
        a = _mm256_fmadd_ps(k3, _mm256_loadu_ps(row + x + 1), a);
        a = _mm256_fmadd_ps(k4, _mm256_loadu_ps(row + x + 2), a);
        _mm256_storeu_ps(trow + x, a);
    }
    for (; x < w - 2; ++x)
        trow[x] = k5[0] * row[x - 2] + k5[1] * row[x - 1] + k5[2] * row[x] + k5[3] * row[x + 1] + k5[4] * row[x + 2];
    for (; x < w; ++x) {
        float acc = 0.f;
        for (int i = -2; i <= 2; ++i) { int xx = std::min(w - 1, std::max(0, x + i)); acc += k5[i + 2] * row[xx]; }
        trow[x] = acc;
    }
}
// 水平 5-tap (gaussBlur 专用, 逐位一致版): 与 gauss5H 相同的钳制/分块策略,
// 但主体用 mul+add (不用 fmadd) —— 标量路径在基线 ISA (无 FMA) 下是 mul+add
// 序列, 这样两条路径逐位一致 (gauss5H 的 fmadd 会在末位差 ~1ulp)。
SM_TARGET_AVX2 SM_NO_FP_CONTRACT
static void gauss5HExact(const float* __restrict row, float* __restrict trow, int w, const float* k5) {
    const __m256 k0 = _mm256_set1_ps(k5[0]), k1 = _mm256_set1_ps(k5[1]), k2 = _mm256_set1_ps(k5[2]);
    const __m256 k3 = _mm256_set1_ps(k5[3]), k4 = _mm256_set1_ps(k5[4]);
    for (int x = 0; x < 2 && x < w; ++x) {
        float acc = 0.f;
        for (int i = -2; i <= 2; ++i) { int xx = std::min(w - 1, std::max(0, x + i)); acc += k5[i + 2] * row[xx]; }
        trow[x] = acc;
    }
    int x = 2;
    for (; x + 8 <= w - 2; x += 8) {
        __m256 acc = _mm256_mul_ps(k0, _mm256_loadu_ps(row + x - 2));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(k1, _mm256_loadu_ps(row + x - 1)));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(k2, _mm256_loadu_ps(row + x)));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(k3, _mm256_loadu_ps(row + x + 1)));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(k4, _mm256_loadu_ps(row + x + 2)));
        _mm256_storeu_ps(trow + x, acc);
    }
    for (; x < w - 2; ++x)
        trow[x] = k5[0] * row[x - 2] + k5[1] * row[x - 1] + k5[2] * row[x] + k5[3] * row[x + 1] + k5[4] * row[x + 2];
    for (; x < w; ++x) {
        float acc = 0.f;
        for (int i = -2; i <= 2; ++i) { int xx = std::min(w - 1, std::max(0, x + i)); acc += k5[i + 2] * row[xx]; }
        trow[x] = acc;
    }
}
// 垂直 5-tap 二项式 (跨 x 向量化): rows5 = clamp(y-2..y+2) 五行的行指针。
// 每输出像素按 i 升序累加 k[i]*rows[i][x], 与标量版运算顺序一致 (默认编译下逐位一致);
// 行钳制只改变取哪一行, 不破坏按 x 的 8 列批量加载。
SM_TARGET_AVX2 SM_NO_FP_CONTRACT
static void gauss5V(const float* const* __restrict rows5, float* __restrict drow, int w, const float* k5) {
    const __m256 k0 = _mm256_set1_ps(k5[0]), k1 = _mm256_set1_ps(k5[1]), k2 = _mm256_set1_ps(k5[2]);
    const __m256 k3 = _mm256_set1_ps(k5[3]), k4 = _mm256_set1_ps(k5[4]);
    int x = 0;
    for (; x + 8 <= w; x += 8) {
        __m256 acc = _mm256_mul_ps(k0, _mm256_loadu_ps(rows5[0] + x));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(k1, _mm256_loadu_ps(rows5[1] + x)));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(k2, _mm256_loadu_ps(rows5[2] + x)));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(k3, _mm256_loadu_ps(rows5[3] + x)));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(k4, _mm256_loadu_ps(rows5[4] + x)));
        _mm256_storeu_ps(drow + x, acc);
    }
    for (; x < w; ++x) {
        float acc = k5[0] * rows5[0][x];
        acc += k5[1] * rows5[1][x];
        acc += k5[2] * rows5[2][x];
        acc += k5[3] * rows5[3][x];
        acc += k5[4] * rows5[4][x];
        drow[x] = acc;
    }
}
// 原始 Sobel/4 (不归一化): 表达式的左结合运算顺序与标量版逐位一致
// (mul/add 显式展开, 不用 fma —— 基线编译无 FMA, 标量版是 mul+add 序列)。
SM_TARGET_AVX2 SM_NO_FP_CONTRACT
static void sobel3x3RowAVX2(const float* __restrict r0, const float* __restrict r1,
                            const float* __restrict r2, float* __restrict dxr,
                            float* __restrict dyr, int w) {
    const __m256 q = _mm256_set1_ps(0.25f), two = _mm256_set1_ps(2.f);
    auto scalarPx = [&](int x) {
        const int x0 = std::max(0, x - 1), x1 = std::min(w - 1, x + 1);
        float gx = (r0[x1] + 2.f * r1[x1] + r2[x1] - r0[x0] - 2.f * r1[x0] - r2[x0]) * 0.25f;
        float gy = (r2[x0] + 2.f * r2[x] + r2[x1] - r0[x0] - 2.f * r0[x] - r0[x1]) * 0.25f;
        dxr[x] = gx;
        dyr[x] = gy;
    };
    scalarPx(0);  // 左边界列 (x-1 clamp)
    int x = 1;
    for (; x + 8 <= w - 1; x += 8) {  // 块内最大列 x+8 <= w-1-1, 加载 x-1..x+8 全部合法
        const __m256 r0m = _mm256_loadu_ps(r0 + x - 1), r1m = _mm256_loadu_ps(r1 + x - 1), r2m = _mm256_loadu_ps(r2 + x - 1);
        const __m256 r0p = _mm256_loadu_ps(r0 + x + 1), r1p = _mm256_loadu_ps(r1 + x + 1), r2p = _mm256_loadu_ps(r2 + x + 1);
        const __m256 r0c = _mm256_loadu_ps(r0 + x), r2c = _mm256_loadu_ps(r2 + x);
        // gx = (r0[xp] + 2*r1[xp] + r2[xp] - r0[xm] - 2*r1[xm] - r2[xm]) * 0.25
        __m256 g = _mm256_add_ps(r0p, _mm256_mul_ps(two, r1p));
        g = _mm256_add_ps(g, r2p);
        g = _mm256_sub_ps(g, r0m);
        g = _mm256_sub_ps(g, _mm256_mul_ps(two, r1m));
        g = _mm256_sub_ps(g, r2m);
        _mm256_storeu_ps(dxr + x, _mm256_mul_ps(g, q));
        // gy = (r2[xm] + 2*r2[x] + r2[xp] - r0[xm] - 2*r0[x] - r0[xp]) * 0.25
        __m256 h = _mm256_add_ps(r2m, _mm256_mul_ps(two, r2c));
        h = _mm256_add_ps(h, r2p);
        h = _mm256_sub_ps(h, r0m);
        h = _mm256_sub_ps(h, _mm256_mul_ps(two, r0c));
        h = _mm256_sub_ps(h, r0p);
        _mm256_storeu_ps(dyr + x, _mm256_mul_ps(h, q));
    }
    for (; x < w - 1; ++x) scalarPx(x);
    if (w >= 2) scalarPx(w - 1);  // 右边界列 (x+1 clamp)
}
// 向量化的 mag = sqrt(gx^2 + gy^2) 全图计算 (IEEE sqrt 逐位一致)
SM_TARGET_AVX2 SM_NO_FP_CONTRACT
static void sqrMagAVX2(const float* __restrict gxp, const float* __restrict gyp,
                       float* __restrict mp, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 a = _mm256_mul_ps(_mm256_loadu_ps(gxp + i), _mm256_loadu_ps(gxp + i));
        const __m256 b = _mm256_mul_ps(_mm256_loadu_ps(gyp + i), _mm256_loadu_ps(gyp + i));
        _mm256_storeu_ps(mp + i, _mm256_sqrt_ps(_mm256_add_ps(a, b)));
    }
    for (; i < n; ++i)
        mp[i] = std::sqrt(gxp[i] * gxp[i] + gyp[i] * gyp[i]);
}
// Sobel/4 + 单位方向归一化 (rsqrt + 1 次牛顿迭代), 直接写入 padded 字段
SM_TARGET_AVX2
static void sobelNormRowAVX2(const float* __restrict r0, const float* __restrict r1,
                             const float* __restrict r2, float* __restrict dxr, float* __restrict dyr,
                             int w, float thr2) {
    const __m256 q = _mm256_set1_ps(0.25f), two = _mm256_set1_ps(2.f);
    const __m256 vthr = _mm256_set1_ps(thr2), veps = _mm256_set1_ps(1e-12f);
    const __m256 half = _mm256_set1_ps(0.5f), one5 = _mm256_set1_ps(1.5f);
    auto scalarPx = [&](int x) {
        const int xm = std::max(0, x - 1), xp = std::min(w - 1, x + 1);
        float gx = (r0[xp] + 2.f * r1[xp] + r2[xp] - r0[xm] - 2.f * r1[xm] - r2[xm]) * 0.25f;
        float gy = (r2[xm] + 2.f * r2[x] + r2[xp] - r0[xm] - 2.f * r0[x] - r0[xp]) * 0.25f;
        float m = std::sqrt(gx * gx + gy * gy);
        if (m >= std::sqrt(thr2) && m > 1e-6f) { dxr[x] = gx / m; dyr[x] = gy / m; }
        else { dxr[x] = 0.f; dyr[x] = 0.f; }
    };
    scalarPx(0);  // 左边界列 (clamp)
    int x = 1;
    for (; x + 8 <= w - 1; x += 8) {
        const __m256 gx = _mm256_mul_ps(_mm256_sub_ps(
            _mm256_add_ps(_mm256_loadu_ps(r0 + x + 1), _mm256_add_ps(_mm256_mul_ps(two, _mm256_loadu_ps(r1 + x + 1)), _mm256_loadu_ps(r2 + x + 1))),
            _mm256_add_ps(_mm256_loadu_ps(r0 + x - 1), _mm256_add_ps(_mm256_mul_ps(two, _mm256_loadu_ps(r1 + x - 1)), _mm256_loadu_ps(r2 + x - 1)))), q);
        const __m256 gy = _mm256_mul_ps(_mm256_sub_ps(
            _mm256_add_ps(_mm256_loadu_ps(r2 + x - 1), _mm256_add_ps(_mm256_mul_ps(two, _mm256_loadu_ps(r2 + x)), _mm256_loadu_ps(r2 + x + 1))),
            _mm256_add_ps(_mm256_loadu_ps(r0 + x - 1), _mm256_add_ps(_mm256_mul_ps(two, _mm256_loadu_ps(r0 + x)), _mm256_loadu_ps(r0 + x + 1)))), q);
        const __m256 mag2 = _mm256_fmadd_ps(gx, gx, _mm256_mul_ps(gy, gy));
        __m256 mi = _mm256_rsqrt_ps(mag2);
        // 牛顿迭代: mi = mi * (1.5 - 0.5*mag2*mi*mi)
        __m256 u = _mm256_mul_ps(mi, mi);
        u = _mm256_mul_ps(u, mag2);
        mi = _mm256_mul_ps(mi, _mm256_fnmadd_ps(half, u, one5));
        __m256 ok = _mm256_and_ps(_mm256_cmp_ps(mag2, vthr, _CMP_GE_OQ), _mm256_cmp_ps(mag2, veps, _CMP_GT_OQ));
        _mm256_storeu_ps(dxr + x, _mm256_and_ps(_mm256_mul_ps(gx, mi), ok));
        _mm256_storeu_ps(dyr + x, _mm256_and_ps(_mm256_mul_ps(gy, mi), ok));
    }
    for (; x < w - 1; ++x) scalarPx(x);
    if (w >= 2) scalarPx(w - 1);  // 右边界列 (clamp)
}

// 同 sobelNormRowAVX2, 额外无条件输出幅值 (精确 sqrt, 不受 rsqrt 近似影响) 与
// 幅值直方图计数 (融合进建场内核, 免对 mag 的二次全图扫描):
// 供自动搜索阈值路径 (threshold=0 + withMag) 使用; dx/dy 写入规则与前者逐位一致。
SM_TARGET_AVX2
static void sobelNormMagRowAVX2(const float* __restrict r0, const float* __restrict r1,
                                const float* __restrict r2, float* __restrict dxr, float* __restrict dyr,
                                float* __restrict mgr, int w, float thr2, uint32_t* __restrict hist) {
    const __m256 q = _mm256_set1_ps(0.25f), two = _mm256_set1_ps(2.f);
    const __m256 vthr = _mm256_set1_ps(thr2), veps = _mm256_set1_ps(1e-12f);
    const __m256 half = _mm256_set1_ps(0.5f), one5 = _mm256_set1_ps(1.5f);
    auto scalarPx = [&](int x) {
        const int xm = std::max(0, x - 1), xp = std::min(w - 1, x + 1);
        float gx = (r0[xp] + 2.f * r1[xp] + r2[xp] - r0[xm] - 2.f * r1[xm] - r2[xm]) * 0.25f;
        float gy = (r2[xm] + 2.f * r2[x] + r2[xp] - r0[xm] - 2.f * r0[x] - r0[xp]) * 0.25f;
        float m = std::sqrt(gx * gx + gy * gy);
        mgr[x] = m;
        if (hist) { int b = (int)(m * 4.0f); hist[b < 0 ? 0 : (b >= SM_MAG_HIST_BINS ? SM_MAG_HIST_BINS - 1 : b)]++; }
        if (m >= std::sqrt(thr2) && m > 1e-6f) { dxr[x] = gx / m; dyr[x] = gy / m; }
        else { dxr[x] = 0.f; dyr[x] = 0.f; }
    };
    scalarPx(0);
    int x = 1;
    alignas(32) float m8[8];
    for (; x + 8 <= w - 1; x += 8) {
        const __m256 gx = _mm256_mul_ps(_mm256_sub_ps(
            _mm256_add_ps(_mm256_loadu_ps(r0 + x + 1), _mm256_add_ps(_mm256_mul_ps(two, _mm256_loadu_ps(r1 + x + 1)), _mm256_loadu_ps(r2 + x + 1))),
            _mm256_add_ps(_mm256_loadu_ps(r0 + x - 1), _mm256_add_ps(_mm256_mul_ps(two, _mm256_loadu_ps(r1 + x - 1)), _mm256_loadu_ps(r2 + x - 1)))), q);
        const __m256 gy = _mm256_mul_ps(_mm256_sub_ps(
            _mm256_add_ps(_mm256_loadu_ps(r2 + x - 1), _mm256_add_ps(_mm256_mul_ps(two, _mm256_loadu_ps(r2 + x)), _mm256_loadu_ps(r2 + x + 1))),
            _mm256_add_ps(_mm256_loadu_ps(r0 + x - 1), _mm256_add_ps(_mm256_mul_ps(two, _mm256_loadu_ps(r0 + x)), _mm256_loadu_ps(r0 + x + 1)))), q);
        const __m256 mag2 = _mm256_fmadd_ps(gx, gx, _mm256_mul_ps(gy, gy));
        __m256 mi = _mm256_rsqrt_ps(mag2);
        __m256 u = _mm256_mul_ps(mi, mi);
        u = _mm256_mul_ps(u, mag2);
        mi = _mm256_mul_ps(mi, _mm256_fnmadd_ps(half, u, one5));
        __m256 ok = _mm256_and_ps(_mm256_cmp_ps(mag2, vthr, _CMP_GE_OQ), _mm256_cmp_ps(mag2, veps, _CMP_GT_OQ));
        _mm256_storeu_ps(dxr + x, _mm256_and_ps(_mm256_mul_ps(gx, mi), ok));
        _mm256_storeu_ps(dyr + x, _mm256_and_ps(_mm256_mul_ps(gy, mi), ok));
        const __m256 magv = _mm256_sqrt_ps(mag2);   // 幅值用精确 sqrt (阈值判定基准)
        _mm256_storeu_ps(mgr + x, magv);
        if (hist) {
            _mm256_store_ps(m8, magv);
            for (int k = 0; k < 8; ++k) {
                int b = (int)(m8[k] * 4.0f);
                hist[b < 0 ? 0 : (b >= SM_MAG_HIST_BINS ? SM_MAG_HIST_BINS - 1 : b)]++;
            }
        }
    }
    for (; x < w - 1; ++x) scalarPx(x);
    if (w >= 2) scalarPx(w - 1);
}

// Sobel+归一化的幅值直方图专用内核: 与 sobelNormMagRowAVX2 的 gx/gy/mag2/
// sqrt(mag2) 算术链与分箱逐位一致, 仅去掉 dx/dy/mag 写入 (rsqrt 反归一化也
// 一并省去)。供 magHistogramL0 (自动搜索阈值) 使用, 与旧 gradientField
// (withMag=true) 的直方图逐位一致。
SM_TARGET_AVX2
static void sobelMagHistRowAVX2(const float* __restrict r0, const float* __restrict r1,
                                const float* __restrict r2, int w, uint32_t* __restrict hist) {
    const __m256 q = _mm256_set1_ps(0.25f), two = _mm256_set1_ps(2.f);
    auto scalarPx = [&](int x) {
        const int xm = std::max(0, x - 1), xp = std::min(w - 1, x + 1);
        float gx = (r0[xp] + 2.f * r1[xp] + r2[xp] - r0[xm] - 2.f * r1[xm] - r2[xm]) * 0.25f;
        float gy = (r2[xm] + 2.f * r2[x] + r2[xp] - r0[xm] - 2.f * r0[x] - r0[xp]) * 0.25f;
        float m = std::sqrt(gx * gx + gy * gy);
        int b = (int)(m * 4.0f);
        hist[b < 0 ? 0 : (b >= SM_MAG_HIST_BINS ? SM_MAG_HIST_BINS - 1 : b)]++;
    };
    scalarPx(0);
    int x = 1;
    alignas(32) float m8[8];
    for (; x + 8 <= w - 1; x += 8) {
        const __m256 gx = _mm256_mul_ps(_mm256_sub_ps(
            _mm256_add_ps(_mm256_loadu_ps(r0 + x + 1), _mm256_add_ps(_mm256_mul_ps(two, _mm256_loadu_ps(r1 + x + 1)), _mm256_loadu_ps(r2 + x + 1))),
            _mm256_add_ps(_mm256_loadu_ps(r0 + x - 1), _mm256_add_ps(_mm256_mul_ps(two, _mm256_loadu_ps(r1 + x - 1)), _mm256_loadu_ps(r2 + x - 1)))), q);
        const __m256 gy = _mm256_mul_ps(_mm256_sub_ps(
            _mm256_add_ps(_mm256_loadu_ps(r2 + x - 1), _mm256_add_ps(_mm256_mul_ps(two, _mm256_loadu_ps(r2 + x)), _mm256_loadu_ps(r2 + x + 1))),
            _mm256_add_ps(_mm256_loadu_ps(r0 + x - 1), _mm256_add_ps(_mm256_mul_ps(two, _mm256_loadu_ps(r0 + x)), _mm256_loadu_ps(r0 + x + 1)))), q);
        const __m256 mag2 = _mm256_fmadd_ps(gx, gx, _mm256_mul_ps(gy, gy));
        const __m256 magv = _mm256_sqrt_ps(mag2);   // 幅值用精确 sqrt (与旧路径分箱基准一致)
        _mm256_store_ps(m8, magv);
        for (int k = 0; k < 8; ++k) {
            int b = (int)(m8[k] * 4.0f);
            hist[b < 0 ? 0 : (b >= SM_MAG_HIST_BINS ? SM_MAG_HIST_BINS - 1 : b)]++;
        }
    }
    for (; x < w - 1; ++x) scalarPx(x);
    if (w >= 2) scalarPx(w - 1);
}
#endif  // IP_X86

void gradientFieldPadded(const Image32f& img, float minContrast, int pad, GradField& out) {
    // 与 gradientField()+padField() 结果逐位一致, 但直接写入 padded 布局,
    // 省掉整图 assign + 整图 memcpy (每层节省数 MB 内存流量)
    const int w = img.w, h = img.h;
    const int wp = w + 2 * pad, hp = h + 2 * pad;
    out.w = wp; out.h = hp;
    out.dx.assign((size_t)wp * hp, 0.f);
    out.dy.assign((size_t)wp * hp, 0.f);
    out.mag.clear();

    static const float k5[5] = {1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
    // 中间缓冲按线程复用 (同尺寸连续调用避免每帧堆分配)
#if defined(IP_X86)
    static thread_local Image32f tmpReuse;
    static thread_local bool tmpAvx2 = ipHasAVX2();
    const bool useAVX2 = tmpAvx2;
    if (tmpReuse.w != w || tmpReuse.h != h) tmpReuse = Image32f(w, h);
    Image32f& tmp = tmpReuse;
#else
    Image32f tmp(w, h);
    const bool useAVX2 = false;
#endif
    const float thr2 = minContrast * minContrast;
    const int nth = std::max(1u, std::thread::hardware_concurrency());
    auto rangeOf = [&](int tid, int& y0, int& y1) {
        int chunk = (h + nth - 1) / nth;
        y0 = std::min(h, tid * chunk);
        y1 = std::min(h, y0 + chunk);
    };
    parallelFor(nth, nth, [&](int tid, int) {
        int y0, y1; rangeOf(tid, y0, y1);
        for (int y = y0; y < y1; ++y) {
            const float* row = &img.data[(size_t)y * w];
            float* trow = &tmp.data[(size_t)y * w];
#if defined(IP_X86)
            if (useAVX2) gauss5H(row, trow, w, k5);
            else
#endif
            {
                for (int x = 0; x < w; ++x) {
                    float acc = 0.f;
                    for (int i = -2; i <= 2; ++i) {
                        int xx = std::min(w - 1, std::max(0, x + i));
                        acc += k5[i + 2] * row[xx];
                    }
                    trow[x] = acc;
                }
            }
        }
    });
    parallelFor(nth, nth, [&](int tid, int) {
        int y0, y1; rangeOf(tid, y0, y1);
        for (int y = y0; y < y1; ++y) {
            const int ym = std::max(0, y - 1), yp = std::min(h - 1, y + 1);
            const float* r0 = &tmp.data[(size_t)ym * w];
            const float* r1 = &tmp.data[(size_t)y * w];
            const float* r2 = &tmp.data[(size_t)yp * w];
            float* dxr = &out.dx[(size_t)(y + pad) * wp + pad];
            float* dyr = &out.dy[(size_t)(y + pad) * wp + pad];
#if defined(IP_X86)
            if (useAVX2) sobelNormRowAVX2(r0, r1, r2, dxr, dyr, w, thr2);
            else
#endif
            {
                for (int x = 0; x < w; ++x) {
                    const int xm = std::max(0, x - 1), xp = std::min(w - 1, x + 1);
                    float gx = (r0[xp] + 2.f * r1[xp] + r2[xp] - r0[xm] - 2.f * r1[xm] - r2[xm]) * 0.25f;
                    float gy = (r2[xm] + 2.f * r2[x] + r2[xp] - r0[xm] - 2.f * r0[x] - r0[xp]) * 0.25f;
                    float m = std::sqrt(gx * gx + gy * gy);
                    if (m >= minContrast && m > 1e-6f) {
                        dxr[x] = gx / m;
                        dyr[x] = gy / m;
                    }
                }
            }
        }
    });
}

void gradientField(const Image32f& img, float minContrast, GradField& out, bool withMag,
                   std::vector<uint32_t>* magHistOut) {
    const int w = img.w, h = img.h;
    out.w = w; out.h = h;
    out.dx.assign((size_t)w * h, 0.f);
    out.dy.assign((size_t)w * h, 0.f);
    // mag 为无条件全图写 (标量/AVX2-mag 内核), resize 免 assign 的全图 memset;
    // dx/dy 为条件写 (弱梯度保持 0), 必须保留 assign 清零。
    if (withMag) out.mag.resize((size_t)w * h);
    else out.mag.clear();

    // σ=1 平滑 (5-tap 二项式, 可分离) + Sobel/4 + 归一化, 按行块并行
    static const float k5[5] = {1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
#if defined(IP_X86)
    static thread_local Image32f tmpReuse;
    static thread_local bool tmpAvx2 = ipHasAVX2();
    const bool useAVX2 = tmpAvx2;
    if (tmpReuse.w != w || tmpReuse.h != h) tmpReuse = Image32f(w, h);
    Image32f& tmp = tmpReuse;
#else
    Image32f tmp(w, h);
    const bool useAVX2 = false;
#endif
    const float thr2 = minContrast * minContrast;
    const int nth = std::max(1u, std::thread::hardware_concurrency());
    // 融合幅值直方图: 各线程局部计数, 归并至 magHistOut (免对 mag 的二次全图扫描)
    const bool wantHist = (magHistOut != nullptr && withMag);
    std::vector<std::vector<uint32_t>> threadHist(wantHist ? (size_t)nth : 0u);
    if (wantHist) for (auto& h : threadHist) h.assign(SM_MAG_HIST_BINS, 0u);
    auto rangeOf = [&](int tid, int& y0, int& y1) {
        int chunk = (h + nth - 1) / nth;
        y0 = std::min(h, tid * chunk);
        y1 = std::min(h, y0 + chunk);
    };
    parallelFor(nth, nth, [&](int tid, int) {
        int y0, y1; rangeOf(tid, y0, y1);
        for (int y = y0; y < y1; ++y) {
            const float* row = &img.data[(size_t)y * w];
            float* trow = &tmp.data[(size_t)y * w];
#if defined(IP_X86)
            if (useAVX2) gauss5H(row, trow, w, k5);
            else
#endif
            {
                for (int x = 0; x < w; ++x) {
                    float acc = 0.f;
                    for (int i = -2; i <= 2; ++i) {
                        int xx = std::min(w - 1, std::max(0, x + i));
                        acc += k5[i + 2] * row[xx];
                    }
                    trow[x] = acc;
                }
            }
        }
    });
    parallelFor(nth, nth, [&](int tid, int) {
        int y0, y1; rangeOf(tid, y0, y1);
        for (int y = y0; y < y1; ++y) {
            const int ym = std::max(0, y - 1), yp = std::min(h - 1, y + 1);
            const float* r0 = &tmp.data[(size_t)ym * w];
            const float* r1 = &tmp.data[(size_t)y * w];
            const float* r2 = &tmp.data[(size_t)yp * w];
            float* dxr = &out.dx[(size_t)y * w];
            float* dyr = &out.dy[(size_t)y * w];
            float* mgr = withMag ? &out.mag[(size_t)y * w] : nullptr;
            uint32_t* hrow = wantHist ? threadHist[tid].data() : nullptr;
#if defined(IP_X86)
            if (useAVX2) {
                if (mgr) sobelNormMagRowAVX2(r0, r1, r2, dxr, dyr, mgr, w, thr2, hrow);
                else sobelNormRowAVX2(r0, r1, r2, dxr, dyr, w, thr2);
            }
            else
#endif
            {
                for (int x = 0; x < w; ++x) {
                    const int xm = std::max(0, x - 1), xp = std::min(w - 1, x + 1);
                    float gx = (r0[xp] + 2.f * r1[xp] + r2[xp] - r0[xm] - 2.f * r1[xm] - r2[xm]) * 0.25f;
                    float gy = (r2[xm] + 2.f * r2[x] + r2[xp] - r0[xm] - 2.f * r0[x] - r0[xp]) * 0.25f;
                    float m = std::sqrt(gx * gx + gy * gy);
                    if (mgr) mgr[x] = m;
                    if (hrow) { int b = (int)(m * 4.0f); hrow[b < 0 ? 0 : (b >= SM_MAG_HIST_BINS ? SM_MAG_HIST_BINS - 1 : b)]++; }
                    if (m >= minContrast && m > 1e-6f) {
                        dxr[x] = gx / m;
                        dyr[x] = gy / m;
                    }
                }
            }
        }
    });
    if (wantHist) {
        magHistOut->assign(SM_MAG_HIST_BINS, 0u);
        for (const auto& h : threadHist)
            for (int b = 0; b < SM_MAG_HIST_BINS; ++b) (*magHistOut)[b] += h[b];
    }
}

// ---------------- L0 幅值直方图 + 窗口建场 (性能: 免全图 L0 场) ----------------
// L0 场只被 level0 候选窗口采样与 evalPolarity 消费 (见 findCoreT/evalPolarity),
// 全图建场+阈值清零趟 (~70MB/帧内存流量) 是纯浪费: 直方图用单趟流式内核
// (平滑行环形缓冲不出线程), L0 场由 fillFieldWindowsL0 按候选窗口补齐。

// 流式直方图的行 sobel (由 magHistogramL0 的环形缓冲驱动); 行 y 的邻行
// (clamp 后) 必须已在 rows 环形缓冲内, 否则结果未定义 (调用方保证)。
static inline void histRow(int y0, int y1, int y, float* const* rows, int w, int h,
                           uint32_t* hrow, bool useAVX2) {
    if (y < y0 || y >= y1 || y < 0) return;
    const int ym = std::max(0, y - 1), yp = std::min(h - 1, y + 1);
    const float* r0 = rows[(size_t)ym % 3];
    const float* r1 = rows[(size_t)y % 3];
    const float* r2 = rows[(size_t)yp % 3];
#if defined(IP_X86)
    if (useAVX2) { sobelMagHistRowAVX2(r0, r1, r2, w, hrow); return; }
#endif
    {
        for (int x = 0; x < w; ++x) {
            const int xm = std::max(0, x - 1), xp = std::min(w - 1, x + 1);
            float gx = (r0[xp] + 2.f * r1[xp] + r2[xp] - r0[xm] - 2.f * r1[xm] - r2[xm]) * 0.25f;
            float gy = (r2[xm] + 2.f * r2[x] + r2[xp] - r0[xm] - 2.f * r0[x] - r0[xp]) * 0.25f;
            float m = std::sqrt(gx * gx + gy * gy);
            int b = (int)(m * 4.0f);
            hrow[b < 0 ? 0 : (b >= SM_MAG_HIST_BINS ? SM_MAG_HIST_BINS - 1 : b)]++;
        }
    }
}

// 单趟流式幅值直方图: 各线程分块, 块内 3 行环形缓冲先 gauss5H 再
// sobelMagHistRowAVX2; 平滑值不出线程 (缓存驻留), 免全图平滑中间缓冲的
// DRAM 写+回读。gauss/sobel 内核与 gradientField 完全一致, 数值逐位一致
// (邻块 halo 行在块内重复计算)。直方图分线程计数后整数归并 (可交换)。
void magHistogramL0(const Image32f& img, std::vector<uint32_t>& hist) {
    const int w = img.w, h = img.h;
    hist.assign(SM_MAG_HIST_BINS, 0u);
    if (w <= 0 || h <= 0) return;
    static const float k5[5] = {1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
#if defined(IP_X86)
    static thread_local bool histAvx2 = ipHasAVX2();
    const bool useAVX2 = histAvx2;
#endif
    const int nth = std::max(1u, std::thread::hardware_concurrency());
    auto rangeOf = [&](int tid, int& y0, int& y1) {
        int chunk = (h + nth - 1) / nth;
        y0 = std::min(h, tid * chunk);
        y1 = std::min(h, y0 + chunk);
    };
    std::vector<std::vector<uint32_t>> threadHist((size_t)nth);
    for (auto& hh : threadHist) hh.assign(SM_MAG_HIST_BINS, 0u);
    parallelFor(nth, nth, [&](int tid, int) {
        int y0, y1; rangeOf(tid, y0, y1);
        if (y0 >= y1) return;
        // gauss 行范围含 sobel 所需的上下 halo 各 1 行 (边界 clamp 后仍逐位一致)
        const int gr0 = std::max(0, y0 - 1), gr1 = std::min(h - 1, y1);   // [gr0, gr1]
        std::vector<float> ringBuf((size_t)3 * w);   // 3 行环形缓冲 (块内复用)
        float* rows[3] = {ringBuf.data(), ringBuf.data() + w, ringBuf.data() + 2 * (size_t)w};
        uint32_t* hrow = threadHist[(size_t)tid].data();
        for (int r = gr0; r <= gr1; ++r) {
            const float* row = &img.data[(size_t)r * w];
            float* trow = rows[(size_t)r % 3];
#if defined(IP_X86)
            if (useAVX2) gauss5H(row, trow, w, k5);
            else
#endif
            {
                for (int x = 0; x < w; ++x) {
                    float acc = 0.f;
                    for (int i = -2; i <= 2; ++i) {
                        int xx = std::min(w - 1, std::max(0, x + i));
                        acc += k5[i + 2] * row[xx];
                    }
                    trow[x] = acc;
                }
            }
            histRow(y0, y1, r - 1, rows, w, h, hrow, useAVX2);
        }
        // 末行收尾: y = gr1 的 sobel 需要 r = gr1+1 处才触发 (循环外补一次;
        // yp 在图底 clamp 到 y 自身, 所需 gauss 行均已在环形缓冲内)
        histRow(y0, y1, gr1, rows, w, h, hrow, useAVX2);
    });
    for (const auto& hh : threadHist)
        for (int b = 0; b < SM_MAG_HIST_BINS; ++b) hist[b] += hh[b];
}

void fillFieldWindowsL0(const Image32f& img0, float thr, const Image8* dysm,
                        const int* cxy, int n, int winR, GradField& f0) {
    const int w = img0.w, h = img0.h;
    if (w <= 0 || h <= 0 || n <= 0) return;
    // 各候选的窗口范围 (clamp 到图内)
    int gx0 = w, gx1 = -1, gy0 = h, gy1 = -1;
    struct Win { int x0, x1, y0, y1; };
    std::vector<Win> wins((size_t)n);
    for (int i = 0; i < n; ++i) {
        Win& v = wins[(size_t)i];
        v.x0 = std::max(0, cxy[2 * i + 0] - winR);
        v.x1 = std::min(w - 1, cxy[2 * i + 0] + winR);
        v.y0 = std::max(0, cxy[2 * i + 1] - winR);
        v.y1 = std::min(h - 1, cxy[2 * i + 1] + winR);
        if (v.x1 < v.x0 || v.y1 < v.y0) { v.x0 = 1; v.x1 = 0; v.y0 = 1; v.y1 = 0; continue; }  // 空窗
        gx0 = std::min(gx0, v.x0); gx1 = std::max(gx1, v.x1);
        gy0 = std::min(gy0, v.y0); gy1 = std::max(gy1, v.y1);
    }
    if (gx1 < gx0) return;
    // 缓冲就位: 尺寸不足才分配 (首帧 resize 清零一次; 后续帧跨帧复用容量,
    // 窗口外旧值残留无害 —— 消费层只在候选窗口 ±r0max 内采样, 越界采样被
    // scoreSafe 的 clamp+掩码 / bilinear 的图外返 0 拦截)
    f0.w = w; f0.h = h;
    if ((size_t)w * h > f0.dx.size()) f0.dx.resize((size_t)w * h);
    if ((size_t)w * h > f0.dy.size()) f0.dy.resize((size_t)w * h);
    f0.mag.clear();
    // 行桶: 每行记录覆盖该行的窗口列段 (重叠窗口各自成段, 拷贝值相同无冲突)
    std::vector<std::vector<std::pair<int, int>>> rowSegs((size_t)gy1 - gy0 + 1);
    for (const Win& v : wins) {
        if (v.x1 < v.x0) continue;
        for (int y = v.y0; y <= v.y1; ++y)
            rowSegs[(size_t)(y - gy0)].push_back({v.x0, v.x1});
    }
    // 横向平滑: 并集行 ±1 行间并行, gauss5H 与 gradientField 同一内核 (结果
    // 逐位一致); 只写并集 halo 行, 其余行不触碰
    static const float k5[5] = {1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16};
#if defined(IP_X86)
    static thread_local bool winAvx2 = ipHasAVX2();
    const bool useAVX2 = winAvx2;
    static thread_local Image32f rowsTmp;
    Image32f& smBuf = rowsTmp;
#else
    static thread_local Image32f rowsTmpF;
    Image32f& smBuf = rowsTmpF;
#endif
    if (smBuf.w != w || smBuf.h != h) smBuf = Image32f(w, h);
    const int ry0 = std::max(0, gy0 - 1), ry1 = std::min(h - 1, gy1 + 1);
    {
        const int nG = ry1 - ry0 + 1;
        const int nthG = rowThreadCount(nG);
        parallelFor(nthG, nthG, [&](int tid, int) {
            const int chunk = (nG + nthG - 1) / nthG;
            const int a0 = std::min(nG, tid * chunk), a1 = std::min(nG, a0 + chunk);
            for (int ri = a0; ri < a1; ++ri) {
                const int y = ry0 + ri;
                const float* row = &img0.data[(size_t)y * w];
                float* trow = &smBuf.data[(size_t)y * w];
#if defined(IP_X86)
                if (useAVX2) gauss5H(row, trow, w, k5);
                else
#endif
                {
                    for (int x = 0; x < w; ++x) {
                        float acc = 0.f;
                        for (int i = -2; i <= 2; ++i) {
                            int xx = std::min(w - 1, std::max(0, x + i));
                            acc += k5[i + 2] * row[xx];
                        }
                        trow[x] = acc;
                    }
                }
            }
        });
    }
    // 行级 sobel (行间并行, 各线程独立行缓冲; 同一行只算一次): 与 gradientField
    // 第二趟同一内核同一调用方式 (整行宽度), 窗口内逐位一致; 仅拷贝各窗口列段。
    const float thr2 = thr * thr;
    const bool useDysm = dysm && dysm->w == w && dysm->h == h && !dysm->data.empty();
    const int nRows = gy1 - gy0 + 1;
    const int nth = rowThreadCount(nRows);
    parallelFor(nth, nth, [&](int tid, int) {
        static thread_local std::vector<float> segDx, segDy;
        if ((int)segDx.size() < w) { segDx.resize(w); segDy.resize(w); }
        const int chunk = (nRows + nth - 1) / nth;
        const int r0 = std::min(nRows, tid * chunk), r1 = std::min(nRows, r0 + chunk);
        for (int ri = r0; ri < r1; ++ri) {
            const int y = gy0 + ri;
            const int ym = std::max(0, y - 1), yp = std::min(h - 1, y + 1);
            const float* s0 = &smBuf.data[(size_t)ym * w];
            const float* s1 = &smBuf.data[(size_t)y * w];
            const float* s2 = &smBuf.data[(size_t)yp * w];
            float* dxs = segDx.data();
            float* dys = segDy.data();
#if defined(IP_X86)
            if (useAVX2) sobelNormRowAVX2(s0, s1, s2, dxs, dys, w, thr2);
            else
#endif
            {
                for (int x = 0; x < w; ++x) {
                    const int xm = std::max(0, x - 1), xp = std::min(w - 1, x + 1);
                    float gx = (s0[xp] + 2.f * s1[xp] + s2[xp] - s0[xm] - 2.f * s1[xm] - s2[xm]) * 0.25f;
                    float gy = (s2[xm] + 2.f * s2[x] + s2[xp] - s0[xm] - 2.f * s0[x] - s0[xp]) * 0.25f;
                    float m = std::sqrt(gx * gx + gy * gy);
                    if (m >= thr && m > 1e-6f) { dxs[x] = gx / m; dys[x] = gy / m; }
                    else { dxs[x] = 0.f; dys[x] = 0.f; }
                }
            }
            // 拷贝该行覆盖的各窗口列段 + 屏蔽区清零
            float* dstDx = &f0.dx[(size_t)y * w];
            float* dstDy = &f0.dy[(size_t)y * w];
            const uint8_t* mrow = useDysm ? &dysm->data[(size_t)y * dysm->w] : nullptr;
            for (const auto& seg : rowSegs[(size_t)ri]) {
                for (int x = seg.first; x <= seg.second; ++x) {
                    dstDx[x] = dxs[x];
                    dstDy[x] = dys[x];
                }
                if (mrow)
                    for (int x = seg.first; x <= seg.second; ++x)
                        if (mrow[x] == 0) { dstDx[x] = 0.f; dstDy[x] = 0.f; }
            }
        }
    });
}

// ---------------- 边缘 (Canny 风格) ----------------
EdgePointSet cannyPoints(const Image32f& img, float minContrast, int minSegLen) {
    const int w = img.w, h = img.h;
    Image32f gx, gy;
    smoothedGradients(img, gx, gy);

    Image32f mag(w, h);
    {
        // mag = sqrt(gx^2 + gy^2): IEEE sqrt 标量/向量都正确舍入, 逐位一致
        const size_t n = mag.data.size();
        const float* __restrict gxp = gx.data.data();
        const float* __restrict gyp = gy.data.data();
        float* __restrict mp = mag.data.data();
#if defined(IP_X86)
        static const bool kMagAVX2 = std::getenv("SM_NO_AVX2") == nullptr && ipHasAVX2();
        if (kMagAVX2) {
            sqrMagAVX2(gxp, gyp, mp, n);
        } else
#endif
        {
            for (size_t i = 0; i < n; ++i)
                mp[i] = std::sqrt(gxp[i] * gxp[i] + gyp[i] * gyp[i]);
        }
    }

    // 非极大值抑制: 沿真实梯度方向取两个亚像素邻居, 双线性插值幅值后比较
    // 旧实现按 |atan2(gy,gx)| 把方向量化为 4 档 (每 45° 一档) 再比较固定邻居, 缺陷:
    //   - 水平/竖直档比较相邻行/列 (相距 1px): 幸存点逐行平移不足半像素,
    //     倾斜边缘被保留成锯齿粗线;
    //   - 对角档比较对角邻居, 相邻两条对角线仅隔 0.707px: 边缘方向偏离对角线
    //     θ 时, 幸存点沿边缘每 0.707/sinθ px 才出现一个, 连不成 8 连通段,
    //     随后被最短边缘段过滤整条删除 (如倾角 27° 的斜边全部消失);
    //   - 负 gy (下半平面) 经 fabs 折叠落入镜像档位, 取到错误的对角邻居。
    // 现按单位梯度向量 (gx,gy)/|g| 取 ±d 两个采样点插值比较: 任意方向的边缘
    // 都得到单像素宽、逐像素 8 连通的幸存线; 180° 方向等价由 ±d 对称保证,
    // 不再需要 atan2 与方向分桶。
    Image8 nms(w, h, 0);
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            float m = mag.at(x, y);
            if (m < minContrast || m <= 1e-6f) continue;  // m<=0 无方向 (minContrast<=0 的退化输入)
            const float inv = 1.f / m;
            const float fx = gx.at(x, y) * inv, fy = gy.at(x, y) * inv;  // 单位梯度方向 (x=列, y=行)
            // 循环排除 1px 边框, 采样点必然落在 [0,w-1]x[0,h-1] 内, bilinear 可直接使用
            const float m1 = bilinear(mag.data, w, h, x + fx, y + fy);
            const float m2 = bilinear(mag.data, w, h, x - fx, y - fy);
            if (m >= m1 && m >= m2)
                nms.at(x, y) = 255;
        }
    }

    // 边缘段过滤: 8 连通域长度 >= minSegLen 才保留 (抑制噪声短边)
    EdgePointSet out;
    if (minSegLen > 1) {
        Image8 keep(w, h, 0);
        std::vector<int> stack;
        std::vector<uint8_t> visited((size_t)w * h, 0);
        std::vector<int> comp;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                size_t idx = (size_t)y * w + x;
                if (!nms.at(x, y) || visited[idx]) continue;
                comp.clear();
                stack.clear();
                stack.push_back(idx);
                visited[idx] = 1;
                while (!stack.empty()) {
                    int cur = stack.back(); stack.pop_back();
                    comp.push_back(cur);
                    int cx = cur % w, cy = cur / w;
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (!dx && !dy) continue;
                            int nx = cx + dx, ny = cy + dy;
                            if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                            size_t nidx = (size_t)ny * w + nx;
                            if (nms.at(nx, ny) && !visited[nidx]) {
                                visited[nidx] = 1;
                                stack.push_back(nidx);
                            }
                        }
                }
                if ((int)comp.size() >= minSegLen)
                    for (int c : comp) keep.data[(size_t)c] = 255;
            }
        }
        nms = keep;
    }

    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (nms.at(x, y)) {
                float m = mag.at(x, y);
                out.x.push_back(x);
                out.y.push_back(y);
                out.gx.push_back(m > 1e-6f ? gx.at(x, y) / m : 0.f);
                out.gy.push_back(m > 1e-6f ? gy.at(x, y) / m : 0.f);
                out.mag.push_back(m);
            }
    return out;
}

// ---------------- 阈值与区域 ----------------
int otsuThreshold(const Image8& im) {
    double hist[256] = {0};
    for (uint8_t v : im.data) hist[v] += 1.0;
    double total = (double)im.data.size();
    double sumAll = 0;
    for (int i = 0; i < 256; ++i) sumAll += i * hist[i];
    double sumB = 0, wB = 0, best = -1;
    int thr = 128;
    for (int t = 0; t < 256; ++t) {
        wB += hist[t];
        if (wB == 0) continue;
        double wF = total - wB;
        if (wF == 0) break;
        sumB += t * hist[t];
        double mB = sumB / wB, mF = (sumAll - sumB) / wF;
        double between = wB * wF * (mB - mF) * (mB - mF);
        if (between > best) { best = between; thr = t; }
    }
    return thr;
}

Rect largestComponentBBox(const Image8& mask) {
    const int w = mask.w, h = mask.h;
    std::vector<uint8_t> visited((size_t)w * h, 0);
    std::vector<int> stack, comp;
    Rect best;
    int64_t bestArea = -1;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            size_t idx = (size_t)y * w + x;
            if (!mask.at(x, y) || visited[idx]) continue;
            comp.clear(); stack.clear();
            stack.push_back(idx); visited[idx] = 1;
            int x0 = x, x1 = x, y0 = y, y1 = y;
            while (!stack.empty()) {
                int cur = stack.back(); stack.pop_back();
                comp.push_back(cur);
                int cx = cur % w, cy = cur / w;
                x0 = std::min(x0, cx); x1 = std::max(x1, cx);
                y0 = std::min(y0, cy); y1 = std::max(y1, cy);
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (!dx && !dy) continue;
                        int nx = cx + dx, ny = cy + dy;
                        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                        size_t nidx = (size_t)ny * w + nx;
                        if (mask.at(nx, ny) && !visited[nidx]) {
                            visited[nidx] = 1;
                            stack.push_back(nidx);
                        }
                    }
            }
            if ((int64_t)comp.size() > bestArea) {
                bestArea = (int64_t)comp.size();
                best = Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
            }
        }
    return best;
}

Rect autoPartRoi(const Image8& im, int margin) {
    int thr = otsuThreshold(im);
    // 零件为暗色目标: 取较小类; 若暗色像素超过一半, 说明目标偏亮, 取亮类
    int64_t dark = 0;
    for (uint8_t v : im.data) if ((int)v < thr) ++dark;
    bool partIsDark = dark * 2 <= (int64_t)im.data.size();
    Image8 mask(im.w, im.h, 0);
    for (int i = 0; i < im.w * im.h; ++i) {
        bool isPart = partIsDark ? ((int)im.data[i] < thr) : ((int)im.data[i] >= thr);
        if (isPart) mask.data[i] = 255;
    }
    Rect bb = largestComponentBBox(mask);
    if (!bb.valid()) return Rect(0, 0, im.w, im.h);
    int x0 = std::max(0, bb.x - margin), y0 = std::max(0, bb.y - margin);
    int x1 = std::min(im.w - 1, bb.x1() + margin);
    int y1 = std::min(im.h - 1, bb.y1() + margin);
    return Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
}

// ---------------- 仿射 ----------------
Aff2 Aff2::inverse() const {
    double det = a * d - b * c;
    if (std::fabs(det) < 1e-12) det = 1e-12;
    Aff2 r;
    r.a = d / det; r.b = -b / det;
    r.c = -c / det; r.d = a / det;
    r.e = -(r.a * e + r.b * f);
    r.f = -(r.c * e + r.d * f);
    return r;
}

Aff2 makeRigid(double thetaRad, double s, double ox, double oy, double tx, double ty) {
    double cs = std::cos(thetaRad) * s, sn = std::sin(thetaRad) * s;
    Aff2 r;
    r.a = cs;  r.b = -sn;
    r.c = sn;  r.d = cs;
    r.e = tx - (r.a * ox + r.b * oy);
    r.f = ty - (r.c * ox + r.d * oy);
    return r;
}

// ---------------- 计时 ----------------
double nowMs() {
    using namespace std::chrono;
    return duration_cast<duration<double, std::milli>>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace sm
