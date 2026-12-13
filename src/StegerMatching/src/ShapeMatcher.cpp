// ============================================================================
// ShapeMatcher.cpp - 基于梯度方向的形状匹配核心实现
//
// 算法链 (与 VisionMaster 高精度匹配公开原理对应):
//  1) createModel: 金字塔 + Canny式边缘点(NMS+最小对比度+最短边缘段) + 梯度方向特征
//  2) find: 顶层穷尽扫描(贪心评分+早期终止) -> 逐层候选精化 -> 原图层亚像素抛物线拟合
//  3) 多目标: 候选 NMS + 最大重叠率抑制
// ============================================================================
#include "sm/ShapeMatcher.h"
#include "sm/x86_compat.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace sm {

static inline double deg2rad(double d) { return d * kPi / 180.0; }
static inline double rad2deg(double r) { return r * 180.0 / kPi; }

// 把角度规范到 [start, start+extent); extent>=360 时按圆周回绕
static inline double normAngle(double a, double start, double extent) {
    if (extent >= 360.0) {
        while (a < start) a += 360.0;
        while (a >= start + 360.0) a -= 360.0;
        return a;
    }
    return std::min(std::max(a, start), start + extent);
}
static inline double angDiffDeg(double a, double b) {
    double d = std::fabs(a - b);
    while (d > 180.0) d = 360.0 - d;
    return d;
}

// ---------------- 内部数据 ----------------
struct RotNN {          // 整数化旋转模型点 (顶层/精化层最近邻评分)
    std::vector<int16_t> ix, iy;
    std::vector<int32_t> off;   // 预计算偏移 off = iy*Wp + ix (字段已加 pad 时免边界检查)
    std::vector<float> dx, dy;
    int n = 0;
};
struct RotF {           // 浮点旋转模型点 (原图层双线性评分/亚像素)
    std::vector<float> px, py, dx, dy;
    int n = 0;
};
struct Cand {
    float x = 0, y = 0, ang = 0, scale = 1, score = 0;
};

struct ShapeMatcher::Impl {
    MatcherParams P;
    Rect roi;                          // 模版 ROI (模版原图坐标)
    int L = 0;                         // 金字塔层数
    double step0 = 0;                  // 第 0 层角度步长(度)
    double origin0x = 0, origin0y = 0; // 旋转中心 (第 0 层 ROI 裁剪图坐标)
    double diameter = 0;               // 模型直径
    Image8   templCrop;                // 模版 ROI 裁剪图
    Image32f templCropF;
    Image8   tplMask;                  // 模版侧掩膜 (ROI 裁剪坐标, 0=排除); 空=无掩膜
    std::vector<float> partMaskF;      // 零件掩膜 (惰性构建, 用于 NCC 验证)

    struct Level {
        int w = 0, h = 0;
        int n = 0;
        std::vector<float> px, py, dx, dy;  // 相对旋转中心, 本层坐标
    };
    std::vector<Level> lv;
    std::vector<std::pair<float, float>> debugPts0;  // 第0层特征点(ROI坐标)

    // ---- find() 跨帧缓冲池 (mutable: find 为 const; 同尺寸连续调用时避免每帧
    //      数十 MB 的金字塔/梯度场/候选向量堆分配与缺页, 视频流场景收益明显) ----
    mutable std::vector<Image32f> pyrPool;
    mutable std::vector<GradField> fieldPool;
    mutable std::vector<std::vector<float>> accPool;
    mutable std::vector<std::vector<Cand>> candPool;   // 顶层候选 + 精化输出复用
    mutable std::vector<int> rowBasePool;
    // 顶层旋转模型跨帧缓存 (键见 findCore)
    mutable std::vector<RotNN> rotCacheTop;
    mutable uint64_t rotKey = 0;
    // 最近一次搜索实际采用的搜索侧阈值 (由 MultiMatcher 经 noteSearchMinContrast 写入;
    // 0 = 尚无记录, verifyNCC/独立 find 路径退回内部固定回退值)
    mutable float lastSearchThr = 0;
    // 自动参数报告: 匹配路径 (const) 会更新搜索侧实际阈值, 故为 mutable
    mutable AutoParamReport rep;               // 自动参数报告 (createModel 填充)

    int nthreads() const { return P.threads > 0 ? P.threads : std::max(1, (int)std::thread::hardware_concurrency()); }

    double stepAt(int level) const { return step0 * std::pow(2.0, level); }
    int numAngle(int level) const {
        double st = stepAt(level);
        return std::max(1, (int)std::floor(P.angleExtent / st + 0.5));
    }
    double angleAt(int level, int ai) const { return normAngle(P.angleStart + ai * stepAt(level), P.angleStart, P.angleExtent); }

    // 缩放网格: 与角度同理遂层加倍, 锚点在 [scaleMin, scaleMax] 中点
    double stepS0 = 0.02;  // 第 0 层缩放步长 (创建时自动计算)
    bool flipDir = false;  // PolarityOpposite: 模型方向已取反 (评分按"相同"处理, 极性判定时还原)
    double scaleStepAt(int level) const { return stepS0 * std::pow(2.0, level); }
    std::vector<double> scaleGrid(int level) const {
        if (!P.useScale) return {1.0};
        double mid = 0.5 * (P.scaleMin + P.scaleMax);
        double st = scaleStepAt(level);
        int kmin = (int)std::ceil((P.scaleMin - mid) / st - 1e-9);
        int kmax = (int)std::floor((P.scaleMax - mid) / st + 1e-9);
        std::vector<double> g;
        if (kmax < kmin) { g.push_back(std::min(P.scaleMax, std::max(P.scaleMin, mid))); return g; }
        for (int k = kmin; k <= kmax; ++k) g.push_back(mid + k * st);
        return g;
    }
    double clampScale(double s) const { return P.useScale ? std::min(P.scaleMax, std::max(P.scaleMin, s)) : 1.0; }

    void buildRotNN(const Level& l, double thetaRad, double s, RotNN& out, int Wp, int capN = -1) const {
        int n = (capN > 0 && capN < l.n) ? capN : l.n;
        out.n = n;
        out.ix.resize(n); out.iy.resize(n);
        out.off.resize(n);
        out.dx.resize(n); out.dy.resize(n);
        const float cs = (float)std::cos(thetaRad) * (float)s;
        const float sn = (float)std::sin(thetaRad) * (float)s;
        for (int i = 0; i < n; ++i) {
            float px = l.px[i], py = l.py[i];
            int rx = (int)lrintf(cs * px - sn * py);
            int ry = (int)lrintf(sn * px + cs * py);
            out.ix[i] = (int16_t)rx;
            out.iy[i] = (int16_t)ry;
            out.off[i] = (int32_t)ry * Wp + rx;
            float dxv = l.dx[i], dyv = l.dy[i];
            out.dx[i] = cs / (float)s * dxv - sn / (float)s * dyv;  // 方向只旋转不缩放
            out.dy[i] = sn / (float)s * dxv + cs / (float)s * dyv;
        }
        // 归一化方向 (旋转保范, 此处仅消除浮点误差)
        for (int i = 0; i < n; ++i) {
            float m = std::sqrt(out.dx[i] * out.dx[i] + out.dy[i] * out.dy[i]);
            if (m > 1e-6f) { out.dx[i] /= m; out.dy[i] /= m; }
        }
    }
    void buildRotF(const Level& l, double thetaRad, double s, RotF& out, int capN = -1) const {
        int n = (capN > 0 && capN < l.n) ? capN : l.n;
        out.n = n;
        out.px.resize(n); out.py.resize(n);
        out.dx.resize(n); out.dy.resize(n);
        const float cs = (float)std::cos(thetaRad), sn = (float)std::sin(thetaRad);
        for (int i = 0; i < n; ++i) {
            float px = l.px[i], py = l.py[i];
            out.px[i] = (float)s * (cs * px - sn * py);
            out.py[i] = (float)s * (sn * px + cs * py);
            float dxv = l.dx[i], dyv = l.dy[i];
            out.dx[i] = cs * dxv - sn * dyv;
            out.dy[i] = sn * dxv + cs * dyv;
        }
    }
};

// ---------------- 评分核 ----------------
// 模板参数 kAbs 对应极性"任意" (PolarityIgnore): 逐点取 |dot|, 方向相反同样计分。
// kAbs=false 即原评分内核 (max(0, dot)), 指令序列与算术逐位不变 —— "相同"极性直接走它,
// "相反"极性在建模时把模型方向取反后同样走它。
// 早期终止: 每 8 点检查一次"部分和均值", 低于 ref-margin 立即放弃。
// 背景/杂乱位置的均值在 8~16 点即收敛到噪声水平 (~0.05~0.25), 远早于跑完全部点;
// margin 随点数增加而收紧 (前 8 点波动大, 放宽到 0.25), 保证真匹配不会被误杀。
static inline float abortMargin(int c) {
    if (c <= 8)  return 0.25f;
    if (c <= 16) return 0.18f;
    if (c <= 32) return 0.14f;
    if (c <= 64) return 0.12f;
    return 0.10f;
}

// ---------------- AVX2 辅助 (需在使用前定义) ----------------
#ifdef SM_X86
// 标准 SSE3 水平求和: v=[a,b,c,d] -> a+b+c+d
SM_TARGET_SSE3
static inline float hsum128(__m128 v) {
    __m128 shuf = _mm_movehdup_ps(v);        // [b,b,d,d]
    __m128 sums = _mm_add_ps(v, shuf);       // [a+b, *, c+d, *]
    shuf        = _mm_movehl_ps(shuf, sums); // [c+d, *, *, *]
    sums        = _mm_add_ss(sums, shuf);    // (a+b)+(c+d)
    return _mm_cvtss_f32(sums);
}
#endif

// 带边界检查版 (原图层整数粗定位用, 字段未加 pad)
// AVX2: clamp+mask gather —— 越界索引 clamp 到合法域后用比较掩码将贡献置零,
// 分数语义与标量版完全一致 (越界点按 0 分计入分母 n)。
#ifdef SM_X86
template <bool kAbs>
SM_TARGET_AVX2
static inline float scoreSafeAVX2(const GradField& g, const RotNN& m, int tx, int ty, float ref, bool* aborted) {
    const int n = m.n;
    const int32_t* __restrict off = m.off.data();
    const float* __restrict mdx = m.dx.data();
    const float* __restrict mdy = m.dy.data();
    const float* __restrict gdx = g.dx.data();
    const float* __restrict gdy = g.dy.data();
    const __m256i vbase = _mm256_set1_epi32(ty * g.w + tx);
    const __m256i vmaxIdx = _mm256_set1_epi32(g.w * g.h - 1);
    const __m256i vzeroi = _mm256_setzero_si256();
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vsign = _mm256_set1_ps(-0.0f);   // 符号位掩码: andnot 后 = |d|
    __m256 vsum = vzero;
    float tail = 0.f;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i vidx = _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(off + i)), vbase);
        // clamp 到 [0, w*h-1] 并记录合法性掩码
        const __m256i vcl = _mm256_max_epi32(_mm256_min_epi32(vidx, vmaxIdx), vzeroi);
        const __m256i vmask = _mm256_cmpeq_epi32(vidx, vcl);
        const __m256 vgx = _mm256_i32gather_ps(gdx, vcl, 4);
        const __m256 vgy = _mm256_i32gather_ps(gdy, vcl, 4);
        __m256 vd = _mm256_mul_ps(_mm256_loadu_ps(mdx + i), vgx);
        vd = _mm256_fmadd_ps(_mm256_loadu_ps(mdy + i), vgy, vd);
        if constexpr (kAbs) vd = _mm256_andnot_ps(vsign, vd);   // 极性"任意": |dot| (清符号位)
        vd = _mm256_and_ps(_mm256_max_ps(vd, vzero), _mm256_castsi256_ps(vmask));
        vsum = _mm256_add_ps(vsum, vd);
        const int c = i + 8;
        const float s = hsum128(_mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1)));
        if (s < (float)c * (ref - abortMargin(c))) { *aborted = true; return -1.f; }
    }
    for (; i < n; ++i) {
        const int x = tx + (int)m.ix[i], y = ty + (int)m.iy[i];
        if ((unsigned)x < (unsigned)g.w && (unsigned)y < (unsigned)g.h) {
            const size_t k = (size_t)y * g.w + x;
            const float d = mdx[i] * gdx[k] + mdy[i] * gdy[k];
            if constexpr (kAbs) tail += std::fabs(d);
            else if (d > 0.f) tail += d;
        }
    }
    *aborted = false;
    return (hsum128(_mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1))) + tail) / (float)n;
}
#endif
template <bool kAbs>
static inline float scoreSafe(const GradField& g, const RotNN& m, int tx, int ty, float ref, bool* aborted) {
#ifdef SM_X86
    static const bool kAVX2 = !std::getenv("SM_NO_AVX2") && detail::cpuHasAVX2FMA();
    if (kAVX2) return scoreSafeAVX2<kAbs>(g, m, tx, ty, ref, aborted);
#endif
    const int n = m.n;
    const int16_t* __restrict ix = m.ix.data();
    const int16_t* __restrict iy = m.iy.data();
    const float* __restrict mdx = m.dx.data();
    const float* __restrict mdy = m.dy.data();
    const float* __restrict gdx = g.dx.data();
    const float* __restrict gdy = g.dy.data();
    const int w = g.w, h = g.h;
    float sum = 0.f;
    for (int i = 0; i < n; ++i) {
        const int x = tx + ix[i], y = ty + iy[i];
        if ((unsigned)x < (unsigned)w && (unsigned)y < (unsigned)h) {
            const size_t k = (size_t)y * w + x;
            const float d = mdx[i] * gdx[k] + mdy[i] * gdy[k];
            if constexpr (kAbs) sum += std::fabs(d);
            else if (d > 0.f) sum += d;  // 负值截断 -> 抗遮挡/抗杂乱
        }
        if ((i & 7) == 7) {
            const int c = i + 1;
            if (sum < (float)c * (ref - abortMargin(c))) { *aborted = true; return -1.f; }
        }
    }
    *aborted = false;
    return sum / (float)n;
}

// 无边界检查版 (金字塔层字段已加 pad, off[] 预计算) —— 顶层扫描/精化层主力内核
template <bool kAbs>
static inline float scorePadScalar(const GradField& g, const RotNN& m, int base, float ref, bool* aborted) {
    const int n = m.n;
    const int32_t* __restrict off = m.off.data();
    const float* __restrict mdx = m.dx.data();
    const float* __restrict mdy = m.dy.data();
    const float* __restrict gdx = g.dx.data();
    const float* __restrict gdy = g.dy.data();
    float sum = 0.f;
    int i = 0;
    for (; i < n; ++i) {
        const size_t k = (size_t)(base + off[i]);
        const float d = mdx[i] * gdx[k] + mdy[i] * gdy[k];
        if constexpr (kAbs) sum += std::fabs(d);
        else if (d > 0.f) sum += d;
        if ((i & 7) == 7) {
            const int c = i + 1;
            if (sum < (float)c * (ref - abortMargin(c))) { *aborted = true; return -1.f; }
        }
    }
    *aborted = false;
    return sum / (float)n;
}

// 完整评分 (padded, 无提前终止) —— 区分度分析/需要精确名次时使用
template <bool kAbs>
static inline float scoreFullPad(const GradField& g, const RotNN& m, int base) {
    const int n = m.n;
    const int32_t* __restrict off = m.off.data();
    const float* __restrict mdx = m.dx.data();
    const float* __restrict mdy = m.dy.data();
    const float* __restrict gdx = g.dx.data();
    const float* __restrict gdy = g.dy.data();
    float sum = 0.f;
    for (int i = 0; i < n; ++i) {
        const size_t k = (size_t)(base + off[i]);
        const float d = mdx[i] * gdx[k] + mdy[i] * gdy[k];
        if constexpr (kAbs) sum += std::fabs(d);
        else if (d > 0.f) sum += d;
    }
    return sum / (float)n;
}

#ifdef SM_X86
// AVX2 gather + FMA 版 scorePad: 8 点/迭代, 运行时 CPU 检测后启用
template <bool kAbs>
SM_TARGET_AVX2
static inline float scorePadAVX2(const GradField& g, const RotNN& m, int base, float ref, bool* aborted) {
    const int n = m.n;
    const int32_t* __restrict off = m.off.data();
    const float* __restrict mdx = m.dx.data();
    const float* __restrict mdy = m.dy.data();
    const float* __restrict gdx = g.dx.data();
    const float* __restrict gdy = g.dy.data();
    const __m256i vbase = _mm256_set1_epi32(base);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vsign = _mm256_set1_ps(-0.0f);   // 符号位掩码: andnot 后 = |d|
    __m256 vsum = vzero;
    float tail = 0.f;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i vidx = _mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(off + i)), vbase);
        const __m256 vgx = _mm256_i32gather_ps(gdx, vidx, 4);
        const __m256 vgy = _mm256_i32gather_ps(gdy, vidx, 4);
        __m256 vd = _mm256_mul_ps(_mm256_loadu_ps(mdx + i), vgx);
        vd = _mm256_fmadd_ps(_mm256_loadu_ps(mdy + i), vgy, vd);
        if constexpr (kAbs) vd = _mm256_andnot_ps(vsign, vd);   // 极性"任意": |dot| (清符号位)
        vsum = _mm256_add_ps(vsum, _mm256_max_ps(vd, vzero));
        const int c = i + 8;
        const float s = hsum128(_mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1)));
        if (s < (float)c * (ref - abortMargin(c))) { *aborted = true; return -1.f; }
    }
    for (; i < n; ++i) {
        const size_t k = (size_t)(base + off[i]);
        const float d = mdx[i] * gdx[k] + mdy[i] * gdy[k];
        if constexpr (kAbs) tail += std::fabs(d);
        else if (d > 0.f) tail += d;
    }
    *aborted = false;
    return (hsum128(_mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1))) + tail) / (float)n;
}
#endif

// 分发: 优先 AVX2, 否则标量 (环境变量 SM_NO_AVX2=1 可强制标量, 用于 A/B 验证)
template <bool kAbs>
static float scorePad(const GradField& g, const RotNN& m, int base, float ref, bool* aborted) {
#ifdef SM_X86
    static const bool kAVX2 = !std::getenv("SM_NO_AVX2") && detail::cpuHasAVX2FMA();
    if (kAVX2) return scorePadAVX2<kAbs>(g, m, base, ref, aborted);
#endif
    return scorePadScalar<kAbs>(g, m, base, ref, aborted);
}

// ---------------- 顶层行扫累加评分 (借鉴 LINEMOD similarity 的累加图思想) ----------------
// 旧内核: 逐位置评分 (每位置一次 gather 加载 40 点) -> gather 延迟主导。
// 新内核: 点主序。固定一个 (角度,缩放) 组合, 让每个模型点对整张累加图做一次
//   "平移行加法": 源地址在行内连续 (tx 与 tx+1 的梯度地址差 1), 可以用连续
//   _mm256_loadu_ps 代替 gather, 且无分支无早退; 全部点加完后在 acc 图上找峰。
// 分数语义与逐位置评分完全一致 (sum of max(0, dot)/n), 仅计算顺序不同。
// 顶层字段极小 (如 91x74 = 6.5KB), 整个 acc 图驻留 L1 缓存, 带宽不是瓶颈。
//
// 行内寄存器累加 (v2): 旧版每点对 acc 做整图读-改-写, (ty,tx) 上形成长度 n 的
//   store->load 转发依赖链 (延迟 ~10 周期/点)。v2 改为行主序: 每行用 ymm 寄存器
//   累加全部 n 个点的贡献, 整行只写一次 —— 依赖链变成可并行的 FMA 吞吐,
//   且省掉 acc 的全部中间读写。输出元素仍按 j 升序累加, 与旧版逐位一致。
//
// 安全性: 源行/列由 padTop 保证 (padTop >= rTop*1.1 + 3 > rTop + 1), 因此
//   (ty+padTop+iy) in [padTop-rTop, padTop+H0-1+rTop] 恒在 [0, g.h) 内,
//   列同理 -> 免边界检查。调用方必须维持该 pad 约定 (find() 中已满足)。
#if defined(SM_X86)
template <bool kAbs>
SM_TARGET_AVX2
static void scanTopRowAVX2(const GradField& g, const RotNN& m, int padTop,
                           int W0, int H0, std::vector<float>& acc) {
    const int Wp = g.w;
    const int n = m.n;
    const int16_t* __restrict ixv = m.ix.data();
    const int16_t* __restrict iyv = m.iy.data();
    const float* __restrict mdx = m.dx.data();
    const float* __restrict mdy = m.dy.data();
    const float* __restrict gdx = g.dx.data();
    const float* __restrict gdy = g.dy.data();
    acc.assign((size_t)W0 * H0, 0.f);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vsign = _mm256_set1_ps(-0.0f);   // 符号位掩码: andnot 后 = |d|
    constexpr int NB = 8;             // 每块 8 个 ymm 累加器 = 64 列 (16 个 ymm 寄存器内)
    const int CW = NB * 8;            // 块宽 64 列
    for (int ty = 0; ty < H0; ++ty) {
        float* a = acc.data() + (size_t)ty * W0;
        // 列分块 (W0 > 64 时字段行重读, 顶层 W0 通常 <= 64)
        for (int xb = 0; xb < W0; xb += CW) {
            const int wcol = std::min(CW, W0 - xb);
            const int nfull = wcol / 8;
            __m256 v[NB];
            for (int b = 0; b < nfull; ++b) v[b] = vzero;
            float tail[NB * 8] = {};   // 尾列 (<8) 标量累加
            for (int j = 0; j < n; ++j) {
                const float ax = mdx[j], ay = mdy[j];
                const __m256 vax = _mm256_set1_ps(ax);
                const __m256 vay = _mm256_set1_ps(ay);
                const size_t src = (size_t)(padTop + iyv[j] + ty) * Wp + padTop + ixv[j] + xb;
                const float* s1 = gdx + src;
                const float* s2 = gdy + src;
                for (int b = 0; b < nfull; ++b) {
                    __m256 d = _mm256_mul_ps(vax, _mm256_loadu_ps(s1 + 8 * b));
                    d = _mm256_fmadd_ps(vay, _mm256_loadu_ps(s2 + 8 * b), d);
                    if constexpr (kAbs) d = _mm256_andnot_ps(vsign, d);   // 极性"任意": |dot| (清符号位)
                    else d = _mm256_max_ps(d, vzero);
                    v[b] = _mm256_add_ps(v[b], d);
                }
                for (int c = nfull * 8; c < wcol; ++c) {
                    const float d = ax * s1[c] + ay * s2[c];
                    if constexpr (kAbs) tail[c - nfull * 8] += std::fabs(d);
                    else tail[c - nfull * 8] += d > 0.f ? d : 0.f;
                }
            }
            for (int b = 0; b < nfull; ++b) _mm256_storeu_ps(a + xb + 8 * b, v[b]);
            for (int c = nfull * 8; c < wcol; ++c) a[xb + c] = tail[c - nfull * 8];
        }
    }
}
#endif
template <bool kAbs>
static void scanTopRowScalar(const GradField& g, const RotNN& m, int padTop,
                             int W0, int H0, std::vector<float>& acc) {
    const int Wp = g.w;
    const int n = m.n;
    const int16_t* __restrict ixv = m.ix.data();
    const int16_t* __restrict iyv = m.iy.data();
    const float* __restrict mdx = m.dx.data();
    const float* __restrict mdy = m.dy.data();
    const float* __restrict gdx = g.dx.data();
    const float* __restrict gdy = g.dy.data();
    acc.assign((size_t)W0 * H0, 0.f);
    for (int j = 0; j < n; ++j) {
        const int iy = iyv[j], ix = ixv[j];
        const float ax = mdx[j], ay = mdy[j];
        const int srcRow0 = padTop + iy;
        const int srcCol0 = padTop + ix;
        for (int ty = 0; ty < H0; ++ty) {
            const float* s1 = gdx + (size_t)(srcRow0 + ty) * Wp + srcCol0;
            const float* s2 = gdy + (size_t)(srcRow0 + ty) * Wp + srcCol0;
            float* a = acc.data() + (size_t)ty * W0;
            for (int tx = 0; tx < W0; ++tx) {
                const float d = ax * s1[tx] + ay * s2[tx];
                if constexpr (kAbs) a[tx] += std::fabs(d);
                else if (d > 0.f) a[tx] += d;
            }
        }
    }
}
template <bool kAbs>
static void scanTopRow(const GradField& g, const RotNN& m, int padTop,
                       int W0, int H0, std::vector<float>& acc) {
#ifdef SM_X86
    static const bool kAVX2 = !std::getenv("SM_NO_AVX2") && detail::cpuHasAVX2FMA();
    if (kAVX2) return scanTopRowAVX2<kAbs>(g, m, padTop, W0, H0, acc);
#endif
    return scanTopRowScalar<kAbs>(g, m, padTop, W0, H0, acc);
}

// 字段加 pad 零边界 (供免边界检查内核使用)
static void padField(const GradField& in, int pad, GradField& out) {
    const int wp = in.w + 2 * pad, hp = in.h + 2 * pad;
    out.w = wp; out.h = hp;
    out.dx.assign((size_t)wp * hp, 0.f);
    out.dy.assign((size_t)wp * hp, 0.f);
    out.mag.clear();
    for (int y = 0; y < in.h; ++y) {
        std::memcpy(&out.dx[(size_t)(y + pad) * wp + pad], &in.dx[(size_t)y * in.w], sizeof(float) * in.w);
        std::memcpy(&out.dy[(size_t)(y + pad) * wp + pad], &in.dy[(size_t)y * in.w], sizeof(float) * in.w);
    }
}

// 双线性评分 (原图层亚像素)
// 注: 曾试过 AVX2 gather 版 (8 点/批), 结果逐位一致但耗时无改善甚至略慢——
// 模型点随机分布使 gather 延迟主导, 且此阶段仅占全帧 ~10%, 故保留标量版。
template <bool kAbs>
static float scoreBilinear(const GradField& g, const RotF& m, float tx, float ty) {
    const int n = m.n;
    const float* __restrict px = m.px.data();
    const float* __restrict py = m.py.data();
    const float* __restrict mdx = m.dx.data();
    const float* __restrict mdy = m.dy.data();
    float sum = 0.f;
    for (int i = 0; i < n; ++i) {
        const float x = tx + px[i], y = ty + py[i];
        const float gx = bilinear(g.dx.data(), g.w, g.h, x, y);
        const float gy = bilinear(g.dy.data(), g.w, g.h, x, y);
        const float d = mdx[i] * gx + mdy[i] * gy;
        if constexpr (kAbs) sum += std::fabs(d);
        else if (d > 0.f) sum += d;
    }
    return sum / (float)n;
}

// 候选去重 NMS (层内): 平移±1px, 角度±0.75步长, 缩放±0.75步长
// 窗口收紧到半个格点左右: 金字塔粗层判别力有限, 两个得分接近但不同的峰
// (例如缩放格点两侧) 都必须存活到下一层精化, 否则会丢掉真实候选
// tailMax > 0 时继续向后走: 前 maxKeep 个进 kept (主候选池), 其后按同一去重窗口
// 最多再收 tailMax 个去重后的落选候选进 *tail —— 弱对比度目标常被强纹理杂波
// 压到顶层百名开外, 这些落选者交由尾部的下一层稀疏探测复核 (见 findCoreT)。
static std::vector<Cand> nmsCands(std::vector<Cand>& cands, float stepA, float stepS, int maxKeep,
                                  std::vector<Cand>* tail = nullptr, int tailMax = 0) {
    auto cmp = [](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.x != b.x) return a.x < b.x;
        return a.y < b.y;
    };
    auto close = [](const Cand& a, const Cand& b, float dA, float dS, float wx, float wy) {
        return std::fabs(a.x - b.x) <= wx && std::fabs(a.y - b.y) <= wy &&
               angDiffDeg(a.ang, b.ang) <= dA && std::fabs(a.scale - b.scale) <= dS;
    };
    std::vector<Cand> kept;
    const size_t n = cands.size();
    if (n == 0) return kept;
    const float dA = 0.75f * stepA, dS = 0.75f * stepS + 1e-4f;
    const bool wantTail = (tail && tailMax > 0);
    // 大输入 (杂波场景顶层可达数万候选) 分块部分排序: 先只对前缀 partial_sort 并去重
    // 扫描, kept+tail 收集满即停; 未满再扩大前缀续扫。partial_sort 扩大前缀时已排序
    // 部分保持不变 (同为全局 top-k), 准入顺序与整堆排序逐位一致。典型帧第一个前缀
    // (约 need*4) 内即收集满, 免整堆 O(n log n) 排序。
    const size_t need = (size_t)maxKeep + (wantTail ? tailMax : 0);
    const size_t chunk = std::max<size_t>(need * 4, 4096);
    const bool chunked = n > chunk * 2;
    // 空间网格去重: 数万候选 × 千级池的线性去重是主要开销 (实测 3ms+/帧);
    // 4px 格 + 3x3 邻域把每次窗口查询从 O(池大小) 降到 O(格内条目)。
    // 只覆盖 kept/tail 两种追加型池; 查询窗口最大 ±2px < 格宽+邻域, 不漏配。
    const bool useGrid = wantTail && n > 2048;
    int gw = 0, gh = 0;
    std::vector<std::vector<std::pair<int8_t, int32_t>>> grid;   // (0=kept,1=tail, 池内下标)
    if (useGrid) {
        int mx = 0, my = 0;
        for (const Cand& c : cands) {
            const int ix = (int)c.x, iy = (int)c.y;
            if (ix > mx) mx = ix;
            if (iy > my) my = iy;
        }
        const int CS = 4;
        gw = mx / CS + 2; gh = my / CS + 2;
        grid.assign((size_t)gw * gh, {});
    }
    auto gridQuery = [&](const Cand& c, float dAv, float dSv, float wx, float wy,
                         bool chkKept, bool chkTail) -> bool {
        const int CS = 4;
        const int cx = std::min(gw - 1, (int)c.x / CS), cy = std::min(gh - 1, (int)c.y / CS);
        for (int gy2 = std::max(0, cy - 1); gy2 <= std::min(gh - 1, cy + 1); ++gy2)
            for (int gx2 = std::max(0, cx - 1); gx2 <= std::min(gw - 1, cx + 1); ++gx2)
                for (const auto& e : grid[(size_t)gy2 * gw + gx2]) {
                    if (e.first == 0) {
                        if (chkKept && close(c, kept[e.second], dAv, dSv, wx, wy)) return true;
                    } else {
                        if (chkTail && close(c, (*tail)[e.second], dAv, dSv, wx, wy)) return true;
                    }
                }
        return false;
    };
    auto gridInsert = [&](int pool, int idx) {
        const Cand& c = (pool == 0) ? kept[idx] : (*tail)[idx];
        const int CS = 4;
        const int cx = std::min(gw - 1, (int)c.x / CS), cy = std::min(gh - 1, (int)c.y / CS);
        grid[(size_t)cy * gw + cx].emplace_back((int8_t)pool, (int32_t)idx);
    };
    size_t sorted = 0, scanned = 0;
    bool done = false;
    while (!done) {
        size_t target;
        if (!chunked) {
            std::sort(cands.begin(), cands.end(), cmp);
            target = n;
        } else {
            target = (sorted == 0) ? std::min(chunk, n)
                                   : std::min(sorted * 4 < sorted ? n : sorted * 4, n);  // 防溢出
            if (target <= sorted) { std::sort(cands.begin(), cands.end(), cmp); target = n; }
            else std::partial_sort(cands.begin(), cands.begin() + (long)target, cands.end(), cmp);
        }
        sorted = target;
        for (; scanned < sorted; ++scanned) {
            const Cand& c = cands[scanned];
            bool dup;
            if (tail) {
                // 紧窗口 (±1px, ±1 步长): kept 与 tail 都查
                dup = useGrid ? gridQuery(c, dA, dS, 1.f, 1.f, true, true)
                              : false;
                if (!useGrid) {
                    for (const Cand& k : kept)
                        if (close(c, k, dA, dS, 1.f, 1.f)) { dup = true; break; }
                    if (!dup)
                        for (const Cand& k : *tail)
                            if (close(c, k, dA, dS, 1.f, 1.f)) { dup = true; break; }
                }
            } else {
                dup = false;
                for (const Cand& k : kept)
                    if (close(c, k, dA, dS, 1.f, 1.f)) { dup = true; break; }
            }
            if (!dup) {
                if ((int)kept.size() < maxKeep) {
                    kept.push_back(c);
                    if (useGrid) gridInsert(0, (int)kept.size() - 1);
                } else if (wantTail) {
                    // 尾部内部用更宽的去重窗口 (±2px, ±1.5 步长): 杂波峰簇在顶层散布
                    // 2-3px/多角度, 紧窗口几乎不合并 (实测 21K 原始 -> 21K 去重), 弱目标
                    // 的真实排名被簇内重复抬高; 宽窗口压缩杂波簇, 让出尾部名额。
                    bool dup2 = useGrid ? gridQuery(c, 1.5f * dA, dS, 2.f, 2.f, false, true)
                                        : false;
                    if (!dup2 && !useGrid) {
                        for (const Cand& k : *tail)
                            if (close(c, k, 1.5f * dA, dS, 2.f, 2.f)) { dup2 = true; break; }
                    }
                    if (!dup2) {
                        tail->push_back(c);
                        if (useGrid) gridInsert(1, (int)tail->size() - 1);
                        if ((int)tail->size() >= tailMax) { done = true; break; }
                    }
                } else {
                    done = true; break;
                }
            }
        }
        if (sorted >= n) done = true;
    }
    return kept;
}

// 抛物线顶点: 给定 (x-h, S1), (x, S2), (x+h, S3), 返回顶点偏移
static inline double parabolaOffset(double Sm, double S0, double Sp, double h, double clampAbs) {
    double denom = Sm - 2.0 * S0 + Sp;
    if (denom >= -1e-9) return 0.0;
    double d = 0.5 * h * (Sm - Sp) / denom;
    if (d > clampAbs) d = clampAbs;
    if (d < -clampAbs) d = -clampAbs;
    return d;
}

// ---------------- 匹配期搜索侧阈值自动推导 (ADR-0003) ----------------
// 对搜索图第 0 层做 σ=1 平滑梯度幅值统计, 取低分位数 P40 乘系数 1.5, 夹在 [1.0, 4.0]:
//   - 噪声大的图分位数高 -> 阈值自动抬高, 弱纹理不再污染评分底噪;
//   - 弱光/离焦图分位数低 -> 阈值自动降到底部, 保留弱梯度的方向信号。
// 模板上限 (弱对比度目标): 阈值同时不得超过模板自身最小对比度 minContrast 的 20%
//   —— 场景里目标的边缘不可能比模板对应边缘更 强, 阈值远超模板下限会把目标
//   本体清零 (浮雕/水印/低反差目标被强杂波淹没的根因之一)。下限用 P40×0.8
//   兑底, 保证强噪声图仍按噪声统计抬高阈值。
// 实测 (data/test): P40 在 0.7~1.75 之间, 推导值 1.04~2.62, 旧固定值 1.5 位于其中。
// 幅值直方图计数 (bin 宽 0.25, 覆盖 Sobel 幅值全域) 取代百万像素全排序, 每帧开销 <1ms。
// P40 直方图 -> 搜索阈值 (共享核心): bin 宽 0.25 覆盖 [0,1024) 幅值域
static float inferThrFromHist(const uint32_t* hist, int NB, uint64_t n, double tplMinContrast) {
    // P40: 累积计数到达 0.40*n 的 bin, 取 bin 中心为分位数估计
    const uint64_t target = (uint64_t)(n * 0.40 + 0.5);
    uint64_t acc = 0;
    int bi = 0;
    for (; bi < NB; ++bi) {
        acc += hist[bi];
        if (acc >= target) break;
    }
    if (bi >= NB) bi = NB - 1;
    const float p40 = (bi + 0.5f) * 0.25f;
    float thr = p40 * 1.5f;
    if (tplMinContrast > 0)
        thr = std::min(thr, std::max(p40 * 0.8f, (float)(tplMinContrast * 0.2)));
    return std::min(4.0f, std::max(1.0f, thr));
}

float inferSearchMinContrast(const Image8& img, double tplMinContrast) {
    if (img.data.empty() || img.w < 2 || img.h < 2) return 1.5f;
    // 全链缓冲按线程复用: 1921x1281 图每帧 5 个 ~10MB 临时缓冲的 mmap/munmap
    // + 缺页是本函数主要开销 (实测缺页成本与卷积计算同量级), 复用后免重新分配。
    static thread_local Image32f fBuf, gxBuf, gyBuf;
    toFloatInto(img, fBuf);
    smoothedGradients(fBuf, gxBuf, gyBuf);   // 内部已行级并行 (大图热点, 占本函数绝大部分耗时)
    enum { NB = 4096 };                       // [0, 1024) 幅值域, bin 宽 0.25
    std::vector<uint32_t> hist((size_t)NB, 0u);
    const size_t n = gxBuf.data.size();
    const float* gxp = gxBuf.data.data();
    const float* gyp = gyBuf.data.data();
    // 幅值直方图计数: 分块并行各自局部计数后归并 (百万像素全扫描的主要开销)
    const int nth = (n >= (1u << 16)) ? std::max(1, (int)std::thread::hardware_concurrency()) : 1;
    if (nth <= 1) {
        for (size_t i = 0; i < n; ++i) {
            const float m = std::sqrt(gxp[i] * gxp[i] + gyp[i] * gyp[i]);
            int b = (int)(m * 4.0f);
            hist[b < 0 ? 0 : (b >= NB ? NB - 1 : b)]++;
        }
    } else {
        std::vector<uint32_t> hists((size_t)NB * nth, 0u);
        parallelFor(nth, nth, [&](int tid, int) {
            uint32_t* hh = &hists[(size_t)tid * NB];
            const size_t chunk = (n + nth - 1) / nth;
            const size_t i0 = std::min(n, (size_t)tid * chunk), i1 = std::min(n, i0 + chunk);
            for (size_t i = i0; i < i1; ++i) {
                const float m = std::sqrt(gxp[i] * gxp[i] + gyp[i] * gyp[i]);
                int b = (int)(m * 4.0f);
                hh[b < 0 ? 0 : (b >= NB ? NB - 1 : b)]++;
            }
        });
        for (int t = 0; t < nth; ++t) {
            const uint32_t* hh = &hists[(size_t)t * NB];
            for (int b = 0; b < NB; ++b) hist[b] += hh[b];
        }
    }
    return inferThrFromHist(hist.data(), NB, (uint64_t)n, tplMinContrast);
}

// 从已建好的 L0 梯度场 mag 推导搜索阈值 (threshold=0 建场时 mag 保留全量幅值):
// 免 sqrt (mag 已是幅值), 免整图重复 toFloat/平滑 —— MultiMatcher 每帧主路径。
float inferSearchMinContrastFromMag(const std::vector<float>& magL0, double tplMinContrast) {
    const size_t n = magL0.size();
    if (n < 4) return 1.5f;
    enum { NB = 4096 };
    std::vector<uint32_t> hist((size_t)NB, 0u);
    const float* mp = magL0.data();
    const int nth = (n >= (1u << 16)) ? std::max(1, (int)std::thread::hardware_concurrency()) : 1;
    if (nth <= 1) {
        for (size_t i = 0; i < n; ++i) {
            int b = (int)(mp[i] * 4.0f);
            hist[b < 0 ? 0 : (b >= NB ? NB - 1 : b)]++;
        }
    } else {
        std::vector<uint32_t> hists((size_t)NB * nth, 0u);
        parallelFor(nth, nth, [&](int tid, int) {
            uint32_t* hh = &hists[(size_t)tid * NB];
            const size_t chunk = (n + nth - 1) / nth;
            const size_t i0 = std::min(n, (size_t)tid * chunk), i1 = std::min(n, i0 + chunk);
            for (size_t i = i0; i < i1; ++i) {
                int b = (int)(mp[i] * 4.0f);
                hh[b < 0 ? 0 : (b >= NB ? NB - 1 : b)]++;
            }
        });
        for (int t = 0; t < nth; ++t) {
            const uint32_t* hh = &hists[(size_t)t * NB];
            for (int b = 0; b < NB; ++b) hist[b] += hh[b];
        }
    }
    return inferThrFromHist(hist.data(), NB, (uint64_t)n, tplMinContrast);
}

// ---------------- 创建模版 ----------------
ShapeMatcher::ShapeMatcher() : impl_(new Impl()) {}
ShapeMatcher::~ShapeMatcher() = default;

bool ShapeMatcher::createModel(const Image8& templ, const Rect& roiIn, const MatcherParams& p, std::string* err) {
    Image8 noMask;
    return createModel(templ, roiIn, noMask, p, err);
}

bool ShapeMatcher::createModel(const Image8& templ, const Rect& roiIn, const Image8& templMaskIn,
                               const MatcherParams& p, std::string* err) {
    auto fail = [&](const std::string& msg) { if (err) *err = msg; return false; };
    if (p.polarity != PolaritySame && p.polarity != PolarityIgnore && p.polarity != PolarityOpposite)
        return fail("invalid polarity");
    Impl& I = *impl_;
    I.P = p;
    I.flipDir = (p.polarity == PolarityOpposite);   // "相反": 模型方向取反, 评分仍按"相同"进行
    I.roi = roiIn;
    if (!I.roi.valid()) I.roi = autoPartRoi(templ, 8);  // 自动 ROI: Otsu + 最大暗色连通域
    I.roi.x = std::max(0, I.roi.x);
    I.roi.y = std::max(0, I.roi.y);
    I.roi.w = std::min(templ.w - I.roi.x, I.roi.w);
    I.roi.h = std::min(templ.h - I.roi.y, I.roi.h);
    if (I.roi.w < 24 || I.roi.h < 24) return fail("ROI too small (<24px)");

    // ---- 模版掩膜 (模型侧 dysm): 裁剪到 ROI; 0=排除区域 ----
    Image8 tplMaskCrop;
    const bool hasMask = (templMaskIn.w == templ.w && templMaskIn.h == templ.h && !templMaskIn.data.empty());
    if (hasMask) {
        tplMaskCrop = Image8(I.roi.w, I.roi.h);
        for (int y = 0; y < I.roi.h; ++y)
            std::memcpy(&tplMaskCrop.data[(size_t)y * I.roi.w],
                        &templMaskIn.data[(size_t)(I.roi.y + y) * templMaskIn.w + I.roi.x], I.roi.w);
    }
    I.tplMask = std::move(tplMaskCrop);

    // ---- 模版侧掩膜金字塔 (惰性构建) + 特征点过滤 ----
    // min-pool 降采样: 粗层块仅当全部子像素均保留时才保留 (排除区不向粗层泄漏)
    // (提前定义: 自动参数推导、特征降档循环同样只看掩膜内像素, ADR-0003)
    std::vector<Image8> maskPyr;
    auto maskAt = [&](int level) -> const Image8& {
        while ((int)maskPyr.size() <= level) {
            if (maskPyr.empty()) { maskPyr.push_back(I.tplMask); continue; }
            const Image8& s = maskPyr.back();
            Image8 d((s.w + 1) / 2, (s.h + 1) / 2, 0);
            for (int y = 0; y < d.h; ++y)
                for (int x = 0; x < d.w; ++x) {
                    uint8_t v = 255;
                    if (2 * x < s.w && 2 * y < s.h) {
                        v = s.at(2 * x, 2 * y);
                        if (2 * x + 1 < s.w) v = std::min(v, s.at(2 * x + 1, 2 * y));
                        if (2 * y + 1 < s.h) v = std::min(v, s.at(2 * x, 2 * y + 1));
                        if (2 * x + 1 < s.w && 2 * y + 1 < s.h) v = std::min(v, s.at(2 * x + 1, 2 * y + 1));
                    } else {
                        v = 0;
                    }
                    d.data[(size_t)y * d.w + x] = v;
                }
            maskPyr.push_back(std::move(d));
        }
        return maskPyr[level];
    };
    auto filterByMask = [&](EdgePointSet& e, int level) {
        if (I.tplMask.data.empty()) return;
        const Image8& mk = maskAt(level);
        EdgePointSet ef;
        ef.x.reserve(e.size()); ef.y.reserve(e.size());
        ef.gx.reserve(e.size()); ef.gy.reserve(e.size()); ef.mag.reserve(e.size());
        for (size_t i = 0; i < e.size(); ++i) {
            const int px = e.x[i], py = e.y[i];
            if (px >= 0 && py >= 0 && px < mk.w && py < mk.h && mk.at(px, py) != 0) {
                ef.x.push_back(px); ef.y.push_back(py);
                ef.gx.push_back(e.gx[i]); ef.gy.push_back(e.gy[i]); ef.mag.push_back(e.mag[i]);
            }
        }
        e = std::move(ef);
    };

    // ---- 裁剪 + 金字塔层数 ----
    I.templCrop = Image8(I.roi.w, I.roi.h);
    for (int y = 0; y < I.roi.h; ++y)
        std::memcpy(&I.templCrop.data[(size_t)y * I.roi.w],
                    &templ.data[(size_t)(I.roi.y + y) * templ.w + I.roi.x], I.roi.w);
    I.templCropF = toFloat(I.templCrop);

    // ---- 自动参数 (VM 风格): 最小对比度 / 最短边缘段 由模版梯度分布计算 ----
    // 掩膜贯穿推导 (ADR-0003): 分位数统计只取识别区/排除区合成掩膜内的像素,
    // 被排除区域的干扰纹理不再影响模板侧阈值。
    bool mcAuto = false, melAuto = false;
    if (I.P.minContrast <= 0) {
        mcAuto = true;
        Image32f gx, gy;
        smoothedGradients(I.templCropF, gx, gy);
        std::vector<float> mags;
        mags.reserve(gx.data.size());
        for (size_t i = 0; i < gx.data.size(); ++i) {
            if (!I.tplMask.data.empty() && I.tplMask.data[i] == 0) continue;   // 掩膜外不参与
            mags.push_back(std::sqrt(gx.data[i] * gx.data[i] + gy.data[i] * gy.data[i]));
        }
        if (mags.empty()) return fail("template mask keeps no pixels");
        std::sort(mags.begin(), mags.end());
        // 强边缘像素集中在幅值分布尾部; 用 P90 的固定比例作门限, 随模版整体对比度自适应
        float m90 = mags[(size_t)((mags.size() - 1) * 0.90)];
        I.P.minContrast = std::min(60.0, std::max(5.0, 0.40 * (double)m90));
    }
    if (I.P.minEdgeLen <= 0) {
        melAuto = true;
        I.P.minEdgeLen = std::min(16, std::max(4, std::min(I.roi.w, I.roi.h) / 25));
    }

    int L = I.P.numLevels;
    if (L <= 0) {
        int minDim = std::min(I.roi.w, I.roi.h);
        L = 1;
        while (((minDim >> L) >= 12) && L < 7) ++L;
    }
    L = std::max(2, std::min(L, 7));
    while (L > 2 && (std::min(I.roi.w, I.roi.h) >> (L - 1)) < 4) --L;
    I.L = L;

    // ---- 金字塔 + 各层特征 ----
    std::vector<Image32f> pyr;
    buildPyramid(I.templCrop, pyr, I.L);
    I.lv.assign(I.L, Impl::Level());
    for (int l = 0; l < I.L; ++l) {
        I.lv[l].w = pyr[l].w;
        I.lv[l].h = pyr[l].h;
    }

    // 第 0 层特征点 -> 旋转中心(质心); 自动对比度时保证掩膜内有效特征点数量充足
    // (降档循环同样只在掩膜内重算, 排除区吃掉大部分特征时能正确触发降档)
    EdgePointSet e0 = cannyPoints(pyr[0], (float)I.P.minContrast, I.P.minEdgeLen);
    filterByMask(e0, 0);
    while (mcAuto && e0.size() < 300 && I.P.minContrast > 5.0) {
        I.P.minContrast = std::max(5.0, I.P.minContrast * 0.6);
        e0 = cannyPoints(pyr[0], (float)I.P.minContrast, I.P.minEdgeLen);
        filterByMask(e0, 0);
    }
    if (e0.size() < 30) return fail("template contrast too low (few edge points)");

    double cx = 0, cy = 0;
    for (size_t i = 0; i < e0.size(); ++i) { cx += e0.x[i]; cy += e0.y[i]; }
    cx /= (double)e0.size(); cy /= (double)e0.size();
    I.origin0x = cx; I.origin0y = cy;

    // 各层点数上限: L0 上限, 每层 x0.35 递减 (中间层只需可靠排序, 顶层只需粗假设)
    auto capAt = [&](int l) {
        int c = (int)(I.P.maxPointsL0 * std::pow(0.35, l));
        return std::max(40, c);
    };

    LCG rng(12345);
    double r0max = 0;
    for (int l = 0; l < I.L; ++l) {
        EdgePointSet e = (l == 0) ? std::move(e0) : cannyPoints(pyr[l], (float)I.P.minContrast, I.P.minEdgeLen);
        filterByMask(e, l);
        size_t cnt = e.size();
        if (cnt < 10 && l >= 2) {
            // 粗层点数枯竭: 掩膜/排除区吃掉了大部分模型, 有效尺寸撑不起这一层 (层数是按 ROI
            // 尺寸定的)。砍掉本层及更粗的层, 让层数退到有效尺寸能支撑的深度, 而不是整次建模失败。
            I.L = l;
            I.lv.resize(l);
            break;
        }
        if (cnt < 10) return fail("too few edge points at pyramid level");

        // 超上限时: 幅值降序 + 空间最小间距贪心抽样
        // (只取强点会导致聚集在最显著的内部特征上, 顶层/中间层判别力下降;
        //  空间分散保证覆盖整个零件含外轮廓, 这是金字塔粗层可靠排序的关键)
        std::vector<int> idx(cnt);
        for (size_t i = 0; i < cnt; ++i) idx[i] = (int)i;
        int cap = capAt(l);
        if ((int)cnt > cap) {
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return e.mag[a] > e.mag[b]; });
            const double md0 = 1.3 * std::sqrt((double)pyr[l].w * pyr[l].h / (double)cap);
            const int gw = std::max(1, (int)(pyr[l].w / md0) + 2);
            const int gh = std::max(1, (int)(pyr[l].h / md0) + 2);
            std::vector<std::vector<int>> buckets((size_t)gw * gh);
            std::vector<uint8_t> taken(cnt, 0);
            std::vector<int> sel;
            sel.reserve(cap);
            double md = md0;
            for (int pass = 0; (int)sel.size() < cap && pass < 4; ++pass, md *= 0.55) {
                for (int pi : idx) {
                    if ((int)sel.size() >= cap) break;
                    if (taken[pi]) continue;
                    const int gx = std::min(gw - 1, std::max(0, (int)(e.x[pi] / md0)));
                    const int gy = std::min(gh - 1, std::max(0, (int)(e.y[pi] / md0)));
                    bool ok = true;
                    for (int yy = std::max(0, gy - 1); ok && yy <= std::min(gh - 1, gy + 1); ++yy)
                        for (int xx = std::max(0, gx - 1); ok && xx <= std::min(gw - 1, gx + 1); ++xx)
                            for (int q : buckets[(size_t)yy * gw + xx]) {
                                const double ddx = (double)e.x[pi] - e.x[q];
                                const double ddy = (double)e.y[pi] - e.y[q];
                                if (ddx * ddx + ddy * ddy < md * md) { ok = false; break; }
                            }
                    if (ok) {
                        taken[pi] = 1;
                        sel.push_back(pi);
                        buckets[(size_t)gy * gw + gx].push_back(pi);
                    }
                }
            }
            idx.swap(sel);
        }
        // 相对旋转中心 (本层坐标: level-l 坐标 = level-0 坐标 / 2^l)
        double sc = std::pow(2.0, l);
        double oxl = I.origin0x / sc, oyl = I.origin0y / sc;
        Impl::Level& Lv = I.lv[l];
        Lv.n = (int)idx.size();
        Lv.px.resize(Lv.n); Lv.py.resize(Lv.n);
        Lv.dx.resize(Lv.n); Lv.dy.resize(Lv.n);
        for (int k = 0; k < Lv.n; ++k) {
            int i = idx[k];
            Lv.px[k] = (float)(e.x[i] - oxl);
            Lv.py[k] = (float)(e.y[i] - oyl);
            Lv.dx[k] = I.flipDir ? -e.gx[i] : e.gx[i];
            Lv.dy[k] = I.flipDir ? -e.gy[i] : e.gy[i];
        }
        // Fisher-Yates 确定性打乱 (统一索引置换, 保持 位置<->方向 配对关系)
        // -> 贪心评分的点序无空间偏差, 早期终止更有效
        std::vector<int> ord(Lv.n);
        for (int k = 0; k < Lv.n; ++k) ord[k] = k;
        for (int k = Lv.n - 1; k > 0; --k) std::swap(ord[k], ord[rng.next((uint32_t)k + 1)]);
        std::vector<float> tpx(Lv.n), tpy(Lv.n), tdx(Lv.n), tdy(Lv.n);
        for (int k = 0; k < Lv.n; ++k) {
            int j = ord[k];
            tpx[k] = Lv.px[j]; tpy[k] = Lv.py[j];
            tdx[k] = Lv.dx[j]; tdy[k] = Lv.dy[j];
        }
        Lv.px.swap(tpx); Lv.py.swap(tpy); Lv.dx.swap(tdx); Lv.dy.swap(tdy);

        if (l == 0) {
            for (int k = 0; k < Lv.n; ++k)
                r0max = std::max(r0max, std::sqrt((double)Lv.px[k] * Lv.px[k] + (double)Lv.py[k] * Lv.py[k]));
            for (int k = 0; k < std::min(Lv.n, 20000); ++k)
                I.debugPts0.emplace_back(Lv.px[k] + (float)oxl, Lv.py[k] + (float)oyl);
        }
    }
    I.diameter = 2.0 * r0max;

    // 顶层特征点过少会降低顶层粗假设可靠性: 逐层递减层数 (每上一层点数约 x0.35)
    while (I.L > 2 && I.lv[I.L - 1].n < 20) {
        --I.L;
        I.lv.resize(I.L);
    }

    // ---- 角度/缩放步长自动计算 ----
    // 角度: 顶层允许步长由特征最大旋转位移 <1px 反推: dtheta = atan(2*sqrt(3)/(3*r_top))
    if (I.P.angleStepDeg <= 0) {
        double rTop = std::max(4.0, r0max / std::pow(2.0, I.L - 1));
        double stepTop = rad2deg(std::atan(2.0 * std::sqrt(3.0) / (3.0 * rTop)));
        if (!I.P.precise) stepTop *= 1.6;   // 快速模式: 更粗的顶层角度步长
        stepTop = std::min(12.0, std::max(2.0, stepTop));
        I.step0 = stepTop / std::pow(2.0, I.L - 1);
    } else {
        I.step0 = I.P.angleStepDeg;
    }
    // 缩放: 第 0 层步长使最外缘特征位移 < 1.5px: ds0 = 1.5/r0 (遂层加倍)
    if (!I.P.useScale) {
        I.stepS0 = 1.0;
    } else if (I.P.scaleStep <= 0) {
        I.stepS0 = std::min(0.02, std::max(0.002, 1.5 / std::max(r0max, 20.0)));
    } else {
        I.stepS0 = I.P.scaleStep;
    }

    // ---- 区分度分析: 模版图上随机错位位姿的得分分布 -> 建议最小分数 ----
    // 原理: 错误位姿的得分反映背景/杂乱的相似度噪声水平, minScore 应高于噪声上限
    // 掩膜贯穿 (ADR-0003): 梯度场在掩膜外清零、撒点只落掩膜内 —— 被排除区域的
    // 干扰纹理不再抬高背景噪声统计与建议最小分数; 无掩膜时行为与掩膜前一致。
    {
        const int topL = I.L - 1;
        // 训练期看不到真实搜索图: 自匹配用内部固定回退值 1.5 (不是用户参数, 见 ADR-0003)
        const float sThr = I.P.searchMinContrast > 0 ? (float)I.P.searchMinContrast : 1.5f;
        GradField tf0, tf;
        gradientField(pyr[topL], sThr, tf0, false);
        const Image8& maskTop = (I.tplMask.data.empty() || I.tplMask.w <= 0)
                                    ? Image8() : maskAt(topL);
        if (!maskTop.data.empty()) {
            // 掩膜外梯度置零 (min-pool 金字塔保证排除区不向粗层泄漏)
            for (int y = 0; y < tf0.h && y < maskTop.h; ++y)
                for (int x = 0; x < tf0.w && x < maskTop.w; ++x)
                    if (maskTop.at(x, y) == 0) { tf0.dx[(size_t)y * tf0.w + x] = 0.f; tf0.dy[(size_t)y * tf0.w + x] = 0.f; }
        }
        const int padT = (int)std::ceil(r0max / std::pow(2.0, topL) * 1.1) + 3;
        padField(tf0, padT, tf);
        const int W0 = tf.w - 2 * padT, H0 = tf.h - 2 * padT;
        const double rTop = std::max(4.0, r0max / std::pow(2.0, topL));
        const double oxT = I.origin0x / std::pow(2.0, topL), oyT = I.origin0y / std::pow(2.0, topL);
        const int nangT = I.numAngle(topL);
        LCG nrng(777);
        RotNN rot;
        std::vector<float> scores;
        scores.reserve(240);
        for (int k = 0; k < 600 && (int)scores.size() < 240; ++k) {
            const int tx = (int)nrng.next((uint32_t)W0);
            const int ty = (int)nrng.next((uint32_t)H0);
            // 背景噪声撒点只落掩膜内像素 (掩膜外已被清零, 落点必为空分数, 不代表背景噪声)
            if (!maskTop.data.empty() && (tx >= maskTop.w || ty >= maskTop.h || maskTop.at(tx, ty) == 0)) continue;
            const double ddx = tx - oxT, ddy = ty - oyT;
            if (ddx * ddx + ddy * ddy < 0.64 * rTop * rTop) continue;  // 排除真实位姿附近
            const double ang = I.angleAt(topL, (int)nrng.next((uint32_t)nangT));
            I.buildRotNN(I.lv[topL], deg2rad(ang), 1.0, rot, tf.w);
            // 噪声水平随极性口径而变 ("任意"取 |dot|, 背景均值约翻倍), 须用同一评分核统计
            const double sc = (p.polarity == PolarityIgnore)
                                  ? scoreFullPad<true>(tf, rot, (ty + padT) * tf.w + (tx + padT))
                                  : scoreFullPad<false>(tf, rot, (ty + padT) * tf.w + (tx + padT));
            scores.push_back((float)sc);
        }
        if (scores.size() >= 50) {
            std::sort(scores.begin(), scores.end());
            // 取较低 60% 作为背景噪声分布 (高分尾部是模版自身其他位置的重叠, 非噪声)
            const size_t n60 = std::max<size_t>(30, (size_t)(scores.size() * 0.6));
            double mu = 0;
            for (size_t i = 0; i < n60; ++i) mu += scores[i];
            mu /= (double)n60;
            double va = 0;
            for (size_t i = 0; i < n60; ++i) { const double d = scores[i] - mu; va += d * d; }
            const double sd = std::sqrt(va / (double)n60);
            I.rep.noiseMean = mu;
            I.rep.noiseStd = sd;
            I.rep.suggestMinScore = std::min(0.60, std::max(0.30, mu + 6.0 * sd + 0.05));
        } else {
            I.rep.suggestMinScore = 0.35;
        }
    }

    // ---- 鲁棒性自检 (借鉴 shape_based_matching/icp_refined 的退化自匹配选阈值思想) ----
    // 把模版图合成 3 档退化场景 (离焦模糊 + 暗光降对比), 用最终参数各跑一次自匹配,
    // 取真值位置上的最低得分。若退化下得分达不到区分度分析的建议阈值, 说明模板
    // 特征可能过拟合到模板图独有的高光/锐边, 按实际鲁棒水平下调建议 minScore;
    // 若鲁棒分极低 (<0.40) 且对比度是自动计算的, 降一档 minContrast 重建模板再测。
    // 掩膜贯穿 (ADR-0003): 退化图以模板掩膜作搜索侧屏蔽区域 —— 掩膜外像素不参与评分;
    // 真值位置用特征质心 origin0 而非 ROI 几何中心, 识别区偏心时仍能正确判定命中。
    if (p.robustCheck) {
        const double sig[3] = {1.2, 2.2, 3.2};
        const float alpha[3] = {0.75f, 0.50f, 0.35f};
        const double truthX = I.origin0x, truthY = I.origin0y;
        const double tol = std::max(8.0, I.diameter * 0.25);
        double robust = 1.0;
        for (int k = 0; k < 3; ++k) {
            Image32f src = toFloat(I.templCrop);
            Image32f blur;
            gaussBlur(src, blur, (float)sig[k]);
            Image8 deg(I.roi.w, I.roi.h);
            for (size_t i = 0; i < blur.data.size(); ++i) {
                float v = blur.data[i] * alpha[k];
                int iv = (int)(v + 0.5f);
                iv = std::min(255, std::max(0, iv));
                // 极性"相反"的模板对应的是亮度反转的场景: 自匹配图也必须反转, 否则自检恒为 0 分,
                // 既给出无意义的鲁棒分, 又会误触发下方的"降档重建"
                deg.data[i] = (uint8_t)(I.flipDir ? 255 - iv : iv);
            }
            MatcherParams fp = I.P;   // 继承角度/缩放搜索设置, 只覆盖自匹配行为参数
            fp.minScore = 0.12;       // 足够低以捕捉严重退化下的真实得分 (背景噪声≈0.05)
            fp.maxMatches = 3;
            fp.maxOverlap = 0.25;
            const std::vector<MatchResult> rs =
                I.tplMask.data.empty() ? find(deg, &fp) : find(deg, &fp, &I.tplMask);
            double best = 0;
            for (const MatchResult& r : rs) {
                // 命中判定用旋转中心 (特征质心) 的位置而非 ROI 中心
                const double d = std::sqrt((r.ox - truthX) * (r.ox - truthX) + (r.oy - truthY) * (r.oy - truthY));
                if (d < tol) best = std::max(best, r.score);
            }
            robust = std::min(robust, best);
        }
        I.rep.robustScore = robust;
        if (robust > 0 && robust < I.rep.suggestMinScore) {
            // 下调到鲁棒可达水平, 但不低于噪声上界 (避免阈值落入误检区)
            const double noiseFloor = I.rep.noiseMean + 4.0 * I.rep.noiseStd + 0.02;
            const double adj = std::max(std::max(0.30, noiseFloor), robust - 0.02);
            if (adj < I.rep.suggestMinScore) {
                I.rep.suggestMinScore = adj;
                I.rep.minScoreAdjusted = true;
            }
        }
        // 极低鲁棒分 + 自动对比度: 特征可能挤在少数高光边缘 -> 降档重建一次
        if (robust < 0.40 && mcAuto && I.P.minContrast > 5.0) {
            MatcherParams p2 = p;
            p2.minContrast = I.P.minContrast * 0.5;
            p2.robustCheck = true;
            // 重建必须带上原始掩膜: 丢了它, 排除区的特征点会在降档后重新混进模型
            return createModel(templ, I.roi, templMaskIn, p2, err);
        }
    }

    // ---- 自动参数报告 ----
    I.rep.roi = I.roi;
    I.rep.levels = I.L;
    I.rep.topW = pyr[I.L - 1].w;
    I.rep.topH = pyr[I.L - 1].h;
    I.rep.diameter = I.diameter;
    I.rep.angleStep0 = I.step0;
    I.rep.angleStepTop = I.stepAt(I.L - 1);
    I.rep.scaleStep0 = I.stepS0;
    I.rep.polarity = I.P.polarity;
    I.rep.minContrast = I.P.minContrast;
    I.rep.minEdgeLen = I.P.minEdgeLen;
    I.rep.maxPointsL0 = I.P.maxPointsL0;
    I.rep.pointsL0 = I.lv[0].n;
    I.rep.minContrastAuto = mcAuto;
    I.rep.minEdgeLenAuto = melAuto;
    // 搜索侧实际阈值: 建模期尚无真实搜索图, 记录训练期内部回退值 1.5;
    // 匹配期每次搜索后由 MultiMatcher 更新为实际采用值 (见 noteSearchMinContrast)
    I.rep.searchMinContrast = 1.5;
    return true;
}

// ---------------- 搜索侧屏蔽区域 (dysm) ----------------
// 屏蔽区域的梯度场置零: 屏蔽区内的搜索图梯度不参与评分, 与 VM 的"屏蔽区域"语义一致
// (位姿覆盖屏蔽区的比例越高, 得分越低)。掩膜金字塔用 max-pool 降采样 (任一子像素可搜
// 索即认为可搜索), 保证屏蔽区不向粗层过度扩张。
static Image8 maxPool2(const Image8& s) {
    Image8 d((s.w + 1) / 2, (s.h + 1) / 2, 0);
    for (int y = 0; y < d.h; ++y)
        for (int x = 0; x < d.w; ++x) {
            uint8_t v = 0;
            const int xs[2] = {2 * x, 2 * x + 1}, ys[2] = {2 * y, 2 * y + 1};
            for (int yy : ys)
                for (int xx : xs)
                    if (xx < s.w && yy < s.h) v = std::max(v, s.at(xx, yy));
            d.data[(size_t)y * d.w + x] = v;
        }
    return d;
}
static void applyDysmToFields(const Image8& dysm, std::vector<GradField>& fields,
                              const std::vector<int>& padOf, int L,
                              int refW, int refH, int lStart = 0) {
    if (dysm.data.empty() || dysm.w != refW || dysm.h != refH) return;  // 尺寸不符 -> 忽略
    std::vector<Image8> mp;
    mp.reserve(L);
    mp.push_back(dysm);
    for (int l = 1; l < L; ++l) mp.push_back(maxPool2(mp.back()));
    // lStart = 1: L0 已窗口化 (fields[0] 无全图缓冲), 屏蔽在 fillFieldWindowL0 内应用
    for (int l = lStart; l < L; ++l) {
        if (l >= (int)fields.size()) break;
        const Image8& mk = mp[l];
        GradField& f = fields[l];
        const int ox = (l >= 1) ? padOf[l] : 0, oy = ox;
        const int fw = f.w;
        for (int y = 0; y < mk.h && (y + oy) < f.h; ++y) {
            float* dxr = &f.dx[(size_t)(y + oy) * fw + ox];
            float* dyr = &f.dy[(size_t)(y + oy) * fw + ox];
            const uint8_t* mr = &mk.data[(size_t)y * mk.w];
            for (int x = 0; x < mk.w; ++x)
                if (mr[x] == 0) { dxr[x] = 0.f; dyr[x] = 0.f; }
        }
    }
}

void prepareSearch(const Image8& searchImg, int levels, double maxR0, float searchThr,
                   const Image8* dysm, PreparedSearch& out, double tplMinContrastForAuto) {
    int Ls = std::max(1, levels);
    while (Ls > 2 && (std::min(searchImg.w, searchImg.h) >> (Ls - 1)) < 4) --Ls;
    out.L = Ls;
    out.searchThr = searchThr;   // 实际采用值回写 (手动值或按图推导结果, ADR-0003)
    buildPyramid(searchImg, out.pyr, Ls);
    out.fields.resize(Ls);
    out.padOf.assign(Ls, 0);
    // L0 场窗口化: L0 场只被 level0 候选窗口采样与 evalPolarity 消费, L>=2 时
    // 不建全图场 (首帧后缓冲容量跨帧复用, 窗口外旧值不会被读); L==1 顶层即 L0,
    // 顶层穷尽扫描必须全图场。平滑缓存/窗口化标志/屏蔽指针一并写入 (ICP 精化后
    // evalPolarity 重算也要按窗口补场)。
    out.l0Windowed = (Ls >= 2);
    out.dysmShield = dysm;
    const bool autoThr = (searchThr <= 0);
    static const bool kProfPrep = std::getenv("SM_PROF_PREP") != nullptr;
    double _tq = kProfPrep ? nowMs() : 0;
    double _tPyr = 0, _tL0 = 0, _tInfer = 0, _tL14 = 0;
    if (!out.l0Windowed) {
        // L==1: 全图 L0 场 (旧路径)
        gradientField(out.pyr[0], autoThr ? 1.5f : searchThr, out.fields[0], false);
        if (kProfPrep) _tL0 = nowMs();
    } else if (autoThr) {
        // 自动阈值: 不建全图 L0 场 —— 直方图专用趟 (与旧 gradientField(withMag=true)
        // 的直方图逐位一致, 免 ~70MB/帧 的场写入+清零趟); 单趟流式, 平滑行环形
        // 缓冲不出线程 (免全图平滑中间缓冲的 DRAM 写+回读)。
        std::vector<uint32_t> hist;
        if (kProfPrep) _tPyr = nowMs();
        magHistogramL0(out.pyr[0], hist);
        if (kProfPrep) _tL0 = nowMs();
        out.searchThr = inferThrFromHist(hist.data(), SM_MAG_HIST_BINS,
                                         (uint64_t)out.pyr[0].w * out.pyr[0].h,
                                         tplMinContrastForAuto);
        if (kProfPrep) _tInfer = nowMs();
        out.fields[0].w = out.pyr[0].w;
        out.fields[0].h = out.pyr[0].h;
        out.fields[0].dx.clear();
        out.fields[0].dy.clear();
        out.fields[0].mag.clear();
    } else {
        // 手动阈值: 直接按 thr 窗口建场 (level0 前补齐), 这里只记尺寸
        out.fields[0].w = out.pyr[0].w;
        out.fields[0].h = out.pyr[0].h;
        out.fields[0].dx.clear();
        out.fields[0].dy.clear();
        out.fields[0].mag.clear();
    }
    for (int l = 1; l < Ls; ++l) {
        const int pad = (int)std::ceil(maxR0 / std::pow(2.0, l) * 1.1) + 3;
        gradientFieldPadded(out.pyr[l], out.searchThr, pad, out.fields[l]);
        out.padOf[l] = pad;
    }
    if (kProfPrep) _tL14 = nowMs();
    if (dysm) applyDysmToFields(*dysm, out.fields, out.padOf, Ls, searchImg.w, searchImg.h,
                                out.l0Windowed ? 1 : 0);
    if (kProfPrep) {
        // 分段计时的空档取值依赖路径, 统一用"距离上一时间戳"口径打印
        double tPrev = _tq;
        double tHistOrBuild = (_tL0 > 0) ? _tL0 - _tq : 0.0;
        if (out.l0Windowed && autoThr) tPrev = _tL0;   // hist 趟终点
        double tInfer = (_tInfer > 0) ? _tInfer - tPrev : 0.0;
        double tL14 = _tL14 - ((_tInfer > 0) ? _tInfer : (_tL0 > 0 ? _tL0 : _tq));
        std::printf("[profp] pyr: %.1f  L0(%s): %.1f  infer: %.2f  L1-4: %.1f  dysm: %.1f\n",
                    _tPyr - _tq, out.l0Windowed ? (autoThr ? "hist" : "skip") : "full",
                    tHistOrBuild, tInfer, tL14, nowMs() - _tL14);
    }
}

// ---------------- 搜索匹配 ----------------
// 搜索行为参数合并: fp 只覆盖搜索行为参数; 位姿搜索范围 (角度/缩放) 与极性
// 由模板训练参数唯一决定, 匹配期不再重复指定。
static MatcherParams mergeFindParams(const MatcherParams& base, double suggestMinScore,
                                     const MatcherParams* fp) {
    MatcherParams P = base;
    if (fp) {
        // 允许覆盖搜索行为参数
        P.minScore = fp->minScore; P.maxMatches = fp->maxMatches; P.maxOverlap = fp->maxOverlap;
        P.threads = fp->threads; P.verbose = fp->verbose;
    }
    // minScore <= 0 = 自动: 使用创建模版时的区分度分析建议值
    if (P.minScore <= 0)
        P.minScore = (suggestMinScore > 0) ? suggestMinScore : 0.35;
    return P;
}

std::vector<MatchResult> ShapeMatcher::find(const Image8& searchImg, const MatcherParams* fp,
                                            const Image8* dysm, const Image8* region) const {
    const Impl& I = *impl_;
    MatcherParams P = mergeFindParams(I.P, I.rep.suggestMinScore, fp);
    int Ls = I.L;
    while (Ls > 2 && (std::min(searchImg.w, searchImg.h) >> (Ls - 1)) < 4) --Ls;
    if (Ls < I.L) return {};  // 图像过小

    // ---- 搜索图金字塔 + 梯度场 (level>=1 加 pad 零边界, 内核免边界检查; 跨帧复用缓冲) ----
    std::vector<Image32f>& pyr = I.pyrPool;          // 跨帧复用
    buildPyramid(searchImg, pyr, Ls);
    std::vector<GradField>& fields = I.fieldPool;    // 跨帧复用 (clear 保 capacity)
    const bool l0Win = (Ls >= 2);                    // L0 场窗口化 (L==1 顶层即 L0 须全图)
    if ((int)fields.size() < Ls) fields.resize(Ls);
    for (int l = 0; l < Ls; ++l) {
        if (l == 0 && l0Win) continue;   // L0 窗口化: 保留缓冲容量/旧帧数据 (窗口外不被读)
        fields[l].dx.clear(); fields[l].dy.clear(); fields[l].mag.clear();
    }
    std::vector<int> padOf(Ls, 0);
    // 搜索侧梯度清零阈值: 远低于模版侧 minContrast, 弱光/离焦图像的方向信号仍有效。
    // 本独立路径 (含建模期自检) 的 0 = 内部固定回退 1.5; 多模板/门面路径的自动推导
    // 在 MultiMatcher::match 里按当前搜索图完成 (ADR-0003), 不经此处。
    const float searchThr = P.searchMinContrast > 0 ? (float)P.searchMinContrast : 1.5f;
    const double r0max = I.diameter * 0.5;
    double _t0 = P.verbose ? nowMs() : 0;
    for (int l = 0; l < Ls; ++l) {
        if (l == 0 && l0Win) {
            // L0 窗口化: 只记尺寸, level0 阶段按候选窗口补齐 (fillFieldWindowL0)
            fields[0].w = pyr[0].w; fields[0].h = pyr[0].h;
            continue;
        }
        if (l >= 1) {
            const int pad = (int)std::ceil(r0max / std::pow(2.0, l) * 1.1) + 3;
            gradientFieldPadded(pyr[l], searchThr, pad, fields[l]);  // 融合 pad 写入, 免整图 memcpy
            padOf[l] = pad;
        } else {
            gradientField(pyr[l], searchThr, fields[l], false);
        }
    }
    if (dysm) applyDysmToFields(*dysm, fields, padOf, Ls, searchImg.w, searchImg.h, l0Win ? 1 : 0);
    if (P.verbose) std::printf("[time] fields: %.1f ms\n", nowMs() - _t0);
    return findCore(pyr[0], dysm, l0Win, searchThr, fields, padOf, P, region);
}

// 在共享 PreparedSearch 上查找 (多模板: 金字塔/梯度场只建一次)
std::vector<MatchResult> ShapeMatcher::findPrepared(const PreparedSearch& ps, const MatcherParams* fp) const {
    const Impl& I = *impl_;
    if (ps.L < I.L || (int)ps.fields.size() < I.L || (int)ps.padOf.size() < I.L) return {};
    MatcherParams P = mergeFindParams(I.P, I.rep.suggestMinScore, fp);
    return findCore(ps.pyr[0], ps.dysmShield, ps.l0Windowed, ps.searchThr,
                    ps.fields, ps.padOf, P, ps.region);
}

// 核心匹配流程: 顶层穷尽扫描 -> 逐层精化 -> 原图层亚像素 -> 重叠抑制。
// 极性"任意"走 |dot| 评分内核 (kAbs=true); "相同"/"相反"共用原内核 (相反已在建模时把
// 方向取反)。按模板参数编译期分派, 热循环内无分支。
std::vector<MatchResult> ShapeMatcher::findCore(const Image32f& img0,
                                                const Image8* dysm0,
                                                bool l0Windowed, float l0Thr,
                                                const std::vector<GradField>& fields,
                                                const std::vector<int>& padOf,
                                                const MatcherParams& P,
                                                const Image8* region) const {
    if (P.polarity == PolarityIgnore)
        return findCoreT<true>(img0, dysm0, l0Windowed, l0Thr, fields, padOf, P, region);
    return findCoreT<false>(img0, dysm0, l0Windowed, l0Thr, fields, padOf, P, region);
}

template <bool kAbs>
std::vector<MatchResult> ShapeMatcher::findCoreT(const Image32f& img0,
                                                 const Image8* dysm0,
                                                 bool l0Windowed, float l0Thr,
                                                 const std::vector<GradField>& fields,
                                                 const std::vector<int>& padOf,
                                                 const MatcherParams& P,
                                                 const Image8* region) const {
    const Impl& I = *impl_;
    const int nt = P.threads > 0 ? P.threads : std::max(1, (int)std::thread::hardware_concurrency());
    const int L = I.L, top = L - 1;
    const float minScore = (float)P.minScore;
    double _t0 = P.verbose ? nowMs() : 0;
    // 各层缩放采样网格 (遂层加倍)
    std::vector<std::vector<double>> sgrid(L);
    for (int l = 0; l < L; ++l) sgrid[l] = I.scaleGrid(l);
    const double stepS0 = I.stepS0;

    // ================= 顶层穷尽扫描 (贪心 + checkpoint 均值早停) =================
    const Impl::Level& mlv = I.lv[top];
    const GradField& ftop = fields[top];
    const int padTop = padOf[top];
    const int W0 = ftop.w - 2 * padTop, H0 = ftop.h - 2 * padTop;  // 未加 pad 的有效尺寸
    const int nang = I.numAngle(top);
    const std::vector<double>& scalesTop = sgrid[top];
    const double stepTop = I.stepAt(top);

    std::vector<std::vector<Cand>>& threadCands = I.candPool;   // 跨帧复用
    if ((int)threadCands.size() < nt) threadCands.resize(nt);
    for (auto& tc : threadCands) tc.clear();
    std::vector<std::vector<float>>& threadAcc = I.accPool;     // 跨帧复用
    if ((int)threadAcc.size() < nt) threadAcc.resize(nt);
    _t0 = P.verbose ? nowMs() : 0;
    const float nTopPts = (float)mlv.n;
    // ---- 跨帧旋转模型缓存: 顶层 (角度,缩放) 网格逐帧不变, RotNN 只需首次构建,
    //      后续帧直接复用 (视频流场景省去每帧282次三角函数+点旋转) ----
    // 缓存键: 字段宽度(padded) + 角度/缩放网格参数 + 顶层点数
    const int nsc = (int)scalesTop.size();
    auto bitsOf = [](double v) -> uint64_t { uint64_t b; std::memcpy(&b, &v, sizeof b); return b; };
    const uint64_t cacheKey = (uint64_t)ftop.w * 2654435761u ^
                              ((uint64_t)mlv.n << 6) ^
                              (bitsOf(P.angleStart) << 1) ^
                              (bitsOf(P.angleExtent) << 2) ^
                              (bitsOf(P.scaleMin) << 3) ^
                              (bitsOf(P.scaleMax) << 4) ^
                              (bitsOf(I.stepS0) << 5) ^
                              (bitsOf(I.stepAt(top)) << 7) ^
                              (P.useScale ? 0x8000u : 0u) ^
                              ((uint64_t)nang << 8) ^ ((uint64_t)nsc << 9);
    // ---- 搜索区域 (region): 只限制候选位置, 不屏蔽梯度, 目标本体可以跨出区域 ----
    // 判据: ROI 中心 (随位姿旋转/缩放) 落在非 0 像素上。顶层按"预测的 ROI 中心"粗筛候选, 结果阶段按
    // 最终 ROI 中心精确判定。粗筛用 max-pool 到顶层的区域 (格内任一像素可搜索即通过): 容差一个顶层
    // 格子, 逐层精化的位移远小于它, 不会误杀区域边缘的真实目标。
    const double ccx = I.roi.w * 0.5, ccy = I.roi.h * 0.5;  // ROI 中心 (裁剪坐标)
    const double scTop = std::pow(2.0, top);
    std::vector<Image8> regionPyr;
    const Image8* regionTop = nullptr;
    if (region && region->w == fields[0].w && region->h == fields[0].h && !region->data.empty()) {
        regionPyr.push_back(*region);
        for (int l = 1; l <= top; ++l) regionPyr.push_back(maxPool2(regionPyr.back()));
        regionTop = &regionPyr[top];
    }
    auto regionAllowsTop = [&](float tx, float ty, double ang, double s) -> bool {
        if (!regionTop) return true;
        // 预测第 0 层 ROI 中心 = 旋转中心 + s * R(ang) * (ROI 中心 - 旋转中心)
        const double th = deg2rad(ang);
        const double px = tx * scTop + s * (std::cos(th) * (ccx - I.origin0x) - std::sin(th) * (ccy - I.origin0y));
        const double py = ty * scTop + s * (std::sin(th) * (ccx - I.origin0x) + std::cos(th) * (ccy - I.origin0y));
        const int gx = (int)std::floor(px / scTop), gy = (int)std::floor(py / scTop);
        return gx >= 0 && gy >= 0 && gx < regionTop->w && gy < regionTop->h && regionTop->at(gx, gy) != 0;
    };
    if (I.rotKey != cacheKey || (int)I.rotCacheTop.size() != nang * nsc) {
        Impl& Im = const_cast<Impl&>(I);
        Im.rotCacheTop.resize((size_t)nang * nsc);
        for (int ai = 0; ai < nang; ++ai) {
            const double ang = I.angleAt(top, ai);
            for (int si = 0; si < nsc; ++si)
                I.buildRotNN(mlv, deg2rad(ang), scalesTop[si], Im.rotCacheTop[(size_t)ai * nsc + si], ftop.w);
        }
        Im.rotKey = cacheKey;
    }
    parallelFor(nang, nt, [&](int ai, int tid) {
        std::vector<Cand>& out = threadCands[tid];
        std::vector<float>& acc = threadAcc[tid];
        const double ang = I.angleAt(top, ai);
        int si = 0;
        for (double s : scalesTop) {
            const RotNN& rot = I.rotCacheTop[(size_t)ai * nsc + si]; ++si;
            // 行扫累加: 点主序, 一个 (角度,缩放) 组合的全部位置一次算完。
            // 无早退 (顶层点少且字段驻留 L1, 全量计算仍快于逐位置 gather+早退)
            scanTopRow<kAbs>(ftop, rot, padTop, W0, H0, acc);
            // 候选收集: 阈值预乘点数免逐像素除法 + 3x3 局部极大
            // (同组合内非极大者必然被 1px 内的更高峰在 nmsCands 中抑制或为坡肩,
            //  提前丢弃减少 nmsCands 输入规模; 多目标由不同角度组合各自出峰)
            const float thrAcc = minScore * nTopPts;
            static const bool kSkipCollect = std::getenv("SM_TOP_SKIP_COLLECT") != nullptr;
            if (!kSkipCollect)
            for (int ty = 0; ty < H0; ++ty) {
                const float* row  = &acc[(size_t)ty * W0];
                const float* rowU = (ty > 0)     ? row - W0 : row;
                const float* rowD = (ty < H0 - 1) ? row + W0 : row;
                for (int tx = 0; tx < W0; ++tx) {
                    const float v = row[tx];
                    if (v < thrAcc) continue;
                    const int x0 = std::max(0, tx - 1), x1 = std::min(W0 - 1, tx + 1);
                    bool isMax = true;
                    for (int xx = x0; isMax && xx <= x1; ++xx)
                        isMax = (rowU[xx] <= v) && (row[xx] <= v) && (rowD[xx] <= v) && isMax;
                    if (!isMax) continue;
                    const float sc = v / nTopPts;
                    if (sc >= minScore && regionAllowsTop((float)tx, (float)ty, ang, s))
                        out.push_back(Cand{(float)tx, (float)ty, (float)ang, (float)s, sc});
                }
            }
        }
    });
    if (P.verbose) std::printf("[time] top scan: %.1f ms (nang=%d nsc=%d)\n", nowMs() - _t0, nang, (int)scalesTop.size());

    std::vector<Cand> cands;
    for (auto& tc : threadCands) cands.insert(cands.end(), tc.begin(), tc.end());
    // 尾部救援 (弱对比度目标): 顶层模型点少且经过重度模糊, 目标的顶层方向信号
    // 会被强纹理杂波淹没 (实测弱浮雕目标顶层排名可到数百名开外), 且顶层峰位
    // 偏差可达 2-3 格 (评分包络歪斜)。主候选池只留 maxCandidates 个, 落选者中
    // 取去重后的 tailMax 个, 在下下层 (判别力已恢复, 目标得分反超杂波) 用稀疏
    // 窗口探测复核; 探测达标的按探测分取优、用探测位姿替换后并入精化池。
    // 开销有界: 探测点数 capped, 窗口 7x7 步长 = 2^层距; 可用 SM_NO_TAIL_RESCUE 关闭。
    std::vector<Cand> tail;
    static const bool kNoTailRescue = std::getenv("SM_NO_TAIL_RESCUE") != nullptr;
    const int tailMax = kNoTailRescue ? 0 : std::min(std::max(1000, P.maxCandidates * 8), 1200);
    double _tn = P.verbose ? nowMs() : 0;
    if (P.verbose) std::printf("[trace] top raw candidates: %zu\n", cands.size());
    cands = nmsCands(cands, (float)stepTop, (float)I.scaleStepAt(top), P.maxCandidates,
                     tailMax > 0 ? &tail : nullptr, tailMax);
    if (P.verbose) std::printf("[time] top nms+tail collect: %.1f ms\n", nowMs() - _tn);
    if (P.verbose) {
        std::printf("[trace] top-level %zu candidates (tail %zu):\n", cands.size(), tail.size());
        for (const Cand& c : cands)
            std::printf("[trace]   L%d x=%.1f y=%.1f ang=%.2f s=%.4f sc=%.3f\n", top, c.x, c.y, c.ang, c.scale, c.score);
    }
    // 探测层: 尽量用下三层 (判别力强, 目标得分明显反超杂波); 层数不足时退到下二层,
    // 再不足 (L<3) 取消救援 —— 小模板/小图不存在本问题。
    int pl = top - 3;
    if (pl < 1) pl = top - 2;
    if (pl >= 1 && !tail.empty()) {
        const GradField& fp = fields[pl];
        const Impl::Level& lvp = I.lv[pl];
        const int padP = padOf[pl];
        const int Wp2 = fp.w - 2 * padP, Hp2 = fp.h - 2 * padP;
        const double scMap = std::pow(2.0, top - pl);  // top 层 -> 探测层坐标倍率
        const int kRad = 3 * (1 << (top - pl));        // 覆盖顶层峰位主要偏差 (精化再延伸 1.5 格)
        const int kStride = 1 << (top - pl);
        const int probePts = std::min(40, lvp.n);      // 探测用点子集 (点序已打乱, 统计等价)
        struct Probed { float score; int bx, by; Cand c; };
        std::vector<Probed> probed(tail.size(), Probed{-1.f, -1, -1, Cand{}});
        std::vector<RotNN> rotScratch(nt);   // 每线程复用, 免每候选 5 次向量分配
        double _tp = P.verbose ? nowMs() : 0;
        parallelFor((int)tail.size(), nt, [&](int ci, int tid) {
            const Cand& c = tail[ci];
            RotNN& rot = rotScratch[tid];
            I.buildRotNN(lvp, deg2rad((double)c.ang), (double)c.scale, rot, fp.w, probePts);
            const int cxp = (int)std::lround(c.x * scMap), cyp = (int)std::lround(c.y * scMap);
            float best = -1.f;
            int bxp = -1, byp = -1;
            for (int dy = -kRad; dy <= kRad; dy += kStride) {
                const int tyi = cyp + dy;
                if (tyi < 0 || tyi >= Hp2) continue;
                const int rb = (tyi + padP) * fp.w + padP;
                for (int dx = -kRad; dx <= kRad; dx += kStride) {
                    const int txi = cxp + dx;
                    if (txi < 0 || txi >= Wp2) continue;
                    bool ab = false;
                    const float sc = scorePad<kAbs>(fp, rot, rb + txi, minScore, &ab);
                    if (!ab && sc > best) { best = sc; bxp = txi; byp = tyi; }
                }
            }
            if (bxp >= 0) probed[ci] = Probed{best, bxp, byp, c};
        });
        probed.erase(std::remove_if(probed.begin(), probed.end(),
                                    [](const Probed& p) { return p.bx < 0; }),
                     probed.end());
        if (P.verbose) std::printf("[time] tail probe: %.1f ms (%zu cands)\n", nowMs() - _tp, tail.size());
        std::sort(probed.begin(), probed.end(), [](const Probed& a, const Probed& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.c.x != b.c.x) return a.c.x < b.c.x;
            return a.c.y < b.c.y;
        });
        const float dA = 0.75f * (float)stepTop, dS = 0.75f * (float)I.scaleStepAt(top) + 1e-4f;
        const int tailAdmit = std::max(120, P.maxCandidates / 2);   // 探测层判别力仍有限, 准入从宽
        std::vector<Cand> admitted;
        admitted.reserve(tailAdmit);
        for (const Probed& pr : probed) {
            if ((int)admitted.size() >= tailAdmit) break;
            bool dup = false;
            for (const Cand& k : cands) {
                if (std::fabs((float)(pr.bx / scMap) - k.x) <= 2.f && std::fabs((float)(pr.by / scMap) - k.y) <= 2.f &&
                    angDiffDeg(pr.c.ang, k.ang) <= dA && std::fabs(pr.c.scale - k.scale) <= dS) {
                    dup = true; break;
                }
            }
            for (const Cand& k : admitted) {
                if (std::fabs((float)(pr.bx / scMap) - k.x) <= 2.f && std::fabs((float)(pr.by / scMap) - k.y) <= 2.f &&
                    angDiffDeg(pr.c.ang, k.ang) <= dA && std::fabs(pr.c.scale - k.scale) <= dS) {
                    dup = true; break;
                }
            }
            if (!dup) {
                Cand nc = pr.c;
                nc.x = (float)(pr.bx / scMap);         // 探测层位姿回写 top 层坐标系
                nc.y = (float)(pr.by / scMap);
                admitted.push_back(nc);
            }
        }
        if (!admitted.empty()) {
            if (P.verbose) {
                std::printf("[trace] tail rescue: %zu probed (probeL=L%d), admitted %zu:\n",
                            probed.size(), pl, admitted.size());
                const size_t kShow = 12;
                for (size_t i = 0; i < probed.size() && i < kShow; ++i)
                    std::printf("[trace]   probe sc=%.3f L%d x=%.1f y=%.1f ang=%.2f s=%.4f\n",
                                probed[i].score, pl, (float)(probed[i].bx / scMap),
                                (float)(probed[i].by / scMap), probed[i].c.ang, probed[i].c.scale);
                for (const Cand& c : admitted)
                    std::printf("[trace]   admit L%d x=%.1f y=%.1f ang=%.2f s=%.4f\n", top, c.x, c.y, c.ang, c.scale);
            }
            for (const Cand& c : admitted) cands.push_back(c);
        }
    }
    if (P.verbose) std::printf("[time] tail rescue total: %.1f ms\n", nowMs() - _tn);
    if (cands.empty()) return {};

    // ================= 逐层向下精化 (level L-2 .. 1) =================
    // 步长逐层加倍 => 上一层最优格点与真实位姿的偏差 <= 本层 1 步,
    // 角度/缩放只需 ±1 步 (旧版 ±2 是冗余的), 平移半径 R=3(首次)/2(其余)
    for (int l = top - 1; l >= 1; --l) {
        _t0 = P.verbose ? nowMs() : 0;
        const GradField& f = fields[l];
        const Impl::Level& lv = I.lv[l];
        const double stepA = I.stepAt(l);
        const int R = (l == top - 1) ? 3 : 2;   // 平移搜索半径
        const int kA = 1;                       // 角度搜索 ±1 步长
        const int kS = 1;                       // 缩放搜索 ±1 步长
        const int padL = padOf[l];
        const int Wl = f.w - 2 * padL, Hl = f.h - 2 * padL;
        std::vector<int>& rowBaseL = I.rowBasePool;   // 跨帧复用
        if ((int)rowBaseL.size() < Hl) rowBaseL.resize(Hl);
        for (int y = 0; y < Hl; ++y) rowBaseL[y] = (y + padL) * f.w + padL;

        std::vector<std::vector<Cand>>& outP = I.candPool;  // 与顶层 threadCands 交替复用 (生命周期不重叠)
        if ((int)outP.size() < nt) outP.resize(nt);
        for (auto& o : outP) o.clear();
        parallelFor((int)cands.size(), nt, [&](int ci, int tid) {
            const Cand& c = cands[ci];
            std::vector<Cand>& out = outP[tid];
            RotNN rot;
            // 两阶段精化 (评分次数 (2kA+1)(2kS+1)(2R+1)^2 = 441 -> 83):
            // A: 中心姿态全平移窗口 -> 最优平移; B: 9 姿态在最优平移处 -> 最优姿态;
            // C: 最优姿态 ±2 平移收尾 (1 步角度/缩放在外缘的位移 <2px, 覆盖充分)
            const float bx = c.x * 2.f, by = c.y * 2.f;  // 映射到下一层
            const int cx = (int)bx, cy = (int)by;
            // Phase A: 中心姿态, (2R+1)^2 平移
            float aBest = -1.f;
            int bdx = 0, bdy = 0;
            {
                I.buildRotNN(lv, deg2rad((double)c.ang), (double)c.scale, rot, f.w);
                for (int dy = -R; dy <= R; ++dy) {
                    const int tyi = cy + dy;
                    if (tyi < 0 || tyi >= Hl) continue;
                    const int rb = rowBaseL[tyi];
                    for (int dx = -R; dx <= R; ++dx) {
                        const int txi = cx + dx;
                        if (txi < 0 || txi >= Wl) continue;
                        bool ab = false;
                        const float sc = scorePad<kAbs>(f, rot, rb + txi, minScore, &ab);
                        if (!ab && sc > aBest) { aBest = sc; bdx = dx; bdy = dy; }
                    }
                }
                if (aBest < 0) return;   // 中心位姿即严重低分, 整个候选放弃 (与旧版 minScore 早停一致)
            }
            const int btx0 = cx + bdx, bty0 = cy + bdy;
            // Phase B: 9 姿态在最优平移处
            float bestScore = -1.f;
            double bAng = (double)c.ang, bS = (double)c.scale;
            int txF = btx0, tyF = bty0;   // 最终平移 (Phase C 可能更新)
            for (int kth = -kA; kth <= kA; ++kth) {
                const double ang = normAngle((double)c.ang + kth * stepA, P.angleStart, P.angleExtent);
                for (int ks = -kS; ks <= kS; ++ks) {
                    const double s = I.clampScale((double)c.scale + ks * I.scaleStepAt(l));
                    I.buildRotNN(lv, deg2rad(ang), s, rot, f.w);
                    if (bty0 < 0 || bty0 >= Hl || btx0 < 0 || btx0 >= Wl) continue;
                    bool ab = false;
                    const float sc = scorePad<kAbs>(f, rot, rowBaseL[bty0] + btx0, minScore, &ab);
                    if (!ab && sc > bestScore) { bestScore = sc; bAng = ang; bS = s; }
                }
            }
            if (bestScore < 0) return;
            // Phase C: 最优姿态 ±2 平移收尾; 姿态未变时与 Phase A 窗口重合, 可跳过
            if (bAng != (double)c.ang || bS != (double)c.scale) {
                I.buildRotNN(lv, deg2rad(bAng), bS, rot, f.w);
                {
                    float cBest = bestScore;
                    int cdx = 0, cdy = 0;
                    for (int dy = -2; dy <= 2; ++dy) {
                        const int tyi = tyF + dy;
                        if (tyi < 0 || tyi >= Hl) continue;
                        const int rb = rowBaseL[tyi];
                        for (int dx = -2; dx <= 2; ++dx) {
                            const int txi = txF + dx;
                            if (txi < 0 || txi >= Wl) continue;
                            bool ab = false;
                            const float sc = scorePad<kAbs>(f, rot, rb + txi, minScore, &ab);
                            if (!ab && sc > cBest) { cBest = sc; cdx = dx; cdy = dy; }
                        }
                    }
                    bestScore = cBest;
                    txF += cdx; tyF += cdy;
                }
            }
            out.push_back(Cand{(float)(txF), (float)(tyF), (float)bAng, (float)bS, bestScore});
        });
        cands.clear();
        for (auto& o : outP) cands.insert(cands.end(), o.begin(), o.end());
        // 候选逐层裁减: 顶层判别力有限需保留较多 (20, 含尾部救援并入的候选),
        // 越向下判别力越强, 保留越少; L1 -> L0 前保留 10 (L0 只需 8)。
        // 大幅减少 scorePad 调用且不损失真候选。
        const int depth = top - l;
        const int keepN = (depth <= 1) ? std::min(P.maxCandidates, 20)
                        : (depth == 2) ? std::min(P.maxCandidates, 12)
                                       : std::min(P.maxCandidates, 10);
        cands = nmsCands(cands, (float)stepA, (float)I.scaleStepAt(l), keepN);
        if (P.verbose) {
            std::printf("[time] refine L%d: %.1f ms\n", l, nowMs() - _t0);
            std::printf("[trace] refined L%d: %zu candidates\n", l, cands.size());
            for (const Cand& c : cands)
                std::printf("[trace]   L%d x=%.1f y=%.1f ang=%.2f s=%.4f sc=%.3f\n", l, c.x, c.y, c.ang, c.scale, c.score);
        }
        if (cands.empty()) return {};
    }

    // ================= 原图层 (level 0): 精化 + 亚像素抛物线拟合 =================
    // 候选数保持 8: 弱梯度图上真实候选的 L1 排名可能靠后, 截断会导致丢目标
    if ((int)cands.size() > 8) cands.resize(8);
    // ---- L0 窗口场填充 (窗口化模式: fields[0] 无全图缓冲, 只有候选窗口有效) ----
    // L0 场仅被本阶段 (scoreSafe/scoreBilinear 在候选 ±r0max 内采样) 与随后
    // evalPolarity (结果位姿 ±r0max, 与候选差 <= ~6px) 消费, 故按候选窗口补场
    // 即可; 窗口内与全图建场逐位一致 (同一内核), 窗口外旧值不被读。
    // 填充须在评分 parallelFor 之前串行完成 (窗口可能重叠, 并行写有竞争)。
    if (l0Windowed && !cands.empty()) {
        double _tw = P.verbose ? nowMs() : 0;
        const int winR = (int)std::ceil(I.diameter * 0.5) + 8;
        // 中心距 <= 2 格 (L0 px) 的候选窗口几乎重合: 同窗口只填一次 (列段重复拷贝
        // 无意义; 窗口半径含 +8 余量, 平移/亚像素漂移 <= 6px, 覆盖充分)
        std::vector<int> cxy;
        cxy.reserve(cands.size() * 2);
        int lastX = -(1 << 29), lastY = -(1 << 29);
        for (const Cand& c : cands) {
            const int cx = (int)(c.x * 2.f), cy = (int)(c.y * 2.f);   // L1 -> L0 (与 level0 映射一致)
            if (std::abs(cx - lastX) <= 2 && std::abs(cy - lastY) <= 2) continue;
            cxy.push_back(cx); cxy.push_back(cy);
            lastX = cx; lastY = cy;
        }
        fillFieldWindowsL0(img0, l0Thr, dysm0, cxy.data(), (int)(cxy.size() / 2),
                           winR, const_cast<GradField&>(fields[0]));
        if (P.verbose)
            std::printf("[time] L0 window fill: %.1f ms (cands=%zu wins=%zu)\n",
                        nowMs() - _tw, cands.size(), cxy.size() / 2);
    }
    _t0 = P.verbose ? nowMs() : 0;
    const GradField& f0 = fields[0];
    const Impl::Level& lv0 = I.lv[0];
    const double stepA0 = I.stepAt(0);
    const int nInt0 = std::min(lv0.n, 600);  // 整数粗定位用采样子集 (点序已打乱, 统计等价)
    const int nSub0 = std::min(lv0.n, 1200); // 亚像素评分点数 (1200 点均值估计已足够稳定)
    std::vector<std::vector<Cand>>& outP = I.candPool;  // 与精化层交替复用
    if ((int)outP.size() < nt) outP.resize(nt);
    for (auto& o : outP) o.clear();
    parallelFor((int)cands.size(), nt, [&](int ci, int tid) {
        const Cand& c = cands[ci];
        std::vector<Cand>& out = outP[tid];
        // ---- 1) 整数位姿粗定位 (两阶段: 先平移后姿态, 评分次数 225 -> 59) ----
        // 步长约定保证上层最优格点与本层真实峰的偏差 <= 1 步; 1 步角度/缩放在
        // 模型最外缘 (r0max) 造成的特征位移 < 2px, 因此中心姿态下的最优平移
        // 与最优姿态下的最优平移相差 <= 2px, 分阶段枚举不丢真峰 (回归已验证)。
        float bestScore = -1.f;
        const float bx = c.x * 2.f, by = c.y * 2.f;   // L1 候选映射到 L0
        const int tx0 = (int)bx, ty0 = (int)by;
        int btx = tx0, bty = ty0;
        RotNN rot;
        // Phase A: 中心姿态, 5x5 平移 -> 最优平移
        I.buildRotNN(lv0, deg2rad((double)c.ang), (double)c.scale, rot, f0.w, nInt0);
        {
            float aBest = -1.f;
            int bdx = 0, bdy = 0;
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx) {
                    bool ab = false;
                    const float sc = scoreSafe<kAbs>(f0, rot, tx0 + dx, ty0 + dy, minScore, &ab);
                    if (!ab && sc > aBest) { aBest = sc; bdx = dx; bdy = dy; }
                }
            if (aBest < 0) return;
            btx = tx0 + bdx; bty = ty0 + bdy;
        }
        // Phase B: 9 姿态 (角度/缩放 ±1 步) 在最优平移处 -> 最优姿态
        double bAng = (double)c.ang, bS = (double)c.scale;
        for (int kth = -1; kth <= 1; ++kth) {
            const double ang = normAngle((double)c.ang + kth * stepA0, P.angleStart, P.angleExtent);
            for (int ks = -1; ks <= 1; ++ks) {
                const double s = I.clampScale((double)c.scale + ks * stepS0);
                I.buildRotNN(lv0, deg2rad(ang), s, rot, f0.w, nInt0);
                bool ab = false;
                const float sc = scoreSafe<kAbs>(f0, rot, btx, bty, minScore, &ab);
                if (!ab && sc > bestScore) { bestScore = sc; bAng = ang; bS = s; }
            }
        }
        if (bestScore < 0) return;
        // Phase C: 最优姿态下 ±2 平移精修; 姿态未变时与 Phase A 窗口重合, 可跳过
        if (bAng != (double)c.ang || bS != (double)c.scale) {
            I.buildRotNN(lv0, deg2rad(bAng), bS, rot, f0.w, nInt0);
            {
                float cBest = bestScore;
                int cdx = 0, cdy = 0;
                for (int dy = -2; dy <= 2; ++dy)
                    for (int dx = -2; dx <= 2; ++dx) {
                        bool ab = false;
                        const float sc = scoreSafe<kAbs>(f0, rot, btx + dx, bty + dy, minScore, &ab);
                        if (!ab && sc > cBest) { cBest = sc; cdx = dx; cdy = dy; }
                    }
                bestScore = cBest;
                btx += cdx; bty += cdy;
            }
        }
        const Cand best = Cand{(float)btx, (float)bty, (float)bAng, (float)bS, bestScore};
        // ---- 2) 双线性评分 + 抛物线亚像素 ----
        const double th = deg2rad((double)best.ang);
        const double sc0 = (double)best.scale;
        RotF rf;
        I.buildRotF(lv0, th, sc0, rf, nSub0);
        float S0 = scoreBilinear<kAbs>(f0, rf, best.x, best.y);
        // x / y
        float Sxp = scoreBilinear<kAbs>(f0, rf, best.x + 1.f, best.y);
        float Sxm = scoreBilinear<kAbs>(f0, rf, best.x - 1.f, best.y);
        float Syp = scoreBilinear<kAbs>(f0, rf, best.x, best.y + 1.f);
        float Sym = scoreBilinear<kAbs>(f0, rf, best.x, best.y - 1.f);
        double dxs = parabolaOffset(Sxm, S0, Sxp, 1.0, 0.9);
        double dys = parabolaOffset(Sym, S0, Syp, 1.0, 0.9);
        // 角度
        double stepRad = deg2rad(stepA0);
        RotF rfAp, rfAm;
        I.buildRotF(lv0, th + stepRad, sc0, rfAp, nSub0);
        I.buildRotF(lv0, th - stepRad, sc0, rfAm, nSub0);
        float SAp = scoreBilinear<kAbs>(f0, rfAp, best.x, best.y);
        float SAm = scoreBilinear<kAbs>(f0, rfAm, best.x, best.y);
        double dang = parabolaOffset(SAm, S0, SAp, stepA0, stepA0);
        // 缩放
        double dangS = 0;
        if (P.useScale) {
            RotF rfSp, rfSm;
            I.buildRotF(lv0, th, std::max(P.scaleMin, sc0 - stepS0), rfSm, nSub0);
            I.buildRotF(lv0, th, std::min(P.scaleMax, sc0 + stepS0), rfSp, nSub0);
            float SSp = scoreBilinear<kAbs>(f0, rfSp, best.x, best.y);
            float SS0 = S0;  // (rf, best.x, best.y) 与上方 S0 同一位姿, 直接复用
            float SSmm = scoreBilinear<kAbs>(f0, rfSm, best.x, best.y);
            dangS = parabolaOffset(SSmm, SS0, SSp, stepS0, stepS0);
        }
        double fx = (double)best.x + dxs;
        double fy = (double)best.y + dys;
        double fAng = normAngle((double)best.ang + dang, P.angleStart, P.angleExtent);
        double fS = std::min(P.scaleMax, std::max(P.scaleMin, sc0 + dangS));
        // ---- 3) 最终亚像素得分 ----
        RotF rfFinal;
        I.buildRotF(lv0, deg2rad(fAng), fS, rfFinal, nSub0);
        float fScore = scoreBilinear<kAbs>(f0, rfFinal, (float)fx, (float)fy);
        if (fScore < S0) { fScore = S0; }  // 抛物线不应劣化; 保守取优
        out.push_back(Cand{(float)fx, (float)fy, (float)fAng, (float)fS, fScore});
    });
    cands.clear();
    for (auto& o : outP) cands.insert(cands.end(), o.begin(), o.end());
    if (P.verbose) std::printf("[time] level0: %.1f ms (cands=%zu)\n", nowMs() - _t0, cands.size());

    // ================= 最终重叠抑制 + 排序输出 =================
    double _tf = P.verbose ? nowMs() : 0;
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.x != b.x) return a.x < b.x;
        return a.y < b.y;
    });
    std::vector<Cand> kept;
    const double dThr = P.maxOverlap * I.diameter;
    for (const Cand& c : cands) {
        if (c.score < minScore) continue;
        if (region) {   // 搜索区域: 最终 ROI 中心 (取整到像素) 须落在可搜索像素上 (在重叠抑制之前判定)
            const double th = deg2rad((double)c.ang), s = (double)c.scale;
            const double px = (double)c.x + s * (std::cos(th) * (ccx - I.origin0x) - std::sin(th) * (ccy - I.origin0y));
            const double py = (double)c.y + s * (std::sin(th) * (ccx - I.origin0x) + std::cos(th) * (ccy - I.origin0y));
            const int gx = (int)std::floor(px), gy = (int)std::floor(py);
            if (gx < 0 || gy < 0 || gx >= region->w || gy >= region->h || region->at(gx, gy) == 0) continue;
        }
        bool dup = false;
        for (const Cand& k : kept) {
            double dx = (double)c.x - k.x, dy = (double)c.y - k.y;
            if (std::sqrt(dx * dx + dy * dy) < dThr && angDiffDeg(c.ang, k.ang) < 15.0) {
                dup = true; break;
            }
        }
        if (!dup) kept.push_back(c);
        if ((int)kept.size() >= P.maxMatches) break;
    }

    if (P.verbose) std::printf("[time] final nms: %.1f ms (cands=%zu)\n", nowMs() - _tf, cands.size());
    // 位姿 -> MatchResult (x,y = ROI 中心; ox,oy = 旋转中心)
    std::vector<MatchResult> results;
    for (const Cand& c : kept) {
        MatchResult m;
        m.angleDeg = normAngle((double)c.ang, -180.0, 360.0);
        if (m.angleDeg >= 180.0) m.angleDeg -= 360.0;
        m.scale = c.scale;
        m.score = c.score;
        m.ox = c.x; m.oy = c.y;
        double cs = std::cos(deg2rad(m.angleDeg)) * m.scale;
        double sn = std::sin(deg2rad(m.angleDeg)) * m.scale;
        m.x = m.ox + cs * (ccx - I.origin0x) - sn * (ccy - I.origin0y);
        m.y = m.oy + sn * (ccx - I.origin0x) + cs * (ccy - I.origin0y);
        evalPolarity(fields[0], m);   // 极性判定: 按模板原始方向逐点比对, 与所选极性模式无关
        results.push_back(m);
    }
    return results;
}

// ---------------- 调试探针: 指定位姿在指定层的完整得分 ----------------
double ShapeMatcher::debugScore(const Image8& searchImg, double x, double y, double angleDeg,
                                double scale, int level, bool verbose) const {
    const Impl& I = *impl_;
    const int L = I.L;
    if (level >= L) return -1;
    int Ls = L;
    while (Ls > 2 && (std::min(searchImg.w, searchImg.h) >> (Ls - 1)) < 4) --Ls;
    std::vector<Image32f> pyr;
    buildPyramid(searchImg, pyr, Ls);
    const double r0max = I.diameter * 0.5;
    const float searchThr = I.P.searchMinContrast > 0 ? (float)I.P.searchMinContrast : 1.5f;
    const int lq = (level < 0) ? L - 1 : level;
    std::vector<double> scores(L, -1.0);
    for (int l = 0; l <= lq; ++l) {
        GradField f0, f;
        gradientField(pyr[l], searchThr, f0, false);
        int pad = 0;
        if (l >= 1) {
            pad = (int)std::ceil(r0max / std::pow(2.0, l) * 1.1) + 3;
            padField(f0, pad, f);
        } else {
            f = std::move(f0);
        }
        const double sc = std::pow(2.0, l);
        const double lx = x / sc, ly = y / sc;
        RotNN rot;
        I.buildRotNN(I.lv[l], deg2rad(angleDeg), scale, rot, f.w);
        const bool absPol = (I.P.polarity == PolarityIgnore);   // 与 find 同一极性口径
        double v;
        if (l >= 1) {
            const int tx = (int)std::lround(lx), ty = (int)std::lround(ly);
            v = absPol ? scoreFullPad<true>(f, rot, (ty + pad) * f.w + (tx + pad))
                       : scoreFullPad<false>(f, rot, (ty + pad) * f.w + (tx + pad));
        } else {
            // L0 无 pad: 手动全量评分 (带边界检查, 不早停)
            const int tx = (int)std::lround(lx), ty = (int)std::lround(ly);
            float sum = 0.f;
            for (int i = 0; i < rot.n; ++i) {
                const int xx = tx + rot.ix[i], yy = ty + rot.iy[i];
                if ((unsigned)xx < (unsigned)f.w && (unsigned)yy < (unsigned)f.h) {
                    const size_t k = (size_t)yy * f.w + xx;
                    const float d = rot.dx[i] * f.dx[k] + rot.dy[i] * f.dy[k];
                    if (absPol) sum += std::fabs(d);
                    else if (d > 0.f) sum += d;
                }
            }
            v = sum / (float)rot.n;
        }
        scores[l] = v;
        if (verbose)
            std::printf("  [dbg] L%d pose=(%.1f,%.1f,%.2fdeg,s=%.3f) -> score=%.4f (n=%d)\n",
                        l, lx, ly, angleDeg, scale, v, rot.n);
    }
    return scores[lq];
}

// ---------------- 回投 NCC 验证 ----------------
// 仅在零件掩膜内计算 NCC (排除模版背景像素, 背景在搜索图中可能完全不同)
double ShapeMatcher::verifyNCC(const Image8& searchImg, const MatchResult& m) const {
    const Impl& I = *impl_;
    const int rw = I.roi.w, rh = I.roi.h;
    if (I.partMaskF.empty()) {
        // 惰性构建零件掩膜: 暗色零件类 (与 autoPartRoi 的领域假设一致)
        Impl* Im = const_cast<Impl*>(&I);
        int thr = otsuThreshold(I.templCrop);
        Im->partMaskF.assign((size_t)rw * rh, 0.f);
        for (int i = 0; i < rw * rh; ++i)
            Im->partMaskF[i] = ((int)I.templCrop.data[i] < thr &&
                                (I.tplMask.data.empty() || I.tplMask.data[i] != 0)) ? 1.f : 0.f;
    }
    Aff2 A = makeRigid(deg2rad(m.angleDeg), m.scale, I.origin0x, I.origin0y, m.ox, m.oy);
    Aff2 Ainv = A.inverse();
    // ROI 四角变换后的包围盒
    double xs[4] = {0, (double)rw - 1, 0, (double)rw - 1};
    double ys[4] = {0, 0, (double)rh - 1, (double)rh - 1};
    double minX = 1e18, minY = 1e18, maxX = -1e18, maxY = -1e18;
    for (int i = 0; i < 4; ++i) {
        double X, Y; A.apply(xs[i], ys[i], X, Y);
        minX = std::min(minX, X); maxX = std::max(maxX, X);
        minY = std::min(minY, Y); maxY = std::max(maxY, Y);
    }
    int x0 = std::max(0, (int)std::floor(minX) - 1), y0 = std::max(0, (int)std::floor(minY) - 1);
    int x1 = std::min(searchImg.w - 1, (int)std::ceil(maxX) + 1);
    int y1 = std::min(searchImg.h - 1, (int)std::ceil(maxY) + 1);
    if (x1 <= x0 || y1 <= y0) return -2;

    double n = 0, sA = 0, sB = 0, sAA = 0, sBB = 0, sAB = 0;
    const int rwM = rw - 1, rhM = rh - 1;
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            double sx, sy;
            Ainv.apply((double)x, (double)y, sx, sy);
            if (sx < 0 || sy < 0 || sx > rwM || sy > rhM) continue;
            size_t midx = (size_t)((int)sy) * rw + (int)sx;
            if (I.partMaskF[midx] < 0.5f) continue;  // 仅零件像素参与
            float tv = bilinear(I.templCropF.data, rw, rh, (float)sx, (float)sy);
            float sv = (float)searchImg.at(x, y);
            n += 1; sA += tv; sB += sv; sAA += tv * tv; sBB += sv * sv; sAB += tv * sv;
        }
    }
    if (n < 100) return -2;
    double cov = sAB - sA * sB / n;
    double vA = sAA - sA * sA / n, vB = sBB - sB * sB / n;
    if (vA <= 1e-9 || vB <= 1e-9) return -2;
    double r = cov / std::sqrt(vA * vB);
    // 按模板极性口径解读: "相反"时场景亮度整体反转, 相关系数取负;
    // "任意"时两种极性都算外观一致, 取绝对值
    if (I.P.polarity == PolarityOpposite) r = -r;
    else if (I.P.polarity == PolarityIgnore) r = std::fabs(r);
    return r;
}

// ---------------- 极性判定 ----------------
// 在结果位姿处把模板第 0 层特征点投到搜索图, 逐点比较"模板方向 (还原为建模前的
// 原始方向)"与"搜索图梯度方向"的点积符号:
//   polarityAgreement = 点积 > 0 的点 / 场景侧有响应的点   (有响应 = 梯度场非零)
//   polarity = 一致率 >= 0.5 ? +1 (同模板极性) : -1 (反极性); 全部无响应则无法判断
void ShapeMatcher::evalPolarity(const GradField& f0, MatchResult& m) const {
    const Impl& I = *impl_;
    m.polarity = 0;
    m.polarityAgreement = -1;
    if (I.lv.empty() || f0.w <= 0 || f0.h <= 0) return;
    RotF rf;
    I.buildRotF(I.lv[0], deg2rad(m.angleDeg), m.scale, rf, 1200);   // 与亚像素评分同一批点
    if (I.flipDir) for (int i = 0; i < rf.n; ++i) { rf.dx[i] = -rf.dx[i]; rf.dy[i] = -rf.dy[i]; }
    const float tx = (float)m.ox, ty = (float)m.oy;
    int valid = 0, agree = 0;
    for (int i = 0; i < rf.n; ++i) {
        const float x = tx + rf.px[i], y = ty + rf.py[i];
        const float gx = bilinear(f0.dx.data(), f0.w, f0.h, x, y);
        const float gy = bilinear(f0.dy.data(), f0.w, f0.h, x, y);
        if (gx == 0.f && gy == 0.f) continue;   // 搜索侧无响应 (低于 searchMinContrast 或被屏蔽)
        ++valid;
        if (rf.dx[i] * gx + rf.dy[i] * gy > 0.f) ++agree;
    }
    if (valid == 0) return;
    m.polarityAgreement = (double)agree / (double)valid;
    m.polarity = (2 * agree >= valid) ? 1 : -1;
}

// ---------------- 访问器 ----------------
const AutoParamReport& ShapeMatcher::autoReport() const { return impl_->rep; }

void ShapeMatcher::noteSearchMinContrast(double v) const {
    impl_->lastSearchThr = (float)v;
    impl_->rep.searchMinContrast = v;   // 模板信息回显本次实际采用的搜索侧阈值
}

double ShapeMatcher::lastSearchMinContrast() const { return impl_->lastSearchThr; }
const Rect& ShapeMatcher::modelRoi() const { return impl_->roi; }
double ShapeMatcher::rotationOriginX() const { return impl_->origin0x; }
double ShapeMatcher::rotationOriginY() const { return impl_->origin0y; }
int ShapeMatcher::numLevels() const { return impl_->L; }
double ShapeMatcher::angleStep0() const { return impl_->step0; }
double ShapeMatcher::modelDiameter() const { return impl_->diameter; }
const Image8& ShapeMatcher::templateImage() const { return impl_->templCrop; }
std::vector<std::pair<float, float>> ShapeMatcher::levelPoints(int level) const {
    if (level < 0 || level >= (int)impl_->lv.size()) return {};
    const Impl::Level& lv = impl_->lv[level];
    double sc = std::pow(2.0, level);
    double oxl = impl_->origin0x / sc, oyl = impl_->origin0y / sc;
    std::vector<std::pair<float, float>> out(lv.n);
    for (int i = 0; i < lv.n; ++i)
        out[i] = {(float)(lv.px[i] + oxl), (float)(lv.py[i] + oyl)};
    return out;
}

void ShapeMatcher::modelPoints0(std::vector<float>& px, std::vector<float>& py,
                                std::vector<float>& dx, std::vector<float>& dy) const {
    if (impl_->lv.empty()) return;
    const Impl::Level& lv = impl_->lv[0];
    px.resize(lv.n); py.resize(lv.n); dx.resize(lv.n); dy.resize(lv.n);
    for (int i = 0; i < lv.n; ++i) {
        px[i] = lv.px[i] + (float)impl_->origin0x;
        py[i] = lv.py[i] + (float)impl_->origin0y;
        dx[i] = lv.dx[i];
        dy[i] = lv.dy[i];
    }
}

}  // namespace sm
