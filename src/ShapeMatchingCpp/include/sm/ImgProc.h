// ============================================================================
// ImgProc.h - 手写图像处理原语 (零依赖, 不调用任何第三方库)
//   高斯滤波 / 图像金字塔 / Sobel 梯度 / Canny 边缘点 / 双线性采样
//   Otsu 阈值 / 连通域 / 仿射变换
// ============================================================================
#pragma once
#include "Image.h"
#include <string>
#include <vector>
#include <thread>
#include <algorithm>

namespace sm {

// ---------------- 基本转换 ----------------
Image32f toFloat(const Image8& im);
void toFloatInto(const Image8& im, Image32f& out);  // 复用 out 缓冲的 toFloat
Image8   toGray8(const Image32f& im);

// ---------------- 滤波与金字塔 ----------------
// 可分离高斯滤波, 半径 = ceil(3*sigma), 边界复制
void gaussBlur(const Image32f& src, Image32f& dst, float sigma);
// 金字塔降采样: 5-tap 二项式平滑 [1,4,6,4,1]/16 后隔行隔列抽取 (与 Halcon/OpenCV 同族)
void pyramidDown(const Image32f& src, Image32f& dst);
// 构建 levels 层金字塔 (pyr[0] = 原图浮点)
void buildPyramid(const Image8& base, std::vector<Image32f>& pyr, int levels);

// ---------------- 梯度 ----------------
// Sobel 3x3, 幅值归一到灰度级(除以 4): dx = dI/dx, dy = dI/dy (y 向下)
void sobel3x3(const Image32f& img, Image32f& dx, Image32f& dy);
// 平滑(sigma=1)+Sobel 得到的梯度场 (模版创建与搜索两侧统一使用该定义)
void smoothedGradients(const Image32f& img, Image32f& gx, Image32f& gy);

// 归一化梯度向量场: |g| >= minContrast 处存储单位向量, 其余置 0 (匹配评分用)
// withMag=false 时不计算/存储幅值 (搜索侧评分只需方向, 省一次全图 sqrt)
struct GradField {
    int w = 0, h = 0;
    std::vector<float> dx, dy, mag;
};
void gradientField(const Image32f& img, float minContrast, GradField& out, bool withMag = false);
// 带零边界的梯度场: 直接输出 (w+2*pad)x(h+2*pad) 的 padded 字段, 等价于
// gradientField() + padField() 但省一次整图拷贝 (内容语义完全一致)
void gradientFieldPadded(const Image32f& img, float minContrast, int pad, GradField& out);

// ---------------- 边缘 (Canny 风格) ----------------
// 非极大值抑制 + 最短边缘段过滤, 返回边缘点及其单位梯度方向
// (对应 Steger 形状匹配的模型特征提取: 模板点 = NMS 后 |g|>=minContrast 的边缘点)
struct EdgePointSet {
    std::vector<int>   x, y;
    std::vector<float> gx, gy;   // 单位方向
    std::vector<float> mag;
    size_t size() const { return x.size(); }
};
EdgePointSet cannyPoints(const Image32f& img, float minContrast, int minSegLen);

// ---------------- 采样 ----------------
// 双线性采样, 图外返回 0
inline float bilinear(const float* plane, int w, int h, float x, float y) {
    if (x < 0.f || y < 0.f || x > w - 1.f || y > h - 1.f) return 0.f;
    int x0 = (int)x, y0 = (int)y;
    int x1 = x0 + 1 < w ? x0 + 1 : x0;
    int y1 = y0 + 1 < h ? y0 + 1 : y0;
    float fx = x - x0, fy = y - y0;
    const float* row0 = plane + (size_t)y0 * w;
    const float* row1 = plane + (size_t)y1 * w;
    float a = row0[x0] + (row0[x1] - row0[x0]) * fx;
    float b = row1[x0] + (row1[x1] - row1[x0]) * fx;
    return a + (b - a) * fy;
}
inline float bilinear(const std::vector<float>& plane, int w, int h, float x, float y) {
    return bilinear(plane.data(), w, h, x, y);
}

// ---------------- 阈值与区域 ----------------
int  otsuThreshold(const Image8& im);
// 自动提取"暗色零件"外接矩形: Otsu 二值 -> 最大 8 连通域 -> 外接框 + margin
Rect autoPartRoi(const Image8& im, int margin);
// 返回二值 mask 中最大 8 连通域的外接框 (mask 非零为前景)
Rect largestComponentBBox(const Image8& mask);

// ---------------- 仿射变换 ----------------
// dst = s * R(theta) * (src - o) + t , 角度弧度制, y 向下坐标系
struct Aff2 {
    double a = 1, b = 0, c = 0, d = 1, e = 0, f = 0;
    void apply(double x, double y, double& X, double& Y) const {
        X = a * x + b * y + e;
        Y = c * x + d * y + f;
    }
    Aff2 inverse() const;
};
Aff2 makeRigid(double thetaRad, double s, double ox, double oy, double tx, double ty);

// 简易并行 for (std::thread 分段), f(i, tid)
template <class F>
inline void parallelFor(int n, int nthreads, F&& f) {
    if (n <= 0) return;
    if (nthreads <= 1) {
        for (int i = 0; i < n; ++i) f(i, 0);
        return;
    }
    int nt = std::min(nthreads, n);
    std::vector<std::thread> ths;
    ths.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        ths.emplace_back([&f, n, nt, t]() {
            for (int i = t; i < n; i += nt) f(i, t);
        });
    }
    for (auto& th : ths) th.join();
}

// ---------------- 计时 ----------------
double nowMs();  // 相对毫秒计时

}  // namespace sm
