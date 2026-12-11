// ============================================================================
// Image.h - 基础图像类型 (零依赖)
//
// 项目: VisionMaster "高精度匹配/快速匹配" 算法复现
// 说明: 所有图像按行优先存储, 坐标约定 x=列(0..w-1), y=行(0..h-1), y 向下。
// ============================================================================
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

namespace sm {

// 全局圆周率常量 (C++17 内联变量)
inline constexpr double kPi = 3.14159265358979323846;

// 8 位灰度图
struct Image8 {
    int w = 0, h = 0;
    std::vector<uint8_t> data;

    Image8() = default;
    Image8(int w_, int h_, uint8_t fill = 0) : w(w_), h(h_), data((size_t)w_ * h_, fill) {}
    bool empty() const { return data.empty(); }
    bool inside(int x, int y) const { return x >= 0 && y >= 0 && x < w && y < h; }
    uint8_t at(int x, int y) const { return data[(size_t)y * w + x]; }
    uint8_t& at(int x, int y) { return data[(size_t)y * w + x]; }
    void fill(uint8_t v) { std::fill(data.begin(), data.end(), v); }
};

// 32 位浮点灰度图
struct Image32f {
    int w = 0, h = 0;
    std::vector<float> data;

    Image32f() = default;
    Image32f(int w_, int h_, float fill = 0.f) : w(w_), h(h_), data((size_t)w_ * h_, fill) {}
    bool empty() const { return data.empty(); }
    float at(int x, int y) const { return data[(size_t)y * w + x]; }
    float& at(int x, int y) { return data[(size_t)y * w + x]; }
};

// 24 位 RGB 图 (用于结果可视化)
struct ImageRGB {
    int w = 0, h = 0;
    std::vector<uint8_t> data;  // RGB 交错存储

    ImageRGB() = default;
    ImageRGB(int w_, int h_, uint8_t fill = 0) : w(w_), h(h_), data((size_t)w_ * h_ * 3, fill) {}
    void set(int x, int y, uint8_t r, uint8_t g, uint8_t b) {
        if (x < 0 || y < 0 || x >= w || y >= h) return;
        uint8_t* p = &data[((size_t)y * w + x) * 3];
        p[0] = r; p[1] = g; p[2] = b;
    }
    void fillAll(uint8_t r, uint8_t g, uint8_t b) {
        for (size_t i = 0; i + 2 < data.size(); i += 3) { data[i] = r; data[i + 1] = g; data[i + 2] = b; }
    }
};

// 简单矩形
struct Rect {
    int x = 0, y = 0, w = 0, h = 0;
    Rect() = default;
    Rect(int x_, int y_, int w_, int h_) : x(x_), y(y_), w(w_), h(h_) {}
    int x1() const { return x + w - 1; }
    int y1() const { return y + h - 1; }
    bool valid() const { return w > 0 && h > 0; }
};

// 确定性伪随机数 (LCG, 用于点序打乱与合成测试场景, 保证结果可复现)
struct LCG {
    uint64_t s;
    explicit LCG(uint64_t seed = 12345) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t)(s >> 33);
    }
    // [0, n)
    uint32_t next(uint32_t n) { return next() % n; }
    double next01() { return (double)next() / 4294967296.0; }
};

}  // namespace sm
