// ============================================================================
// ImgProc.h - 手写图像处理原语 (零依赖, 不调用任何第三方库)
//   高斯滤波 / 图像金字塔 / Sobel 梯度 / Canny 边缘点 / 双线性采样
//   Otsu 阈值 / 连通域 / 仿射变换
// ============================================================================
#pragma once
#include "Image.h"
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>
#include <thread>
#include <algorithm>
#include <chrono>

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
// 搜索侧阈值推导用的幅值直方图 bin 数 ([0,1024) 幅值域, bin 宽 0.25;
// 与 inferSearchMinContrast 的分域一致, 见 ShapeMatcher.h)
enum { SM_MAG_HIST_BINS = 4096 };
// magHistOut 非空时 (须配合 withMag=true): 建场同时按幅值累加 SM_MAG_HIST_BINS
// 直方图 (融合进建场内核, 免去对 mag 的第二次全图流式扫描), bin 宽 0.25 覆盖
// [0,1024) 幅值域; 输出前先清零, 调用方据此做分位数统计。
void gradientField(const Image32f& img, float minContrast, GradField& out, bool withMag = false,
                   std::vector<uint32_t>* magHistOut = nullptr);
// 带零边界的梯度场: 直接输出 (w+2*pad)x(h+2*pad) 的 padded 字段, 等价于
// gradientField() + padField() 但省一次整图拷贝 (内容语义完全一致)
void gradientFieldPadded(const Image32f& img, float minContrast, int pad, GradField& out);

// L0 幅值直方图 (自动搜索阈值推导专用): 直方图与 gradientField(img, 0, out, true,
// &hist) 逐位一致 (同一 gauss5H/sobel 内核、同一 sqrt 与分箱), 但不写 dx/dy/mag
// 数组。单趟流式: 各线程用 3 行环形缓冲先 gauss 再 sobel+hist, 平滑行不出线程
// (缓存驻留), 免全图平滑中间缓冲的 DRAM 写+回读 (~20MB/帧)。
void magHistogramL0(const Image32f& img, std::vector<uint32_t>& hist);

// 在 f0 (全尺寸缓冲, 允许含旧帧数据) 中为 n 个候选中心 cxy[2i]=(x,y) 各填充半径
// winR 的 L0 窗口梯度场: 窗口内与 gradientField(img0, thr, f0, false) 逐位一致。
// 实现按"行并集"组织: 并集行 ±1 先并行 gauss5H, 再并行对每个并集行做整行 sobel
// (同一内核), 按行桶把各窗口的列段拷入 —— 重叠窗口不重复算。
// 窗口外不触碰 (旧值残留无害: 消费层只在候选窗口 ±r0max 内采样)。dysm 非空
// (全图尺寸) 时窗口内 dysm==0 的像素 dx/dy 清零 (与 applyDysmToFields 在 L0
// 的语义一致)。
void fillFieldWindowsL0(const Image32f& img0, float thr, const Image8* dysm,
                        const int* cxy, int n, int winR, GradField& f0);

// 单候选便捷封装 (等价 fillFieldWindowsL0 n=1)
inline void fillFieldWindowL0(const Image32f& img0, float thr, const Image8* dysm,
                              int cx, int cy, int winR, GradField& f0) {
    const int cxy[2] = {cx, cy};
    fillFieldWindowsL0(img0, thr, dysm, cxy, 1, winR, f0);
}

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

// 可复用并行 for: worker 线程按调用线程 thread_local 常驻, 避免每次调用
// 新建/销毁 N 个 std::thread (一帧内 parallelFor 调用十余次, 创建开销累积明显)。
// 每个调用线程拥有独立池 => 不同句柄在不同线程并发调用时互不干扰,
// 与"同一句柄不支持并发、不同句柄可并发"的线程约定一致。
// 实现要点: 用 epoch 版本号区分批次, done_ 在每批开始前清零, 仅 id<nt 的 worker
// 参与本批并计入 done_; 任务体在锁内按值复制到 std::function, 生命周期覆盖整批。
// 线程回收: 句柄销毁时调用 shutdown() 主动 join 本池 worker; worker 空闲超过
// kIdleMs 也会自行退休, 兜底"销毁发生在别的线程/忘了销毁"的场景, 避免 CLR 宿主
// 关闭时仍有本 DLL 创建的线程存活。
class ParallelPool {
public:
    static ParallelPool& instance() {
        static thread_local ParallelPool pool;
        return pool;
    }
    ~ParallelPool() { shutdown(); }

    // 回收本线程池的 worker。之后再次 dispatch 会按需重建, 可重复使用。
    void shutdown() {
        std::vector<std::thread> toJoin;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (workers_.empty()) return;
            stop_ = true;
            toJoin.swap(workers_);
            fn_ = nullptr;       // 释放可能捕获调用栈引用的任务体
            nt_ = 1;
            done_ = 0;
        }
        cv_start_.notify_all();
        for (std::thread& th : toJoin) if (th.joinable()) th.join();
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = false;
        }
    }
    ParallelPool(const ParallelPool&) = delete;
    ParallelPool& operator=(const ParallelPool&) = delete;

    template <class F>
    void dispatch(int n, int nt, F&& f) {
        std::function<void(int)> body = [&](int t) {
            for (int i = t; i < n; i += nt) f(i, t);
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            // 建 worker 与本批参数在同一把锁内落定, 避免 worker 在两者之间
            // 空闲退休导致本批等不到 done_。
            ensureWorkersLocked(std::max(0, nt - 1));
            fn_ = body;          // 按值复制, worker 持有独立副本
            nt_ = nt;
            done_ = 0;
            ++epoch_;
            ++active_;
        }
        cv_start_.notify_all();
        body(0);  // 调用线程自身承担 t=0 分片，与旧 parallelFor 行为一致
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return done_ >= nt - 1; });
        --active_;
    }

private:
    ParallelPool() = default;

    static constexpr int kIdleMs = 300;

    // 调用时持有 mu_
    void ensureWorkersLocked(int count) {
        while ((int)workers_.size() < count) {
            const int id = (int)workers_.size() + 1;
            const uint64_t startEpoch = epoch_;  // 新建 worker 从当前批次起算, 不执行旧任务
            workers_.emplace_back([this, id, startEpoch]() { workerLoop(id, startEpoch); });
        }
    }
    void workerLoop(int id, uint64_t seen) {
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            if (!cv_start_.wait_for(lk, std::chrono::milliseconds(kIdleMs),
                                    [&] { return stop_ || epoch_ != seen; })) {
                // 空闲且没有进行中的批次: 自行退休。自线程不能 join, 只能 detach
                // 后从池里摘除, 下次 dispatch 会重建。
                if (!stop_ && active_ == 0 && epoch_ == seen) { retireSelfLocked(); return; }
                continue;
            }
            if (stop_) return;
            seen = epoch_;
            std::function<void(int)> fn = fn_;  // 锁内复制，避免悬垂
            const int nt = nt_;
            lk.unlock();
            if (id < nt) fn(id);                // id>=nt 的 worker 本轮闲置
            lk.lock();
            if (id < nt && ++done_ >= nt - 1) cv_done_.notify_one();
        }
    }

    // 调用时持有 mu_
    void retireSelfLocked() {
        const auto self = std::this_thread::get_id();
        for (auto it = workers_.begin(); it != workers_.end(); ++it) {
            if (it->get_id() == self) {
                it->detach();
                workers_.erase(it);
                return;
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_, cv_done_;
    std::function<void(int)> fn_;
    int nt_ = 1, done_ = 0, active_ = 0;
    uint64_t epoch_ = 0;
    bool stop_ = false;
};

// 并行 for: f(i, tid)，worker 池按调用线程复用。
template <class F>
inline void parallelFor(int n, int nthreads, F&& f) {
    if (n <= 0) return;
    if (nthreads <= 1) {
        for (int i = 0; i < n; ++i) f(i, 0);
        return;
    }
    ParallelPool::instance().dispatch(n, std::min(nthreads, n), f);
}

// ---------------- 计时 ----------------
double nowMs();  // 相对毫秒计时

}  // namespace sm
