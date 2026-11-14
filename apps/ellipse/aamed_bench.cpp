/*
 * aamed_bench.cpp
 * AAMED(弧邻接矩阵)椭圆检测的单图性能基准。
 * 与 apps/ellipse/ellipse_bench.cpp(standard 路)对照使用。
 *
 * 用法:
 *   aamed_bench <image> [--iters N]
 *
 *   --iters N   正式计时 N 次(默认 7)。第 0 轮为预热(首次调用含 Node_FC
 *               预分配, 1080p 约 550MB, 不计入分段统计的对比基准)。
 *
 * 分段耗时来自上游自带的 DETAIL_BREAKDOWN 统计(definition.h 默认开启),
 * 结束时调用 showDatasetBreakdown() 打印各阶段平均值:
 *   Pre-Processing  = 高斯模糊 + Canny + findContours + BoldEdge
 *   Arc Segmentation = approxPolyDP + FSA_Segment
 *   Arc Grouping    = 排序/KD树/邻接矩阵/linkArcs/GetArcMat/根弧搜索组合,
 *                     其中 Ellipse Fitting / Validation 两项单独列出(已从
 *                     Grouping 里扣除)
 *   Ellipse Cluster = NMS
 */
#include <opencv2/opencv.hpp>

#include "FLED.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n == 0) return 0.0;
    if (n % 2) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// 结果签名: 供优化前后逐项对比(cx/cy/a/b/phi/score)
static void print_signature(FLED& aamed, int idx) {
    std::printf("[run %d] ellipses=%zu\n", idx, aamed.detEllipses.size());
    char buf[2048];
    size_t off = 0;
    for (size_t i = 0; i < aamed.detEllipses.size(); ++i) {
        const cv::RotatedRect& rr = aamed.detEllipses[i];
        double score = (i < aamed.GetDetEllipseScore().size()) ? aamed.GetDetEllipseScore()[i] : 0.0;
        int n = std::snprintf(buf + off, sizeof(buf) - off,
                              "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f | ",
                              rr.center.x, rr.center.y,
                              rr.size.width, rr.size.height, rr.angle, score);
        if (n < 0) break;
        off += (size_t)n;
    }
    if (off) std::printf("  sig: %s\n", buf);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <image> [--iters N]\n", argv[0]);
        return 1;
    }
    int iters = 7;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--iters") == 0) iters = std::atoi(argv[i + 1]);
    }
    iters = std::max(iters, 1);

    cv::Mat img = cv::imread(argv[1], cv::IMREAD_COLOR);
    if (img.empty()) {
        std::printf("failed to load image: %s\n", argv[1]);
        return 1;
    }
    cv::Mat gray;
    if (img.channels() == 3) cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    else gray = img;

    // 与 sbm::AamedDetector 同参数: 默认 SetParameters(CV_PI/3, 3.4, 0.77),
    // NMS IoU 0.7(OUR_CLUSTER_METHOD 下的透传值)
    FLED aamed(gray.rows, gray.cols);
    aamed.SetParameters(CV_PI / 3.0, 3.4, 0.77);
    aamed.SetNMSIoU(0.7);

    std::vector<double> times;
    times.reserve(iters + 1);
    for (int i = 0; i <= iters; ++i) {
        // run_FLED 会 GaussianBlur 就地改图, 每轮传副本(与适配层一致)
        cv::Mat work = gray.clone();
        const auto t0 = std::chrono::steady_clock::now();
        aamed.run_FLED(work);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        times.push_back(ms);
        // ds_* 累加器只在 showDetailBreakdown 里递增, 正式轮每轮调用一次(不打印);
        // 预热轮跳过, 避免 OpenCV 首次惰性初始化污染平均值
        cv::Vec<double, 10> det;
        if (i > 0) aamed.showDetailBreakdown(det, 0);
        if (i == 0) {
            std::printf("[warmup] ellipses=%zu, %.2f ms (含首次 Node_FC 预分配)\n",
                        aamed.detEllipses.size(), ms);
        }
        if (i == 1) print_signature(aamed, i);
    }

    const double med = median_of(times);
    double sum = 0, tmin = times.front();
    for (double t : times) {
        sum += t;
        if (t < tmin) tmin = t;
    }
    std::printf("image %dx%d: median %.2f ms, mean %.2f ms, min %.2f ms, n=%zu\n",
                gray.cols, gray.rows, med, sum / times.size(), tmin, times.size());

    std::printf("--- DETAIL_BREAKDOWN (第 1..%d 轮平均) ---\n", iters);
    aamed.showDatasetBreakdown();
    return 0;
}
