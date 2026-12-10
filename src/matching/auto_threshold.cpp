// ============================================================================
// 训练阈值(弱/强)自动探测
//
// 背景: line2D 的 weak_thresh / strong_thresh 是"贴着图走"的参数 ——
//   强阈值 = 训练图上梯度够强才能当模板特征点(只作用于训练侧, 不参与场景响应图),
//   弱阈值 = 场景图上多弱的边可以参与匹配(只作用于匹配侧, 不参与训练选点),
// 不同图片对比度差一个量级, 手调非常痛苦。
//
// 旧做法的坑(2026-12 重构): 原来只按"训练图自身梯度分位数 + 候选点约为期望特征点 3 倍"
// 打分, 这个口径完全不看场景, 于是会一路顶到搜索上界。实测 test/case4(亮红零件模板 vs
// 暗光/离焦实拍场景)给出的建议是 弱 127.5 / 强 255, 五张场景图全部匹配失败(得分 0~9);
// test/case3、test/case5 同样是强阈值被顶到 200 以上、真实场景几乎匹配不上。
// 根因: 强阈值越高, 候选池越小, selectScatteredFeatures 的初始间距
//   (distance = 候选数/特征数 + 1) 也越小, 特征点会挤在少数几条极端锐利的
//   高光/反光边缘上 —— 而这类边缘恰恰是离焦和反光最先抹掉的东西。实测同一张模板图:
//   强=255(候选 287) 时特征点只占 55 个粗网格, 强=10 时占 97 个, 场景平均分从 2.9 涨到 63.7。
//   "候选点约 3 倍"恰好会把这个退化解判成最优, 因为 287/100 ≈ 2.87。
//   弱阈值跟着 strong * weak_ratio 水涨船高只是次要因素(实测在同一 strong 下, weak 从 1 调到
//   127 影响很小), 但它同样失去了"按场景侧口径定值"的意义。
//
// 新做法(仍然复用训练时的口径, 绝不另起炉灶):
//   1. 按 train() 同样的方式做 padding / 组合掩码(正向-负向-排除区);
//   2. 梯度分布直接取自训练同款的 ColorGradientPyramid(它是 public 成员),
//      用来撒候选强阈值, 并给出"ROI 梯度中位数"等诊断;
//   3. **对每个候选阈值做真实的退化自匹配**: 把训练图按"离焦模糊 + 暗光降对比"
//      合成 3 档退化场景, 用候选阈值真跑一遍 addTemplate + match, 取"真值位置上"
//      的最低得分作为该候选的鲁棒分 robust。这一步直接度量"模板会不会过拟合到
//      模板图独有的极端高光边缘", 而不是靠候选点数猜;
//   4. 选阈值: 先看候选里"最好能做到多稳"(best_robust), 再在
//      robust >= max(robust_floor, best_robust - robust_margin) 的候选里取**强阈值最大**
//      的那个 —— 强阈值越大特征点越硬, 但只要鲁棒分离最优不远就算过关;
//      若所有候选都到不了这条线, 退而取 robust 最高的那个并在 note 里说明;
//      用"相对最优的容差"而不是单一绝对下限, 是因为不同图的鲁棒分上限差很多
//      (干净合成件 90+, 草地纹理只有 30 上下), 固定下限要么形同虚设要么永远不可达;
//   5. 可选做一次"原图自匹配自检"(self_score), 作为口径一致性的冒烟指标。
// ============================================================================
#include "matcher_core.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <streambuf>
#include <vector>

namespace sbm {

namespace {

// ---------------------------------------------------------------------------
// line2Dup 的 extractTemplate 在特征点不够时会往 std::cout 打日志, 扫阈值时会刷屏,
// 这里临时把 cout 接到一个空缓冲上(不影响别处输出)。
// ---------------------------------------------------------------------------
class NullStreamBuf : public std::streambuf {
public:
    int overflow(int c) override { return c == std::char_traits<char>::eof() ? 0 : c; }
    int sync() override { return 0; }
};

class CoutSuspend {
public:
    CoutSuspend() : prev_(std::cout.rdbuf(&buf_)) {}
    ~CoutSuspend() { std::cout.rdbuf(prev_); }
    CoutSuspend(const CoutSuspend&) = delete;
    CoutSuspend& operator=(const CoutSuspend&) = delete;

private:
    NullStreamBuf buf_;
    std::streambuf* prev_;
};

// 已排序序列的分位取值
float quantile_sorted(const std::vector<float>& v, float q) {
    if (v.empty()) return 0.f;
    double pos = static_cast<double>(v.size() - 1) * static_cast<double>(q);
    size_t i = static_cast<size_t>(pos);
    if (i >= v.size() - 1) return v.back();
    double f = pos - static_cast<double>(i);
    return v[i] * (1.0f - static_cast<float>(f)) + v[i + 1] * static_cast<float>(f);
}

// 复刻 extractTemplate 里的候选点判定: 5x5 局部极大 + 幅值过强阈值 + 方向量化有效
int count_candidates(const cv::Mat& magnitude,
                     const cv::Mat& angle,
                     const cv::Mat& local_mask,
                     float strong) {
    const int k = 2;   // nms_kernel_size / 2
    const float threshold_sq = strong * strong;
    int count = 0;

    for (int r = k; r < magnitude.rows - k; ++r) {
        const float* mag_center = magnitude.ptr<const float>(r);
        const float* mag_up1 = magnitude.ptr<const float>(r - 1);
        const float* mag_up2 = magnitude.ptr<const float>(r - 2);
        const float* mag_dn1 = magnitude.ptr<const float>(r + 1);
        const float* mag_dn2 = magnitude.ptr<const float>(r + 2);
        const uchar* mask_r = local_mask.empty() ? nullptr : local_mask.ptr<const uchar>(r);
        const uchar* ang_r = angle.ptr<const uchar>(r);

        for (int c = k; c < magnitude.cols - k; ++c) {
            if (mask_r && mask_r[c] == 0) continue;
            const float* mag_r = mag_center + c;
            float score = mag_r[0];
            if (score <= threshold_sq) continue;
            if (ang_r[c] == 0) continue;

            bool is_max = true;
            for (int dr = -k; dr <= k && is_max; ++dr) {
                const float* row = dr == -2 ? mag_up2 : (dr == -1 ? mag_up1 :
                                   (dr == 1 ? mag_dn1 : mag_dn2));
                const float* p = row + c;
                for (int dc = -k; dc <= k; ++dc) {
                    if (dr == 0 && dc == 0) continue;
                    if (score < p[dc]) { is_max = false; break; }
                }
            }
            if (is_max) ++count;
        }
    }
    return count;
}

// 最终阈值下再跑一次, 把特征点画到 ROI 上, 便于肉眼核对
cv::Mat draw_features_on_roi(const cv::Mat& padded_img,
                             const cv::Mat& padded_mask,
                             float weak, float strong, int feature_num,
                             int padding, int w, int h) {
    cv::Mat preview = padded_img(cv::Rect(padding, padding, w, h)).clone();
    // 预览图统一成三通道: 灰度图上画 (0,0,255) 只会取到第一个分量(黑点), 看不出特征点。
    if (preview.channels() == 1) cv::cvtColor(preview, preview, cv::COLOR_GRAY2BGR);
    else if (preview.channels() == 4) cv::cvtColor(preview, preview, cv::COLOR_BGRA2BGR);
    line2Dup::Template templ;
    {
        CoutSuspend muted;
        line2Dup::ColorGradientPyramid pyr(padded_img, padded_mask, weak,
                                           static_cast<size_t>(feature_num), strong);
        if (!pyr.extractTemplate(templ)) return preview;
        // 注意: ColorGradientPyramid::extractTemplate 只填 width/height(-1)/pyramid_level,
        // 不填 tl_x/tl_y (那是 addTemplate -> cropTemplates 才做的)。特征点坐标
        // 直接就是这张 padded 图上的坐标, 减掉 padding 才是 ROI 内坐标。
        for (const auto& f : templ.features) {
            int px = static_cast<int>(f.x) - padding;
            int py = static_cast<int>(f.y) - padding;
            if (px >= 0 && px < w && py >= 0 && py < h)
                cv::circle(preview, cv::Point(px, py), 2, cv::Scalar(0, 0, 255), -1);
        }
    }
    return preview;
}

// ---------------------------------------------------------------------------
// 合成退化档位: 现场图相对模板图常见的两类损失 —— 离焦(高斯模糊, 抹掉高频锐边)
// 与暗光(整体乘系数, 按比例压低梯度幅值)。三档覆盖"轻微/明显/严重", 取最差一档
// 作为候选阈值的鲁棒分, 因此阈值不会朝"只有模板图才有的极端高光边缘"上跑。
// ---------------------------------------------------------------------------
struct DegradeLevel {
    double sigma;   // 高斯模糊标准差(像素), 模拟离焦
    float alpha;    // 灰度乘系数, 模拟暗光/低对比
};

const DegradeLevel kDegradeLevels[] = {
    {1.2, 0.75f},   // 轻微离焦 + 略暗
    {2.2, 0.50f},   // 明显离焦 + 半亮度
    {3.2, 0.35f},   // 重离焦 + 暗光
};
constexpr int kDegradeCount = static_cast<int>(sizeof(kDegradeLevels) / sizeof(kDegradeLevels[0]));

// 判定"命中真值位置"的容差(像素)。自匹配的正确位置是模板包围盒左上角,
// 粗层定位精度受 T 限制, 留一点余量。
constexpr int kSelfTolPx = 16;

// 大图降档阈值: 退化评估要给每个候选跑一遍 addTemplate + K 次匹配,
// 面积越大越慢, 超过它只保留最重一档(最重一档本来就是约束项)。
constexpr double kHeavyPaddedArea = 8.0e6;

cv::Mat degrade_scene(const cv::Mat& src, double sigma, float alpha) {
    cv::Mat blurred;
    if (sigma > 0.05)
        cv::GaussianBlur(src, blurred, cv::Size(0, 0), sigma, sigma, cv::BORDER_REPLICATE);
    else
        blurred = src;
    if (alpha >= 0.999f) return blurred;
    cv::Mat out;
    blurred.convertTo(out, blurred.type(), static_cast<double>(alpha), 0.0);
    return out;
}

// 在退化场景上跑一次匹配, 只取"落在真值位置附近"的最高置信度。
// 只看真值位置而不是全局最大值: 模板若过拟合到某块高光, 它可能在这块高光上到处高分,
// 那属于误报而不是"还能认得出目标"。
float self_match_score(line2Dup::Detector& det, const cv::Mat& scene,
                       const std::string& class_id, int template_id,
                       int tl_x, int tl_y, int tol) {
    line2Dup::MatchParams mp;
    mp.class_ids.assign(1, class_id);
    mp.min_confidence = 1.f;   // 只要能出结果即可, 由调用方决定合格线
    mp.nms = true;
    mp.nms_overlap = 0.3f;
    mp.use_refine = false;
    mp.fill_overlap = false;
    mp.max_matches = 0;

    std::vector<line2Dup::Match> ms;
    {
        CoutSuspend muted;
        ms = det.match(scene, mp);
    }
    float best = 0.f;
    for (const auto& m : ms) {
        if (m.template_id != template_id) continue;
        if (std::abs(m.x - tl_x) <= tol && std::abs(m.y - tl_y) <= tol)
            best = std::max(best, m.similarity);
    }
    return best;
}

}  // namespace

// ===========================================================================
ThresholdEstimate estimate_train_thresholds(
    const cv::Mat& train_image, const std::vector<int>& roi,
    const cv::Mat& positive_mask, const cv::Mat& negative_mask,
    const std::vector<ExclusionZone>& exclusion_zones,
    const ThresholdSearchOptions& opt) {
    ThresholdEstimate out;
    out.requested_features = opt.feature_num > 0 ? opt.feature_num : 100;
    out.ok = false;

    // ---------- 1. 参数校验 / ROI 裁剪(与 train() 保持同样的口径) ----------
    if (train_image.empty()) throw std::invalid_argument("训练图为空。");
    if (roi.size() != 4) throw std::invalid_argument("roi 必须是 [x, y, w, h]。");
    const int x = roi[0], y = roi[1], w = roi[2], h = roi[3];
    if (w <= 0 || h <= 0) throw std::invalid_argument("ROI区域为空或无效。");
    cv::Rect roi_rect(x, y, w, h);
    if (roi_rect.x < 0 || roi_rect.y < 0 ||
        roi_rect.x + roi_rect.width > train_image.cols ||
        roi_rect.y + roi_rect.height > train_image.rows)
        throw std::invalid_argument("ROI区域超出训练图范围。");
    cv::Mat roi_image = train_image(roi_rect).clone();
    // line2D 内部的 Sobel 在 16 位输入上会读到越界内存, 统一按实际最大值压到 0~255,
    // 这样阈值单位也和 UI 上的 0~255 口径一致。
    if (roi_image.depth() != CV_8U) {
        double mx = 0.0;
        cv::minMaxLoc(roi_image, nullptr, &mx);
        cv::Mat conv;
        roi_image.convertTo(conv, CV_8U, mx > 0.0 ? 255.0 / mx : 1.0, 0.0);
        roi_image = conv;
    }
    // 通道数收敛到"单通道或三通道": 场景侧 fusion 链的首节点只认这两种
    // (BGR2GRAY_8UC3_8U 或 Gauss1x5_8U), 4 通道输入会直接触发
    // "first node is not compatible" 断言。训练侧能容忍 4 通道(走 BGRA2GRAY),
    // 但匹配侧不能 —— 这里先归一, 免得探测阶段崩在断言上。
    if (roi_image.channels() == 4) {
        cv::cvtColor(roi_image, roi_image, cv::COLOR_BGRA2BGR);
    } else if (roi_image.channels() != 1 && roi_image.channels() != 3) {
        cv::Mat gray;
        cv::cvtColor(roi_image, gray,
                     roi_image.channels() == 2 ? cv::COLOR_YUV2GRAY_YUY2 : cv::COLOR_BGR2GRAY);
        roi_image = gray;
    }

    // padding 与 MatcherCore::train 保持一致: 只需容下"ROI 绕自身中心旋转/缩放后的
    // 扫掠包围盒"。旧公式 diagonal*max_scale*1.5 + 50 对扁长 ROI 会开出数倍面积的
    // padded 图, 探测阶段的耗时与内存都随面积线性上涨, 且自检的"4M 像素"上限会被
    // 轻易触发 —— 大模板反而拿不到自检保护, 正好是 case3/case4/case5 翻车的那批图。
    double diagonal = std::sqrt(static_cast<double>(w) * w + static_cast<double>(h) * h);
    double max_scale = std::max(static_cast<double>(opt.scale_end), 1.0);
    int padding = static_cast<int>(
        std::ceil((diagonal * max_scale - std::min(w, h)) * 0.5)) + 60;
    const int padded_w = w + 2 * padding, padded_h = h + 2 * padding;

    cv::Mat padded_img = cv::Mat::zeros(padded_h, padded_w, roi_image.type());
    roi_image.copyTo(padded_img(cv::Rect(padding, padding, w, h)));

    // ---------- 2. 组合掩码(正向 / 负向 / 排除区), 与 train() 第 4 步一致 ----------
    cv::Mat padded_mask = cv::Mat::zeros(padded_h, padded_w, CV_8UC1);
    bool have_positive = false;
    cv::Mat pm = mask_for_roi(positive_mask, roi_rect, train_image.size());
    if (!pm.empty() && cv::countNonZero(pm) > 0) {
        have_positive = true;
        pm.copyTo(padded_mask(cv::Rect(padding, padding, w, h)));
    }
    if (!have_positive)
        cv::rectangle(padded_mask, cv::Rect(padding, padding, w, h), cv::Scalar(255), -1);

    cv::Mat nm = mask_for_roi(negative_mask, roi_rect, train_image.size());
    if (!nm.empty() && cv::countNonZero(nm) > 0)
        padded_mask(cv::Rect(padding, padding, w, h)).setTo(0, nm);
    for (const ExclusionZone& zone : exclusion_zones) {
        int px = zone.x + padding, py = zone.y + padding;
        if (zone.type == "exclude_rect") {
            cv::rectangle(padded_mask, cv::Rect(px, py, zone.w, zone.h), cv::Scalar(0), -1);
        } else if (zone.type == "exclude_ellipse") {
            cv::ellipse(padded_mask, cv::Point(px + zone.w / 2, py + zone.h / 2),
                        cv::Size(zone.w / 2, zone.h / 2), 0, 0, 360, cv::Scalar(0), -1);
        }
    }

    // ---------- 3. 梯度分布统计(只用于撒候选强阈值 + 诊断) ----------
    // 直接拿训练同款的 ColorGradientPyramid(public 成员)当数据源, 不另写一套 Sobel。
    // 这里用"很宽松"的弱阈值先建一次: hysteresis 几乎不放过任何像素, magnitude
    // 就接近原始梯度分布, 用来撒候选强阈值最合适。
    cv::Mat local_mask;
    cv::erode(padded_mask, local_mask, cv::Mat(), cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);

    std::vector<float> grads;      // 有效区内的等效梯度幅值(已排序)
    grads.reserve(static_cast<size_t>(local_mask.total()));
    {
        line2Dup::ColorGradientPyramid ref_pyr(padded_img, padded_mask,
                                               opt.strong_min * opt.weak_ratio,
                                               static_cast<size_t>(out.requested_features),
                                               opt.strong_min);
        for (int r = 0; r < local_mask.rows && r < ref_pyr.magnitude.rows; ++r) {
            const uchar* mr = local_mask.ptr<const uchar>(r);
            const float* vr = ref_pyr.magnitude.ptr<const float>(r);
            for (int c = 0; c < local_mask.cols && c < ref_pyr.magnitude.cols; ++c)
                if (mr[c]) grads.push_back(std::sqrt(vr[c]));
        }
    }
    out.mask_pixels = static_cast<int>(grads.size());
    out.features_image = roi_image.clone();
    if (out.features_image.channels() == 1)
        cv::cvtColor(out.features_image, out.features_image, cv::COLOR_GRAY2BGR);

    if (out.mask_pixels < 20) {
        out.note = "有效区域太小(疑似涂抹掩码把 ROI 屏蔽光了), 无法探测阈值。";
        return out;
    }
    std::sort(grads.begin(), grads.end());
    out.median_gradient = quantile_sorted(grads, 0.5f);
    out.p95_gradient = std::max(quantile_sorted(grads, 0.95f), 1.f);

    if (out.p95_gradient < 1.5f) {   // 图里几乎没有梯度: 给默认值 + 提示
        out.note = "ROI 内几乎没有梯度(疑似纯色 / 严重模糊), 无法自动探测, 已回退到默认阈值 (弱 30 / 强 60)。";
        return out;
    }

    // ---------- 4. 沿梯度分位数撒候选强阈值 ----------
    static const float kQuantiles[] = {
        0.999f, 0.995f, 0.99f, 0.98f, 0.97f, 0.95f, 0.93f, 0.90f, 0.87f, 0.85f,
        0.82f, 0.80f, 0.77f, 0.75f, 0.72f, 0.70f, 0.65f, 0.60f, 0.55f, 0.50f,
        0.45f, 0.40f, 0.35f, 0.30f, 0.25f, 0.20f, 0.15f
    };
    // 分位表本身是"从大到小"写的, 这里反过来遍历, 得到升序阶梯, 并按"相邻至少相差 10%"
    // 去重 —— 重尾分布(高光/反光)下高端分位会挤成一堆, 全评估一遍纯属浪费。
    std::vector<float> ladder;   // 升序
    for (int qi = static_cast<int>(sizeof(kQuantiles) / sizeof(kQuantiles[0])) - 1; qi >= 0; --qi) {
        float v = std::min(quantile_sorted(grads, kQuantiles[qi]), opt.strong_max);
        v = std::max(v, opt.strong_min);
        if (!ladder.empty() && v <= ladder.back() * 1.10f) continue;
        ladder.push_back(v);
    }
    if (ladder.empty()) {
        out.note = "未能从梯度分布中生成候选阈值, 已回退到默认阈值。";
        return out;
    }

    // ---------- 5. 退化场景(合成离焦 + 暗光) ----------
    // 场景 = padded 训练图本身; 尺寸补到 16 的倍数(MIPP 步长要求), 与 MatcherCore::match 一致。
    cv::Mat scene_base = padded_img.clone();
    if (scene_base.rows % 16 != 0 || scene_base.cols % 16 != 0) {
        const int nh = (scene_base.rows + 15) / 16 * 16;
        const int nw = (scene_base.cols + 15) / 16 * 16;
        cv::Mat padded = cv::Mat::zeros(nh, nw, scene_base.type());
        scene_base.copyTo(padded(cv::Rect(0, 0, scene_base.cols, scene_base.rows)));
        scene_base = padded;
    }
    std::vector<cv::Mat> scenes;
    const bool heavy = static_cast<double>(padded_w) * padded_h > kHeavyPaddedArea;
    const int first_level = heavy ? kDegradeCount - 1 : 0;   // 大图只跑最重一档
    for (int k = first_level; k < kDegradeCount; ++k)
        scenes.push_back(degrade_scene(scene_base, kDegradeLevels[k].sigma,
                                       kDegradeLevels[k].alpha));

    cv::Mat obj_mask = cv::Mat::zeros(padded_h, padded_w, CV_8UC1);
    cv::rectangle(obj_mask, cv::Rect(padding, padding, w, h), cv::Scalar(255), -1);

    std::vector<int> levels = opt.pyramid_levels;
    if (levels.empty()) levels = {4, 8};

    const int min_features = std::max(10, static_cast<int>(std::round(out.requested_features * 0.6f)));

    // ---------- 6. 逐个候选真跑一遍: 训练模板 + 退化自匹配 ----------
    struct Cand {
        float strong = 0.f;
        float weak = 0.f;
        int n_feat = 0;
        float robust = 0.f;      // 各退化档自匹配得分的最小值
    };
    std::vector<Cand> scored;
    scored.reserve(ladder.size());

    for (float s : ladder) {
        // 弱阈值仍是强阈值的比例(对外参数语义不变), 但夹住上界保证 weak < strong:
        // 两者作用于不同侧, 同值时 strong 侧会连带把场景门控抬得过高。
        float wk = s * opt.weak_ratio;
        wk = std::max(wk, 1.0f);
        wk = std::min(wk, s * 0.95f);

        Cand c;
        c.strong = s;
        c.weak = wk;

        line2Dup::Detector det(out.requested_features, levels, wk, s);
        int tid = -1;
        {
            CoutSuspend muted;
            tid = det.addTemplate(padded_img, "self", obj_mask, 0);
        }
        if (tid < 0) continue;

        const std::vector<line2Dup::Template>& tps = det.getTemplates("self", tid);
        const line2Dup::Template* t0 = nullptr;
        for (const auto& t : tps)
            if (t.pyramid_level == 0) { t0 = &t; break; }
        if (t0 == nullptr && !tps.empty()) t0 = &tps[0];
        if (t0 == nullptr) continue;
        c.n_feat = static_cast<int>(t0->features.size());
        if (c.n_feat < 10) continue;

        c.robust = 100.f;
        for (const cv::Mat& scene : scenes) {
            const float sc = self_match_score(det, scene, "self", tid,
                                              t0->tl_x, t0->tl_y, kSelfTolPx);
            c.robust = std::min(c.robust, sc);
        }
        scored.push_back(c);
    }

    // ---------- 7. 选阈值 ----------
    // 主规则: 先看这批候选"最好能做到多稳"(best_robust), 再在
    //   robust >= max(robust_floor, best_robust - robust_margin)
    // 的候选里取**强阈值最大**的那个 —— 强阈值越大特征点越硬, 但只要鲁棒分离最优不远,
    // 就说明它没有过拟合到模板图独有的极端高光边缘。
    // 用"相对最优的容差"而不是单一绝对下限, 是因为不同图的鲁棒分上限差很多:
    // 干净合成件能到 90+, 草地纹理这类只能到 30 左右, 固定下限要么形同虚设要么永远不可达。
    // 绝对下限只做兜底: 最好都到不了它, 就取鲁棒分最高的并明确提示。
    float best_robust = -1.f;
    for (const Cand& c : scored)
        if (c.n_feat >= min_features) best_robust = std::max(best_robust, c.robust);
    const float target = std::max(opt.robust_floor, best_robust - opt.robust_margin);

    const Cand* best = nullptr;          // 达标候选里强阈值最大的
    const Cand* most_robust = nullptr;   // 兜底: 全体候选里鲁棒分最高的
    for (const Cand& c : scored) {
        // 打平时取强阈值更大的(更保守): 同样的鲁棒分下, 特征点更硬一点更抗误报
        if (most_robust == nullptr || c.robust >= most_robust->robust) most_robust = &c;
        if (c.n_feat < min_features) continue;
        if (c.robust + 1e-3f >= target) {
            if (best == nullptr || c.strong > best->strong) best = &c;
        }
    }
    const bool reached_target = (best != nullptr);
    if (best == nullptr) best = most_robust;
    if (best == nullptr) {
        out.note = "ROI 内取不到足够的强边缘, 该 ROI 不适合模板训练: 请确认 ROI 是否框住目标本体, "
                   "或用涂抹掩码去掉杂纹理。";
        return out;
    }

    out.strong_thresh = std::round(best->strong * 10.f) / 10.f;
    out.weak_thresh = std::round(best->weak * 10.f) / 10.f;
    out.features = best->n_feat;
    out.robust_score = best->robust;
    out.ok = true;

    // ---------- 8. 候选点数诊断(只在最终阈值上算一次) ----------
    {
        CoutSuspend muted;
        line2Dup::ColorGradientPyramid pyr(padded_img, padded_mask, best->weak,
                                           static_cast<size_t>(out.requested_features),
                                           best->strong);
        out.candidates = count_candidates(pyr.magnitude, pyr.angle, local_mask, best->strong);
    }

    // ---------- 9. 提示语 ----------
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "建议阈值: 弱 %.1f / 强 %.1f (期望特征点 %d, 实得 %d, 候选点 %d, "
                  "ROI 梯度中位数 %.1f, 退化自匹配最差 %.1f)",
                  out.weak_thresh, out.strong_thresh, out.requested_features,
                  out.features, out.candidates, out.median_gradient, out.robust_score);
    out.note = buf;

    if (!reached_target) {
        std::snprintf(buf, sizeof(buf),
                      " | 注意: 所有候选阈值在\"离焦/暗光\"退化场景下自匹配都到不了 %.0f 分"
                      "(最好只有 %.1f), 已取最稳的一组。请确认训练图与现场图差异是否过大, "
                      "或适当降低特征点数量/放大 ROI。",
                      target, out.robust_score);
        out.note += buf;
    }
    if (out.features < min_features)
        out.note += " | 注意: ROI 内够强的边缘不足, 已尽量取满; 确认 ROI 是否框住目标本体, 或用涂抹掩码去掉杂纹理。";
    if (out.strong_thresh < 12.f)
        out.note += " | 注意: 该图整体对比很低, 强阈值已压得很低; 若匹配误报多, 请把强阈值手动抬高 10~20。";

    // ---------- 10. 原图自匹配自检(冒烟测试) ----------
    if (opt.run_self_check && static_cast<double>(padded_w) * padded_h <= 1.6e7) {
        try {
            // 场景 = 训练图本身。不做任何滤波: 与 MatcherCore::match 的口径一致
            // (模板与场景两侧都不滤), 这样自检得分就是真实可达的上限。
            line2Dup::Detector det(out.requested_features, levels,
                                   out.weak_thresh, out.strong_thresh);
            int tid = -1;
            {
                CoutSuspend muted;
                tid = det.addTemplate(padded_img, "self", obj_mask, 0);
            }
            if (tid >= 0) {
                const std::vector<line2Dup::Template>& tps = det.getTemplates("self", tid);
                int tl_x = 0, tl_y = 0;
                for (const auto& t : tps)
                    if (t.pyramid_level == 0) { tl_x = t.tl_x; tl_y = t.tl_y; break; }
                out.self_score = self_match_score(det, scene_base, "self", tid,
                                                  tl_x, tl_y, kSelfTolPx);
            }
        } catch (...) {
            out.self_score = -1.0;   // 自检失败不影响主结果
        }
        if (out.self_score >= 0.0) {
            std::snprintf(buf, sizeof(buf), " | 原图自匹配自检 %.1f%%", out.self_score);
            out.note += buf;
        }
    }

    // ---------- 11. 特征点预览图 ----------
    out.features_image = draw_features_on_roi(padded_img, padded_mask, out.weak_thresh,
                                              out.strong_thresh, out.requested_features,
                                              padding, w, h);
    return out;
}

}  // namespace sbm
