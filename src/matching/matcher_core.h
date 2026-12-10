#ifndef SBM_MATCHER_CORE_H
#define SBM_MATCHER_CORE_H
// 纯 C++ 内核: 训练 / 加载 / 匹配的完整实现, 不含任何 pybind11 / Python / NumPy 依赖。
//
// 设计要点:
//   - 对外接口只用 POD 结构体 + cv::Mat, 方便再挂任意前端 (pybind11 / C ABI / C++/CLI);
//   - 中文路径在内核侧根治: YAML 用 FileStorage MEMORY 模式读写内存,
//     再以 std::filesystem(UTF-8) 落盘;
//   - 语义与旧版 matcher.py 完全一致 (字段名 / 计算口径 / 产物格式)。
//
// 本文件(及其 .cpp)不允许 include 任何 pybind11 头文件。

#include <opencv2/core.hpp>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "line2Dup.h"

namespace sbm {

// ---------------- 训练参数 ----------------
struct TrainParams {
    int feature_num = 100;
    std::vector<int> pyramid_levels{4, 8};
    float weak_thresh = 30.f;
    float strong_thresh = 60.f;
    float angle_start = 0.f;
    float angle_extent = 0.f;
    float angle_step = 15.f;
    float scale_start = 1.f;
    float scale_end = 1.f;
    float scale_step = 0.5f;
};

// add_template_class 的覆盖参数。每项独立带 has_* 标记:
// 调用方没给就用 has=false, 保留原有值。
struct TrainParamsOverride {
    bool has_feature_num = false;
    int feature_num = 0;
    bool has_pyramid_levels = false;
    std::vector<int> pyramid_levels;
    bool has_weak_thresh = false;
    float weak_thresh = 0.f;
    bool has_strong_thresh = false;
    float strong_thresh = 0.f;
};

// 排除区: type 为 "exclude_rect" 或 "exclude_ellipse"
struct ExclusionZone {
    std::string type;
    int x = 0, y = 0, w = 0, h = 0;
};

// ---------------- 阈值自动探测 ----------------
// 训练时 weak_thresh / strong_thresh 必须同时贴合"训练图"和"现场图":
//   强阈值  决定训练图上哪些点够强才能成为模板特征点(太高 -> 特征点挤在少数极端锐利的高光边缘上,
//           现场一离焦就全丢; 太低 -> 抓到噪声/纹理)
//   弱阈值  决定场景图上多弱的边可以参与匹配(太高 -> 场景下目标边缘对不上、置信度上不去; 太低 -> 噪声 responses 变多)
// 手调这两个数很痛苦, estimate_train_thresholds() 按"模板能不能认出被劣化过的自己"给出建议值。
//
// 打分口径(见 auto_threshold.cpp):
//   把训练图合成若干档"离焦模糊 + 暗光降对比"的退化场景, 每个候选阈值真跑一遍
//   addTemplate + match, 取"真值位置上"的最低置信度作为鲁棒分 robust。
//   选阈值时先看候选里最好的 robust, 再在 robust 不低于"最优 - robust_margin"的候选里
//   取强阈值最大的那个 —— 强阈值越大特征点越硬, 但只有扛得住退化才算数;
//   全都扛不住时取 robust 最高的并提示。
//   这样阈值不会朝"只有模板图才有的极端高光边缘"上跑(case4: 亮红零件模板 vs 暗光离焦现场)。
struct ThresholdEstimate {
    float weak_thresh = 30.f;      // 建议弱阈值
    float strong_thresh = 60.f;    // 建议强阈值
    bool ok = false;               // false = 图本身没法给出可信建议(如 ROI 内几乎无梯度), 此时为默认值
    // ---- 诊断(供 UI / 日志展示, 便于人工复核) ----
    int mask_pixels = 0;           // 参与训练的有效像素数(ROI 减去屏蔽区)
    int requested_features = 0;    // 期望特征点数
    int candidates = 0;            // 该阈值下的候选点数
    int features = 0;              // 该阈值下实际取到的特征点数
    float median_gradient = 0.f;   // 有效区梯度幅值中位数(内部比较用的"等效梯度")
    float p95_gradient = 0.f;
    float robust_score = -1.f;     // 退化场景自匹配的最低置信度(选阈值用的主指标), -1 = 未计算
    float self_score = -1.f;       // 用训练图自己当场景做一次自匹配的置信度, -1 = 未计算
    std::string note;              // 提示语
    cv::Mat features_image;        // ROI 原图 + 探测到的特征点(红点), 便于肉眼核对
};

struct ThresholdSearchOptions {
    int feature_num = 100;         // 与 TrainParams::feature_num 一致
    std::vector<int> pyramid_levels{4, 8};   // 与 TrainParams::pyramid_levels 一致(自检时用)
    float scale_end = 1.f;         // 与 TrainParams::scale_end 一致(只影响 padding 计算, 让统计口径与训练一致)
    float weak_ratio = 0.5f;       // 弱阈值 = weak_ratio * 强阈值(会自动夹到 < 强阈值)
    float strong_min = 4.f;        // 强阈值搜索下界
    float strong_max = 255.f;      // 强阈值搜索上界(阈值单位就是 0~255, 别超过它)
    // 退化场景(离焦 + 暗光)自匹配的选阈值容差: 先看候选里"最好能做到多稳"(best_robust),
    // 再在 robust >= max(robust_floor, best_robust - robust_margin) 的候选里取强阈值最大的。
    // 用相对最优的容差而不是单一绝对下限, 是因为不同图的鲁棒分上限差很多(干净合成件 90+,
    // 草地纹理只有 30 左右), 固定下限要么形同虚设, 要么永远不可达。
    // 调大 robust_margin -> 更敢用高强阈值(特征点更硬, 但对退化更敏感);
    // 调小 -> 更偏向低强阈值(更抗退化, 但更容易吃到纹理/噪声)。
    float robust_margin = 10.f;
    // 绝对兜底下限: 连最好的一组都到不了它, 就取鲁棒分最高的并在 note 里警告"该模板扛不住退化"。
    float robust_floor = 40.f;
    bool run_self_check = true;    // 是否额外做一次"原图自匹配"自检(略耗时)
};

/// 自动探测某张训练图(ROI 区域)合适的弱/强阈值。
/// :param train_image 训练图(灰度或 BGR)
/// :param roi         [x, y, w, h]
/// :param positive_mask / negative_mask: ROI 尺寸的 uint8 掩码, 空 Mat = 不使用(语义同 MatcherCore::train)
/// :param exclusion_zones: 排除区(ROI 坐标), 语义同 train
/// 参数不合法时抛异常; ROI 内无梯度等退化情况返回 ok=false(仍填默认值 + note)。
ThresholdEstimate estimate_train_thresholds(
    const cv::Mat& train_image, const std::vector<int>& roi,
    const cv::Mat& positive_mask, const cv::Mat& negative_mask,
    const std::vector<ExclusionZone>& exclusion_zones,
    const ThresholdSearchOptions& opt = ThresholdSearchOptions());

// ---------------- 训练结果 ----------------
struct TrainResult {
    std::string yaml_path;
    std::string info_path;
    std::string preview_path;    // 空串 = 预览图未写出 (对 Python 侧表现为 None)
    std::string save_dir;
    std::string base_name;
    cv::Mat features_image;      // ROI + 特征点红点标注图
    int template_count = 0;
};

// ---------------- 匹配结果 ----------------
struct MatchResult {
    std::string class_id;
    int template_id = 0;
    double score = 0.0;
    double x = 0.0, y = 0.0;
    bool icp_refined = false;
    std::vector<std::pair<double, double>> refined_box_points;   // 4 个角点
    std::vector<std::pair<double, double>> matched_features;     // 精修后的特征点
    double refined_x = 0.0, refined_y = 0.0, refined_angle = 0.0;
    // ---- 命中模板自身的姿态参数 (旧版 Matcher 顺手丢掉过, 这里补上) ----
    double angle = 0.0;          // 命中的那个模板训练时的旋转角 (度)
    double scale = 1.0;          // 命中的那个模板训练时的缩放系数 (info.json 的 templates[tid].scale)
    // ICP 精修引入的额外缩放: 模板坐标里已含 scale, 精修变换的线性部分还会再乘一层,
    // 所以"最终相对原图的大小" = scale * refined_scale。口径与 refined_angle 一致。
    double refined_scale = 1.0;
    double fitness = -1.0;
    double overlap = 0.0;
    // 抓取点, 至少 1 个; 第 1 个即旧版 dict 里的 grasp_point
    std::vector<std::pair<double, double>> grasp_points;
};

// 把"整图尺寸"或"ROI 尺寸"的掩码统一裁成 ROI 尺寸；两者都不是时取交集，
// 交集外按"不屏蔽"填 255。消费端不必再自己裁掩码。
cv::Mat mask_for_roi(const cv::Mat& mask, const cv::Rect& roi, const cv::Size& image_size);

// ---------------- 加载结果 ----------------
struct LoadedClass {
    std::string class_id;
    TrainParams params;          // 最终生效的训练参数
};

class MatcherCore {
public:
    MatcherCore() = default;

    /// 清空所有已加载的模板和检测器实例
    void clear();

    /// 训练并保存单个模板
    /// :param roi: [x, y, w, h]
    /// :param positive_mask / negative_mask: ROI 尺寸的 uint8 单通道图; 空 Mat = 不使用
    TrainResult train(const cv::Mat& train_image, const std::vector<int>& roi,
                      const std::string& class_id, const TrainParams& params,
                      const std::string& save_dir,
                      const std::vector<ExclusionZone>& exclusion_zones,
                      const cv::Mat& positive_mask, const cv::Mat& negative_mask);

    /// 加载模板类别, path 可以是 xxx.yaml / xxx.info.json / xxx.json
    LoadedClass add_template_class(const std::string& path,
                                   const TrainParamsOverride& override_params);

    std::vector<std::string> get_loaded_class_ids() const;

    /// 某类别训练时主模板的特征点 (ROI 坐标)
    std::vector<std::pair<double, double>> get_base_template_features(
        const std::string& class_id) const;

    /// 执行匹配
    /// :param class_ids: nullptr = 匹配全部已加载类别
    /// :param grasp_cfg: nullptr = 不使用抓取点配置 (退化为精修中心)
    /// :param masks: 场景 mask, 空 Mat = 不加限制
    std::vector<MatchResult> match(
        const cv::Mat& image, double score_threshold,
        const std::vector<std::string>* class_ids,
        bool use_nms, double nms_threshold,
        const std::map<std::string, std::vector<std::pair<double, double>>>* grasp_cfg,
        int max_matches, double min_fitness, bool use_refine,
        double max_overlap, const cv::Mat& masks, bool fill_overlap);

private:
    struct ClassMeta {
        std::map<int, std::pair<double, double>> templates;      // template_id -> (angle, scale)
        std::vector<std::pair<double, double>> base_features;
        int original_w = 0;
        int original_h = 0;
        int padding = 0;
    };

    line2Dup::Detector detector_;
    bool detector_ready_ = false;
    TrainParams detector_params_;                 // 最近一次初始化检测器所用的合并参数
    std::vector<std::string> class_order_;        // 保持加载顺序
    std::map<std::string, ClassMeta> class_meta_;
    // 每个类别的 yaml 路径：参数变化时重建检测器后据此把已加载类别重新装回，
    // 调用方只需 AddTemplateClass 新类别，不必自己在外部 Clear + 全量重载。
    std::map<std::string, std::string> class_paths_;
    bool reloading_ = false;                      // 防止重建时递归触发再次重建
};

}  // namespace sbm

#endif  // SBM_MATCHER_CORE_H
