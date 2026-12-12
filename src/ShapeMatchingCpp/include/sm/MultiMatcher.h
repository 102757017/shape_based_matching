// ============================================================================
// MultiMatcher.h - 多模板形状匹配管理器
//
// 功能 (对应 shape_based_matching line2Dup::Detector 的多模板语义 +
//       icp_refined 的 ICP 精化, 并按 VM 的习惯提供搜索侧屏蔽区域):
//   - 多模板: addTemplate 逐个登记 (可各自指定 ROI / 模板掩膜 / 参数),
//     匹配时可选择全部或子集模板, 结果跨模板统一排序与重叠抑制
//   - 共享搜索缓冲: 每帧的金字塔 + 梯度场只构建一次 (prepareSearch),
//     各模板通过 findPrepared 复用 —— 多模板的边际成本远低于独立匹配
//   - 模板掩膜: 模板侧 dysm (0=排除区域, 不参与特征提取与 NCC)
//   - 搜索侧屏蔽区域 (dysm): 屏蔽区梯度置零, 覆盖屏蔽区的位姿得分按比例降低
//   - ICP 精化: 候选位姿用 2D 点到面 ICP 对齐搜索图强边缘 (icp_refined 风格),
//     fitness/rmse 质量指标随结果返回
// ============================================================================
#pragma once
#include "ShapeMatcher.h"
#include "Icp.h"
#include <memory>
#include <string>
#include <vector>

namespace sm {

// 匹配期参数 (0 值 = 沿用自动 / 默认)。
// 位姿搜索范围 (角度/缩放) 与极性属于模板训练参数 (MatcherParams), 由模板唯一决定,
// 匹配期不再重复指定; 线程数固定取硬件逻辑核数。
struct MultiMatchParams {
    double minScore = 0;           // 0 = 使用模板自动建议值
    int    maxMatches = 1;
    double maxOverlap = 0.25;      // 中心距 < maxOverlap*直径 且角度差<15° 抑制

    // 搜索侧最小对比度 (搜索图梯度清零阈值; ADR-0003 起归匹配参数):
    //   0 = 自动: 按当前搜索图第 0 层 σ=1 平滑梯度幅值 P40×1.5 推导, 夹在 [1.0,4.0],
    //       同一帧的所有模板共享一次推导结果; 手动值 (>0) 优先。
    //   旧模板参数 MatcherParams::searchMinContrast 已废弃, 不再参与匹配。
    double searchMinContrast = 0;

    // ICP 位姿精化 (icp_refined 风格)
    bool   useIcp = false;
    int    icpMaxIter = 20;
    double icpMaxCorrDist = 0;     // 0 = 自动 (直径/16, clamp [4,15] px;
                                   //     抑制杂乱背景误对应拉偏位姿)
    double icpMinFitness = 0.70;   // fitness 低于此值不接受精化位姿

    // 搜索侧掩膜 (dysm) 的语义: false = 屏蔽区域 (屏蔽区梯度不参与评分, 位姿覆盖屏蔽区越多得分越低);
    // true = 搜索区域 (不屏蔽梯度, 只保留 ROI 中心落在非 0 区域的结果)
    bool   dysmAsRegion = false;

    // 回投 NCC 验证
    bool   verifyNCC = false;
    bool   verbose = false;
};

// 跨模板合并后的匹配结果
struct ScoredMatch {
    int tplId = -1;
    MatchResult m;
    double icpFitness = -1;        // ICP 内点比例 (-1 = 未运行 ICP)
    double icpRmse = -1;           // ICP 内点 RMSE (px)
    int    icpIters = 0;           // ICP 迭代次数
    bool   icpApplied = false;     // 精化位姿是否被采纳
};

class MultiMatcher {
public:
    MultiMatcher() = default;
    ~MultiMatcher() = default;

    // 登记模板。roi/mask 可为空 (自动 ROI / 无掩膜); name 可为空。
    // 返回模板 id (>=0); 失败返回 -1 并填 err。
    int addTemplate(const Image8& templ, const Rect* roi, const Image8* mask,
                    const MatcherParams& p, const std::string& name,
                    std::string* err = nullptr);

    bool removeTemplate(int id);
    // 清空全部模板 (句柄复用: 下一次 addTemplate 的 id 从 1 重新计数)
    void clear();
    int  count() const;
    std::vector<int> ids() const;
    // 模板信息 (自动参数报告 + 名称); 成功返回 true
    bool templateInfo(int id, AutoParamReport* out, std::string* nameOut = nullptr) const;
    double templateDiameter(int id) const;
    const ShapeMatcher* get(int id) const;
    bool hasTemplate(int id) const;
    // 模板训练时的角度/缩放范围
    bool templateRange(int id, double* angleStart, double* angleExtent,
                       double* scaleMin, double* scaleMax) const;

    // 多模板匹配。
    //   dysm: 搜索侧屏蔽区域 (同搜索图尺寸, 0=屏蔽), 可空
    //   ids/nIds: 参与的模板子集 (NULL/0 = 全部)
    //   p: 可空 (全部默认)
    // 返回跨模板排序/去重后的匹配列表 (<= maxMatches)
    std::vector<ScoredMatch> match(const Image8& search, const Image8* dysm,
                                   const int* ids, int nIds,
                                   const MultiMatchParams* p,
                                   std::string* err = nullptr) const;

    // 对单个已有结果做 ICP 精化 (也可用于外部来源的位姿)
    bool refineIcp(int tplId, const Image8& search, ScoredMatch& s,
                   const MultiMatchParams* p = nullptr) const;

private:
    struct Entry {
        int id = 0;
        std::string name;
        double diameter = 0;
        std::unique_ptr<ShapeMatcher> sm;
        MatcherParams tp;          // 训练参数 (运行期覆盖合并的基底)
    };
    const Entry* findEntry(int id) const;
    // ICP 精化核心 (场景由调用方构建, 多结果共享)
    bool refineIcpOnScene(const IcpScene& scene, const Entry* e, ScoredMatch& s,
                          const MultiMatchParams& MP) const;
    std::vector<Entry> entries_;
    int nextId_ = 1;
};

}  // namespace sm
