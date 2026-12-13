// ============================================================================
// ShapeMatcher.h - 基于梯度方向的形状匹配 (Shape-Based Matching)
//
// 复现海康 VisionMaster "高精度匹配"/"快速匹配" 的核心算法链:
//   [创建模版] 图像金字塔 -> 平滑+Sobel梯度 -> 非极大值抑制边缘点(最小对比度
//              门限 + 最短边缘段过滤) -> 保留各层梯度方向单位向量特征
//   [搜索匹配] 金字塔由粗到细: 顶层穷尽平移 x 角度 x 缩放扫描, 贪心评分 +
//              早期终止; 各层只精化上层候选(局部窗口), 最后回到原图层
//   [亚像素精化] 抛物线拟合 x/y/角度/缩放 得到亚像素位姿
//   [结果]     得分/位置/角度/缩放, 支持 NMS 多目标输出
//
// 理论依据: C. Steger, "Occlusion, Clutter, and Illumination Invariant
//   Object Recognition", DAGM 2002 (Halcon shape-based matching 同族算法,
//   亦为 VM 高精度匹配所公开描述的梯度方向相似度匹配原理)
// ============================================================================
#pragma once
#include "Image.h"
#include "ImgProc.h"
#include <memory>
#include <string>
#include <vector>

namespace sm {

// ---------------- 极性 ----------------
// 边缘极性 = 梯度方向 (由暗指向亮)。模板边缘与场景边缘的极性是否必须一致:
enum Polarity {
    PolaritySame     = 0,   // 相同 (默认): 场景边缘极性须与模板一致, 极性相反的边缘计 0 分
    PolarityIgnore   = 1,   // 任意: 逐点忽略极性 (按 |cos| 评分), 兼容全局/局部反极性
    PolarityOpposite = 2,   // 相反: 只找极性整体反转的目标 (模板特征方向取反后按"相同"评分)
};

// ---------------- 参数 ----------------
struct MatcherParams {
    // ----- 金字塔 -----
    int    numLevels      = 0;      // 0 = 自动 (层内 ROI 最小边 >= 12)

    // ----- 位姿搜索空间 -----
    double angleStart     = -180.0; // 起始角 (度)
    double angleExtent    = 360.0;  // 角度范围 (度)
    double angleStepDeg   = 0.0;    // 第 0 层角度步长 (度); 0 = 自动
                                    //   自动: 由顶层模型半径确定, 精度模式*1.0 / 快速模式*1.6
    bool   useScale       = true;   // 是否启用缩放搜索
    double scaleMin       = 0.90;
    double scaleMax       = 1.10;
    double scaleStep      = 0.0;    // 第 0 层缩放步长; 0 = 自动 (1.5/模型半径, 遂层加倍)
    // 位姿搜索范围 (角度/缩放) 由模板参数唯一决定, 匹配期不再重复指定

    // ----- 极性 -----
    int    polarity       = PolaritySame;   // 见 enum Polarity (模板属性, 建模时生效)

    // ----- 特征提取 -----
    double minContrast    = 0.0;   // 最小对比度(模版侧特征点筛选, 梯度幅值门限)
                                    //   0 = 自动: 由模版梯度幅值分布自动计算 (VM 自动参数)
    double searchMinContrast = 0.0; // [废弃, 仅保留给直接使用 find() 的 C++ 调用方]
                                    //   搜索侧阈值已按 ADR-0003 归入匹配参数 (见 MultiMatchParams
                                    //   ::searchMinContrast): 0 = 自动(按当前搜索图推导), 手动值优先。
                                    //   本字段只在 ShapeMatcher::find()/verifyNCC 的独立路径生效
                                    //   (0 = 内部固定回退 1.5, 建模期自检亦走该回退), 多模板/门面
                                    //   路径不再读它。
    int    minEdgeLen     = 10;     // 最短边缘段长度(像素); <=0 = 自动
    int    maxPointsL0    = 2200;   // 第 0 层最大模型点数 (各层按 2.2^l 递减)

    // ----- 匹配行为 -----
    double minScore       = 0.0;    // 最小分数 (0~1); 0 = 自动: 由模版区分度分析确定
    bool   robustCheck    = true;   // 建模时做退化自匹配鲁棒性自检 (离焦+暗光退化自匹配,
                                    //   自动校准建议 minScore; 增加建模耗时约 40ms)
    int    maxMatches     = 1;      // 最大匹配数
    double maxOverlap     = 0.25;   // 最大重叠率: 中心距 < maxOverlap*模型直径 且 角度差<15° 抑制
    int    maxCandidates  = 40;     // 金字塔逐层跟踪的候选数上限 (顶层判别力有限, 需容纳多个峰)
    bool   precise        = true;   // true=高精度匹配模式, false=快速匹配模式
    int    threads        = 0;      // 并行线程数, 0 = 自动

    bool   verbose        = false;
};

// ---------------- 匹配结果 ----------------
struct MatchResult {
    double x = 0, y = 0;        // 模版 ROI 中心在搜索图中的亚像素位置 (旋转/缩放后)
    double ox = 0, oy = 0;      // 旋转中心(模版特征质心)在搜索图中的位置
    double angleDeg = 0;        // 旋转角 [-180,180), 图像坐标系 y 向下, 正值=屏幕顺时针
    double scale    = 1.0;      // 缩放系数 (模版 -> 图像)
    double score    = 0;        // 相似度得分 [0,1]
    double ncc      = -2;       // 回投 NCC 验证值 (调用 verifyNCC 后填写)
    int    polarity = 0;        // 命中目标相对模板的极性: +1 相同 / -1 相反 / 0 无法判断
    double polarityAgreement = -1;  // 极性一致率 [0,1]: 场景有响应的模型点中方向一致者的占比;
                                    //   -1 = 无法判断 (场景侧全部无响应)
};

// ---------------- 模版自动参数报告 (VM 风格: 由模版图自动计算合适参数) ----------------
struct AutoParamReport {
    Rect  roi;                    // 自动提取的模版 ROI
    int   levels = 0;             // 金字塔层数
    int   topW = 0, topH = 0;     // 顶层尺寸
    double diameter = 0;          // 模型直径 (px)
    double angleStep0 = 0;        // 第 0 层角度步长 (度)
    double angleStepTop = 0;      // 顶层角度步长 (度)
    double scaleStep0 = 0;        // 第 0 层缩放步长
    int    polarity = PolaritySame;  // 模板极性设置 (回显 MatcherParams::polarity)
    double minContrast = 0;       // 最小对比度
    int    minEdgeLen = 0;        // 最短边缘段
    int    maxPointsL0 = 0;       // 特征点上限
    int    pointsL0 = 0;          // 实际特征点数 (L0)
    bool   minContrastAuto = false;
    bool   minEdgeLenAuto = false;
    // 区分度分析: 在模版图上采样随机错位位姿的得分分布 -> 建议最小分数
    double noiseMean = 0, noiseStd = 0;
    double suggestMinScore = 0;
    // 鲁棒性自检: 把模版图合成 3 档退化场景 (离焦模糊 sigma=1.2/2.2/3.2 + 暗光
    // 亮度x0.75/0.5/0.35), 用最终参数各跑一次自匹配, 取真值位置上的最低得分。
    // 直接度量"模板是否过拟合到模板图独有的高光/锐边"——退化后仍能认出自己才算数。
    double robustScore = -1;          // -1 = 未计算
    bool   minScoreAdjusted = false;  // suggestMinScore 是否因鲁棒性不足而下调
    // 搜索侧最小对比度实际值: 建模完成时为训练期内部回退值 1.5 (此时还没有真实搜索图,
    // 见 ADR-0003); 每次经 MultiMatcher/preparedSearch 的搜索后更新为本次实际采用的值
    // (手动匹配参数或按搜索图推导的结果), 供界面/调用方回填只读显示。
    double searchMinContrast = 1.5;
};

// ---------------- 预处理搜索缓冲 (多模板共享) ----------------
// 搜索图金字塔 + 各层梯度场只需按图构建一次, 可被多个模板的 findPrepared() 复用
// (多模板/多实例场景下避免每模板重复构建金字塔与梯度场)。
struct PreparedSearch {
    std::vector<Image32f> pyr;      // 金字塔 (pyr[0] = 原图浮点)
    std::vector<GradField> fields;  // 各层梯度场 (l>=1 已加零边界)
    std::vector<int> padOf;         // 各层 pad 宽度 (l=0 为 0)
    int L = 0;                      // 实际层数
    float searchThr = 0;            // 本次实际采用的搜索侧阈值 (手动值或按图推导结果)
    // L0 场窗口化: true = fields[0] 未建全图场, 由 findCoreT 在 level0 阶段按候选
    // 窗口补齐 (fillFieldWindowsL0)。L>=2 时窗口化 (L0 全图场只被候选窗口消费);
    // L==1 时顶层即 L0, 必须全图建场。
    bool l0Windowed = false;
    // 搜索侧屏蔽区域 (第 0 层, 全图尺寸, 0 = 屏蔽): 仅窗口化模式下供窗口建场在
    // 窗口内清零 (全模式已在建场时应用)。指针生命周期须覆盖本 ps 上的全部
    // findPrepared/ICP 调用 (MultiMatcher::match 内满足)。
    const Image8* dysmShield = nullptr;
    // 搜索区域 (第 0 层, 同搜索图尺寸, 非 0 = 允许 ROI 中心落在该像素); 空 = 不限。
    // 只限制候选位置, 不屏蔽梯度 (区别于屏蔽区域 dysm)
    const Image8* region = nullptr;
};

// 构建共享搜索缓冲。maxR0 = 参与模板的最大半径 (直径/2), 决定各层 pad;
// searchThr > 0 = 手动搜索侧梯度清零阈值 (直接建各层场);
// searchThr <= 0 = 自动: L0 不建全图场, 由单趟流式 magHistogramL0 按幅值直方图
//   推导阈值 (与旧 withMag=true 建场内核逐位一致); L0 场由 findCoreT 在 level0
//   阶段按候选窗口补齐 (fillFieldWindowsL0);
//   tplMinContrastForAuto = 自动推导的模板侧封顶用最小对比度 (可 0 = 不封顶)。
// dysm = 搜索侧屏蔽区域 (可空)。实际采用值写入 out.searchThr。
void prepareSearch(const Image8& searchImg, int levels, double maxR0, float searchThr,
                   const Image8* dysm, PreparedSearch& out,
                   double tplMinContrastForAuto = 0.0);

// 匹配期搜索侧最小对比度自动推导 (ADR-0003): 对搜索图第 0 层做 σ=1 平滑梯度幅值
// 统计, 取低分位数 P40 乘系数 1.5, 夹在 [1.0, 4.0]。噪声大的图分位数高 -> 自动抬高,
// 弱光图分位数低 -> 自动降低。直方图计数避免每帧对百万像素全排序的开销。
// tplMinContrast > 0 时额外用模板自身最小对比度的 20% 封顶 (下限 P40×0.8 兑底):
// 弱对比度目标 (浮雕/水印) 的场景边缘不可能强过模板对应边缘, 阈值远超模板下限
// 会把目标本体清零。多模板时传参与模板中最小的 minContrast。
float inferSearchMinContrast(const Image8& searchImg, double tplMinContrast = 0.0);

// 同上, 但幅值直方图取自已建好的第 0 层梯度场 mag (threshold=0 建场时保留全量幅值,
// 免去重复的整图 toFloat/平滑/平方和; 免 sqrt —— mag 已是幅值)。
// 注: 平滑内核与 gradientField 一致 (gauss5H fmadd 版), 与 gaussBlur 逐位一致版
// 在 ULP 级有差异, 阈值仅可能在直方图 bin 边界上相差 1 档 (0.25)。
float inferSearchMinContrastFromMag(const std::vector<float>& magL0, double tplMinContrast = 0.0);

// ---------------- 匹配器 ----------------
class ShapeMatcher {
public:
    ShapeMatcher();
    ~ShapeMatcher();

    // 创建模版。roi 为空时自动提取 (Otsu + 最大暗色连通域 + 8px 边距)
    bool createModel(const Image8& templ, const Rect& roi, const MatcherParams& p,
                     std::string* err = nullptr);

    // 带模版掩膜的创建: templMask 与 templ 同尺寸, 0=排除(不参与特征提取与NCC),
    // 非 0=保留。对应 VM 的"模版显示区域/屏蔽区域"与 shape_based_matching 的
    // addTemplate(img, class_id, mask) 的模型侧 mask。
    bool createModel(const Image8& templ, const Rect& roi, const Image8& templMask,
                     const MatcherParams& p, std::string* err = nullptr);

    // 在搜索图中查找目标 (findParams 非空时只覆盖搜索行为参数 minScore/maxMatches/
    // maxOverlap/threads/verbose; 位姿搜索范围与极性始终取模板训练值。
    // dysm 非空时为搜索侧屏蔽区域: 同搜索图尺寸, 0=屏蔽 (该区梯度不参与评分), 非 0=可搜索)
    // region 非空时为搜索区域: 同搜索图尺寸, 只保留 ROI 中心 (取整到像素) 落在非 0 像素上的结果
    std::vector<MatchResult> find(const Image8& search, const MatcherParams* findParams = nullptr,
                                  const Image8* dysm = nullptr, const Image8* region = nullptr) const;

    // 在共享 PreparedSearch 上查找 (要求 ps->L >= 模板层数)。多模板场景:
    // MultiMatcher 用 prepareSearch() 构建一次, 各模板共享, 省去重复金字塔/梯度场。
    std::vector<MatchResult> findPrepared(const PreparedSearch& ps,
                                          const MatcherParams* findParams = nullptr) const;

    // 回投 NCC 验证: 将模版 ROI 按位姿反变换回搜索图, 计算归一化互相关 [-1,1]
    // (按模板极性口径: 相反取负号, 任意取绝对值)
    double verifyNCC(const Image8& search, const MatchResult& m) const;

    // 极性判定: 在结果位姿处逐点比较模板方向与搜索图梯度方向, 填写
    // m.polarity / m.polarityAgreement。f0 为搜索图第 0 层梯度场 (与 find 同一定义)。
    // find() 已对每条结果调用; 外部改动位姿 (如 ICP 精化) 后可重新调用。
    void evalPolarity(const GradField& f0, MatchResult& m) const;

    // ----- 信息访问 -----
    const AutoParamReport& autoReport() const;  // 模版自动参数报告

    // 记录本次搜索实际采用的搜索侧阈值 (手动值或按图推导), 更新到自动参数报告的
    // searchMinContrast 字段, 供模板信息查询/界面回填。const: 匹配路径均为 const。
    void noteSearchMinContrast(double v) const;

    // 调试: 在指定金字塔层以指定位姿计算完整得分 (不早停), 用于诊断候选链
    //   level >=0: 该层得分 (位姿自动映射到该层); level=-1: 逐层打增并返回 L0 得分
    double debugScore(const Image8& search, double x, double y, double angleDeg, double scale,
                      int level, bool verbose) const;
    const Rect& modelRoi() const;          // 模版 ROI (原图坐标系)
    double rotationOriginX() const;        // 旋转中心 (模版 ROI 内坐标)
    double rotationOriginY() const;
    int    numLevels() const;
    double angleStep0() const;             // 第 0 层角度步长 (度)
    double modelDiameter() const;          // 模型直径 (像素, 用于 NMS)
    double lastSearchMinContrast() const;  // 最近一次搜索实际采用的搜索侧阈值 (无记录 = 0)
    const Image8& templateImage() const;   // 模版原图副本
    std::vector<std::pair<float, float>> levelPoints(int level) const;  // 调试: 某层特征点(ROI坐标)

    // sbm 兼容层用: 第 0 层模型点 (ROI 坐标 + 模板坐标系单位梯度方向)
    void modelPoints0(std::vector<float>& px, std::vector<float>& py,
                      std::vector<float>& dx, std::vector<float>& dy) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    // 核心匹配流程 (金字塔/梯度场由调用方提供), find/findPrepared 共用。
    // kAbs = 极性"任意" (逐点取 |dot| 评分); 其余极性走 kAbs=false 的原评分内核。
    // region: 搜索区域 (可空), 见 PreparedSearch::region。
    // img0: L0 源图 (窗口化建场用), dysm0 = 搜索侧屏蔽区域 (可空, 窗口内清零)。
    std::vector<MatchResult> findCore(const Image32f& img0,
                                      const Image8* dysm0,
                                      bool l0Windowed, float l0Thr,
                                      const std::vector<GradField>& fields,
                                      const std::vector<int>& padOf,
                                      const MatcherParams& P,
                                      const Image8* region) const;
    template <bool kAbs>
    std::vector<MatchResult> findCoreT(const Image32f& img0,
                                       const Image8* dysm0,
                                       bool l0Windowed, float l0Thr,
                                       const std::vector<GradField>& fields,
                                       const std::vector<int>& padOf,
                                       const MatcherParams& P,
                                       const Image8* region) const;
};

}  // namespace sm
