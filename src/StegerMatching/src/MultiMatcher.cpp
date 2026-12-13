// ============================================================================
// MultiMatcher.cpp - 多模板形状匹配管理器实现
// ============================================================================
#include "sm/MultiMatcher.h"
#include <algorithm>
#include <cmath>

namespace sm {

static inline double mmDeg2rad(double d) { return d * kPi / 180.0; }
static inline double mmRad2deg(double r) { return r * 180.0 / kPi; }
static inline double mmAngDiff(double a, double b) {
    double d = std::fabs(a - b);
    while (d > 180.0) d = 360.0 - d;
    return d;
}

// ---------------- 模板管理 ----------------
int MultiMatcher::addTemplate(const Image8& templ, const Rect* roi, const Image8* mask,
                              const MatcherParams& p, const std::string& name,
                              std::string* err) {
    std::unique_ptr<ShapeMatcher> sm(new ShapeMatcher());
    if (!sm->createModel(templ, roi ? *roi : Rect(), mask ? *mask : Image8(), p, err)) return -1;
    Entry e;
    e.id = nextId_++;
    e.name = name.empty() ? ("tpl_" + std::to_string(e.id)) : name;
    e.diameter = sm->modelDiameter();
    e.tp = p;
    e.sm = std::move(sm);
    entries_.push_back(std::move(e));
    return entries_.back().id;
}

bool MultiMatcher::removeTemplate(int id) {
    for (size_t i = 0; i < entries_.size(); ++i)
        if (entries_[i].id == id) { entries_.erase(entries_.begin() + i); return true; }
    return false;
}

void MultiMatcher::clear() {
    entries_.clear();
    nextId_ = 1;
}

int MultiMatcher::count() const { return (int)entries_.size(); }

std::vector<int> MultiMatcher::ids() const {
    std::vector<int> v;
    v.reserve(entries_.size());
    for (const Entry& e : entries_) v.push_back(e.id);
    return v;
}

const MultiMatcher::Entry* MultiMatcher::findEntry(int id) const {
    for (const Entry& e : entries_)
        if (e.id == id) return &e;
    return nullptr;
}

bool MultiMatcher::templateInfo(int id, AutoParamReport* out, std::string* nameOut) const {
    const Entry* e = findEntry(id);
    if (!e) return false;
    if (out) *out = e->sm->autoReport();
    if (nameOut) *nameOut = e->name;
    return true;
}

double MultiMatcher::templateDiameter(int id) const {
    const Entry* e = findEntry(id);
    return e ? e->diameter : 0;
}

const ShapeMatcher* MultiMatcher::get(int id) const {
    const Entry* e = findEntry(id);
    return e ? e->sm.get() : nullptr;
}

bool MultiMatcher::hasTemplate(int id) const { return findEntry(id) != nullptr; }

bool MultiMatcher::templateRange(int id, double* angleStart, double* angleExtent,
                                 double* scaleMin, double* scaleMax) const {
    const Entry* e = findEntry(id);
    if (!e) return false;
    if (angleStart) *angleStart = e->tp.angleStart;
    if (angleExtent) *angleExtent = e->tp.angleExtent;
    if (scaleMin) *scaleMin = e->tp.scaleMin;
    if (scaleMax) *scaleMax = e->tp.scaleMax;
    return true;
}

// ---------------- 多模板匹配 ----------------
std::vector<ScoredMatch> MultiMatcher::match(const Image8& search, const Image8* dysm,
                                             const int* ids, int nIds,
                                             const MultiMatchParams* p,
                                             std::string* err) const {
    std::vector<ScoredMatch> out;
    auto fail = [&](const std::string& msg) { if (err) *err = msg; out.clear(); return out; };
    if (entries_.empty()) return fail("no template");
    MultiMatchParams MP;
    if (p) MP = *p;
    if (MP.maxMatches <= 0) MP.maxMatches = 1;

    // 1) 选择参与模板
    std::vector<const Entry*> sel;
    if (ids && nIds > 0) {
        for (int k = 0; k < nIds; ++k) {
            const Entry* e = findEntry(ids[k]);
            if (!e) return fail("template id not found");
            sel.push_back(e);
        }
    } else {
        for (const Entry& e : entries_) sel.push_back(&e);
    }

    // 2) 共享搜索缓冲: 层数/最大半径取所有参与模板的最宽松组合;
    //    搜索侧阈值归匹配参数 (ADR-0003): 手动值 (>0) 直接用, 否则按当前搜索图
    //    自动推导一次, 同帧所有模板共享。旧模板参数 MatcherParams::searchMinContrast
    //    已废弃, 不再参与。
    int Lmax = 0;
    double maxR0 = 0;
    for (const Entry* e : sel) {
        Lmax = std::max(Lmax, e->sm->numLevels());
        maxR0 = std::max(maxR0, e->diameter * 0.5);
    }
    // 参与模板中最小的模板侧最小对比度: 搜索阈值推导的封顶用 (弱对比度目标保护,
    // 见 inferSearchMinContrast); 0 = 无可用值 (不封顶)
    double tplMinContrast = 0;
    for (const Entry* e : sel) {
        const double mc = e->sm->autoReport().minContrast;
        if (mc > 0 && (tplMinContrast <= 0 || mc < tplMinContrast)) tplMinContrast = mc;
    }
    // 搜索侧阈值 (ADR-0003): 手动值 (>0) 直接建场; 0 = 自动 —— 交给 prepareSearch
    // 在 L0 梯度场 (thr=0, 含 mag) 上按 mag 直方图推导并统一清零, 免去独立
    // inferSearchMinContrast 对整图的重复 toFloat/平滑/平方和 (每帧热点)。
    const float searchThr = (MP.searchMinContrast > 0) ? (float)MP.searchMinContrast : 0.f;
    // PreparedSearch 按线程复用: 金字塔/梯度场缓冲同尺寸时跨帧免重新分配/缺页
    // (1921x1281 五层金字塔+梯度场 ~30MB, 每帧重分配的 mmap+缺页开销显著)。
    // 线程约定与 ParallelPool 一致: 同一句柄不支持并发, 不同句柄/线程互不干扰。
    static thread_local PreparedSearch psReuse;
    PreparedSearch& ps = psReuse;
    // dysm 两种语义: 屏蔽区域 (默认) 进梯度场; 搜索区域不屏蔽梯度, 只限制结果位置
    prepareSearch(search, Lmax, maxR0, searchThr, (dysm && !MP.dysmAsRegion) ? dysm : nullptr, ps,
                  tplMinContrast);
    ps.region = (dysm && MP.dysmAsRegion) ? dysm : nullptr;
    const float usedThr = ps.searchThr;

    // 3) 各模板在共享缓冲上匹配
    std::vector<ScoredMatch> all;
    all.reserve(sel.size() * (size_t)std::max(1, MP.maxMatches));
    for (const Entry* e : sel) {
        // 实际采用的搜索侧阈值写入模板报告, 供模板信息查询/界面回填 (ADR-0003)
        e->sm->noteSearchMinContrast(usedThr);
        // 匹配期只覆盖搜索行为参数; 角度/缩放范围与极性沿用各模板的训练参数
        MatcherParams fp = e->tp;
        fp.minScore = MP.minScore;
        fp.maxMatches = MP.maxMatches;
        if (MP.maxOverlap > 0) fp.maxOverlap = MP.maxOverlap;
        fp.verbose = MP.verbose;
        std::vector<MatchResult> rs = e->sm->findPrepared(ps, &fp);
        for (const MatchResult& m : rs) {
            ScoredMatch s;
            s.tplId = e->id;
            s.m = m;
            all.push_back(s);
        }
    }
    if (all.empty()) return out;

    // 4) 跨模板排序 + 重叠抑制 (直径取两模板较大者) + maxMatches 截断
    std::sort(all.begin(), all.end(), [](const ScoredMatch& a, const ScoredMatch& b) {
        if (a.m.score != b.m.score) return a.m.score > b.m.score;
        return a.tplId < b.tplId;
    });
    const double ovThr = MP.maxOverlap > 0 ? MP.maxOverlap : 0.25;
    for (const ScoredMatch& c : all) {
        bool dup = false;
        for (const ScoredMatch& k : out) {
            const double dx = c.m.ox - k.m.ox, dy = c.m.oy - k.m.oy;
            const double dmax = std::max(templateDiameter(c.tplId), templateDiameter(k.tplId));
            if (std::sqrt(dx * dx + dy * dy) < ovThr * dmax && mmAngDiff(c.m.angleDeg, k.m.angleDeg) < 15.0) {
                dup = true; break;
            }
        }
        if (!dup) out.push_back(c);
        if ((int)out.size() >= MP.maxMatches) break;
    }
    if (out.empty()) return out;

    // 5) ICP 位姿精化 (共享场景; 采纳前做 fitness/rmse/增量幅度三重校验)
    if (MP.useIcp) {
        const float strongThr = usedThr * 3.0f;
        EdgePointSet spts = cannyPoints(ps.pyr[0], strongThr, 3);   // minSegLen=3 滤除噪声短边
        IcpScene scene;
        const double mcd = MP.icpMaxCorrDist > 0
                               ? MP.icpMaxCorrDist
                               : std::min(15.0, std::max(4.0, maxR0 * 0.0625));
        scene.build(spts, mcd);
        for (ScoredMatch& s : out) {
            const Entry* e = findEntry(s.tplId);
            // 精化被采纳后位姿变了, 极性判定要在新位姿上重算 (用共享的第 0 层梯度场);
            // L0 窗口化模式下位姿可能已移出原候选窗口, 先按新位姿补场再判极性
            if (refineIcpOnScene(scene, e, s, MP) && e) {
                if (ps.l0Windowed)
                    fillFieldWindowL0(ps.pyr[0], ps.searchThr, ps.dysmShield,
                                      (int)std::lround(s.m.ox), (int)std::lround(s.m.oy),
                                      (int)std::ceil(e->diameter * 0.5) + 8, ps.fields[0]);
                e->sm->evalPolarity(ps.fields[0], s.m);
            }
        }
    }

    // 6) 回投 NCC 验证
    if (MP.verifyNCC) {
        for (ScoredMatch& s : out) {
            const Entry* e = findEntry(s.tplId);
            if (e) s.m.ncc = e->sm->verifyNCC(search, s.m);
        }
    }
    return out;
}

// ---------------- 单结果 ICP 精化 (内部: 场景由调用方提供) ----------------
bool MultiMatcher::refineIcpOnScene(const IcpScene& scene, const Entry* e, ScoredMatch& s,
                                    const MultiMatchParams& MP) const {
    if (!e) return false;

    // 模型点: 第 0 层特征点, 相对旋转中心 (点序已打乱, 取前 1000 个统计等价)
    const std::vector<std::pair<float, float>> pts0 = e->sm->levelPoints(0);
    const double oox = e->sm->rotationOriginX(), ooy = e->sm->rotationOriginY();
    const size_t cnt = std::min<size_t>(pts0.size(), 1000);
    std::vector<float> mx(cnt), my(cnt);
    for (size_t i = 0; i < cnt; ++i) {
        mx[i] = pts0[i].first - (float)oox;
        my[i] = pts0[i].second - (float)ooy;
    }
    IcpCriteria crit;
    crit.maxIter = MP.icpMaxIter > 0 ? MP.icpMaxIter : 20;
    const double mcd = MP.icpMaxCorrDist > 0
                           ? MP.icpMaxCorrDist
                           : std::min(15.0, std::max(4.0, e->diameter * 0.0625));
    crit.maxCorrDist = mcd;
    double aOut = 0, oxOut = 0, oyOut = 0;
    IcpResult r = icp2DPoint2Plane(scene, mx, my, mmDeg2rad(s.m.angleDeg), s.m.ox, s.m.oy,
                                   crit, aOut, oxOut, oyOut);
    s.icpFitness = r.ok ? r.fitness : -1;
    s.icpRmse = r.ok ? r.rmse : -1;
    s.icpIters = r.iters;

    // 采纳条件: 收敛 + fitness 达标 + rmse 紧凑 + 增量幅度合理
    // (大幅增量说明原位姿错误或场景杂乱, 不采纳)
    const double maxStep = std::max(3.0, mcd * 0.5);
    const bool plausible = std::fabs(r.dtx) < maxStep && std::fabs(r.dty) < maxStep &&
                           std::fabs(mmRad2deg(r.dtheta)) < 3.0;
    const bool tight = r.ok && r.rmse <= 0.45 * mcd;
    if (r.ok && r.fitness >= (MP.icpMinFitness > 0 ? MP.icpMinFitness : 0.70) && tight && plausible) {
        double newAng = mmRad2deg(aOut);
        while (newAng >= 180.0) newAng -= 360.0;
        while (newAng < -180.0) newAng += 360.0;
        s.m.angleDeg = newAng;
        s.m.ox = oxOut;
        s.m.oy = oyOut;
        // 重算 ROI 中心位置
        const Rect& roi = e->sm->modelRoi();
        const double cs = std::cos(mmDeg2rad(s.m.angleDeg)) * s.m.scale;
        const double sn = std::sin(mmDeg2rad(s.m.angleDeg)) * s.m.scale;
        s.m.x = s.m.ox + cs * (roi.w * 0.5 - oox) - sn * (roi.h * 0.5 - ooy);
        s.m.y = s.m.oy + sn * (roi.w * 0.5 - oox) + cs * (roi.h * 0.5 - ooy);
        s.icpApplied = true;
        return true;
    }
    return false;
}

// ---------------- 单结果 ICP 精化 (公开: 自建场景) ----------------
bool MultiMatcher::refineIcp(int tplId, const Image8& search, ScoredMatch& s,
                             const MultiMatchParams* p) const {
    const Entry* e = findEntry(tplId);
    if (!e) return false;
    MultiMatchParams MP;
    if (p) MP = *p;
    // 场景: 原图层强边缘点 (强边缘阈值 = 搜索侧阈值 x3, 复用同一推导, 不单独暴露参数)
    Image32f f0 = toFloat(search);
    const float st = MP.searchMinContrast > 0
                         ? (float)MP.searchMinContrast
                         : inferSearchMinContrast(search);
    EdgePointSet spts = cannyPoints(f0, st * 3.0f, 3);
    const double mcd = MP.icpMaxCorrDist > 0
                           ? MP.icpMaxCorrDist
                           : std::min(15.0, std::max(4.0, e->diameter * 0.0625));
    IcpScene scene;
    scene.build(spts, mcd);
    if (!refineIcpOnScene(scene, e, s, MP)) return false;
    // 精化被采纳: 位姿变了, 极性判定在新位姿上重算 (需要搜索图第 0 层梯度场;
    // 复用上方 toFloat 结果, 省一次全图转换)
    GradField gf0;
    gradientField(f0, st, gf0, false);
    e->sm->evalPolarity(gf0, s.m);
    return true;
}

}  // namespace sm
