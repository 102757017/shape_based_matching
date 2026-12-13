// ============================================================================
// ShapeMatchC.cpp - C ABI 高层接口实现 (包装 MultiMatcher / ShapeMatcher)
// ============================================================================
#include "sm/ShapeMatchC.h"
#include "sm/MultiMatcher.h"
#include "sm/ShapeMatcher.h"
#include "sm/ImgProc.h"
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#define SM_CORE_VERSION "1.3"

using namespace sm;

// ---------------- 内部: 错误字符串 ----------------
namespace {
struct SmcState {
    MultiMatcher mm;
    std::string lastErr;
};
}  // namespace

static void smc_set_err(const smc_matcher* m, const std::string& msg) {
    if (m) reinterpret_cast<SmcState*>(const_cast<smc_matcher*>(m))->lastErr = msg;
}

// ---------------- 参数初始化 ----------------
void smc_tpl_params_init(SmcTplParams* p) {
    if (!p) return;
    std::memset(p, 0, sizeof(*p));
    p->angle_extent = -1;      // 自动 (全角度); 0 = 不搜索旋转
    p->use_scale = -1;
    p->precise = -1;
    p->robust_check = -1;
}

void smc_match_params_init(SmcMatchParams* p) {
    if (!p) return;
    std::memset(p, 0, sizeof(*p));
}

// ---------------- 参数映射 ----------------
static MatcherParams smcTplToParams(const SmcTplParams* p) {
    MatcherParams mp;
    if (!p) return mp;
    mp.numLevels = p->num_levels;
    // 角度范围: <0 = 自动 (全角度, 起始角无关, 统一记 -180); 0 = 不搜索旋转; >0 = 自定义区间
    if (p->angle_extent < 0.0) {
        mp.angleStart = (p->angle_start != 0.0) ? p->angle_start : -180.0;
        mp.angleExtent = 360.0;
    } else {
        mp.angleStart = p->angle_start;
        mp.angleExtent = p->angle_extent;
    }
    mp.angleStepDeg = p->angle_step_deg;
    mp.useScale = (p->use_scale < 0) ? true : (p->use_scale != 0);
    if (p->scale_min > 0) mp.scaleMin = p->scale_min;
    if (p->scale_max > 0) mp.scaleMax = p->scale_max;
    if (mp.scaleMax <= mp.scaleMin) mp.scaleMax = mp.scaleMin + 1e-6;
    mp.scaleStep = p->scale_step;
    mp.polarity = p->polarity;
    mp.minContrast = p->min_contrast;
    mp.searchMinContrast = 0;   // SmcTplParams.search_min_contrast 自 v3 废弃 (ADR-0003):
                                // 不再参与匹配; 搜索侧阈值改由 SmcMatchParams 提供。
                                // 建模期区分度/鲁棒自检在内核内用固定回退值 1.5。
    mp.minEdgeLen = p->min_edge_len;   // <=0 = 自动
    mp.maxPointsL0 = p->max_points_l0 > 0
                         ? p->max_points_l0
                         : ((p->precise == 0) ? 1200 : 2200);
    mp.precise = (p->precise != 0);
    mp.robustCheck = (p->robust_check < 0) ? true : (p->robust_check != 0);
    return mp;
}

static MultiMatchParams smcMatchToParams(const SmcMatchParams* p) {
    static const bool kProfMatch = std::getenv("SM_PROF_MATCH") != nullptr;
    MultiMatchParams mp;
    if (!p) { mp.verbose = kProfMatch; return mp; }
    mp.minScore = p->min_score;
    mp.maxMatches = p->max_matches > 0 ? p->max_matches : 1;
    mp.maxOverlap = p->max_overlap > 0 ? p->max_overlap : 0.25;
    mp.useIcp = p->use_icp != 0;
    mp.icpMaxIter = p->icp_max_iter > 0 ? p->icp_max_iter : 20;
    mp.icpMaxCorrDist = p->icp_max_corr_dist;
    mp.icpMinFitness = p->icp_min_fitness;   // 0 = 内核默认 (0.70)
    mp.verifyNCC = p->verify_ncc != 0;
    mp.dysmAsRegion = p->dysm_as_region != 0;
    mp.searchMinContrast = p->search_min_contrast;   // v3: 0 = 自动按搜索图推导
    mp.verbose = kProfMatch;   // SM_PROF_MATCH=1 时打印各阶段耗时 (与 SM_PROF_PREP 同模式)
    return mp;
}

static Image8 smcWrapImage(const uint8_t* img, int w, int h, int stride) {
    Image8 out(w, h);
    const int st = stride > 0 ? stride : w;
    if ((size_t)st == (size_t)w && w > 0) {
        std::memcpy(out.data.data(), img, (size_t)w * h);
    } else {
        for (int y = 0; y < h; ++y)
            std::memcpy(&out.data[(size_t)y * w], img + (size_t)y * st, (size_t)w);
    }
    return out;
}

// 把 1/3 通道 8 位图包装成内核灰度图。3 通道按 BGR 处理, 权重与取整同
// SbmCompat.cpp::grayFrom ((R*299+G*587+B*114)/1000 四舍五入), 与 Python 门面
// 旧口径逐位一致。8 位输入的加权和最大 255000 (< 2^24), float32 精确表示整数,
// 故整数域 (sum+500)/1000 与 float 版 lround 逐位等价, 且省去 lround 调用。
// 一次遍历完成转换, 省掉调用方 Python 侧 float64 全图临时数组与多次扫描。
static Image8 smcWrapImageEx(const uint8_t* img, int w, int h, int stride, int channels) {
    if (channels == 1) return smcWrapImage(img, w, h, stride);
    Image8 out(w, h);
    const int st = stride > 0 ? stride : w * channels;
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = img + (size_t)y * st;
        uint8_t* dst = &out.data[(size_t)y * w];
        for (int x = 0; x < w; ++x) {
            const int b = row[x * 3 + 0];
            const int g = row[x * 3 + 1];
            const int r = row[x * 3 + 2];
            dst[x] = (uint8_t)((r * 299 + g * 587 + b * 114 + 500) / 1000);
        }
    }
    return out;
}

static void smcFillMatch(const ScoredMatch& s, SmcMatch* out) {
    out->template_id = s.tplId;
    out->x = s.m.x;  out->y = s.m.y;
    out->ox = s.m.ox; out->oy = s.m.oy;
    out->angle_deg = s.m.angleDeg;
    out->scale = s.m.scale;
    out->score = s.m.score;
    out->ncc = s.m.ncc;
    out->icp_fitness = s.icpFitness;
    out->icp_rmse = s.icpRmse;
    out->icp_applied = s.icpApplied ? 1 : 0;
    out->polarity = s.m.polarity;
    out->polarity_agreement = s.m.polarityAgreement;
}

// ---------------- 生命周期 ----------------
smc_matcher* smc_create(void) {
    SmcState* st = new (std::nothrow) SmcState();
    return st ? reinterpret_cast<smc_matcher*>(st) : nullptr;
}

void smc_destroy(smc_matcher* m) {
    if (m) delete reinterpret_cast<SmcState*>(m);
    // 回收本调用线程的并行 worker, 避免句柄销毁后 DLL 线程继续存活
    // (CLR testhost 关闭时会等待这些线程)。空闲兜底见 ParallelPool::kIdleMs。
    ParallelPool::instance().shutdown();
}

// ---------------- 多模板管理 ----------------
int smc_add_template_ex(smc_matcher* m,
                        const uint8_t* img, int w, int h, int img_stride, int channels,
                        const uint8_t* mask, int mask_stride,
                        const int* roi,
                        const SmcTplParams* p,
                        int* out_id) {
    SmcState* st = reinterpret_cast<SmcState*>(m);
    if (!st || !img || w < 24 || h < 24) {
        smc_set_err(m, "invalid argument (null image or too small)");
        return SM_ERR_INVALID;
    }
    if (channels != 1 && channels != 3) {
        smc_set_err(m, "invalid channels (expect 1=gray or 3=BGR)");
        return SM_ERR_INVALID;
    }
    if (p && p->polarity != PolaritySame && p->polarity != PolarityIgnore &&
        p->polarity != PolarityOpposite) {
        smc_set_err(m, "unsupported polarity (expect 0=same, 1=ignore, 2=opposite)");
        return SM_ERR_UNSUPPORTED;
    }
    Image8 timg = smcWrapImageEx(img, w, h, img_stride, channels);
    Image8 tmask;
    if (mask) {
        if (mask_stride <= 0) mask_stride = w;
        tmask = smcWrapImage(mask, w, h, mask_stride);
    }
    Rect r;
    if (roi) { r.x = roi[0]; r.y = roi[1]; r.w = roi[2]; r.h = roi[3]; }
    MatcherParams mp = smcTplToParams(p);
    std::string name = (p && p->name[0]) ? std::string(p->name) : std::string();
    std::string err;
    const int id = st->mm.addTemplate(timg, roi ? &r : nullptr,
                                      mask ? &tmask : nullptr, mp, name, &err);
    if (id < 0) {
        smc_set_err(m, err.empty() ? "template creation failed" : err);
        return SM_ERR_TEMPLATE;
    }
    if (out_id) *out_id = id;
    st->lastErr.clear();
    return SM_OK;
}

int smc_add_template(smc_matcher* m,
                     const uint8_t* img, int w, int h, int img_stride,
                     const uint8_t* mask, int mask_stride,
                     const int* roi,
                     const SmcTplParams* p,
                     int* out_id) {
    return smc_add_template_ex(m, img, w, h, img_stride, 1,
                               mask, mask_stride, roi, p, out_id);
}

int smc_remove_template(smc_matcher* m, int template_id) {
    SmcState* st = reinterpret_cast<SmcState*>(m);
    if (!st) return SM_ERR_INVALID;
    if (!st->mm.removeTemplate(template_id)) {
        smc_set_err(m, "template id not found");
        return SM_ERR_NOT_FOUND;
    }
    return SM_OK;
}

int smc_num_templates(const smc_matcher* m) {
    const SmcState* st = reinterpret_cast<const SmcState*>(m);
    return st ? st->mm.count() : 0;
}

int smc_template_ids(const smc_matcher* m, int* out_ids, int max_n) {
    const SmcState* st = reinterpret_cast<const SmcState*>(m);
    if (!st || !out_ids || max_n <= 0) return SM_ERR_INVALID;
    const std::vector<int> v = st->mm.ids();
    const int n = std::min((int)v.size(), max_n);
    for (int i = 0; i < n; ++i) out_ids[i] = v[i];
    return n;
}

int smc_get_template_info(const smc_matcher* m, int template_id, SmcTplInfo* out) {
    const SmcState* st = reinterpret_cast<const SmcState*>(m);
    if (!st || !out) return SM_ERR_INVALID;
    AutoParamReport rep;
    std::string name;
    if (!st->mm.templateInfo(template_id, &rep, &name)) {
        smc_set_err(m, "template id not found");
        return SM_ERR_NOT_FOUND;
    }
    std::memset(out, 0, sizeof(*out));
    out->levels = rep.levels;
    out->roi[0] = rep.roi.x; out->roi[1] = rep.roi.y;
    out->roi[2] = rep.roi.w; out->roi[3] = rep.roi.h;
    out->diameter = rep.diameter;
    out->angle_step0 = rep.angleStep0;
    out->angle_step_top = rep.angleStepTop;
    out->scale_step0 = rep.scaleStep0;
    out->min_contrast = rep.minContrast;
    out->points_l0 = rep.pointsL0;
    out->max_points_l0 = rep.maxPointsL0;
    out->min_edge_len = rep.minEdgeLen;
    out->suggest_min_score = rep.suggestMinScore;
    out->robust_score = rep.robustScore;
    out->polarity = rep.polarity;
    out->origin_x = st->mm.get(template_id)->rotationOriginX();
    out->origin_y = st->mm.get(template_id)->rotationOriginY();
    /* v3 末尾追加字段 (前面字段偏移不变) */
    out->search_min_contrast = rep.searchMinContrast;
    out->min_contrast_auto = rep.minContrastAuto ? 1 : 0;
    out->min_edge_len_auto = rep.minEdgeLenAuto ? 1 : 0;
    std::strncpy(out->name, name.c_str(), sizeof(out->name) - 1);
    return SM_OK;
}

int smc_get_template_range(const smc_matcher* m, int template_id,
                           double* out_angle, double* out_scale) {
    const SmcState* stc = reinterpret_cast<const SmcState*>(m);
    if (!stc) return SM_ERR_INVALID;
    double a0 = 0, aext = 0, smin = 0, smax = 0;
    if (!stc->mm.templateRange(template_id, &a0, &aext, &smin, &smax)) {
        smc_set_err(m, "template id not found");
        return SM_ERR_NOT_FOUND;
    }
    if (out_angle) { out_angle[0] = a0; out_angle[1] = aext; }
    if (out_scale) { out_scale[0] = smin; out_scale[1] = smax; }
    return SM_OK;
}

int smc_get_template_points(const smc_matcher* m, int template_id,
                            double* out_xy, int max_points) {
    const SmcState* st = reinterpret_cast<const SmcState*>(m);
    if (!st) return SM_ERR_INVALID;
    const ShapeMatcher* sm = st->mm.get(template_id);
    if (!sm) return SM_ERR_NOT_FOUND;
    const std::vector<std::pair<float, float>> pts = sm->levelPoints(0);
    if (out_xy && max_points > 0) {
        const int n = std::min((int)pts.size(), max_points);
        for (int i = 0; i < n; ++i) {
            out_xy[i * 2 + 0] = pts[i].first;
            out_xy[i * 2 + 1] = pts[i].second;
        }
    }
    return (int)pts.size();
}

// ---------------- 匹配 ----------------
int smc_match_ex(smc_matcher* m,
                 const uint8_t* img, int w, int h, int img_stride, int channels,
                 const uint8_t* dysm, int dysm_stride,
                 const int* ids, int n_ids,
                 const SmcMatchParams* p,
                 SmcMatch* out_matches, int max_out, int* out_n) {
    SmcState* st = reinterpret_cast<SmcState*>(m);
    if (!st || !img || w < 4 || h < 4 || !out_matches || max_out <= 0) {
        smc_set_err(m, "invalid argument");
        return SM_ERR_INVALID;
    }
    if (channels != 1 && channels != 3) {
        smc_set_err(m, "invalid channels (expect 1=gray or 3=BGR)");
        return SM_ERR_INVALID;
    }
    // 预检模板子集 (区分 "id 不存在" 与一般匹配失败)
    if (ids && n_ids > 0) {
        for (int k = 0; k < n_ids; ++k) {
            if (!st->mm.hasTemplate(ids[k])) {
                smc_set_err(m, "template id not found");
                return SM_ERR_NOT_FOUND;
            }
        }
    }
    Image8 simg = smcWrapImageEx(img, w, h, img_stride, channels);
    Image8 sdysm;
    if (dysm) {
        if (dysm_stride <= 0) dysm_stride = w;
        sdysm = smcWrapImage(dysm, w, h, dysm_stride);
    }
    MultiMatchParams mp = smcMatchToParams(p);
    std::string err;
    const std::vector<ScoredMatch> rs =
        st->mm.match(simg, dysm ? &sdysm : nullptr, ids, n_ids, &mp, &err);
    if (!err.empty()) {
        smc_set_err(m, err);
        return SM_ERR_MATCH;
    }
    const int n = std::min((int)rs.size(), max_out);
    for (int i = 0; i < n; ++i) smcFillMatch(rs[i], &out_matches[i]);
    if (out_n) *out_n = (int)rs.size();
    st->lastErr.clear();
    return (int)rs.size() > max_out ? SM_ERR_OVERFLOW : (int)rs.size();
}

int smc_match(smc_matcher* m,
              const uint8_t* img, int w, int h, int img_stride,
              const uint8_t* dysm, int dysm_stride,
              const int* ids, int n_ids,
              const SmcMatchParams* p,
              SmcMatch* out_matches, int max_out, int* out_n) {
    return smc_match_ex(m, img, w, h, img_stride, 1,
                        dysm, dysm_stride, ids, n_ids, p,
                        out_matches, max_out, out_n);
}

int smc_refine_icp(smc_matcher* m, int template_id,
                   const uint8_t* img, int w, int h, int img_stride,
                   SmcMatch* match,
                   const SmcMatchParams* p,
                   SmcIcpResult* out) {
    SmcState* st = reinterpret_cast<SmcState*>(m);
    if (!st || !img || !match || w < 4 || h < 4) {
        smc_set_err(m, "invalid argument");
        return SM_ERR_INVALID;
    }
    if (!st->mm.hasTemplate(template_id)) {
        smc_set_err(m, "template id not found");
        return SM_ERR_NOT_FOUND;
    }
    Image8 simg = smcWrapImage(img, w, h, img_stride);
    MultiMatchParams mp = smcMatchToParams(p);
    mp.useIcp = true;
    ScoredMatch s;
    s.tplId = template_id;
    s.m.x = match->x; s.m.y = match->y;
    s.m.ox = match->ox; s.m.oy = match->oy;
    s.m.angleDeg = match->angle_deg;
    s.m.scale = (match->scale > 0) ? match->scale : 1.0;
    s.m.score = match->score;
    const double oxIn = match->ox, oyIn = match->oy, angIn = match->angle_deg;
    const bool applied = st->mm.refineIcp(template_id, simg, s, &mp);
    match->x = s.m.x; match->y = s.m.y;
    match->ox = s.m.ox; match->oy = s.m.oy;
    match->angle_deg = s.m.angleDeg;
    match->scale = s.m.scale;
    match->icp_fitness = s.icpFitness;
    match->icp_rmse = s.icpRmse;
    match->icp_applied = applied ? 1 : 0;
    if (out) {
        std::memset(out, 0, sizeof(*out));
        out->dx = s.m.ox - oxIn;
        out->dy = s.m.oy - oyIn;
        out->dtheta_deg = s.m.angleDeg - angIn;
        out->x = s.m.x; out->y = s.m.y;
        out->ox = s.m.ox; out->oy = s.m.oy;
        out->angle_deg = s.m.angleDeg;
        out->fitness = s.icpFitness;
        out->rmse = s.icpRmse;
        out->iters = s.icpIters;
        out->applied = applied ? 1 : 0;
    }
    return applied ? SM_OK : SM_ERR_MATCH;
}

// ---------------- 诊断 ----------------
const char* smc_last_error(const smc_matcher* m) {
    const SmcState* st = reinterpret_cast<const SmcState*>(m);
    return st ? st->lastErr.c_str() : "";
}

int smc_version(char* buf, int buflen) {
    if (!buf || buflen <= 0) return SM_ERR_INVALID;
    const std::string v = "steger_match_c " + std::to_string(SM_C_API_VERSION) +
                          "." + SM_CORE_VERSION;
    const int n = std::min((int)v.size(), buflen - 1);
    std::memcpy(buf, v.c_str(), (size_t)n);
    buf[n] = '\0';
    return n;
}
