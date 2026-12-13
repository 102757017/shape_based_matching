// ============================================================================
// main.cpp - 性能基准测试程序
//
// 对应 VisionMaster 匹配工具的测试流程:
//   1) 创建模版 (高精度/快速两种模式各自建模, 打印模型统计)
//   2) 在模版图自身上自检 (期望 score~1.0, 角度0, 缩放1)
//   3) 对每张测试图 x 每种模式: 重复 N 次取中位耗时, 输出得分/亚像素位姿/NCC
//   4) 合成多目标场景 (已知真值 GT): 验证旋转+缩放+多目标精度
//   5) 输出: 控制台数据表 + results/benchmark.csv + 结果可视化 BMP
// ============================================================================
#include "sm/ShapeMatcher.h"
#include "sm/ImageIO.h"
#include "sm/Draw.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <string>
#include <thread>
#include <vector>

using namespace sm;

// ---------------- CLI ----------------
struct Options {
    std::string templatePath = "data/model.bmp";
    std::string testDir      = "data/test";
    std::string singleTest;
    std::string outDir       = "results";
    std::string mode         = "both";   // fast | precise | both
    Rect   roi; bool hasRoi = false;
    double minScore   = 0;      // 0 = 自动 (由模版区分度分析确定)
    int    maxMatches = 1;
    double maxOverlap = 0.25;
    int    numLevels  = 0;
    double angleStep  = 0;
    double scaleMin = 0.90, scaleMax = 1.10, scaleStep = 0.0;  // 0 = 自动遂层加倍
    bool   noScale = false;
    int    polarity = PolaritySame;   // 极性: 0 相同 / 1 任意 / 2 相反
    double minContrast = 0;     // 0 = 自动 (由模版梯度分布计算)
    int    repeats = 10;
    int    threads = 0;
    bool   compose = true;
    bool   robustCheck = true;   // 退化自匹配鲁棒性自检
    bool   viz     = true;
    bool   verbose = false;
    std::string probe;   // "x,y,ang,scale": 指定位姿逐层得分诊断
};

static void printUsage() {
    std::printf(
        "Usage: steger_match_bench [options]\n"
        "  --template <path>       template BMP (default data/model.bmp)\n"
        "  --roi x,y,w,h           manual template ROI (default: auto)\n"
        "  --test <path>           single test image\n"
        "  --testdir <dir>         directory of test BMPs (default data/test)\n"
        "  --mode fast|precise|both\n"
        "  --min-score <f>         0 = auto from template distinctiveness (default)\n"
        "  --max-matches <n>       default 1\n"
        "  --max-overlap <f>       default 0.25\n"
        "  --num-levels <n>        0 = auto\n"
        "  --angle-step <deg>      level-0 angle step, 0 = auto\n"
        "  --scale-min/max/step    default 0.90 / 1.10 / 0.05\n"
        "  --no-scale              disable scale search\n"
        "  --polarity <mode>       same | ignore | op[posite]  (default same)\n"
        "  --min-contrast <f>      0 = auto from template gradient stats (default)\n"
        "  --repeats <n>           timing repeats per image (default 10)\n"
        "  --threads <n>           0 = auto\n"
        "  --out <dir>             output dir (default results)\n"
        "  --no-compose            skip synthetic multi-instance test\n"
        "  --no-viz                skip visualization BMPs\n");
}

static Options parseArgs(int argc, char** argv, bool* ok) {
    Options o; *ok = true;
    auto next = [&](int& i) -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--template") o.templatePath = next(i);
        else if (a == "--roi") {
            int x, y, w, h;
            if (std::sscanf(next(i).c_str(), "%d,%d,%d,%d", &x, &y, &w, &h) == 4) {
                o.roi = Rect(x, y, w, h); o.hasRoi = true;
            }
        } else if (a == "--test") o.singleTest = next(i);
        else if (a == "--testdir") o.testDir = next(i);
        else if (a == "--mode") o.mode = next(i);
        else if (a == "--min-score") o.minScore = std::atof(next(i).c_str());
        else if (a == "--max-matches") o.maxMatches = std::atoi(next(i).c_str());
        else if (a == "--max-overlap") o.maxOverlap = std::atof(next(i).c_str());
        else if (a == "--num-levels") o.numLevels = std::atoi(next(i).c_str());
        else if (a == "--angle-step") o.angleStep = std::atof(next(i).c_str());
        else if (a == "--scale-min") o.scaleMin = std::atof(next(i).c_str());
        else if (a == "--scale-max") o.scaleMax = std::atof(next(i).c_str());
        else if (a == "--scale-step") o.scaleStep = std::atof(next(i).c_str());
        else if (a == "--no-scale") o.noScale = true;
        else if (a == "--polarity") {
            const std::string v = next(i);
            if (v == "same") o.polarity = PolaritySame;
            else if (v == "ignore") o.polarity = PolarityIgnore;
            else if (v == "op" || v == "opposite") o.polarity = PolarityOpposite;
            else o.polarity = std::atoi(v.c_str());
        }
        else if (a == "--min-contrast") o.minContrast = std::atof(next(i).c_str());
        else if (a == "--repeats") o.repeats = std::max(1, std::atoi(next(i).c_str()));
        else if (a == "--threads") o.threads = std::atoi(next(i).c_str());
        else if (a == "--out") o.outDir = next(i);
        else if (a == "--no-compose") o.compose = false;
        else if (a == "--no-viz") o.viz = false;
        else if (a == "--no-robust-check") o.robustCheck = false;
        else if (a == "--verbose") o.verbose = true;
        else if (a == "--probe") o.probe = next(i);
        else if (a == "--help" || a == "-h") { printUsage(); *ok = false; }
        else { std::printf("unknown option: %s\n", a.c_str()); printUsage(); *ok = false; }
    }
    return o;
}

// ---------------- 工具 ----------------
static std::string stemOf(const std::string& path) {
    size_t p = path.find_last_of("/\\");
    std::string f = (p == std::string::npos) ? path : path.substr(p + 1);
    size_t d = f.find_last_of('.');
    return (d == std::string::npos) ? f : f.substr(0, d);
}

static std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap; va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

static MatcherParams baseParams(const Options& o, bool precise) {
    MatcherParams p;
    p.numLevels = o.numLevels;
    p.angleStepDeg = o.angleStep;
    p.useScale = !o.noScale;
    p.scaleMin = o.scaleMin; p.scaleMax = o.scaleMax; p.scaleStep = o.scaleStep;
    p.polarity = o.polarity;
    p.minScore = o.minScore;
    p.maxMatches = o.maxMatches;
    p.maxOverlap = o.maxOverlap;
    p.minContrast = o.minContrast;
    p.threads = o.threads;
    p.precise = precise;
    p.verbose = o.verbose;
    if (!precise) p.maxPointsL0 = 1200;  // 快速匹配: 更稀疏的特征点
    return p;
}

// 模型特征点绘制到搜索图 (绿色轮廓点)
static void drawModelPoints(ImageRGB& vis, const ShapeMatcher& m, const MatchResult& r,
                            const std::vector<std::pair<float, float>>& pts, Color c) {
    Aff2 A = makeRigid(r.angleDeg * kPi / 180.0, r.scale,
                       m.rotationOriginX(), m.rotationOriginY(), r.ox, r.oy);
    int stride = std::max(1, (int)pts.size() / 800);
    for (size_t i = 0; i < pts.size(); i += stride) {
        double X, Y;
        A.apply(pts[i].first, pts[i].second, X, Y);
        vis.set((int)std::lround(X), (int)std::lround(Y), c.r, c.g, c.b);
        // 加粗 1px
        vis.set((int)std::lround(X) + 1, (int)std::lround(Y), c.r, c.g, c.b);
        vis.set((int)std::lround(X), (int)std::lround(Y) + 1, c.r, c.g, c.b);
    }
}

static void annotate(ImageRGB& vis, int line, const std::string& text) {
    drawText(vis, 8, 6 + line * 16 * 1, text, CLR_WHITE, 1);
}

// 单个匹配结果可视化
static void drawMatch(ImageRGB& vis, const ShapeMatcher& m, const MatchResult& r,
                      const std::vector<std::pair<float, float>>& pts, Color c) {
    drawModelPoints(vis, m, r, pts, c);
    drawRotRect(vis, r.x, r.y, m.modelRoi().w, m.modelRoi().h, r.angleDeg, r.scale, CLR_YELLOW, 1);
    drawCross(vis, r.x, r.y, 9, CLR_RED, 1);
}

struct BenchRow {
    std::string image, mode;
    int matchIdx = 0;
    double score = 0, x = 0, y = 0, ang = 0, scl = 0, ncc = 0, tms = 0;
    bool found = false;
};

static void writeCsv(const std::string& path, const std::vector<BenchRow>& rows) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return;
    std::fprintf(f, "image,mode,match,score,x,y,angle_deg,scale,ncc,time_ms\n");
    for (const BenchRow& r : rows) {
        if (r.found)
            std::fprintf(f, "%s,%s,%d,%.4f,%.2f,%.2f,%.3f,%.4f,%.4f,%.2f\n",
                         r.image.c_str(), r.mode.c_str(), r.matchIdx, r.score, r.x, r.y, r.ang, r.scl, r.ncc, r.tms);
        else
            std::fprintf(f, "%s,%s,%d,NOT_FOUND,,,,,,,,%.2f\n", r.image.c_str(), r.mode.c_str(), r.matchIdx, r.tms);
    }
    std::fclose(f);
}

// ---------------- 基准测试: 模版 + 测试图列表 ----------------
static void runBenchmark(const Options& o, const Image8& templ, const std::vector<std::string>& testPaths,
                         bool precise, std::vector<BenchRow>& csvRows) {
    const char* modeName = precise ? "PRECISE" : "FAST";
    std::printf("\n=================================================================\n");
    std::printf(" [%s] %s\n", modeName, precise ? "高精度匹配 (High-precision matching)" : "快速匹配 (Fast matching)");
    std::printf("=================================================================\n");

    MatcherParams p = baseParams(o, precise);
    ShapeMatcher matcher;
    double t0 = nowMs();
    std::string err;
    p.robustCheck = o.robustCheck;
    if (!matcher.createModel(templ, o.hasRoi ? o.roi : Rect(), p, &err)) {
        std::printf("  MODEL CREATION FAILED: %s\n", err.c_str());
        return;
    }
    double createMs = nowMs() - t0;

    // VM 风格自动参数报告
    const AutoParamReport& ar = matcher.autoReport();
    double effMinScore = (p.minScore > 0) ? p.minScore
                        : (ar.suggestMinScore > 0 ? ar.suggestMinScore : 0.35);
    std::printf("  [auto] 由模版自动计算参数 (VM 风格):\n");
    std::printf("    ROI=[%d,%d,%d,%d] 直径=%.0fpx 金字塔层数=%d 顶层=%dx%d\n",
                ar.roi.x, ar.roi.y, ar.roi.w, ar.roi.h, ar.diameter,
                ar.levels, ar.topW, ar.topH);
    std::printf("    角度步长: L0=%.3fdeg 顶层=%.2fdeg | 缩放步长: L0=%.4f\n",
                ar.angleStep0, ar.angleStepTop, ar.scaleStep0);
    std::printf("    最小对比度=%.1f%s 最短边缘=%d%s 特征点 L0=%d (上限 %d)\n",
                ar.minContrast, ar.minContrastAuto ? "(auto)" : "",
                ar.minEdgeLen, ar.minEdgeLenAuto ? "(auto)" : "",
                ar.pointsL0, ar.maxPointsL0);
    std::printf("    区分度: 背景噪声 μ=%.3f σ=%.3f → 建议minScore=%.2f (使用 %.2f)\n",
                ar.noiseMean, ar.noiseStd, ar.suggestMinScore, effMinScore);
    if (ar.robustScore >= 0)
        std::printf("    鲁棒自检: 退化自匹配(离焦+暗光x3档)最低分=%.2f%s\n",
                    ar.robustScore, ar.minScoreAdjusted ? " → 已下调建议minScore" : "");

    // 模型统计
    std::printf("  model: roi=[%d,%d,%d,%d] levels=%d step_L0=%.3fdeg diameter=%.0fpx\n",
                matcher.modelRoi().x, matcher.modelRoi().y, matcher.modelRoi().w, matcher.modelRoi().h,
                matcher.numLevels(), matcher.angleStep0(), matcher.modelDiameter());
    std::printf("  points/level:");
    for (int l = 0; l < matcher.numLevels(); ++l)
        std::printf(" L%d=%d", l, (int)matcher.levelPoints(l).size());
    std::printf("\n  model creation: %.1f ms | threads=%d\n", createMs, p.threads > 0 ? p.threads : (int)std::max(1u, std::thread::hardware_concurrency()));

    // 自检: 模版图自身
    {
        std::vector<MatchResult> self = matcher.find(templ, &p);
        if (!self.empty())
            std::printf("  self-check: score=%.3f pos=(%.1f,%.1f) ang=%.2f scale=%.3f polarity=%+d(agree=%.2f)  [expect ~1.0/0/1]\n",
                        self[0].score, self[0].x, self[0].y, self[0].angleDeg, self[0].scale,
                        self[0].polarity, self[0].polarityAgreement);
        else
            std::printf("  self-check: NOT FOUND (unexpected)\n");
    }

    // 表头
    std::printf("\n  %-28s %-6s %-7s %-9s %-9s %-8s %-6s %-7s %s\n",
                "image", "match", "score", "X(px)", "Y(px)", "angle", "scale", "ncc", "t(ms)");
    std::printf("  %s\n", std::string(88, '-').c_str());

    std::vector<std::string> images = testPaths;
    for (const std::string& path : images) {
        Image8 img;
        if (!loadImage8(path, img, &err)) {
            std::printf("  LOAD FAILED %s: %s\n", path.c_str(), err.c_str());
            continue;
        }
        // 重复计时
        std::vector<MatchResult> res;
        std::vector<double> times;
        for (int r = 0; r < o.repeats; ++r) {
            double t1 = nowMs();
            res = matcher.find(img, &p);
            times.push_back(nowMs() - t1);
        }
        std::sort(times.begin(), times.end());
        double med = times[times.size() / 2];

        std::string name = stemOf(path);
        if (res.empty()) {
            std::printf("  %-28s %-6s %-7s %-9s %-9s %-8s %-6s %-7s %.1f\n",
                        name.c_str(), "-", "-", "-", "-", "-", "-", "-", med);
            BenchRow row; row.image = name; row.mode = modeName; row.matchIdx = 1;
            row.tms = med; row.found = false; csvRows.push_back(row);
        } else {
            for (size_t k = 0; k < res.size(); ++k) {
                MatchResult& m = res[k];
                m.ncc = matcher.verifyNCC(img, m);
                std::printf("  %-28s %-6zu %-7.3f %-9.2f %-9.2f %-8.2f %-6.3f %-7.3f %.1f\n",
                            name.c_str(), k + 1, m.score, m.x, m.y, m.angleDeg, m.scale, m.ncc, med);
                if (o.verbose)
                    std::printf("      origin=(%.2f,%.2f) polarity=%+d(agree=%.2f)\n", m.ox, m.oy,
                                m.polarity, m.polarityAgreement);
                BenchRow row; row.image = name; row.mode = modeName; row.matchIdx = (int)k + 1;
                row.score = m.score; row.x = m.x; row.y = m.y; row.ang = m.angleDeg;
                row.scl = m.scale; row.ncc = m.ncc; row.tms = med; row.found = true;
                csvRows.push_back(row);
            }
        }

        // 可视化 (首图保存)
        if (o.viz) {
            ImageRGB vis = toRGB(img);
            static const Color palette[] = {CLR_GREEN, CLR_CYAN, CLR_ORANGE};
            auto pts = matcher.levelPoints(0);
            for (size_t k = 0; k < res.size() && k < 3; ++k)
                drawMatch(vis, matcher, res[k], pts, palette[k % 3]);
            int line = 0;
            annotate(vis, line++, fmt("%s [%s]", name.c_str(), modeName));
            for (size_t k = 0; k < res.size() && k < 3; ++k)
                annotate(vis, line++,
                         fmt("#%d s=%.3f a=%.2fdeg (%.1f,%.1f) ncc=%.3f %.1fms", (int)k + 1,
                             res[k].score, res[k].angleDeg, res[k].x, res[k].y, res[k].ncc, med));
            saveBMP24(o.outDir + "/" + name + "_" + modeName + ".bmp", vis);
        }
    }
}

// ---------------- 合成多目标测试 (已知真值) ----------------
struct GT { double x, y, ang, scl; };

static void runComposeTest(const Options& o, const Image8& templ, std::vector<BenchRow>& csvRows) {
    std::printf("\n=================================================================\n");
    std::printf(" [SYNTHETIC] 多目标+旋转+缩放 合成测试 (已知真值 GT)\n");
    std::printf("=================================================================\n");

    const int W = 880, H = 660;
    Image8 scene(W, H, 0);
    LCG rng(777);
    // 背景: 灰度渐变 + 噪声
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            double v = 150.0 + 45.0 * x / W + 12.0 * y / H;
            v += (double)(int)rng.next(11) - 5;  // ±5 灰度噪声
            scene.at(x, y) = (uint8_t)std::min(255.0, std::max(0.0, v));
        }
    // 杂乱干扰: 随机矩形/圆
    for (int k = 0; k < 6; ++k) {
        int x = rng.next(W), y = rng.next(H), w = 20 + rng.next(90), h = 15 + rng.next(70);
        uint8_t v = (uint8_t)(60 + rng.next(160));
        for (int yy = y; yy < std::min(H, y + h); ++yy)
            for (int xx = x; xx < std::min(W, x + w); ++xx) scene.at(xx, yy) = v;
    }

    // 零件裁剪 + 掩膜
    ShapeMatcher ref;
    MatcherParams rp = baseParams(o, true);
    std::string err;
    if (!ref.createModel(templ, o.hasRoi ? o.roi : Rect(), rp, &err)) {
        std::printf("  model creation failed: %s\n", err.c_str());
        return;
    }
    const Rect roi = ref.modelRoi();
    const Image8& crop = ref.templateImage();
    // 掩膜: 用全图 Otsu 阈值 (零件在紧贴 ROI 内占多数, 不能用少数类启发式;
    // 本模版为暗色零件置于亮背景, 取暗类)
    int thr = otsuThreshold(templ);
    Image32f maskF(roi.w, roi.h);
    for (int i = 0; i < roi.w * roi.h; ++i) {
        maskF.data[i] = ((int)crop.data[i] < thr) ? 255.f : 0.f;
    }
    Image32f cropF = toFloat(crop);

    // 贴图两个实例 (旋转 + 缩放)
    GT gts[2] = {{250, 230, 35.0, 1.00}, {620, 480, -100.0, 0.92}};
    double ccx = roi.w * 0.5, ccy = roi.h * 0.5;
    for (const GT& g : gts) {
        Aff2 A = makeRigid(g.ang * kPi / 180.0, g.scl,
                           ref.rotationOriginX(), ref.rotationOriginY(), 0, 0);
        // t 使 ROI 中心落在 (g.x, g.y): t = target - A(roiCenter)
        double ax, ay;
        A.apply(ccx, ccy, ax, ay);
        double tx = g.x - ax, ty = g.y - ay;
        Aff2 T = makeRigid(g.ang * kPi / 180.0, g.scl,
                           ref.rotationOriginX(), ref.rotationOriginY(), tx, ty);
        Aff2 Tinv = T.inverse();
        // 目标包围盒
        double xs[4] = {0, (double)roi.w - 1, 0, (double)roi.w - 1};
        double ys[4] = {0, 0, (double)roi.h - 1, (double)roi.h - 1};
        double x0 = 1e18, y0 = 1e18, x1 = -1e18, y1 = -1e18;
        for (int i = 0; i < 4; ++i) {
            double X, Y; T.apply(xs[i], ys[i], X, Y);
            x0 = std::min(x0, X); x1 = std::max(x1, X);
            y0 = std::min(y0, Y); y1 = std::max(y1, Y);
        }
        for (int y = std::max(0, (int)y0); y <= std::min(H - 1, (int)y1 + 1); ++y)
            for (int x = std::max(0, (int)x0); x <= std::min(W - 1, (int)x1 + 1); ++x) {
                double sx, sy;
                Tinv.apply((double)x, (double)y, sx, sy);
                if (sx < 0 || sy < 0 || sx > roi.w - 1 || sy > roi.h - 1) continue;
                float mv = bilinear(maskF.data, roi.w, roi.h, (float)sx, (float)sy);
                if (mv > 127.f) {
                    float pv = bilinear(cropF.data, roi.w, roi.h, (float)sx, (float)sy);
                    float bv = (float)scene.at(x, y);
                    float nv = bv * (1.f - mv / 255.f) + pv * (mv / 255.f);  // 边缘羽化
                    scene.at(x, y) = (uint8_t)std::min(255.f, std::max(0.f, nv + 0.5f));
                }
            }
    }

    if (o.viz) saveBMP24(o.outDir + "/compose_scene.bmp", toRGB(scene));

    // 两种模式查找 maxMatches=3
    std::printf("  GT: #1 center=(250,230) ang=+35.00 scale=1.00 | #2 center=(620,480) ang=-100.00 scale=0.92\n");
    std::printf("  %-8s %-5s %-7s %-9s %-9s %-10s %-9s %-6s %s\n",
                "mode", "match", "score", "errX(px)", "errY(px)", "errAng(deg)", "errScale", "ncc", "t(ms)");
    std::printf("  %s\n", std::string(84, '-').c_str());

    bool modes[2] = {true, false};
    for (bool precise : modes) {
        const char* modeName = precise ? "PRECISE" : "FAST";
        MatcherParams p = baseParams(o, precise);
        p.maxMatches = 3;
        ShapeMatcher m2;
        if (!m2.createModel(templ, o.hasRoi ? o.roi : Rect(), p, &err)) {
            std::printf("  model failed: %s\n", err.c_str());
            continue;
        }
        std::vector<MatchResult> res;
        std::vector<double> times;
        for (int r = 0; r < o.repeats; ++r) {
            double t1 = nowMs();
            res = m2.find(scene, &p);
            times.push_back(nowMs() - t1);
        }
        std::sort(times.begin(), times.end());
        double med = times[times.size() / 2];
        auto pts = m2.levelPoints(0);
        for (size_t k = 0; k < res.size(); ++k) {
            res[k].ncc = m2.verifyNCC(scene, res[k]);
            // 就近关联 GT
            int gi = 0;
            double bestD = 1e18;
            for (int g = 0; g < 2; ++g) {
                double d = std::hypot(res[k].x - gts[g].x, res[k].y - gts[g].y);
                if (d < bestD) { bestD = d; gi = g; }
            }
            const GT& g = gts[gi];
            double errX = res[k].x - g.x, errY = res[k].y - g.y;
            double errA = res[k].angleDeg - g.ang;
            while (errA > 180) errA -= 360;
            while (errA < -180) errA += 360;
            double errS = res[k].scale - g.scl;
            std::printf("  %-8s %-5zu %-7.3f %-9.3f %-9.3f %+10.3f %-9.4f %-6.3f %.1f\n",
                        modeName, k + 1, res[k].score, errX, errY, errA, errS, res[k].ncc, med);
            BenchRow row; row.image = "compose#" + std::to_string(gi + 1); row.mode = modeName;
            row.matchIdx = (int)k + 1; row.score = res[k].score; row.x = res[k].x; row.y = res[k].y;
            row.ang = res[k].angleDeg; row.scl = res[k].scale; row.ncc = res[k].ncc;
            row.tms = med; row.found = true;
            csvRows.push_back(row);
        }
        if (res.empty()) {
            std::printf("  %-8s NOT FOUND\n", modeName);
            BenchRow row; row.image = "compose"; row.mode = modeName; row.matchIdx = 1;
            row.tms = med; row.found = false;
            csvRows.push_back(row);
        }
        if (o.viz) {
            ImageRGB vis = toRGB(scene);
            static const Color palette[] = {CLR_GREEN, CLR_CYAN};
            for (size_t k = 0; k < res.size() && k < 2; ++k)
                drawMatch(vis, m2, res[k], pts, palette[k % 2]);
            for (const GT& g : gts) drawCross(vis, g.x, g.y, 12, CLR_BLUE, 1);
            int line = 0;
            annotate(vis, line++, fmt("compose multi-instance [%s]", modeName));
            for (size_t k = 0; k < res.size() && k < 2; ++k)
                annotate(vis, line++,
                         fmt("#%d s=%.3f a=%.2f (%.1f,%.1f) %.1fms", (int)k + 1,
                             res[k].score, res[k].angleDeg, res[k].x, res[k].y, med));
            saveBMP24(o.outDir + "/compose_" + modeName + ".bmp", vis);
        }
    }
}

// ---------------- main ----------------
int main(int argc, char** argv) {
    bool ok = true;
    Options o = parseArgs(argc, argv, &ok);
    if (!ok) return 0;

    std::string err;
    Image8 templ;
    if (!loadImage8(o.templatePath, templ, &err)) {
        std::printf("ERROR: cannot load template %s: %s\n", o.templatePath.c_str(), err.c_str());
        return 1;
    }

    // 收集测试图
    std::vector<std::string> tests;
    if (!o.singleTest.empty()) {
        tests.push_back(o.singleTest);
    } else {
        // 列出目录下 .bmp (std::filesystem 替代 POSIX dirent, 兼容 MSVC)
        namespace fs = std::filesystem;
        std::error_code ec;
        for (fs::directory_iterator it(o.testDir, ec), end; it != end; it.increment(ec)) {
            std::string n = it->path().filename().string();
            if (n.size() > 4 && n.substr(n.size() - 4) == ".bmp")
                tests.push_back(o.testDir + "/" + n);
        }
        std::sort(tests.begin(), tests.end());
    }
    if (tests.empty())
        std::printf("WARNING: no test images in %s (only self-check will run)\n", o.testDir.c_str());

    std::printf("=================================================================\n");
    std::printf(" Shape-Based Matching Benchmark  (VisionMaster 高精度/快速匹配 复现)\n");
    std::printf("=================================================================\n");
    std::printf(" template : %s (%dx%d)\n", o.templatePath.c_str(), templ.w, templ.h);
    std::printf(" test imgs: %d file(s) | repeats=%d | stb(JPG/PNG)=%s\n",
                (int)tests.size(), o.repeats, hasStbSupport() ? "yes" : "no");
    std::printf(" params   : minScore=%s maxMatches=%d maxOverlap=%.2f scale=[%.2f,%.2f]/%s (%s) polarity=%d\n",
                o.minScore > 0 ? fmt("%.2f", o.minScore).c_str() : "auto",
                o.maxMatches, o.maxOverlap, o.scaleMin, o.scaleMax,
                o.scaleStep > 0 ? fmt("%.4f", o.scaleStep).c_str() : "auto",
                o.noScale ? "off" : "on", o.polarity);

    std::vector<BenchRow> csvRows;
    bool doPrecise = (o.mode == "both" || o.mode == "precise");
    bool doFast    = (o.mode == "both" || o.mode == "fast");

    // 模版自身也作为测试图 (自检)
    std::vector<std::string> allTests;
    allTests.push_back(o.templatePath);
    allTests.insert(allTests.end(), tests.begin(), tests.end());

    if (doPrecise) runBenchmark(o, templ, allTests, true, csvRows);
    if (doFast)    runBenchmark(o, templ, allTests, false, csvRows);
    if (o.compose && !tests.empty()) runComposeTest(o, templ, csvRows);

    // 位姿诊断: 指定位姿逐层完整得分 (极性口径与 find 一致)
    if (!o.probe.empty() && !o.singleTest.empty()) {
        double px, py, pa, ps;
        if (std::sscanf(o.probe.c_str(), "%lf,%lf,%lf,%lf", &px, &py, &pa, &ps) == 4) {
            MatcherParams pp = baseParams(o, o.mode != "fast");
            ShapeMatcher pm;
            if (pm.createModel(templ, o.hasRoi ? o.roi : Rect(), pp, &err)) {
                Image8 pimg;
                if (loadImage8(o.singleTest, pimg, &err))
                    pm.debugScore(pimg, px, py, pa, ps, -1, true);
            }
        }
    }

    writeCsv(o.outDir + "/benchmark.csv", csvRows);
    std::printf("\noutput: %s/benchmark.csv + visualization BMPs\n", o.outDir.c_str());
    return 0;
}
