// ============================================================================
// SbmCompat.cpp - shape_based_matching (icp_refined) C ABI 兼容层实现
//
// 把 sbm_* 接口语义适配到本库 sm:: 内核:
//   - class_id 字符串 <-> MultiMatcher 整数模板 id
//   - train 落盘 <base>.yaml + <base>.info.json + <base>.jpg(PNG 内容灰度)
//   - positive/negative/exclusion 屏蔽组合 (顺序与上游一致)
//   - masks 非0=参与 -> 本库 dysm 0=屏蔽 (取反)
//   - 结果构造: 旋转框/特征点/抓取点投影, refined_angle 取反 (上游 OpenCV
//     口径正=屏幕逆时针; 本库正=屏幕顺时针), score x100
//   - overlap: 轴对齐 AABB 交/自身面积; NMS 贪心, 分母=被抑制者面积
//   - 持久化加载 = 按落盘参数+模板图重训 (建模确定性, 结果一致)
// ============================================================================
#include "sm/sbm_compat.h"

#include "sm/MultiMatcher.h"
#include "sm/ImageIO.h"
#include "sm/ImgProc.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using namespace sm;

namespace {

// ---------------- 小工具 ----------------

const double kThrScale = 4.0;   // 上游原始 Sobel 幅值 / 本库 Sobel(÷4) 幅值

std::string toLower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// 灰度转换 (channels=3 按 BGR, 权重与 OpenCV 一致)
bool grayFrom(const sbm_image_t* im, Image8& out) {
    if (!im || !im->data || im->width <= 0 || im->height <= 0) return false;
    const int w = im->width, h = im->height;
    const int ch = (im->channels == 3) ? 3 : 1;
    const int step = im->step > 0 ? im->step : w * ch;
    out = Image8(w, h);
    const unsigned char* src = im->data;
    if (ch == 1) {
        for (int y = 0; y < h; ++y)
            std::memcpy(&out.data[(size_t)y * w], src + (size_t)y * step, (size_t)w);
    } else {
        for (int y = 0; y < h; ++y) {
            const unsigned char* row = src + (size_t)y * step;
            uint8_t* dst = &out.data[(size_t)y * w];
            for (int x = 0; x < w; ++x) {
                float b = row[x * 3 + 0], g = row[x * 3 + 1], r = row[x * 3 + 2];
                dst[x] = (uint8_t)std::lround((r * 299 + g * 587 + b * 114) / 1000.0);
            }
        }
    }
    return true;
}

// 掩码 -> Image8 (整图尺寸裁 ROI / ROI 尺寸直取), 非0=参与
bool maskToImage(const sbm_image_t* m, int imgW, int imgH, const Rect& roi, Image8& out) {
    if (!m || !m->data || m->width <= 0 || m->height <= 0) return false;
    const int ch = (m->channels == 3) ? 3 : 1;
    const int step = m->step > 0 ? m->step : m->width * ch;
    if (m->width == imgW && m->height == imgH) {
        out = Image8(roi.w, roi.h);
        for (int y = 0; y < roi.h; ++y) {
            const unsigned char* row = m->data + (size_t)y * step;
            for (int x = 0; x < roi.w; ++x) out.data[(size_t)y * roi.w + x] = row[(roi.x + x) * ch] ? 255 : 0;
        }
        return true;
    }
    if (m->width == roi.w && m->height == roi.h) {
        out = Image8(roi.w, roi.h);
        for (int y = 0; y < roi.h; ++y) {
            const unsigned char* row = m->data + (size_t)y * step;
            for (int x = 0; x < roi.w; ++x) out.data[(size_t)y * roi.w + x] = row[x * ch] ? 255 : 0;
        }
        return true;
    }
    // 尺寸不匹配: 取交集, 交集外按"不屏蔽"填 255 (与上游 mask_for_roi 一致)
    out = Image8(roi.w, roi.h, 255);
    int x0 = std::max(0, -roi.x), y0 = std::max(0, -roi.y);
    int x1 = std::min(roi.w, m->width - roi.x), y1 = std::min(roi.h, m->height - roi.y);
    for (int y = y0; y < y1; ++y) {
        const unsigned char* row = m->data + (size_t)(roi.y + y) * step;
        for (int x = x0; x < x1; ++x) out.data[(size_t)y * roi.w + x] = row[(roi.x + x) * ch] ? 255 : 0;
    }
    return true;
}

// 椭圆内测试 (轴对齐, 与上游 cv::ellipse(center, axes=(w/2,h/2)) 填充一致)
bool inEllipse(double x, double y, double cx, double cy, double a, double b) {
    if (a <= 0 || b <= 0) return false;
    double dx = (x - cx) / a, dy = (y - cy) / b;
    return dx * dx + dy * dy <= 1.0;
}

// 训练侧掩膜组合: 正向白名单(缺省=整个 ROI) -> 负向清零 -> 排除区清零
// zones 坐标为 ROI 相对坐标 (上游语义)
Image8 composeTplMask(const Rect& roi, const sbm_image_t* positive,
                      const sbm_image_t* negative,
                      const sbm_exclusion_zone_t* zones, int zoneCount) {
    Image8 m(roi.w, roi.h, 255);
    Image8 pm, nm;
    if (positive && maskToImage(positive, roi.w, roi.h, Rect(0, 0, roi.w, roi.h), pm)) {
        int nz = 0;
        for (uint8_t v : pm.data) nz += (v != 0);
        if (nz > 0)   // 有正向涂抹: 非0处参与, 其余屏蔽
            for (size_t i = 0; i < pm.data.size(); ++i) m.data[i] = pm.data[i] ? 255 : 0;
    }
    if (negative && maskToImage(negative, roi.w, roi.h, Rect(0, 0, roi.w, roi.h), nm)) {
        for (size_t i = 0; i < nm.data.size(); ++i)
            if (nm.data[i]) m.data[i] = 0;
    }
    for (int k = 0; k < zoneCount; ++k) {
        const sbm_exclusion_zone_t& z = zones[k];
        std::string type = z.type ? toLower(z.type) : "exclude_rect";
        int x0 = std::max(0, z.x), y0 = std::max(0, z.y);
        int x1 = std::min(roi.w, z.x + z.w), y1 = std::min(roi.h, z.y + z.h);
        if (type == "exclude_ellipse") {
            double cx = z.x + z.w * 0.5, cy = z.y + z.h * 0.5;
            double a = z.w * 0.5, b = z.h * 0.5;
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x)
                    if (inEllipse(x + 0.5, y + 0.5, cx, cy, a, b)) m.data[(size_t)y * roi.w + x] = 0;
        } else {  // exclude_rect
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) m.data[(size_t)y * roi.w + x] = 0;
        }
    }
    return m;
}

// ---------------- PNG 写入 (灰度 8 位, zlib stored 块, 零依赖) ----------------

uint32_t crc32_buf(const uint8_t* p, size_t n) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        init = true;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

uint32_t adler32_buf(const uint8_t* p, size_t n) {
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < n; ++i) {
        a = (a + p[i]) % 65521;
        b = (b + a) % 65521;
    }
    return (b << 16) | a;
}

void pngChunk(std::vector<uint8_t>& out, const char* type, const std::vector<uint8_t>& data) {
    uint32_t n = (uint32_t)data.size();
    out.push_back((n >> 24) & 0xFF); out.push_back((n >> 16) & 0xFF);
    out.push_back((n >> 8) & 0xFF);  out.push_back(n & 0xFF);
    size_t crcStart = out.size();
    for (int i = 0; i < 4; ++i) out.push_back((uint8_t)type[i]);
    out.insert(out.end(), data.begin(), data.end());
    uint32_t crc = crc32_buf(&out[crcStart], out.size() - crcStart);
    out.push_back((crc >> 24) & 0xFF); out.push_back((crc >> 16) & 0xFF);
    out.push_back((crc >> 8) & 0xFF);  out.push_back(crc & 0xFF);
}

bool savePngGray(const std::string& path, const Image8& img) {
    const int w = img.w, h = img.h;
    std::vector<uint8_t> raw;
    raw.reserve((size_t)(w + 1) * h);
    for (int y = 0; y < h; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), img.data.begin() + (size_t)y * w, img.data.begin() + (size_t)(y + 1) * w);
    }
    std::vector<uint8_t> z;
    z.push_back(0x78); z.push_back(0x01);
    size_t off = 0;
    while (off < raw.size()) {
        size_t len = std::min<size_t>(65535, raw.size() - off);
        bool finalBlk = (off + len >= raw.size());
        z.push_back(finalBlk ? 1 : 0);
        z.push_back(len & 0xFF); z.push_back((len >> 8) & 0xFF);
        z.push_back(~len & 0xFF); z.push_back((~len >> 8) & 0xFF);
        z.insert(z.end(), raw.begin() + off, raw.begin() + off + len);
        off += len;
    }
    uint32_t ad = adler32_buf(raw.data(), raw.size());
    z.push_back((ad >> 24) & 0xFF); z.push_back((ad >> 16) & 0xFF);
    z.push_back((ad >> 8) & 0xFF);  z.push_back(ad & 0xFF);

    std::vector<uint8_t> ihdr;
    auto be32 = [&ihdr](uint32_t v) {
        ihdr.push_back((v >> 24) & 0xFF); ihdr.push_back((v >> 16) & 0xFF);
        ihdr.push_back((v >> 8) & 0xFF);  ihdr.push_back(v & 0xFF);
    };
    be32((uint32_t)w); be32((uint32_t)h);
    ihdr.push_back(8); ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0);

    std::vector<uint8_t> out;
    const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    out.insert(out.end(), sig, sig + 8);
    pngChunk(out, "IHDR", ihdr);
    pngChunk(out, "IDAT", z);
    pngChunk(out, "IEND", {});

    // C ABI 约定路径为 UTF-8; Windows 下窄路径会按 ANSI 解释, 必须走 u8path。
    std::ofstream f(fs::u8path(path), std::ios::binary);
    if (!f) return false;
    f.write((const char*)out.data(), (std::streamsize)out.size());
    return (bool)f;
}

// ---------------- 极简 JSON ----------------

std::string jsonEscape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, 8, "\\u%04x", c); o += b; }
                else o += (char)c;
        }
    }
    return o;
}

struct Jv {
    enum T { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
    bool b = false;
    double num = 0;
    std::string s;
    std::vector<Jv> arr;
    std::map<std::string, Jv> obj;

    bool isNum() const { return t == NUM; }
    bool isObj() const { return t == OBJ; }
    bool isArr() const { return t == ARR; }
    const Jv* find(const std::string& k) const {
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    double asNum(double dft = 0) const { return t == NUM ? num : dft; }
    int asInt(int dft = 0) const { return t == NUM ? (int)std::lround(num) : dft; }
};

struct JParser {
    const char* p;
    const char* end;
    bool ok = true;
    void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
    Jv parse() {
        Jv v;
        ws();
        if (p >= end) { ok = false; return v; }
        char c = *p;
        if (c == '{') {
            v.t = Jv::OBJ; ++p; ws();
            if (p < end && *p == '}') { ++p; return v; }
            while (p < end) {
                ws();
                if (*p != '"') { ok = false; return v; }
                Jv key = parse();
                if (!ok) return v;
                ws();
                if (p >= end || *p != ':') { ok = false; return v; }
                ++p;
                Jv val = parse();
                if (!ok) return v;
                v.obj[key.s] = val;
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return v; }
                ok = false; return v;
            }
            ok = false; return v;
        }
        if (c == '[') {
            v.t = Jv::ARR; ++p; ws();
            if (p < end && *p == ']') { ++p; return v; }
            while (p < end) {
                Jv val = parse();
                if (!ok) return v;
                v.arr.push_back(val);
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return v; }
                ok = false; return v;
            }
            ok = false; return v;
        }
        if (c == '"') {
            v.t = Jv::STR; ++p;
            while (p < end && *p != '"') {
                if (*p == '\\' && p + 1 < end) {
                    ++p;
                    switch (*p) {
                        case '"': v.s += '"'; break;
                        case '\\': v.s += '\\'; break;
                        case '/': v.s += '/'; break;
                        case 'n': v.s += '\n'; break;
                        case 't': v.s += '\t'; break;
                        case 'r': v.s += '\r'; break;
                        case 'b': v.s += '\b'; break;
                        case 'f': v.s += '\f'; break;
                        case 'u': {
                            if (p + 4 < end) {
                                int cp = 0;
                                for (int i = 1; i <= 4; ++i) {
                                    char hc = p[i];
                                    cp <<= 4;
                                    if (hc >= '0' && hc <= '9') cp |= hc - '0';
                                    else if (hc >= 'a' && hc <= 'f') cp |= hc - 'a' + 10;
                                    else if (hc >= 'A' && hc <= 'F') cp |= hc - 'A' + 10;
                                }
                                if (cp < 0x80) v.s += (char)cp;
                                else if (cp < 0x800) {
                                    v.s += (char)(0xC0 | (cp >> 6));
                                    v.s += (char)(0x80 | (cp & 0x3F));
                                } else {
                                    v.s += (char)(0xE0 | (cp >> 12));
                                    v.s += (char)(0x80 | ((cp >> 6) & 0x3F));
                                    v.s += (char)(0x80 | (cp & 0x3F));
                                }
                                p += 4;
                            }
                            break;
                        }
                        default: v.s += *p; break;
                    }
                    ++p;
                } else { v.s += *p; ++p; }
            }
            if (p < end) ++p; else ok = false;
            return v;
        }
        if (c == 't' || c == 'f') {
            v.t = Jv::BOOL;
            if (p + 4 <= end && std::strncmp(p, "true", 4) == 0) { v.b = true; p += 4; }
            else if (p + 5 <= end && std::strncmp(p, "false", 5) == 0) { v.b = false; p += 5; }
            else ok = false;
            return v;
        }
        if (c == 'n' && p + 4 <= end && std::strncmp(p, "null", 4) == 0) { v.t = Jv::NUL; p += 4; return v; }
        v.t = Jv::NUM;
        const char* s0 = p;
        if (*p == '-' || *p == '+') ++p;
        while (p < end && (std::isdigit((unsigned char)*p) || *p == '.' || *p == 'e' || *p == 'E' || *p == '-' || *p == '+')) ++p;
        if (p == s0) { ok = false; return v; }
        v.num = std::strtod(s0, nullptr);
        return v;
    }
};

bool jsonParse(const std::string& text, Jv& out) {
    JParser jp{text.c_str(), text.c_str() + text.size()};
    out = jp.parse();
    return jp.ok;
}

// 从本库自己写出的受限 YAML 中读一个数值字段 (行形如 "  <key>: <num>")。
// 只认行首 (跳过空白后) 的键, 避免命中其它键的子串; 找不到或无法解析返回 false。
bool yamlNumber(const std::string& text, const std::string& key, double& out) {
    const std::string tag = key + ":";
    size_t pos = 0;
    while ((pos = text.find(tag, pos)) != std::string::npos) {
        size_t k = text.rfind('\n', pos) + 1;   // 行首 (首行时 rfind 返回 npos, +1 回绕为 0)
        while (k < pos && (text[k] == ' ' || text[k] == '\t')) ++k;
        if (k == pos) {
            const char* v = text.c_str() + pos + tag.size();
            char* end = nullptr;
            const double num = std::strtod(v, &end);
            if (end != v) { out = num; return true; }
        }
        pos += tag.size();
    }
    return false;
}

// ---------------- 受限 YAML 写入 (仅本库自己的 schema, 加载只读 info.json) ----------------

void writeYamlTemplate(std::ostream& os, const std::string& classId, const std::string& imgFile,
                       int imgW, int imgH, const Rect& roi, const sbm_train_params_t& p) {
    os << "%YAML 1.2\n---\n";
    os << "format: \"shape_match_cpp_sbmc_v1\"\n";   // 历史落盘格式标识, 改名不改契约
    os << "class_id: \"" << jsonEscape(classId) << "\"\n";
    os << "template_image: \"" << jsonEscape(imgFile) << "\"\n";
    os << "image_w: " << imgW << "\n";
    os << "image_h: " << imgH << "\n";
    os << "roi: [" << roi.x << ", " << roi.y << ", " << roi.w << ", " << roi.h << "]\n";
    os << "training_params:\n";
    os << "  feature_num: " << p.feature_num << "\n";
    os << "  pyramid_levels: [";
    for (int i = 0; i < p.pyramid_level_count; ++i) { if (i) os << ", "; os << p.pyramid_levels[i]; }
    os << "]\n";
    os << "  weak_thresh: " << p.weak_thresh << "\n";
    os << "  strong_thresh: " << p.strong_thresh << "\n";
    os << "  angle_start: " << p.angle_start << "\n";
    os << "  angle_extent: " << p.angle_extent << "\n";
    os << "  angle_step: " << p.angle_step << "\n";
    os << "  scale_start: " << p.scale_start << "\n";
    os << "  scale_end: " << p.scale_end << "\n";
    os << "  scale_step: " << p.scale_step << "\n";
    os << "note: \"由 StegerMatching 生成; 模板特征以参数+模板图重训恢复, 与上游 line2Dup yaml 不互换\"\n";
}

// ---------------- 位姿 / 重叠 ----------------

struct Pose {
    double s = 1, ca = 1, sa = 0, ox = 0, oy = 0, rx = 0, ry = 0;
    double px(double x, double y) const { return ox + s * (ca * (x - rx) - sa * (y - ry)); }
    double py(double x, double y) const { return oy + s * (sa * (x - rx) + ca * (y - ry)); }
};

struct Aabb { double x0, y0, x1, y1; };

Aabb aabbOf(const Pose& P, double w, double h) {
    double xs[4] = {P.px(0, 0), P.px(w, 0), P.px(w, h), P.px(0, h)};
    double ys[4] = {P.py(0, 0), P.py(w, 0), P.py(w, h), P.py(0, h)};
    Aabb r{xs[0], ys[0], xs[0], ys[0]};
    for (int i = 1; i < 4; ++i) {
        r.x0 = std::min(r.x0, xs[i]); r.x1 = std::max(r.x1, xs[i]);
        r.y0 = std::min(r.y0, ys[i]); r.y1 = std::max(r.y1, ys[i]);
    }
    return r;
}

// 上游口径置信度: 对齐 line2Dup 的 LUT 投票语义 ——
//   同 bin → 4 分, 相邻 bin → 3 分 (LUT3 部分分), 异 bin/无响应/越界 → 0 分;
//   similarity = 100 × Σvote / (4 × 特征点数)。无响应按上游口径计为失配。
double sbmConfidence(const Image32f& gx, const Image32f& gy, const Pose& P,
                     const float* px, const float* py, const float* dx, const float* dy,
                     int n, double weakThrOurs) {
    if (n <= 0) return 0;
    const double kBin = 45.0 * kPi / 180.0;
    auto binOf = [kBin](double phi) {
        double a = phi < 0 ? phi + 2.0 * kPi : phi;
        int b = (int)(a / kBin);
        return b & 7;
    };
    long long voteSum = 0;
    for (int i = 0; i < n; ++i) {
        double sx = P.px(px[i], py[i]);
        double sy = P.py(px[i], py[i]);
        int x0 = (int)std::floor(sx), y0 = (int)std::floor(sy);
        if (x0 < 0 || y0 < 0 || x0 + 1 >= gx.w || y0 + 1 >= gy.h) continue;
        double fx = sx - x0, fy = sy - y0;
        const float* gr0 = &gx.data[(size_t)y0 * gx.w + x0];
        const float* gr1 = gr0 + gx.w;
        const float* gb0 = &gy.data[(size_t)y0 * gy.w + x0];
        const float* gb1 = gb0 + gy.w;
        double gxs = gr0[0] * (1 - fx) * (1 - fy) + gr0[1] * fx * (1 - fy) +
                     gr1[0] * (1 - fx) * fy + gr1[1] * fx * fy;
        double gys = gb0[0] * (1 - fx) * (1 - fy) + gb0[1] * fx * (1 - fy) +
                     gb1[0] * (1 - fx) * fy + gb1[1] * fx * fy;
        double mag = std::sqrt(gxs * gxs + gys * gys);
        if (mag < weakThrOurs) continue;   // 搜索侧无响应 → 0 分 (上游语义)
        // 模版方向经位姿旋转 (纯旋转, 与缩放无关)
        double rdx = P.ca * dx[i] - P.sa * dy[i];
        double rdy = P.sa * dx[i] + P.ca * dy[i];
        int bS = binOf(std::atan2(gys, gxs)), bM = binOf(std::atan2(rdy, rdx));
        int dBin = std::abs(bS - bM);
        dBin = std::min(dBin, 8 - dBin);
        voteSum += (dBin == 0) ? 4 : (dBin == 1 ? 3 : 0);
    }
    return (double)voteSum / (4.0 * (double)n);
}

// ---------------- 句柄 ----------------

struct SbmClass {
    std::string classId, baseName, saveDir, yamlPath, infoPath, imgPath, maskPath;
    int tplId = -1;
    int roiW = 0, roiH = 0;
    double featureNum = 100;
    std::vector<int> levels;
    double weak = 30, strong = 60;
    double angleStart = 0, angleExtent = 0, angleStep = 15;
    double scaleStart = 1, scaleEnd = 1, scaleStep = 0.5;
};

struct Slot {
    sbm_match_result_t r{};
    std::string classId;
    std::vector<double> feats;
    std::vector<double> grasp;
};

struct SbmHandle {
    MultiMatcher mm;
    std::map<std::string, std::unique_ptr<SbmClass>> classes;
    std::map<std::string, std::vector<std::pair<double, double>>> grasp;
    std::deque<Slot> slots;
    std::string trY, trI, trS, trB;
    std::vector<uint8_t> trImg;
    sbm_image_t trImgView{};
    std::string estNote;
    std::vector<uint8_t> estImg;
    sbm_image_t estImgView{};
    std::string lastError;
    void fail(const std::string& e) { lastError = e; }
};

thread_local std::string g_sbmLastError;

MatcherParams mapTrainParams(const sbm_train_params_t& p) {
    MatcherParams P;
    // 上游的 pyramid_levels (每层位移容差 T) 与 angle_step / scale_step (离散模板变体的间隔)
    // 描述的是 line2Dup 的离散采样, 与本内核"金字塔由粗到细连续搜索"没有对应关系, 实测两项
    // 直接映射都有害 (数据: data/model.bmp, 直径 552px):
    //   - 个数 -> 层数: 习惯值 [4,8] 把层数压到 2, 大零件的穷举扫描落在半分辨率层, 约 2.5s/次;
    //   - 步长 -> 第 0 层步长: 习惯值 (15° / 0.05~0.1) 比内核按模型半径推导的步长粗 1~2 个数量级,
    //     目标位姿稍偏离网格就丢匹配, 或尺度偏差数个百分点。
    // 因此这三项一律交给内核自动参数 (层数 / 步长按模型尺寸推导); 记录与回显仍用调用方的原值。
    P.numLevels = 0;
    P.angleStart = p.angle_start;
    P.angleExtent = p.angle_extent > 0 ? p.angle_extent : 0;   // <=0: 单角度
    P.angleStepDeg = 0.0;
    double s0 = std::min(p.scale_start, p.scale_end);
    double s1 = std::max(p.scale_start, p.scale_end);
    P.useScale = (s1 - s0) > 1e-9;
    if (P.useScale) {
        P.scaleMin = s0;
        P.scaleMax = s1;              // scaleStep 保持 0 = 自动
    }
    P.minContrast = p.strong_thresh > 0 ? p.strong_thresh / kThrScale : 0.0;
    P.searchMinContrast = p.weak_thresh > 0 ? p.weak_thresh / kThrScale : 0.0;
    P.maxPointsL0 = p.feature_num > 0 ? p.feature_num : 2200;
    P.robustCheck = true;
    P.precise = true;
    return P;
}

void fillSbmTrainParams(const SbmClass& c, sbm_train_params_t* p) {
    if (!p) return;
    std::memset(p, 0, sizeof(*p));
    p->feature_num = (int)std::lround(c.featureNum);
    p->pyramid_level_count = std::min<int>((int)c.levels.size(), SBM_MAX_PYRAMID_LEVELS);
    for (int i = 0; i < p->pyramid_level_count; ++i) p->pyramid_levels[i] = c.levels[i];
    p->weak_thresh = c.weak;
    p->strong_thresh = c.strong;
    p->angle_start = c.angleStart;
    p->angle_extent = c.angleExtent;
    p->angle_step = c.angleStep;
    p->scale_start = c.scaleStart;
    p->scale_end = c.scaleEnd;
    p->scale_step = c.scaleStep;
}

// 训练核心: 灰度图 + ROI + 整图掩膜 -> 登记 MultiMatcher
SbmClass* trainCore(SbmHandle* h, const Image8& gray, const Rect& roi, const Image8& fullMask,
                    const sbm_train_params_t* p, const char* classId) {
    MatcherParams P = mapTrainParams(*p);
    std::string err;
    int tplId = h->mm.addTemplate(gray, &roi, &fullMask, P, classId, &err);
    if (tplId < 0) { h->fail("train failed: " + err); return nullptr; }
    auto c = std::make_unique<SbmClass>();
    c->classId = classId;
    c->tplId = tplId;
    c->roiW = roi.w;
    c->roiH = roi.h;
    c->featureNum = (p->feature_num > 0) ? p->feature_num : 100;
    c->levels.assign(p->pyramid_levels, p->pyramid_levels + std::min(p->pyramid_level_count, SBM_MAX_PYRAMID_LEVELS));
    c->weak = p->weak_thresh;
    c->strong = p->strong_thresh;
    c->angleStart = p->angle_start;
    c->angleExtent = p->angle_extent;
    c->angleStep = p->angle_step;
    c->scaleStart = p->scale_start;
    c->scaleEnd = p->scale_end;
    c->scaleStep = p->scale_step;
    SbmClass* out = c.get();
    h->classes[c->classId] = std::move(c);
    return out;
}

// BGR 预览图: ROI 裁剪 + 特征点红点 (train/estimate 的 features_image)
void buildFeaturePreview(const sbm_image_t* src, const Rect& roi,
                         const std::vector<std::pair<float, float>>& pts,
                         std::vector<uint8_t>& outBgr, sbm_image_t& view) {
    const int w = roi.w, h = roi.h;
    const int ch = (src->channels == 3) ? 3 : 1;
    const int step = src->step > 0 ? src->step : src->width * ch;
    outBgr.assign((size_t)w * h * 3, 0);
    for (int y = 0; y < h; ++y) {
        const unsigned char* row = src->data + (size_t)(roi.y + y) * step;
        for (int x = 0; x < w; ++x) {
            uint8_t* d = &outBgr[((size_t)y * w + x) * 3];
            if (ch == 3) { d[0] = row[(roi.x + x) * 3 + 0]; d[1] = row[(roi.x + x) * 3 + 1]; d[2] = row[(roi.x + x) * 3 + 2]; }
            else { d[0] = d[1] = d[2] = row[roi.x + x]; }
        }
    }
    for (const auto& pt : pts) {
        int cx = (int)std::lround(pt.first), cy = (int)std::lround(pt.second);
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                int x = cx + dx, y = cy + dy;
                if (x < 0 || y < 0 || x >= w || y >= h) continue;
                bool ring = (std::abs(dx) + std::abs(dy)) == 2;
                uint8_t* d = &outBgr[((size_t)y * w + x) * 3];
                if (ring) { d[0] = 0; d[1] = 0; d[2] = 0; }
                else { d[0] = 30; d[1] = 30; d[2] = 230; }
            }
    }
    view.data = outBgr.data();
    view.width = w;
    view.height = h;
    view.channels = 3;
    view.step = w * 3;
}

// 探测/重训共用的临时参数
sbm_train_params_t estimateTrainParams(int featureNum, int levelCount, double strong, double weak) {
    sbm_train_params_t P;
    sbm_train_params_init(&P);
    P.feature_num = featureNum;
    P.pyramid_level_count = levelCount;
    for (int i = 0; i < levelCount; ++i) P.pyramid_levels[i] = 4 + 4 * i;
    P.strong_thresh = strong;
    P.weak_thresh = weak;
    P.angle_extent = 0;            // 探测不评估旋转
    P.scale_start = P.scale_end = 1.0;
    return P;
}

}  // namespace

// ============================================================================
// C ABI 实现
// ============================================================================

extern "C" {

SBM_API void* sbm_create(void) {
    try {
        return (void*)(new SbmHandle());
    } catch (...) { return nullptr; }
}

SBM_API void sbm_destroy(void* handle) {
    delete (SbmHandle*)handle;
    // 回收本调用线程的并行 worker, 避免句柄销毁后 DLL 线程继续存活
    // (CLR testhost 关闭时会等待这些线程)。空闲兜底见 ParallelPool::kIdleMs。
    ParallelPool::instance().shutdown();
}

SBM_API void sbm_clear(void* handle) {
    SbmHandle* h = (SbmHandle*)handle;
    if (!h) return;
    h->mm.clear();
    h->classes.clear();
    h->grasp.clear();
    h->slots.clear();
    h->lastError.clear();
}

SBM_API void sbm_train_params_init(sbm_train_params_t* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->feature_num = 100;
    params->pyramid_level_count = 2;
    params->pyramid_levels[0] = 4;
    params->pyramid_levels[1] = 8;
    params->weak_thresh = 30.0;
    params->strong_thresh = 60.0;
    params->angle_start = 0.0;
    params->angle_extent = 0.0;
    params->angle_step = 15.0;
    params->scale_start = 1.0;
    params->scale_end = 1.0;
    params->scale_step = 0.5;
}

SBM_API int sbm_train(void* handle, const sbm_image_t* image, const int roi[4],
                      const char* class_id, const sbm_train_params_t* params,
                      const char* save_dir, const sbm_exclusion_zone_t* zones,
                      int zone_count, const sbm_image_t* positive_mask,
                      const sbm_image_t* negative_mask, sbm_train_result_t* out) {
    SbmHandle* h = (SbmHandle*)handle;
    g_sbmLastError.clear();
    if (!h || !out || !roi || !class_id || !params || !image) {
        g_sbmLastError = "null argument";
        return -1;
    }
    try {
        Image8 gray;
        if (!grayFrom(image, gray)) { h->fail("bad image"); return -1; }
        Rect r(roi[0], roi[1], roi[2], roi[3]);
        if (r.w <= 0 || r.h <= 0 || r.x < 0 || r.y < 0 ||
            r.x + r.w > gray.w || r.y + r.h > gray.h) {
            h->fail("roi out of image");
            return -1;
        }
        Image8 roiMask = composeTplMask(r, positive_mask, negative_mask, zones, zone_count);
        Image8 fullMask(gray.w, gray.h, 0);
        for (int y = 0; y < r.h; ++y)
            std::memcpy(&fullMask.data[(size_t)(r.y + y) * gray.w + r.x],
                        &roiMask.data[(size_t)y * r.w], (size_t)r.w);

        // 同名类别: 先移除旧模板 (重训替换语义, 与上游一致)
        auto it = h->classes.find(class_id);
        if (it != h->classes.end()) {
            h->mm.removeTemplate(it->second->tplId);
            h->classes.erase(it);
        }

        SbmClass* c = trainCore(h, gray, r, fullMask, params, class_id);
        if (!c) return -1;

        // ---- 落盘 ----
        std::string saveDir = save_dir ? save_dir : ".";
        std::error_code ec;
        fs::create_directories(fs::u8path(saveDir), ec);
        if (!fs::exists(fs::u8path(saveDir))) { h->fail("cannot access save_dir: " + saveDir); return -1; }
        std::string base = class_id;
        c->saveDir = saveDir;
        c->baseName = base;
        c->yamlPath = saveDir + "/" + base + ".yaml";
        c->infoPath = saveDir + "/" + base + ".info.json";
        c->imgPath = saveDir + "/" + base + ".jpg";
        c->maskPath = saveDir + "/" + base + ".mask.png";

        int nz = 0;
        for (uint8_t v : roiMask.data) nz += (v != 0);
        bool needMask = nz < r.w * r.h;

        // 模板 ROI 图 (从原始输入裁剪; BGR 输入转灰度)
        Image8 tplCrop(r.w, r.h);
        {
            const int ch = (image->channels == 3) ? 3 : 1;
            const int step = image->step > 0 ? image->step : image->width * ch;
            for (int y = 0; y < r.h; ++y) {
                const unsigned char* row = image->data + (size_t)(r.y + y) * step;
                for (int x = 0; x < r.w; ++x) {
                    if (ch == 3) {
                        float b = row[(r.x + x) * 3 + 0], g = row[(r.x + x) * 3 + 1], rr = row[(r.x + x) * 3 + 2];
                        tplCrop.data[(size_t)y * r.w + x] =
                            (uint8_t)std::lround((rr * 299 + g * 587 + b * 114) / 1000.0);
                    } else tplCrop.data[(size_t)y * r.w + x] = row[r.x + x];
                }
            }
        }
        if (!savePngGray(c->imgPath, tplCrop)) { h->fail("cannot write template image"); return -1; }
        if (needMask && !savePngGray(c->maskPath, roiMask)) { h->fail("cannot write template mask"); return -1; }

        {
            std::ofstream yf(fs::u8path(c->yamlPath), std::ios::binary);
            if (!yf) { h->fail("cannot write yaml"); return -1; }
            writeYamlTemplate(yf, class_id, base + ".jpg", image->width, image->height, r, *params);
        }
        {
            const ShapeMatcher* s = h->mm.get(c->tplId);
            std::vector<std::pair<float, float>> pts = s->levelPoints(0);
            std::ostringstream js;
            js << "{\n    \"class_id\": \"" << jsonEscape(class_id) << "\",\n";
            js << "    \"training_params\": {\n";
            js << "        \"feature_num\": " << params->feature_num << ",\n";
            js << "        \"pyramid_levels\": [";
            for (int i = 0; i < params->pyramid_level_count; ++i) { if (i) js << ", "; js << params->pyramid_levels[i]; }
            js << "],\n";
            js << "        \"weak_thresh\": " << params->weak_thresh << ",\n";
            js << "        \"strong_thresh\": " << params->strong_thresh << "\n";
            js << "    },\n";
            js << "    \"sm_angle_range\": [" << params->angle_start << ", " << params->angle_extent << "],\n";
            js << "    \"sm_scale_range\": [" << std::min(params->scale_start, params->scale_end) << ", "
               << std::max(params->scale_start, params->scale_end) << "],\n";
            // 步长必须随模板落盘: 加载 = 按落盘参数重训。丢了步长, 重载后的模型会换成
            // 另一套角度/缩放搜索网格 (曾退回 15°/0.5), 与训练时的模板不再等价。
            js << "    \"sm_angle_step\": " << params->angle_step << ",\n";
            js << "    \"sm_scale_step\": " << params->scale_step << ",\n";
            js << "    \"templates\": {\n        \"0\": {\n            \"angle\": 0.0,\n            \"scale\": 1.0\n        }\n    },\n";
            js << "    \"base_template_features\": [";
            for (size_t i = 0; i < pts.size(); ++i) {
                if (i) js << ", ";
                js << "[" << pts[i].first << ", " << pts[i].second << "]";
            }
            js << "],\n";
            js << "    \"original_w\": " << r.w << ",\n    \"original_h\": " << r.h << ",\n";
            js << "    \"padding\": 0,\n    \"engine\": \"shape_match_cpp\"\n}\n";   // 历史字段值, 保持旧模板可导入
            std::ofstream jf(fs::u8path(c->infoPath), std::ios::binary);
            if (!jf) { h->fail("cannot write info.json"); return -1; }
            std::string jsStr = js.str();
            jf.write(jsStr.data(), (std::streamsize)jsStr.size());
        }

        // ---- 训练结果 (内部缓冲, 下次调用前有效) ----
        const ShapeMatcher* s = h->mm.get(c->tplId);
        buildFeaturePreview(image, r, s->levelPoints(0), h->trImg, h->trImgView);
        h->trY = c->yamlPath;
        h->trI = c->infoPath;
        h->trS = saveDir;
        h->trB = base;
        std::memset(out, 0, sizeof(*out));
        out->yaml_path = h->trY.c_str();
        out->info_path = h->trI.c_str();
        out->preview_path = nullptr;
        out->save_dir = h->trS.c_str();
        out->base_name = h->trB.c_str();
        out->template_count = 1;
        out->features_image = h->trImgView;
        h->lastError.clear();
        return 0;
    } catch (const std::exception& e) { h->fail(e.what()); return -1; }
    catch (...) { h->fail("unknown error"); return -1; }
}

SBM_API const char* sbm_add_template_class(void* handle, const char* path,
                                           const sbm_train_params_t* override_params,
                                           sbm_train_params_t* out_final_params) {
    SbmHandle* h = (SbmHandle*)handle;
    g_sbmLastError.clear();
    if (!h || !path) { g_sbmLastError = "null argument"; return nullptr; }
    try {
        std::string p = path;
        size_t dotPos = p.find_last_of('.');
        std::string suffix = (dotPos == std::string::npos) ? std::string() : toLower(p.substr(dotPos));
        size_t slash = p.find_last_of("/\\");
        std::string name = (slash == std::string::npos) ? p : p.substr(slash + 1);
        std::string dir = (slash == std::string::npos) ? std::string(".") : p.substr(0, slash);
        std::string yamlPath, infoPath;
        if (suffix == ".json") {
            std::string infoTag = ".info.json";
            std::string base;
            if (name.size() >= infoTag.size() && name.compare(name.size() - infoTag.size(), infoTag.size(), infoTag) == 0)
                base = name.substr(0, name.size() - infoTag.size());
            else {
                size_t dot = name.find_last_of('.');
                base = (dot == std::string::npos) ? name : name.substr(0, dot);
            }
            yamlPath = dir + "/" + base + ".yaml";
            infoPath = dir + "/" + base + ".info.json";
        } else {
            yamlPath = p;
            size_t dot = name.find_last_of('.');
            std::string base = (dot == std::string::npos) ? name : name.substr(0, dot);
            infoPath = dir + "/" + base + ".info.json";
        }
        if (!fs::exists(fs::u8path(yamlPath)) || !fs::exists(fs::u8path(infoPath))) {
            h->fail("模板文件或信息文件未找到: " + yamlPath + " / " + infoPath);
            return nullptr;
        }

        // 读 info.json
        std::ifstream jf(fs::u8path(infoPath), std::ios::binary);
        std::stringstream buf;
        buf << jf.rdbuf();
        Jv root;
        if (!jsonParse(buf.str(), root) || !root.isObj()) { h->fail("info.json parse failed"); return nullptr; }
        const Jv* tp = root.find("training_params");
        std::string classId = root.find("class_id") ? root.find("class_id")->s : "";
        if (classId.empty()) {   // 与上游一致: class_id = yaml 文件名 stem
            size_t dot = name.find_last_of('.');
            classId = (dot == std::string::npos) ? name : name.substr(0, dot);
        }

        // 读 yaml: 校验 class_id 一致性 (内容不跨库互换)
        std::string ytxt;
        {
            std::ifstream yf(fs::u8path(yamlPath), std::ios::binary);
            std::stringstream yb;
            yb << yf.rdbuf();
            ytxt = yb.str();
            size_t cid = ytxt.find("class_id:");
            if (cid != std::string::npos) {
                size_t q1 = ytxt.find('"', cid), q2 = q1 == std::string::npos ? std::string::npos : ytxt.find('"', q1 + 1);
                if (q1 != std::string::npos && q2 != std::string::npos && ytxt.substr(q1 + 1, q2 - q1 - 1) != classId) {
                    h->fail("yaml/info.json class_id 不一致");
                    return nullptr;
                }
            }
        }

        // 组装参数 (info.json -> override)
        double featureNum = 100;
        std::vector<int> levels{4, 8};
        double weak = 30, strong = 60;
        double angStart = 0, angExtent = 0;
        double sclMin = 1, sclMax = 1;
        // 步长: -1 = 尚未知。新版 info.json 自带 sm_angle_step / sm_scale_step; 旧版文件只在
        // yaml 的 training_params 里有记录 (下方回退去读); 两处都没有则按自动步长。
        double angStep = -1, sclStep = -1;
        if (const Jv* lv = root.find("sm_angle_range"); lv && lv->isArr() && lv->arr.size() >= 2) {
            angStart = lv->arr[0].asNum(); angExtent = lv->arr[1].asNum();
        }
        if (const Jv* lv = root.find("sm_scale_range"); lv && lv->isArr() && lv->arr.size() >= 2) {
            sclMin = lv->arr[0].asNum(); sclMax = lv->arr[1].asNum();
        }
        if (const Jv* v = root.find("sm_angle_step"); v && v->isNum()) angStep = v->num;
        if (const Jv* v = root.find("sm_scale_step"); v && v->isNum()) sclStep = v->num;
        {
            double num = 0;
            if (angStep < 0 && yamlNumber(ytxt, "angle_step", num)) angStep = num;
            if (sclStep < 0 && yamlNumber(ytxt, "scale_step", num)) sclStep = num;
        }
        if (angStep < 0) angStep = 0;   // 无记录 -> 自动步长
        if (sclStep < 0) sclStep = 0;
        if (tp && tp->isObj()) {
            if (const Jv* v = tp->find("feature_num"); v && v->isNum()) featureNum = v->num;
            if (const Jv* v = tp->find("pyramid_levels"); v && v->isArr()) {
                levels.clear();
                for (const Jv& e : v->arr) levels.push_back(e.asInt());
            }
            if (const Jv* v = tp->find("weak_thresh"); v && v->isNum()) weak = v->num;
            if (const Jv* v = tp->find("strong_thresh"); v && v->isNum()) strong = v->num;
        }
        if (override_params) {
            featureNum = override_params->feature_num > 0 ? override_params->feature_num : featureNum;
            if (override_params->pyramid_level_count > 0) {
                levels.assign(override_params->pyramid_levels,
                              override_params->pyramid_levels + std::min(override_params->pyramid_level_count, SBM_MAX_PYRAMID_LEVELS));
            }
            if (override_params->weak_thresh > 0) weak = override_params->weak_thresh;
            if (override_params->strong_thresh > 0) strong = override_params->strong_thresh;
        }

        // 读模板图 (<base>.jpg, PNG 内容; stb 按魔数识别) 与可选掩膜
        std::string imgPath = dir + "/" + classId + ".jpg";
        std::string maskPath = dir + "/" + classId + ".mask.png";
        Image8 gray;
        if (!loadImage8(imgPath, gray)) { h->fail("cannot load template image: " + imgPath); return nullptr; }

        Rect roi(0, 0, gray.w, gray.h);
        sbm_train_params_t P;
        std::memset(&P, 0, sizeof(P));
        P.feature_num = (int)std::lround(featureNum);
        P.pyramid_level_count = std::min<int>((int)levels.size(), SBM_MAX_PYRAMID_LEVELS);
        for (int i = 0; i < P.pyramid_level_count; ++i) P.pyramid_levels[i] = levels[i];
        P.weak_thresh = weak;
        P.strong_thresh = strong;
        P.angle_start = angStart;
        P.angle_extent = angExtent;
        P.angle_step = angStep;     // 与训练时一致 (见上方步长来源说明)
        P.scale_start = sclMin;
        P.scale_end = sclMax;
        P.scale_step = sclStep;

        // 掩膜恢复 (落盘过掩膜才有; 无则整图参与)
        Image8 fullMask(gray.w, gray.h, 255);
        {
            Image8 m;
            if (loadImage8(maskPath, m) && m.w == gray.w && m.h == gray.h) fullMask = m;
        }

        auto it = h->classes.find(classId);
        if (it != h->classes.end()) {
            h->mm.removeTemplate(it->second->tplId);
            h->classes.erase(it);
        }
        SbmClass* c = trainCore(h, gray, roi, fullMask, &P, classId.c_str());
        if (!c) return nullptr;
        c->saveDir = dir;
        c->baseName = classId;
        c->yamlPath = yamlPath;
        c->infoPath = infoPath;
        c->imgPath = imgPath;
        c->maskPath = maskPath;

        if (out_final_params) fillSbmTrainParams(*c, out_final_params);
        h->lastError.clear();
        return c->classId.c_str();
    } catch (const std::exception& e) { h->fail(e.what()); return nullptr; }
    catch (...) { h->fail("unknown error"); return nullptr; }
}

SBM_API int sbm_loaded_class_count(void* handle) {
    SbmHandle* h = (SbmHandle*)handle;
    return h ? (int)h->classes.size() : -1;
}

SBM_API const char* sbm_loaded_class_id(void* handle, int index) {
    SbmHandle* h = (SbmHandle*)handle;
    if (!h || index < 0 || index >= (int)h->classes.size()) return nullptr;
    auto it = h->classes.begin();
    std::advance(it, index);
    return it->second->classId.c_str();
}

SBM_API int sbm_base_features(void* handle, const char* class_id, double* out_xy, int max_points) {
    SbmHandle* h = (SbmHandle*)handle;
    g_sbmLastError.clear();
    if (!h || !class_id) { g_sbmLastError = "null argument"; return -1; }
    auto it = h->classes.find(class_id);
    if (it == h->classes.end()) { h->fail("class not loaded"); return -1; }
    const ShapeMatcher* s = h->mm.get(it->second->tplId);
    if (!s) return -1;
    std::vector<std::pair<float, float>> pts = s->levelPoints(0);
    int n = (int)pts.size();
    if (out_xy) {
        int w = std::min(n, max_points);
        for (int i = 0; i < w; ++i) {
            out_xy[i * 2 + 0] = pts[i].first;
            out_xy[i * 2 + 1] = pts[i].second;
        }
    }
    return n;
}

SBM_API void sbm_threshold_search_params_init(sbm_threshold_search_params_t* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->feature_num = 100;
    params->pyramid_level_count = 2;
    params->pyramid_levels[0] = 4;
    params->pyramid_levels[1] = 8;
    params->scale_end = 1.0;
    params->weak_ratio = 0.5;
    params->strong_min = 4.0;
    params->strong_max = 255.0;
    params->run_self_check = 1;
}

SBM_API int sbm_estimate_thresholds(void* handle, const sbm_image_t* image, const int roi[4],
                                    const sbm_threshold_search_params_t* params,
                                    const sbm_exclusion_zone_t* zones, int zone_count,
                                    const sbm_image_t* positive_mask,
                                    const sbm_image_t* negative_mask,
                                    sbm_threshold_estimate_t* out) {
    SbmHandle* h = (SbmHandle*)handle;
    g_sbmLastError.clear();
    if (!h || !out || !image || !roi) { g_sbmLastError = "null argument"; return -1; }
    try {
        std::memset(out, 0, sizeof(*out));
        out->self_score = -1;
        out->robust_score = -1;

        Image8 gray;
        if (!grayFrom(image, gray)) { h->fail("bad image"); return -1; }
        Rect r(roi[0], roi[1], roi[2], roi[3]);
        if (r.w <= 0 || r.h <= 0 || r.x < 0 || r.y < 0 || r.x + r.w > gray.w || r.y + r.h > gray.h) {
            h->fail("roi out of image");
            return -1;
        }
        Image8 roiMask = composeTplMask(r, positive_mask, negative_mask, zones, zone_count);
        int maskPix = 0;
        for (uint8_t v : roiMask.data) maskPix += (v != 0);

        sbm_threshold_search_params_t SP;
        if (params) SP = *params; else sbm_threshold_search_params_init(&SP);
        int featureNum = SP.feature_num > 0 ? SP.feature_num : 100;
        int levelCount = SP.pyramid_level_count > 0 ? std::min(8, SP.pyramid_level_count) : 2;
        double weakRatio = SP.weak_ratio > 0 ? SP.weak_ratio : 0.5;
        double sMin = SP.strong_min > 0 ? SP.strong_min : 4.0;
        double sMax = SP.strong_max > 0 ? SP.strong_max : 255.0;
        if (weakRatio >= 1.0) weakRatio = 0.95;

        // ---- ROI 梯度统计 (本库 Sobel/4 尺度, 输出 x4 = 上游尺度) ----
        Image32f crop(r.w, r.h), sm, gx, gy;
        for (int y = 0; y < r.h; ++y)
            for (int x = 0; x < r.w; ++x) crop.at(x, y) = gray.at(r.x + x, r.y + y);
        gaussBlur(crop, sm, 1.0f);
        sobel3x3(sm, gx, gy);
        std::vector<float> mags;
        mags.reserve((size_t)r.w * r.h);
        for (int y = 1; y < r.h - 1; ++y)
            for (int x = 1; x < r.w - 1; ++x) {
                if (!roiMask.at(x, y)) continue;
                float m = std::sqrt(gx.at(x, y) * gx.at(x, y) + gy.at(x, y) * gy.at(x, y));
                mags.push_back(m);
            }
        std::sort(mags.begin(), mags.end());
        auto quantile = [&](double q) -> float {
            if (mags.empty()) return 0;
            size_t i = (size_t)std::min((size_t)mags.size() - 1, (size_t)std::lround(q * (mags.size() - 1)));
            return mags[i];
        };
        double medianSbm = quantile(0.5) * kThrScale;
        double p95Sbm = quantile(0.95) * kThrScale;

        // ---- 候选强阈值 (P40..P90 分位, 上游尺度) ----
        std::vector<double> cands;
        const double qs[] = {0.40, 0.50, 0.60, 0.70, 0.80, 0.90};
        for (double q : qs) {
            double c = quantile(q) * kThrScale;
            c = std::min(sMax, std::max(sMin, c));
            cands.push_back(std::lround(c));
        }
        if ((int)mags.size() < 50) cands.push_back(std::min(sMax, std::max(sMin, 30.0)));
        std::sort(cands.begin(), cands.end());
        cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
        if (cands.empty()) cands.push_back(std::min(sMax, std::max(sMin, 30.0)));

        Image8 fullMask(gray.w, gray.h, 0);
        for (int y = 0; y < r.h; ++y)
            std::memcpy(&fullMask.data[(size_t)(r.y + y) * gray.w + r.x],
                        &roiMask.data[(size_t)y * r.w], (size_t)r.w);

        // ---- 逐候选建模 + 退化自匹配鲁棒分 ----
        struct CandRes { double strong, robust; int features; };
        std::vector<CandRes> results;
        for (double c : cands) {
            sbm_train_params_t P = estimateTrainParams(featureNum, levelCount, c, weakRatio * c);
            int tplId = h->mm.addTemplate(gray, &r, &fullMask, mapTrainParams(P), "$estimate$", nullptr);
            if (tplId < 0) { results.push_back({c, -1, 0}); continue; }
            const ShapeMatcher* s = h->mm.get(tplId);
            double robust = s->autoReport().robustScore;
            robust = robust < 0 ? 0 : robust * 100.0;
            int feats = s->autoReport().pointsL0;
            results.push_back({c, robust, feats});
            h->mm.removeTemplate(tplId);   // 探测模板不留在句柄里
        }
        if (results.empty()) {
            h->fail("no valid candidate threshold");
            out->ok = 0;
            out->mask_pixels = maskPix;
            out->requested_features = featureNum;
            out->median_gradient = medianSbm;
            out->p95_gradient = p95Sbm;
            h->estNote = "ROI 内有效梯度不足, 无法探测阈值";
            out->note = h->estNote.c_str();
            return 0;
        }

        // 选择: robust >= max(40, best-10) 里取强阈值最大; 全不行取最稳 (与上游同规则)
        double best = -1;
        for (const auto& cr : results) best = std::max(best, cr.robust);
        const double kFloor = 40.0, kMargin = 10.0;
        const CandRes* chosen = nullptr;
        for (const auto& cr : results) {
            if (cr.robust < 0) continue;
            if (cr.robust >= std::max(kFloor, best - kMargin)) {
                if (!chosen || cr.strong > chosen->strong) chosen = &cr;
            }
        }
        bool degraded = false;
        if (!chosen) {
            for (const auto& cr : results)
                if (!chosen || cr.robust > chosen->robust) chosen = &cr;
            degraded = true;
        }

        double strongOut = chosen->strong;
        double weakOut = std::max(1.0, std::min(strongOut * weakRatio, strongOut - 1.0));

        // ---- 原图自匹配 ----
        double selfScore = -1;
        if (SP.run_self_check) {
            sbm_train_params_t P = estimateTrainParams(featureNum, levelCount, strongOut, weakOut);
            int tplId = h->mm.addTemplate(gray, &r, &fullMask, mapTrainParams(P), "$estimate$", nullptr);
            if (tplId >= 0) {
                // 单位姿 (0°, 不缩放) 自匹配: 位姿范围取自 P (estimateTrainParams 已设
                // angle_extent=0 / scale_start=scale_end), 匹配期只放宽分数阈值
                MatcherParams fp;
                fp.minScore = 0.0001;
                fp.maxMatches = 1;
                const ShapeMatcher* s = h->mm.get(tplId);
                std::vector<MatchResult> rs = s->find(gray, &fp, nullptr);
                if (!rs.empty()) selfScore = rs[0].score * 100.0;
                h->mm.removeTemplate(tplId);
            }
        }

        // ---- 特征点预览 (最优阈值重训一次) ----
        out->features = chosen->features;
        {
            sbm_train_params_t P = estimateTrainParams(featureNum, levelCount, strongOut, weakOut);
            int tplId = h->mm.addTemplate(gray, &r, &fullMask, mapTrainParams(P), "$estimate$", nullptr);
            if (tplId >= 0) {
                const ShapeMatcher* s = h->mm.get(tplId);
                buildFeaturePreview(image, r, s->levelPoints(0), h->estImg, h->estImgView);
                out->features = s->autoReport().pointsL0;
                h->mm.removeTemplate(tplId);
            }
        }

        out->weak_thresh = weakOut;
        out->strong_thresh = strongOut;
        out->ok = (out->features > 0) ? 1 : 0;
        out->mask_pixels = maskPix;
        out->requested_features = featureNum;
        out->candidates = out->features;
        out->median_gradient = medianSbm;
        out->p95_gradient = p95Sbm;
        out->robust_score = chosen->robust;
        out->self_score = selfScore;
        {
            std::ostringstream ns;
            ns << "已按退化自匹配鲁棒性选择: 强阈值 " << strongOut << " / 弱阈值 " << weakOut
               << ", 特征点 " << out->features << " 个, 退化鲁棒分 " << chosen->robust;
            if (degraded) ns << "; 警告: 无候选达到鲁棒下限 40, 已取最稳的一组 (模板可能对离焦/暗光敏感)";
            h->estNote = ns.str();
            out->note = h->estNote.c_str();
        }
        out->features_image = h->estImgView;
        h->lastError.clear();
        return 0;
    } catch (const std::exception& e) { h->fail(e.what()); return -1; }
    catch (...) { h->fail("unknown error"); return -1; }
}

SBM_API int sbm_set_grasp_points(void* handle, const char* class_id, const double* xy, int count) {
    SbmHandle* h = (SbmHandle*)handle;
    g_sbmLastError.clear();
    if (!h || !class_id) { g_sbmLastError = "null argument"; return -1; }
    if (count <= 0 || !xy) { h->grasp.erase(class_id); return 0; }
    std::vector<std::pair<double, double>> pts;
    pts.reserve((size_t)count);
    for (int i = 0; i < count; ++i) pts.push_back({xy[i * 2 + 0], xy[i * 2 + 1]});
    h->grasp[class_id] = std::move(pts);
    return 0;
}

SBM_API int sbm_match(void* handle, const sbm_image_t* image, double score_threshold,
                      const char* const* class_ids, int class_id_count,
                      int use_nms, double nms_threshold, int max_matches,
                      double min_fitness, int use_refine, double max_overlap,
                      const sbm_image_t* masks, int fill_overlap) {
    SbmHandle* h = (SbmHandle*)handle;
    g_sbmLastError.clear();
    if (!h || !image) { g_sbmLastError = "null argument"; return -1; }
    try {
        h->slots.clear();
        Image8 gray;
        if (!grayFrom(image, gray)) { h->fail("bad image"); return -1; }

        // 参与的类别 (未加载的跳过)
        std::vector<int> tplIds;
        if (class_ids && class_id_count > 0) {
            for (int i = 0; i < class_id_count; ++i) {
                auto it = h->classes.find(class_ids[i] ? class_ids[i] : "");
                if (it != h->classes.end()) tplIds.push_back(it->second->tplId);
            }
        } else {
            for (const auto& kv : h->classes) tplIds.push_back(kv.second->tplId);
        }
        if (tplIds.empty()) return 0;

        // 搜索侧屏蔽: masks 非0=参与 -> dysm 非0=可搜索 (本库语义), 0=屏蔽
        Image8 dysm;
        if (masks && masks->data && masks->width > 0 && masks->height > 0) {
            const int ch = (masks->channels == 3) ? 3 : 1;
            const int step = masks->step > 0 ? masks->step : masks->width * ch;
            int w = std::min(masks->width, gray.w), hh = std::min(masks->height, gray.h);
            dysm = Image8(gray.w, gray.h, 255);
            for (int y = 0; y < hh; ++y) {
                const unsigned char* row = masks->data + (size_t)y * step;
                for (int x = 0; x < w; ++x)
                    dysm.data[(size_t)y * gray.w + x] = row[x * ch] ? 255 : 0;
            }
        }

        // 匹配参数: 大候选池 + 仅近重复预抑制 (精确 NMS 在本层复刻)
        MultiMatchParams MP;
        MP.minScore = score_threshold > 0 ? std::min(score_threshold / 100.0, 0.35) : 0.0001;
        int pool = max_matches > 0 ? std::min(1024, max_matches * 4 + 16) : 256;
        MP.maxMatches = pool;
        MP.maxOverlap = 0.35;          // 仅去掉 1~2px 网格近重复, 保留相邻真目标
        MP.verifyNCC = false;
        MP.useIcp = false;             // ICP 在 NMS/截断后逐结果精化 (与上游顺序一致)
        // 搜索侧最小对比度 (v3 起归匹配参数, ADR-0003): 沿用上游 weak_thresh 语义 ——
        // 手动值 (>0) 取参与类别中的最小者 (与旧"取最宽松组合"一致);
        // 全部自动 (weak<=0) 时传 0, 交内核按当前搜索图自动推导。
        {
            bool anyAuto = false;
            double weakMin = 0;
            for (int tid : tplIds) {
                auto cit = std::find_if(h->classes.begin(), h->classes.end(),
                                        [&](const auto& kv) { return kv.second->tplId == tid; });
                if (cit == h->classes.end() || cit->second->weak <= 0) { anyAuto = true; continue; }
                const double w = cit->second->weak / kThrScale;
                weakMin = (weakMin > 0) ? std::min(weakMin, w) : w;
            }
            const double fallback = anyAuto ? 1.5 : 1e9;   // 旧内核对自动类别固定回退 1.5
            MP.searchMinContrast = (weakMin > 0) ? std::min(weakMin, fallback) : 0.0;
        }

        std::string err;
        std::vector<ScoredMatch> raw = h->mm.match(gray, dysm.empty() ? nullptr : &dysm,
                                                   tplIds.data(), (int)tplIds.size(), &MP, &err);
        if (raw.empty()) return 0;

        // ---- 梯度场 (上游口径置信度用) ----
        Image32f f0 = toFloat(gray), smF, cgx, cgy;
        gaussBlur(f0, smF, 1.0f);
        sobel3x3(smF, cgx, cgy);

        // ---- 每结果的模型点缓存 + 置信度 (预 ICP 位姿) ----
        std::map<int, std::array<std::vector<float>, 4>> ptsCache;
        std::map<int, double> weakOfTpl;
        for (const ScoredMatch& sm : raw) {
            if (ptsCache.count(sm.tplId)) continue;
            const ShapeMatcher* s = h->mm.get(sm.tplId);
            auto cit = std::find_if(h->classes.begin(), h->classes.end(),
                                    [&](const auto& kv) { return kv.second->tplId == sm.tplId; });
            std::array<std::vector<float>, 4> pts;
            if (s && cit != h->classes.end()) {
                s->modelPoints0(pts[0], pts[1], pts[2], pts[3]);
                weakOfTpl[sm.tplId] = cit->second->weak > 0 ? cit->second->weak / kThrScale : 1.5;
            } else weakOfTpl[sm.tplId] = 1.5;
            ptsCache[sm.tplId] = std::move(pts);
        }
        std::vector<double> conf(raw.size(), 0.0);
        for (size_t i = 0; i < raw.size(); ++i) {
            Pose P;
            P.s = raw[i].m.scale;
            double a = raw[i].m.angleDeg * kPi / 180.0;
            P.ca = std::cos(a); P.sa = std::sin(a);
            P.ox = raw[i].m.ox; P.oy = raw[i].m.oy;
            P.rx = h->mm.get(raw[i].tplId)->rotationOriginX();
            P.ry = h->mm.get(raw[i].tplId)->rotationOriginY();
            const auto& pts = ptsCache[raw[i].tplId];
            conf[i] = 100.0 * sbmConfidence(cgx, cgy, P, pts[0].data(), pts[1].data(),
                                            pts[2].data(), pts[3].data(),
                                            (int)pts[0].size(), weakOfTpl[raw[i].tplId]);
        }
        // 上游口径阈值过滤 (similarity >= min_confidence), conf 与 raw 同步压缩
        if (score_threshold > 0) {
            std::vector<ScoredMatch> k2;
            std::vector<double> c2;
            for (size_t i = 0; i < raw.size(); ++i)
                if (conf[i] >= score_threshold) { k2.push_back(raw[i]); c2.push_back(conf[i]); }
            raw.swap(k2);
            conf.swap(c2);
        }
        if (raw.empty()) return 0;

        // ---- AABB (每个结果的旋转 ROI 包围盒) ----
        std::vector<Aabb> rects(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            const ShapeMatcher* s = h->mm.get(raw[i].tplId);
            Pose P;
            P.s = raw[i].m.scale;
            double a = raw[i].m.angleDeg * kPi / 180.0;
            P.ca = std::cos(a); P.sa = std::sin(a);
            P.ox = raw[i].m.ox; P.oy = raw[i].m.oy;
            P.rx = s->rotationOriginX(); P.ry = s->rotationOriginY();
            rects[i] = aabbOf(P, s->modelRoi().w, s->modelRoi().h);
        }
        // ---- overlap: 被(其他结果)盖住率 = max(交面积)/自身面积 ----
        std::vector<double> overlap(raw.size(), 0.0);
        if (fill_overlap) {
            for (size_t i = 0; i < raw.size(); ++i) {
                double self = (rects[i].x1 - rects[i].x0) * (rects[i].y1 - rects[i].y0);
                if (self <= 0) continue;
                double best = 0;
                for (size_t j = 0; j < raw.size(); ++j) {
                    if (i == j) continue;
                    double ix = std::min(rects[i].x1, rects[j].x1) - std::max(rects[i].x0, rects[j].x0);
                    double iy = std::min(rects[i].y1, rects[j].y1) - std::max(rects[i].y0, rects[j].y0);
                    if (ix > 0 && iy > 0) best = std::max(best, ix * iy / self);
                }
                overlap[i] = best;
            }
        }
        // max_overlap 过滤 (上游: overlap <= max_overlap 保留; >=1 不过滤)
        if (max_overlap < 1.0) {
            std::vector<ScoredMatch> k2;
            std::vector<Aabb> r2;
            std::vector<double> c2, o2;
            for (size_t i = 0; i < raw.size(); ++i)
                if (overlap[i] <= max_overlap) {
                    k2.push_back(raw[i]); r2.push_back(rects[i]);
                    c2.push_back(conf[i]); o2.push_back(overlap[i]);
                }
            raw.swap(k2);
            rects.swap(r2);
            conf.swap(c2);
            overlap.swap(o2);
        }

        // ---- NMS / 同目标去重 (与上游逐行一致) ----
        std::vector<int> order(raw.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (conf[a] != conf[b]) return conf[a] > conf[b];   // 上游按 similarity 排序
            return a < b;
        });
        std::vector<char> dead(raw.size(), 0);
        std::vector<int> keep;
        if (use_nms) {
            for (int i : order) {
                if (dead[i]) continue;
                keep.push_back(i);
                for (int j : order) {
                    if (j == i || dead[j]) continue;
                    // 分母=被比较者(候选 j)自身面积: 小框被大框盖住会被抑制
                    double ix = std::min(rects[i].x1, rects[j].x1) - std::max(rects[i].x0, rects[j].x0);
                    double iy = std::min(rects[i].y1, rects[j].y1) - std::max(rects[i].y0, rects[j].y0);
                    double inter = (ix > 0 && iy > 0) ? ix * iy : 0;
                    double selfJ = (rects[j].x1 - rects[j].x0) * (rects[j].y1 - rects[j].y0);
                    if (selfJ > 0 && inter / selfJ > nms_threshold) dead[j] = 1;
                }
            }
        } else {
            for (int i : order) {
                bool dup = false;
                for (int k : keep) {
                    if (raw[k].tplId != raw[i].tplId) continue;   // 上游按 class_id 区分
                    double ix = std::min(rects[k].x1, rects[i].x1) - std::max(rects[k].x0, rects[i].x0);
                    double iy = std::min(rects[k].y1, rects[i].y1) - std::max(rects[k].y0, rects[i].y0);
                    double inter = (ix > 0 && iy > 0) ? ix * iy : 0;
                    double selfI = (rects[i].x1 - rects[i].x0) * (rects[i].y1 - rects[i].y0);
                    if (selfI > 0 && inter / selfI > 0.9) { dup = true; break; }
                }
                if (!dup) keep.push_back(i);
            }
        }

        // ---- max_matches 截断 ----
        if (max_matches > 0 && (int)keep.size() > max_matches) keep.resize((size_t)max_matches);

        // ---- ICP 精修 (逐幸存者, 与上游顺序一致) ----
        if (use_refine) {
            MultiMatchParams IP;
            IP.useIcp = true;
            IP.searchMinContrast = MP.searchMinContrast;   // 复用同一搜索侧阈值 (ADR-0003)
            for (int idx : keep) h->mm.refineIcp(raw[idx].tplId, gray, raw[idx], &IP);
        }
        // ---- min_fitness 过滤 (仅 use_refine 时生效, 与上游一致) ----
        if (use_refine && min_fitness > 0) {
            std::vector<int> k2;
            for (int idx : keep)
                if (!(raw[idx].icpFitness >= 0 && raw[idx].icpFitness < min_fitness)) k2.push_back(idx);
            keep.swap(k2);
        }

        // ---- 构造结果槽 (指针在入队后填写, 保证指向稳定缓冲) ----
        for (int idx : keep) {
            const ScoredMatch& sm = raw[idx];
            const ShapeMatcher* s = h->mm.get(sm.tplId);
            auto cit = std::find_if(h->classes.begin(), h->classes.end(),
                                    [&](const auto& kv) { return kv.second->tplId == sm.tplId; });
            if (cit == h->classes.end()) continue;
            const SbmClass& cls = *cit->second;

            Pose P;
            P.s = sm.m.scale;
            double a = sm.m.angleDeg * kPi / 180.0;
            P.ca = std::cos(a); P.sa = std::sin(a);
            P.ox = sm.m.ox; P.oy = sm.m.oy;
            P.rx = s->rotationOriginX(); P.ry = s->rotationOriginY();

            h->slots.emplace_back();
            Slot& slot = h->slots.back();
            slot.classId = cls.classId;
            for (const auto& pt : s->levelPoints(0)) {
                slot.feats.push_back(P.px(pt.first, pt.second));
                slot.feats.push_back(P.py(pt.first, pt.second));
            }
            auto git = h->grasp.find(cls.classId);
            if (git != h->grasp.end() && !git->second.empty()) {
                for (const auto& gp : git->second) {
                    slot.grasp.push_back(P.px(gp.first, gp.second));
                    slot.grasp.push_back(P.py(gp.first, gp.second));
                }
            }
            if (slot.grasp.empty()) {
                slot.grasp.push_back(sm.m.x);
                slot.grasp.push_back(sm.m.y);
            }

            sbm_match_result_t& r = slot.r;
            std::memset(&r, 0, sizeof(r));
            r.class_id = slot.classId.c_str();
            r.template_id = 0;
            // score = 上游口径置信度 (在最终位姿上重算, ICP 精修后方向对齐更好)
            const auto& pts = ptsCache[sm.tplId];
            r.score = 100.0 * sbmConfidence(cgx, cgy, P, pts[0].data(), pts[1].data(),
                                            pts[2].data(), pts[3].data(),
                                            (int)pts[0].size(), weakOfTpl[sm.tplId]);
            r.x = P.px(0, 0);
            r.y = P.py(0, 0);
            r.icp_refined = use_refine ? 1 : 0;
            double cor[4][2] = {{0, 0}, {(double)cls.roiW, 0}, {(double)cls.roiW, (double)cls.roiH}, {0, (double)cls.roiH}};
            for (int k = 0; k < 4; ++k) {
                r.box[k * 2 + 0] = P.px(cor[k][0], cor[k][1]);
                r.box[k * 2 + 1] = P.py(cor[k][0], cor[k][1]);
            }
            r.feature_count = (int)(slot.feats.size() / 2);
            r.features = slot.feats.data();
            r.refined_x = sm.m.x;   // 精修中心 = ROI 中心位姿
            r.refined_y = sm.m.y;
            double ra = -sm.m.angleDeg;   // 上游口径: 正 = 屏幕逆时针
            while (ra < -180.0) ra += 360.0;
            while (ra >= 180.0) ra -= 360.0;
            r.refined_angle = ra;
            r.fitness = use_refine ? sm.icpFitness : -1.0;
            r.overlap = overlap.empty() ? 0.0 : overlap[idx];
            r.grasp_count = (int)(slot.grasp.size() / 2);
            r.grasp_points = slot.grasp.data();
            r.angle = 0.0;
            r.scale = 1.0;
            r.refined_scale = sm.m.scale;
        }
        h->lastError.clear();
        return (int)h->slots.size();
    } catch (const std::exception& e) { h->fail(e.what()); return -1; }
    catch (...) { h->fail("unknown error"); return -1; }
}

SBM_API int sbm_match_result(void* handle, int index, sbm_match_result_t* out) {
    SbmHandle* h = (SbmHandle*)handle;
    g_sbmLastError.clear();
    if (!h || !out) { g_sbmLastError = "null argument"; return -1; }
    if (index < 0 || index >= (int)h->slots.size()) { h->fail("index out of range"); return -1; }
    *out = h->slots[index].r;
    return 0;
}

SBM_API const char* sbm_last_error(void* handle) {
    SbmHandle* h = (SbmHandle*)handle;
    if (h && !h->lastError.empty()) return h->lastError.c_str();
    return g_sbmLastError.c_str();
}

}  // extern "C"
