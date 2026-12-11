// ============================================================================
// ImageIO.cpp - BMP 编解码实现 (手写, 零依赖) + 可选 stb 扩展
// ============================================================================
#include "sm/ImageIO.h"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#ifdef SM_HAVE_STB
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#include "stb_image.h"
#endif

namespace sm {

namespace {

uint16_t rd16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
uint32_t rd32(const uint8_t* p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }
void wr16(std::vector<uint8_t>& v, uint16_t x) { v.push_back((uint8_t)(x & 0xFF)); v.push_back((uint8_t)(x >> 8)); }
void wr32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back((uint8_t)(x & 0xFF)); v.push_back((uint8_t)((x >> 8) & 0xFF));
    v.push_back((uint8_t)((x >> 16) & 0xFF)); v.push_back((uint8_t)((x >> 24) & 0xFF));
}

// C ABI 约定路径为 UTF-8。MSVC 的窄 fopen 按 ANSI 解释字节, 中文路径会失败,
// 因此统一从 u8path 转宽路径打开; 非 Windows 保持原来的窄路径语义。
FILE* openUtf8(const std::string& path, const char* mode) {
#if defined(_WIN32) && defined(_MSC_VER)
    std::wstring wp = std::filesystem::u8path(path).wstring();
    std::wstring wm(mode, mode + std::strlen(mode));
    FILE* f = nullptr;
    return _wfopen_s(&f, wp.c_str(), wm.c_str()) == 0 ? f : nullptr;
#else
    return std::fopen(path.c_str(), mode);
#endif
}

bool readBMP(const std::string& path, Image8& out, std::string* err) {
    FILE* f = openUtf8(path, "rb");
    if (!f) { if (err) *err = "cannot open " + path; return false; }
    uint8_t hdr[54];
    if (std::fread(hdr, 1, 54, f) != 54) { std::fclose(f); if (err) *err = "bad BMP header"; return false; }
    if (hdr[0] != 'B' || hdr[1] != 'M') { std::fclose(f); if (err) *err = "not a BMP file"; return false; }
    uint32_t dataOffset = rd32(hdr + 10);
    uint32_t headerSize = rd32(hdr + 14);
    int32_t w = (int32_t)rd32(hdr + 18);
    int32_t hRaw = (int32_t)rd32(hdr + 22);
    uint16_t bpp = rd16(hdr + 28);
    uint32_t compression = rd32(hdr + 30);
    if (compression != 0) { std::fclose(f); if (err) *err = "compressed BMP unsupported"; return false; }
    bool topDown = hRaw < 0;
    int h = topDown ? -hRaw : hRaw;
    if (w <= 0 || h <= 0) { std::fclose(f); if (err) *err = "bad BMP size"; return false; }

    // 读取调色板 (8位)
    std::vector<uint8_t> palette;
    if (bpp == 8) {
        int nColors = rd32(hdr + 46);
        if (nColors == 0) nColors = 256;
        palette.resize((size_t)nColors * 4);
        if (std::fread(palette.data(), 1, palette.size(), f) != palette.size()) {
            std::fclose(f); if (err) *err = "bad palette"; return false;
        }
    } else if (bpp != 24 && bpp != 32) {
        std::fclose(f); if (err) *err = "unsupported BMP bpp (need 8/24/32)"; return false;
    }

    out = Image8(w, h);
    const int rowBytes = (int)(((size_t)bpp / 8 * w + 3) / 4 * 4);
    std::vector<uint8_t> row(rowBytes);
    for (int y = 0; y < h; ++y) {
        if (std::fread(row.data(), 1, rowBytes, f) != (size_t)rowBytes) {
            std::fclose(f); if (err) *err = "truncated BMP data"; return false;
        }
        int dy = topDown ? y : (h - 1 - y);
        uint8_t* dst = &out.data[(size_t)dy * w];
        if (bpp == 8) {
            for (int x = 0; x < w; ++x) {
                int idx = row[x] * 4;
                // 灰度调色板直接取亮度
                dst[x] = (uint8_t)((palette[idx] * 299 + palette[idx + 1] * 587 + palette[idx + 2] * 114) / 1000);
            }
        } else if (bpp == 24) {
            for (int x = 0; x < w; ++x)
                dst[x] = (uint8_t)((row[x * 3] * 299 + row[x * 3 + 1] * 587 + row[x * 3 + 2] * 114) / 1000);
        } else {
            for (int x = 0; x < w; ++x)
                dst[x] = (uint8_t)((row[x * 4] * 299 + row[x * 4 + 1] * 587 + row[x * 4 + 2] * 114) / 1000);
        }
    }
    std::fclose(f);
    (void)dataOffset; (void)headerSize;
    return true;
}

}  // namespace

bool loadImage8(const std::string& path, Image8& out, std::string* err) {
    auto endswith = [](const std::string& s, const char* suf) {
        size_t n = s.size(), m = std::strlen(suf);
        return n >= m && std::tolower(s[n - m]) == std::tolower(suf[0]) && s.substr(n - m) == suf;
    };
    if (endswith(path, ".bmp")) return readBMP(path, out, err);
#ifdef SM_HAVE_STB
    int w = 0, h = 0, ch = 0;
    FILE* sf = openUtf8(path, "rb");
    uint8_t* data = sf ? stbi_load_from_file(sf, &w, &h, &ch, 1) : nullptr;
    if (sf) std::fclose(sf);
    if (!data) { if (err) *err = "stb load failed: " + path; return false; }
    out = Image8(w, h);
    std::memcpy(out.data.data(), data, (size_t)w * h);
    stbi_image_free(data);
    return true;
#else
    if (err) *err = "only BMP input supported (build with third_party/stb_image.h for JPG/PNG)";
    return false;
#endif
}

bool saveBMP24(const std::string& path, const ImageRGB& img, std::string* err) {
    const int w = img.w, h = img.h;
    const int rowBytes = (w * 3 + 3) / 4 * 4;
    const uint32_t dataSize = (uint32_t)rowBytes * h;
    std::vector<uint8_t> f;
    f.reserve(54 + dataSize);
    f.push_back('B'); f.push_back('M');
    wr32(f, 54 + dataSize);
    wr32(f, 0); wr32(f, 54);
    wr32(f, 40);
    wr32(f, (uint32_t)w); wr32(f, (uint32_t)h);
    wr16(f, 1); wr16(f, 24);
    wr32(f, 0); wr32(f, dataSize);
    wr32(f, 2835); wr32(f, 2835);
    wr32(f, 0); wr32(f, 0);
    std::vector<uint8_t> row(rowBytes, 0);
    for (int y = h - 1; y >= 0; --y) {
        for (int x = 0; x < w; ++x) {
            const uint8_t* p = &img.data[((size_t)y * w + x) * 3];
            row[x * 3] = p[2]; row[x * 3 + 1] = p[1]; row[x * 3 + 2] = p[0];  // BGR
        }
        f.insert(f.end(), row.begin(), row.end());
    }
    FILE* fp = openUtf8(path, "wb");
    if (!fp) { if (err) *err = "cannot write " + path; return false; }
    bool ok = std::fwrite(f.data(), 1, f.size(), fp) == f.size();
    std::fclose(fp);
    return ok;
}

bool saveBMP8Gray(const std::string& path, const Image8& img, std::string* err) {
    const int w = img.w, h = img.h;
    const int rowBytes = (w + 3) / 4 * 4;
    const uint32_t dataSize = (uint32_t)rowBytes * h + 1024;
    std::vector<uint8_t> f;
    f.push_back('B'); f.push_back('M');
    wr32(f, 54 + dataSize);
    wr32(f, 0); wr32(f, 54);
    wr32(f, 40);
    wr32(f, (uint32_t)w); wr32(f, (uint32_t)h);
    wr16(f, 1); wr16(f, 8);
    wr32(f, 0); wr32(f, dataSize);
    wr32(f, 2835); wr32(f, 2835);
    wr32(f, 256); wr32(f, 256);
    for (int i = 0; i < 256; ++i) {  // 灰度调色板
        f.push_back((uint8_t)i); f.push_back((uint8_t)i); f.push_back((uint8_t)i); f.push_back(0);
    }
    std::vector<uint8_t> row(rowBytes, 0);
    for (int y = h - 1; y >= 0; --y) {
        for (int x = 0; x < w; ++x) row[x] = img.at(x, y);
        f.insert(f.end(), row.begin(), row.end());
    }
    FILE* fp = openUtf8(path, "wb");
    if (!fp) { if (err) *err = "cannot write " + path; return false; }
    bool ok = std::fwrite(f.data(), 1, f.size(), fp) == f.size();
    std::fclose(fp);
    return ok;
}

ImageRGB toRGB(const Image8& gray) {
    ImageRGB out(gray.w, gray.h);
    for (int y = 0; y < gray.h; ++y)
        for (int x = 0; x < gray.w; ++x) {
            uint8_t v = gray.at(x, y);
            out.set(x, y, v, v, v);
        }
    return out;
}

bool hasStbSupport() {
#ifdef SM_HAVE_STB
    return true;
#else
    return false;
#endif
}

}  // namespace sm
