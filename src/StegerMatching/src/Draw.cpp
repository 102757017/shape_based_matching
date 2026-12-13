// ============================================================================
// Draw.cpp - 手写绘图实现 (含 5x7 位图字体)
// ============================================================================
#include "sm/Draw.h"
#include <cctype>
#include <cmath>
#include <map>
#include <cstring>

namespace sm {

void drawLine(ImageRGB& img, double x0, double y0, double x1, double y1, Color c, int thick) {
    // Bresenham + 粗细
    int ix0 = (int)std::lround(x0), iy0 = (int)std::lround(y0);
    int ix1 = (int)std::lround(x1), iy1 = (int)std::lround(y1);
    int dx = std::abs(ix1 - ix0), sx = ix0 < ix1 ? 1 : -1;
    int dy = -std::abs(iy1 - iy0), sy = iy0 < iy1 ? 1 : -1;
    int err = dx + dy;
    int half = std::max(0, thick / 2);
    for (;;) {
        for (int oy = -half; oy <= half; ++oy)
            for (int ox = -half; ox <= half; ++ox)
                img.set(ix0 + ox, iy0 + oy, c.r, c.g, c.b);
        if (ix0 == ix1 && iy0 == iy1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; ix0 += sx; }
        if (e2 <= dx) { err += dx; iy0 += sy; }
    }
}

void drawCross(ImageRGB& img, double x, double y, int len, Color c, int thick) {
    drawLine(img, x - len, y, x + len, y, c, thick);
    drawLine(img, x, y - len, x, y + len, c, thick);
}

void drawRotRect(ImageRGB& img, double cx, double cy, double w, double h, double angDeg, double scale, Color c, int thick) {
    double rad = angDeg * kPi / 180.0;
    double cs = std::cos(rad), sn = std::sin(rad);
    auto tx = [&](double x, double y) {
        double dx = (x - w / 2) * scale, dy = (y - h / 2) * scale;
        return std::make_pair(cx + cs * dx - sn * dy, cy + sn * dx + cs * dy);
    };
    auto p0 = tx(0, 0), p1 = tx(w, 0), p2 = tx(w, h), p3 = tx(0, h);
    drawLine(img, p0.first, p0.second, p1.first, p1.second, c, thick);
    drawLine(img, p1.first, p1.second, p2.first, p2.second, c, thick);
    drawLine(img, p2.first, p2.second, p3.first, p3.second, c, thick);
    drawLine(img, p3.first, p3.second, p0.first, p0.second, c, thick);
}

void drawCircle(ImageRGB& img, double cx, double cy, double r, Color c) {
    int n = std::max(12, (int)(r * 6.0));
    double px = cx + r, py = cy;
    for (int i = 1; i <= n; ++i) {
        double a = 2 * kPi * i / n;
        double x = cx + r * std::cos(a), y = cy + r * std::sin(a);
        drawLine(img, px, py, x, y, c, 1);
        px = x; py = y;
    }
}

// ---------------- 5x7 位图字体 (7 行 x 5 列, '#' 为亮点) ----------------
namespace font {

struct Glyph { const char* rows[7]; };

// 只定义可视化需要的字符; 其余字符回退为方块
static const std::map<char, Glyph>& table() {
    static const std::map<char, Glyph> t = {
        {' ', {".....", ".....", ".....", ".....", ".....", ".....", "....."}},
        {'0', {".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."}},
        {'1', {"..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."}},
        {'2', {".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"}},
        {'3', {".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###."}},
        {'4', {"...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."}},
        {'5', {"#####", "#....", "####.", "....#", "....#", "#...#", ".###."}},
        {'6', {"..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."}},
        {'7', {"#####", "....#", "...#.", "..#..", "..#..", "..#..", "..#.."}},
        {'8', {".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."}},
        {'9', {".###.", "#...#", "#...#", ".####", "....#", "#...#", ".###."}},
        {'A', {".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"}},
        {'B', {"####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."}},
        {'C', {".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."}},
        {'D', {"####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."}},
        {'E', {"#####", "#....", "#....", "####.", "#....", "#....", "#####"}},
        {'F', {"#####", "#....", "#....", "####.", "#....", "#....", "#...."}},
        {'G', {".###.", "#...#", "#....", "#..##", "#...#", "#...#", ".###."}},
        {'H', {"#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"}},
        {'I', {"#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"}},
        {'J', {"....#", "....#", "....#", "....#", "....#", "#...#", ".###."}},
        {'K', {"#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"}},
        {'L', {"#....", "#....", "#....", "#....", "#....", "#....", "#####"}},
        {'M', {"#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"}},
        {'N', {"#...#", "##..#", "##..#", "#.#.#", "#..##", "#..##", "#...#"}},
        {'O', {".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."}},
        {'P', {"####.", "#...#", "#...#", "####.", "#....", "#....", "#...."}},
        {'Q', {".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"}},
        {'R', {"####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"}},
        {'S', {".####", "#....", "#....", ".###.", "....#", "....#", "####."}},
        {'T', {"#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."}},
        {'U', {"#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."}},
        {'V', {"#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."}},
        {'W', {"#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"}},
        {'X', {"#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"}},
        {'Y', {"#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."}},
        {'Z', {"#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"}},
        {'.', {".....", ".....", ".....", ".....", ".....", ".##..", ".##.."}},
        {',', {".....", ".....", ".....", ".....", ".##..", ".##..", ".#..."}},
        {':', {".....", ".....", "..#..", ".....", ".....", "..#..", "....."}},
        {'-', {".....", ".....", ".....", ".###.", ".....", ".....", "....."}},
        {'=', {".....", ".....", "#####", ".....", "#####", ".....", "....."}},
        {'+', {".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."}},
        {'%', {"##..#", "##..#", "..#..", ".#...", "#..##", "...##", "...##"}},
        {'(', {"..##.", ".#...", "#....", "#....", "#....", ".#...", "..##."}},
        {')', {".##..", "...#.", "....#", "....#", "....#", "...#.", ".##.."}},
        {'/', {"....#", "...#.", "...#.", "..#..", "..#..", ".#...", ".#..."}},
    };
    return t;
}

}  // namespace font

void drawText(ImageRGB& img, double x, double y, const std::string& text, Color c, int scale) {
    // 小写转大写
    std::string up = text;
    for (char& ch : up) ch = (char)std::toupper((unsigned char)ch);
    const auto& t = font::table();
    double cx = x;
    // 黑描边: 先偏移画一遍
    for (int pass = 0; pass < 2; ++pass) {
        Color col = (pass == 0) ? CLR_BLACK : c;
        double ox = cx + (pass == 0 ? scale * 0.5 : 0);
        double oy = y + (pass == 0 ? scale * 0.5 : 0);
        double px = ox;
        for (char ch : up) {
            auto it = t.find(ch);
            if (it != t.end()) {
                for (int r = 0; r < 7; ++r)
                    for (int cc = 0; cc < 5; ++cc)
                        if (it->second.rows[r][cc] == '#')
                            for (int sy = 0; sy < scale; ++sy)
                                for (int sx = 0; sx < scale; ++sx)
                                    img.set((int)(px + cc * scale + sx), (int)(oy + r * scale + sy), col.r, col.g, col.b);
            } else {  // 回退: 空心方块
                for (int k = 0; k < 5 * scale; ++k) {
                    img.set((int)(px + k), (int)oy, col.r, col.g, col.b);
                    img.set((int)(px + k), (int)(oy + 6 * scale), col.r, col.g, col.b);
                }
                for (int k = 0; k < 7 * scale; ++k) {
                    img.set((int)px, (int)(oy + k), col.r, col.g, col.b);
                    img.set((int)(px + 4 * scale), (int)(oy + k), col.r, col.g, col.b);
                }
            }
            px += 6 * scale;  // 1 列字距
        }
    }
}

int textWidth(const std::string& text, int scale) {
    return (int)text.size() * 6 * scale;
}

}  // namespace sm
