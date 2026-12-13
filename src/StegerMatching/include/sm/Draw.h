// ============================================================================
// Draw.h - 手写绘图 (Bresenham 直线/旋转矩形/十字/位图字体文本)
// ============================================================================
#pragma once
#include "Image.h"
#include "ImgProc.h"

namespace sm {

struct Color {
    uint8_t r, g, b;
};
static const Color CLR_GREEN  = {0, 220, 0};
static const Color CLR_RED    = {230, 30, 30};
static const Color CLR_YELLOW = {240, 200, 20};
static const Color CLR_CYAN   = {30, 200, 230};
static const Color CLR_ORANGE = {255, 140, 0};
static const Color CLR_WHITE  = {255, 255, 255};
static const Color CLR_BLACK  = {0, 0, 0};
static const Color CLR_BLUE   = {60, 90, 240};

void drawLine(ImageRGB& img, double x0, double y0, double x1, double y1, Color c, int thick = 1);
void drawCross(ImageRGB& img, double x, double y, int len, Color c, int thick = 1);
// 由中心/宽高/角度(度)/缩放画旋转矩形
void drawRotRect(ImageRGB& img, double cx, double cy, double w, double h, double angDeg, double scale, Color c, int thick = 1);
void drawCircle(ImageRGB& img, double cx, double cy, double r, Color c);
// 文本 (5x7 位图字体, 小写转大写, scale=像素放大倍数; 带黑描边)
void drawText(ImageRGB& img, double x, double y, const std::string& text, Color c, int scale = 2);
int  textWidth(const std::string& text, int scale = 2);

}  // namespace sm
