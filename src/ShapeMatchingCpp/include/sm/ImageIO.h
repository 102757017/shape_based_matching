// ============================================================================
// ImageIO.h - 图像文件读写 (零依赖)
//   支持: BMP 8位调色板灰度 / 24位BGR / 32位BGRA, 自顶向下与自底向上行序
//   输出: 24位 BMP
//   可选: 编译期检测到 third_party/stb_image.h 时同时支持 JPG/PNG 输入
// ============================================================================
#pragma once
#include "Image.h"
#include <string>

namespace sm {

bool loadImage8(const std::string& path, Image8& out, std::string* err = nullptr);
bool saveBMP24(const std::string& path, const ImageRGB& img, std::string* err = nullptr);
bool saveBMP8Gray(const std::string& path, const Image8& img, std::string* err = nullptr);
ImageRGB toRGB(const Image8& gray);
bool hasStbSupport();  // 是否编译了 JPG/PNG 支持

}  // namespace sm
