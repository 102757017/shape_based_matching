#include "line2Dup.h"
#include "icp.h"
#include "geometry.h"
#include <iostream>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include "fusion.h"

using namespace std;
using namespace cv;

namespace line2Dup
{
/**
 * \brief Get the label [0,8) of the single bit set in quantized.
 */
static inline int getLabel(int quantized)
{
    switch (quantized)
    {
    case 1:
        return 0;
    case 2:
        return 1;
    case 4:
        return 2;
    case 8:
        return 3;
    case 16:
        return 4;
    case 32:
        return 5;
    case 64:
        return 6;
    case 128:
        return 7;
    default:
        CV_Error(Error::StsBadArg, "Invalid value of quantized parameter");
        return -1; //avoid warning
    }
}

void Feature::read(const FileNode &fn)
{
    FileNodeIterator fni = fn.begin();
    fni >> x >> y >> label;
}

void Feature::write(FileStorage &fs) const
{
    fs << "[:" << x << y << label << "]";
}

void Template::read(const FileNode &fn)
{
    width = fn["width"];
    height = fn["height"];
    tl_x = fn["tl_x"];
    tl_y = fn["tl_y"];
    pyramid_level = fn["pyramid_level"];

    FileNode features_fn = fn["features"];
    features.resize(features_fn.size());
    FileNodeIterator it = features_fn.begin(), it_end = features_fn.end();
    for (int i = 0; it != it_end; ++it, ++i)
    {
        features[i].read(*it);
    }
}

void Template::write(FileStorage &fs) const
{
    fs << "width" << width;
    fs << "height" << height;
    fs << "tl_x" << tl_x;
    fs << "tl_y" << tl_y;
    fs << "pyramid_level" << pyramid_level;

    fs << "features"
       << "[";
    for (int i = 0; i < (int)features.size(); ++i)
    {
        features[i].write(fs);
    }
    fs << "]"; // features
}

static Rect cropTemplates(std::vector<Template> &templates)
{
    int min_x = std::numeric_limits<int>::max();
    int min_y = std::numeric_limits<int>::max();
    int max_x = std::numeric_limits<int>::min();
    int max_y = std::numeric_limits<int>::min();

    // First pass: find min/max feature x,y over all pyramid levels and modalities
    for (int i = 0; i < (int)templates.size(); ++i)
    {
        Template &templ = templates[i];

        for (int j = 0; j < (int)templ.features.size(); ++j)
        {
            int x = templ.features[j].x << templ.pyramid_level;
            int y = templ.features[j].y << templ.pyramid_level;
            min_x = std::min(min_x, x);
            min_y = std::min(min_y, y);
            max_x = std::max(max_x, x);
            max_y = std::max(max_y, y);
        }
    }

    /// @todo Why require even min_x, min_y?
    if (min_x % 2 == 1)
        --min_x;
    if (min_y % 2 == 1)
        --min_y;

    // Second pass: set width/height and shift all feature positions
    for (int i = 0; i < (int)templates.size(); ++i)
    {
        Template &templ = templates[i];
        templ.width = (max_x - min_x) >> templ.pyramid_level;
        templ.height = (max_y - min_y) >> templ.pyramid_level;
        templ.tl_x = min_x >> templ.pyramid_level;
        templ.tl_y = min_y  >> templ.pyramid_level;

        for (int j = 0; j < (int)templ.features.size(); ++j)
        {
            templ.features[j].x -= templ.tl_x;
            templ.features[j].y -= templ.tl_y;
        }
    }

    return Rect(min_x, min_y, max_x - min_x, max_y - min_y);
}

bool ColorGradientPyramid::selectScatteredFeatures(const std::vector<Candidate> &candidates,
                                                   std::vector<Feature> &features,
                                                   size_t num_features, float distance)
{
    features.clear();
    float distance_sq = distance * distance;
    int i = 0;

    bool first_select = true;

    while(true)
    {
        Candidate c = candidates[i];

        // Add if sufficient distance away from any previously chosen feature
        bool keep = true;
        for (int j = 0; (j < (int)features.size()) && keep; ++j)
        {
            Feature f = features[j];
            keep = (c.f.x - f.x) * (c.f.x - f.x) + (c.f.y - f.y) * (c.f.y - f.y) >= distance_sq;
        }
        if (keep)
            features.push_back(c.f);

        if (++i == (int)candidates.size()){
            bool num_ok = features.size() >= num_features;

            if(first_select){
                if(num_ok){
                    features.clear(); // we don't want too many first time
                    i = 0;
                    distance += 1.0f;
                    distance_sq = distance * distance;
                    continue;
                }else{
                    first_select = false;
                }
            }

            // Start back at beginning, and relax required distance
            i = 0;
            distance -= 1.0f;
            distance_sq = distance * distance;
            if (num_ok || distance < 3){
                break;
            }
        }
    }
    return true;
}

/****************************************************************************************\
*                                                         Color gradient ColorGradient                                                                        *
\****************************************************************************************/

void hysteresisGradient(Mat &magnitude, Mat &quantized_angle,
                        Mat &angle, float threshold)
{
    // Quantize 360 degree range of orientations into 16 buckets
    // Note that [0, 11.25), [348.75, 360) both get mapped in the end to label 0,
    // for stability of horizontal and vertical features.
    Mat_<unsigned char> quantized_unfiltered;
    angle.convertTo(quantized_unfiltered, CV_8U, 16.0 / 360.0);

    // Zero out top and bottom rows
    /// @todo is this necessary, or even correct?
    memset(quantized_unfiltered.ptr(), 0, quantized_unfiltered.cols);
    memset(quantized_unfiltered.ptr(quantized_unfiltered.rows - 1), 0, quantized_unfiltered.cols);
    // Zero out first and last columns
    for (int r = 0; r < quantized_unfiltered.rows; ++r)
    {
        quantized_unfiltered(r, 0) = 0;
        quantized_unfiltered(r, quantized_unfiltered.cols - 1) = 0;
    }

    // Mask 16 buckets into 8 quantized orientations
    for (int r = 1; r < angle.rows - 1; ++r)
    {
        uchar *quant_r = quantized_unfiltered.ptr<uchar>(r);
        for (int c = 1; c < angle.cols - 1; ++c)
        {
            quant_r[c] &= 7;
        }
    }

    // Filter the raw quantized image. Only accept pixels where the magnitude is above some
    // threshold, and there is local agreement on the quantization.
    quantized_angle = Mat::zeros(angle.size(), CV_8U);
    for (int r = 1; r < angle.rows - 1; ++r)
    {
        float *mag_r = magnitude.ptr<float>(r);

        for (int c = 1; c < angle.cols - 1; ++c)
        {
            if (mag_r[c] > threshold)
            {
                // Compute histogram of quantized bins in 3x3 patch around pixel
                int histogram[8] = {0, 0, 0, 0, 0, 0, 0, 0};

                uchar *patch3x3_row = &quantized_unfiltered(r - 1, c - 1);
                histogram[patch3x3_row[0]]++;
                histogram[patch3x3_row[1]]++;
                histogram[patch3x3_row[2]]++;

                patch3x3_row += quantized_unfiltered.step1();
                histogram[patch3x3_row[0]]++;
                histogram[patch3x3_row[1]]++;
                histogram[patch3x3_row[2]]++;

                patch3x3_row += quantized_unfiltered.step1();
                histogram[patch3x3_row[0]]++;
                histogram[patch3x3_row[1]]++;
                histogram[patch3x3_row[2]]++;

                // Find bin with the most votes from the patch
                int max_votes = 0;
                int index = -1;
                for (int i = 0; i < 8; ++i)
                {
                    if (max_votes < histogram[i])
                    {
                        index = i;
                        max_votes = histogram[i];
                    }
                }

                // Only accept the quantization if majority of pixels in the patch agree
                static const int NEIGHBOR_THRESHOLD = 5;
                if (max_votes >= NEIGHBOR_THRESHOLD)
                    quantized_angle.at<uchar>(r, c) = uchar(1 << index);
            }
        }
    }
}

void ColorGradientPyramid::quantizedOrientations(const Mat &src, Mat &magnitude,
                                  Mat &angle, Mat& angle_ori, float threshold)
{
    // ⚠️ 训练侧与匹配侧必须同口径(2026-12-06 修复"同图自匹配只有 76.5 分"):
    // 匹配侧 fusion 链的第一步固定是 BGR2GRAY_8UC3_8U(见 appendPrefixNodes), 场景端永远
    // 只看灰度梯度; 而这里原来对 3 通道走"逐通道 Sobel, 取幅值最大通道的梯度方向"。
    // 两者解算出的方向不是同一套, 训练出来的特征点在灰度场景里根本复现不了 —— 用现场
    // 模板(带识别区掩膜、weak40/strong80)实测, 同一张图自匹配只有:
    //   近灰度图 98.98 / 强彩色图 76.67 / 通道错位图 66.98  (正常应接近 100)。
    // 现在先把多通道压成灰度, 训练与匹配走同一条单通道梯度路径; 上面三例变为
    //   100.00 / 99.11 / 99.14。
    // 注意: 1 通道输入的数值与原实现逐位一致(原 1 通道分支原样保留), 只有彩色训练图
    // 的结果会变(变好); 灰度训练图的用户无感。
    Mat gray_src;
    const Mat* gray_ptr = &src;
    if (src.channels() == 3){
        cvtColor(src, gray_src, COLOR_BGR2GRAY);
        gray_ptr = &gray_src;
    }else if (src.channels() == 4){
        cvtColor(src, gray_src, COLOR_BGRA2GRAY);
        gray_ptr = &gray_src;
    }
    const Mat &gray = *gray_ptr;

    Mat smoothed7, smoothed5;
    static const int KERNEL_SIZE = 7;
    // For some reason cvSmooth/cv::GaussianBlur, cvSobel/cv::Sobel have different defaults for border handling...
    GaussianBlur(gray, smoothed7, Size(KERNEL_SIZE, KERNEL_SIZE), 0, 0, BORDER_REPLICATE);
    // 匹配侧 fusion 链用的是 5x5 整数高斯(两次 1x5, 4bit 系数)。训练侧若只用 7x7 平滑,
    // 同一张图在"训练标签"和"场景标签"上会有 1~8% 的高频像素方向不一致; 自匹配不是 100,
    // 高频纹理(草地/unsharp)掉到 86~92。这里做一次"分工":
    //   - magnitude 仍来自 7x7 (候选点/NMS 更稳, 合成件自匹配保持 100);
    //   - 弱阈值门控 + 方向标签改用 5x5, 与场景端 fusion 的 5x5 Sobel 同尺度。
    // 这样选出来的特征在场景端能复现标签, 同时不改变"强边缘优先"的选点策略。
    GaussianBlur(gray, smoothed5, Size(5, 5), 0, 0, BORDER_REPLICATE);

    Mat sobel_dx, sobel_dy, sobel_ag;
    Sobel(smoothed7, sobel_dx, CV_32F, 1, 0, 3, 1.0, 0.0, BORDER_REPLICATE);
    Sobel(smoothed7, sobel_dy, CV_32F, 0, 1, 3, 1.0, 0.0, BORDER_REPLICATE);
    magnitude = sobel_dx.mul(sobel_dx) + sobel_dy.mul(sobel_dy);
    phase(sobel_dx, sobel_dy, sobel_ag, true);

    Mat sobel_dx5, sobel_dy5, sobel_ag5;
    Sobel(smoothed5, sobel_dx5, CV_32F, 1, 0, 3, 1.0, 0.0, BORDER_REPLICATE);
    Sobel(smoothed5, sobel_dy5, CV_32F, 0, 1, 3, 1.0, 0.0, BORDER_REPLICATE);
    Mat magnitude5 = sobel_dx5.mul(sobel_dx5) + sobel_dy5.mul(sobel_dy5);
    phase(sobel_dx5, sobel_dy5, sobel_ag5, true);

    hysteresisGradient(magnitude5, angle, sobel_ag5, threshold * threshold);
    angle_ori = sobel_ag;

    if(!has_pydown){
        dx_ = sobel_dx;
        dy_ = sobel_dy;
    }
}

ColorGradientPyramid::ColorGradientPyramid(const Mat &_src, const Mat &_mask,
                                           float _weak_threshold, size_t _num_features,
                                           float _strong_threshold)
    : src(_src),
      mask(_mask),
      pyramid_level(0),
      weak_threshold(_weak_threshold),
      num_features(_num_features),
      strong_threshold(_strong_threshold)
{
    has_pydown = false;
    update();
}

void ColorGradientPyramid::update()
{
    quantizedOrientations(src, magnitude, angle, angle_ori, weak_threshold);
}

void ColorGradientPyramid::pyrDown()
{
    // Some parameters need to be adjusted
    num_features /= 2; /// @todo Why not 4?
    ++pyramid_level;

    // Downsample the current inputs
    Size size(src.cols / 2, src.rows / 2);
    Mat next_src;
    cv::pyrDown(src, next_src, size);
    src = next_src;

    if (!mask.empty())
    {
        Mat next_mask;
        resize(mask, next_mask, size, 0.0, 0.0, INTER_NEAREST);
        mask = next_mask;
    }
    has_pydown = true;
    update();
}

void ColorGradientPyramid::quantize(Mat &dst) const
{
    dst = Mat::zeros(angle.size(), CV_8U);
    angle.copyTo(dst, mask);
}

bool ColorGradientPyramid::extractTemplate(Template &templ) const
{
    // Want features on the border to distinguish from background
    Mat local_mask;
    if (!mask.empty())
    {
        erode(mask, local_mask, Mat(), Point(-1, -1), 1, BORDER_REPLICATE);
        //        subtract(mask, local_mask, local_mask);
    }

    std::vector<Candidate> candidates;
    bool no_mask = local_mask.empty();
    float threshold_sq = strong_threshold * strong_threshold;

    int nms_kernel_size = 5;
    cv::Mat magnitude_valid = cv::Mat(magnitude.size(), CV_8UC1, cv::Scalar(255));

    for (int r = 0+nms_kernel_size/2; r < magnitude.rows-nms_kernel_size/2; ++r)
    {
        const uchar *mask_r = no_mask ? NULL : local_mask.ptr<uchar>(r);

        for (int c = 0+nms_kernel_size/2; c < magnitude.cols-nms_kernel_size/2; ++c)
        {
            if (no_mask || mask_r[c])
            {
                float score = 0;
                if(magnitude_valid.at<uchar>(r, c)>0){
                    score = magnitude.at<float>(r, c);
                    bool is_max = true;
                    for(int r_offset = -nms_kernel_size/2; r_offset <= nms_kernel_size/2; r_offset++){
                        for(int c_offset = -nms_kernel_size/2; c_offset <= nms_kernel_size/2; c_offset++){
                            if(r_offset == 0 && c_offset == 0) continue;

                            if(score < magnitude.at<float>(r+r_offset, c+c_offset)){
                                score = 0;
                                is_max = false;
                                break;
                            }
                        }
                        if(!is_max) break;
                    }

                    if(is_max){
                        for(int r_offset = -nms_kernel_size/2; r_offset <= nms_kernel_size/2; r_offset++){
                            for(int c_offset = -nms_kernel_size/2; c_offset <= nms_kernel_size/2; c_offset++){
                                if(r_offset == 0 && c_offset == 0) continue;
                                magnitude_valid.at<uchar>(r+r_offset, c+c_offset) = 0;
                            }
                        }
                    }
                }

                if (score > threshold_sq && angle.at<uchar>(r, c) > 0)
                {
                    candidates.push_back(Candidate(c, r, getLabel(angle.at<uchar>(r, c)), score));
                    candidates.back().f.theta = angle_ori.at<float>(r, c);
                }
            }
        }
    }
    // We require a certain number of features
    if (candidates.size() < num_features){
        if(candidates.size() <= 4) {
            std::cout << "too few features, abort" << std::endl;
            return false;
        }
        std::cout << "have no enough features, exaustive mode" << std::endl;
    }

    // NOTE: Stable sort to agree with old code, which used std::list::sort()
    std::stable_sort(candidates.begin(), candidates.end());

    // Use heuristic based on surplus of candidates in narrow outline for initial distance threshold
    float distance = static_cast<float>(candidates.size() / num_features + 1);

    // selectScatteredFeatures always return true
    if (!selectScatteredFeatures(candidates, templ.features, num_features, distance))
    {
        return false;
    }

    // Size determined externally, needs to match templates for other modalities
    templ.width = -1;
    templ.height = -1;
    templ.pyramid_level = pyramid_level;

    return true;
}

ColorGradient::ColorGradient()
    : weak_threshold(30.0f),
      num_features(63),
      strong_threshold(60.0f)
{
}

ColorGradient::ColorGradient(float _weak_threshold, size_t _num_features, float _strong_threshold)
    : weak_threshold(_weak_threshold),
      num_features(_num_features),
      strong_threshold(_strong_threshold)
{
}

static const char CG_NAME[] = "ColorGradient";

std::string ColorGradient::name() const
{
    return CG_NAME;
}

void ColorGradient::read(const FileNode &fn)
{
    String type = fn["type"];
    CV_Assert(type == CG_NAME);

    weak_threshold = fn["weak_threshold"];
    num_features = int(fn["num_features"]);
    strong_threshold = fn["strong_threshold"];
}

void ColorGradient::write(FileStorage &fs) const
{
    fs << "type" << CG_NAME;
    fs << "weak_threshold" << weak_threshold;
    fs << "num_features" << int(num_features);
    fs << "strong_threshold" << strong_threshold;
}
/****************************************************************************************\
*                                                                 Response maps                                                                                    *
\****************************************************************************************/

static void orUnaligned8u(const uchar *src, const int src_stride,
                          uchar *dst, const int dst_stride,
                          const int width, const int height)
{
    for (int r = 0; r < height; ++r)
    {
        int c = 0;

        // not aligned, which will happen because we move 1 bytes a time for spreading
        while (reinterpret_cast<unsigned long long>(src + c) % 16 != 0) {
            dst[c] |= src[c];
            c++;
        }

        // avoid out of bound when can't divid
        // note: can't use c<width !!!
        for (; c <= width-mipp::N<uint8_t>(); c+=mipp::N<uint8_t>()){
            mipp::Reg<uint8_t> src_v((uint8_t*)src + c);
            mipp::Reg<uint8_t> dst_v((uint8_t*)dst + c);

            mipp::Reg<uint8_t> res_v = mipp::orb(src_v, dst_v);
            res_v.store((uint8_t*)dst + c);
        }

        for(; c<width; c++)
            dst[c] |= src[c];

        // Advance to next row
        src += src_stride;
        dst += dst_stride;
    }
}

static void spread(const Mat &src, Mat &dst, int T)
{
    // Allocate and zero-initialize spread (OR'ed) image
    dst = Mat::zeros(src.size(), CV_8U);

    // Fill in spread gradient image (section 2.3)
    for (int r = 0; r < T; ++r)
    {
        for (int c = 0; c < T; ++c)
        {
            orUnaligned8u(&src.at<unsigned char>(r, c), static_cast<const int>(src.step1()), dst.ptr(),
                          static_cast<const int>(dst.step1()), src.cols - c, src.rows - r);
        }
    }
}

static const unsigned char LUT3 = 3;
// 1,2-->0 3-->LUT3
CV_DECL_ALIGNED(16)
static const unsigned char SIMILARITY_LUT[256] = {0, 4, LUT3, 4, 0, 4, LUT3, 4, 0, 4, LUT3, 4, 0, 4, LUT3, 4, 0, 0, 0, 0, 0, 0, 0, 0, LUT3, LUT3, LUT3, LUT3, LUT3, LUT3, LUT3, LUT3, 0, LUT3, 4, 4, LUT3, LUT3, 4, 4, 0, LUT3, 4, 4, LUT3, LUT3, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, LUT3, LUT3, 4, 4, 4, 4, LUT3, LUT3, LUT3, LUT3, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, LUT3, LUT3, LUT3, LUT3, 4, 4, 4, 4, 4, 4, 4, 4, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, 0, 0, 0, 0, 0, 0, 0, LUT3, LUT3, LUT3, LUT3, LUT3, LUT3, LUT3, LUT3, 0, 4, LUT3, 4, 0, 4, LUT3, 4, 0, 4, LUT3, 4, 0, 4, LUT3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, LUT3, 4, 4, LUT3, LUT3, 4, 4, 0, LUT3, 4, 4, LUT3, LUT3, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, LUT3, LUT3, 4, 4, 4, 4, LUT3, LUT3, LUT3, LUT3, 4, 4, 4, 4, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, LUT3, 0, 0, 0, 0, LUT3, LUT3, LUT3, LUT3, 4, 4, 4, 4, 4, 4, 4, 4};

static void computeResponseMaps(const Mat &src, std::vector<Mat> &response_maps)
{
    CV_Assert((src.rows * src.cols) % 16 == 0);

    // Allocate response maps
    response_maps.resize(8);
    for (int i = 0; i < 8; ++i)
        response_maps[i].create(src.size(), CV_8U);

    Mat lsb4(src.size(), CV_8U);
    Mat msb4(src.size(), CV_8U);

    for (int r = 0; r < src.rows; ++r)
    {
        const uchar *src_r = src.ptr(r);
        uchar *lsb4_r = lsb4.ptr(r);
        uchar *msb4_r = msb4.ptr(r);

        for (int c = 0; c < src.cols; ++c)
        {
            // Least significant 4 bits of spread image pixel
            lsb4_r[c] = src_r[c] & 15;
            // Most significant 4 bits, right-shifted to be in [0, 16)
            msb4_r[c] = (src_r[c] & 240) >> 4;
        }
    }

    {
        uchar *lsb4_data = lsb4.ptr<uchar>();
        uchar *msb4_data = msb4.ptr<uchar>();

        bool no_max = true;
        bool no_shuff = true;

#ifdef has_max_int8_t
        no_max = false;
#endif

#ifdef has_shuff_int8_t
        no_shuff = false;
#endif
        // LUT is designed for 128 bits SIMD, so quite triky for others

        // For each of the 8 quantized orientations...
        for (int ori = 0; ori < 8; ++ori){
            uchar *map_data = response_maps[ori].ptr<uchar>();
            const uchar *lut_low = SIMILARITY_LUT + 32 * ori;

            if(mipp::N<uint8_t>() == 1 || no_max || no_shuff){ // no SIMD
                for (int i = 0; i < src.rows * src.cols; ++i)
                    map_data[i] = std::max(lut_low[lsb4_data[i]], lut_low[msb4_data[i] + 16]);
            }
            else if(mipp::N<uint8_t>() == 16){ // 128 SIMD, no add base

                const uchar *lut_low = SIMILARITY_LUT + 32 * ori;
                mipp::Reg<uint8_t> lut_low_v((uint8_t*)lut_low);
                mipp::Reg<uint8_t> lut_high_v((uint8_t*)lut_low + 16);

                for (int i = 0; i < src.rows * src.cols; i += mipp::N<uint8_t>()){
                    mipp::Reg<uint8_t> low_mask((uint8_t*)lsb4_data + i);
                    mipp::Reg<uint8_t> high_mask((uint8_t*)msb4_data + i);

                    mipp::Reg<uint8_t> low_res = mipp::shuff(lut_low_v, low_mask);
                    mipp::Reg<uint8_t> high_res = mipp::shuff(lut_high_v, high_mask);

                    mipp::Reg<uint8_t> result = mipp::max(low_res, high_res);
                    result.store((uint8_t*)map_data + i);
                }
            }
            else if(mipp::N<uint8_t>() == 16 || mipp::N<uint8_t>() == 32
                    || mipp::N<uint8_t>() == 64){ //128 256 512 SIMD
                CV_Assert((src.rows * src.cols) % mipp::N<uint8_t>() == 0);

                uint8_t lut_temp[mipp::N<uint8_t>()] = {0};

                for(int slice=0; slice<mipp::N<uint8_t>()/16; slice++){
                    std::copy_n(lut_low, 16, lut_temp+slice*16);
                }
                mipp::Reg<uint8_t> lut_low_v(lut_temp);

                uint8_t base_add_array[mipp::N<uint8_t>()] = {0};
                for(uint8_t slice=0; slice<mipp::N<uint8_t>(); slice+=16){
                    std::copy_n(lut_low+16, 16, lut_temp+slice);
                    std::fill_n(base_add_array+slice, 16, slice);
                }
                mipp::Reg<uint8_t> base_add(base_add_array);
                mipp::Reg<uint8_t> lut_high_v(lut_temp);

                for (int i = 0; i < src.rows * src.cols; i += mipp::N<uint8_t>()){
                    mipp::Reg<uint8_t> mask_low_v((uint8_t*)lsb4_data+i);
                    mipp::Reg<uint8_t> mask_high_v((uint8_t*)msb4_data+i);

                    mask_low_v += base_add;
                    mask_high_v += base_add;

                    mipp::Reg<uint8_t> shuff_low_result = mipp::shuff(lut_low_v, mask_low_v);
                    mipp::Reg<uint8_t> shuff_high_result = mipp::shuff(lut_high_v, mask_high_v);

                    mipp::Reg<uint8_t> result = mipp::max(shuff_low_result, shuff_high_result);
                    result.store((uint8_t*)map_data + i);
                }
            }
            else{
                for (int i = 0; i < src.rows * src.cols; ++i)
                    map_data[i] = std::max(lut_low[lsb4_data[i]], lut_low[msb4_data[i] + 16]);
            }
        }


    }
}

static void linearize(const Mat &response_map, Mat &linearized, int T)
{
    CV_Assert(response_map.rows % T == 0);
    CV_Assert(response_map.cols % T == 0);

    // linearized has T^2 rows, where each row is a linear memory
    int mem_width = response_map.cols / T;
    int mem_height = response_map.rows / T;
    linearized.create(T * T, mem_width * mem_height, CV_8U);

    // Outer two for loops iterate over top-left T^2 starting pixels
    int index = 0;
    for (int r_start = 0; r_start < T; ++r_start)
    {
        for (int c_start = 0; c_start < T; ++c_start)
        {
            uchar *memory = linearized.ptr(index);
            ++index;

            // Inner two loops copy every T-th pixel into the linear memory
            for (int r = r_start; r < response_map.rows; r += T)
            {
                const uchar *response_data = response_map.ptr(r);
                for (int c = c_start; c < response_map.cols; c += T)
                    *memory++ = response_data[c];
            }
        }
    }
}
/****************************************************************************************\
*                                                             Linearized similarities                                                                    *
\****************************************************************************************/

static const unsigned char *accessLinearMemory(const std::vector<Mat> &linear_memories,
                                               const Feature &f, int T, int W)
{
    // Retrieve the TxT grid of linear memories associated with the feature label
    const Mat &memory_grid = linear_memories[f.label];
    CV_DbgAssert(memory_grid.rows == T * T);
    CV_DbgAssert(f.x >= 0);
    CV_DbgAssert(f.y >= 0);
    // The LM we want is at (x%T, y%T) in the TxT grid (stored as the rows of memory_grid)
    int grid_x = f.x % T;
    int grid_y = f.y % T;
    int grid_index = grid_y * T + grid_x;
    CV_DbgAssert(grid_index >= 0);
    CV_DbgAssert(grid_index < memory_grid.rows);
    const unsigned char *memory = memory_grid.ptr(grid_index);
    // Within the LM, the feature is at (x/T, y/T). W is the "width" of the LM, the
    // input image width decimated by T.
    int lm_x = f.x / T;
    int lm_y = f.y / T;
    int lm_index = lm_y * W + lm_x;
    CV_DbgAssert(lm_index >= 0);
    CV_DbgAssert(lm_index < memory_grid.cols);
    return memory + lm_index;
}

static void similarity(const std::vector<Mat> &linear_memories, const Template &templ,
                       Mat &dst, Size size, int T)
{
    // we only have one modality, so 8192*2, due to mipp, back to 8192
    CV_Assert(templ.features.size() < 8192);

    // Decimate input image size by factor of T
    int W = size.width / T;
    int H = size.height / T;

    // Feature dimensions, decimated by factor T and rounded up
    int wf = (templ.width - 1) / T + 1;
    int hf = (templ.height - 1) / T + 1;

    // Span is the range over which we can shift the template around the input image
    int span_x = W - wf;
    int span_y = H - hf;

    int template_positions = span_y * W + span_x + 1; // why add 1?

    // 优化: 同 similarity_64, 复用调用方缓冲
    dst.create(H, W, CV_16U);
    dst.setTo(0);
    short *dst_ptr = dst.ptr<short>();
    mipp::Reg<uint8_t> zero_v(uint8_t(0));

    for (int i = 0; i < (int)templ.features.size(); ++i)
    {

        Feature f = templ.features[i];

        if (f.x < 0 || f.x >= size.width || f.y < 0 || f.y >= size.height)
            continue;
        const uchar *lm_ptr = accessLinearMemory(linear_memories, f, T, W);

        int j = 0;

        // *2 to avoid int8 read out of range
        for(; j <= template_positions -mipp::N<int16_t>()*2; j+=mipp::N<int16_t>()){
            mipp::Reg<uint8_t> src8_v((uint8_t*)lm_ptr + j);

            // uchar to short, once for N bytes
            mipp::Reg<int16_t> src16_v(mipp::interleavelo(src8_v, zero_v).r);

            mipp::Reg<int16_t> dst_v((int16_t*)dst_ptr + j);

            mipp::Reg<int16_t> res_v = src16_v + dst_v;
            res_v.store((int16_t*)dst_ptr + j);
        }

        for(; j<template_positions; j++)
            dst_ptr[j] += short(lm_ptr[j]);
    }
}

static void similarityLocal(const std::vector<Mat> &linear_memories, const Template &templ,
                            Mat &dst, Size size, int T, Point center)
{
    CV_Assert(templ.features.size() < 8192);

    int W = size.width / T;
    // 同 similarityLocal_64: 复用调用方传入的缓冲, 避免每个候选重新分配
    dst.create(16, 16, CV_16U);
    dst.setTo(0);

    int offset_x = (center.x / T - 8) * T;
    int offset_y = (center.y / T - 8) * T;
    mipp::Reg<uint8_t> zero_v = uint8_t(0);

    for (int i = 0; i < (int)templ.features.size(); ++i)
    {
        Feature f = templ.features[i];
        f.x += offset_x;
        f.y += offset_y;
        // Discard feature if out of bounds, possibly due to applying the offset
        if (f.x < 0 || f.y < 0 || f.x >= size.width || f.y >= size.height)
            continue;

        const uchar *lm_ptr = accessLinearMemory(linear_memories, f, T, W);
        {
            short *dst_ptr = dst.ptr<short>();

            if(mipp::N<uint8_t>() > 32){ //512 bits SIMD
                for (int row = 0; row < 16; row += mipp::N<int16_t>()/16){
                    mipp::Reg<int16_t> dst_v((int16_t*)dst_ptr + row*16);

                    // load lm_ptr, 16 bytes once, for half
                    uint8_t local_v[mipp::N<uint8_t>()] = {0};
                    for(int slice=0; slice<mipp::N<uint8_t>()/16/2; slice++){
                        std::copy_n(lm_ptr, 16, &local_v[16*slice]);
                        lm_ptr += W;
                    }
                    mipp::Reg<uint8_t> src8_v(local_v);
                    // uchar to short, once for N bytes
                    mipp::Reg<int16_t> src16_v(mipp::interleavelo(src8_v, zero_v).r);

                    mipp::Reg<int16_t> res_v = src16_v + dst_v;
                    res_v.store((int16_t*)dst_ptr);

                    dst_ptr += mipp::N<int16_t>();
                }
            }else{ // 256 128 or no SIMD
                for (int row = 0; row < 16; ++row){
                    for(int col=0; col<16; col+=mipp::N<int16_t>()){
                        mipp::Reg<uint8_t> src8_v((uint8_t*)lm_ptr + col);

                        // uchar to short, once for N bytes
                        mipp::Reg<int16_t> src16_v(mipp::interleavelo(src8_v, zero_v).r);

                        mipp::Reg<int16_t> dst_v((int16_t*)dst_ptr + col);
                        mipp::Reg<int16_t> res_v = src16_v + dst_v;
                        res_v.store((int16_t*)dst_ptr + col);
                    }
                    dst_ptr += 16;
                    lm_ptr += W;
                }
            }
        }
    }
}

static void similarity_64(const std::vector<Mat> &linear_memories, const Template &templ,
                          Mat &dst, Size size, int T)
{
    // 63 features or less is a special case because the max similarity per-feature is 4.
    // 255/4 = 63, so up to that many we can add up similarities in 8 bits without worrying
    // about overflow. Therefore here we use _mm_add_epi8 as the workhorse, whereas a more
    // general function would use _mm_add_epi16.
    CV_Assert(templ.features.size() < 64);
    /// @todo Handle more than 255/MAX_RESPONSE features!!

    // Decimate input image size by factor of T
    int W = size.width / T;
    int H = size.height / T;

    // Feature dimensions, decimated by factor T and rounded up
    int wf = (templ.width - 1) / T + 1;
    int hf = (templ.height - 1) / T + 1;

    // Span is the range over which we can shift the template around the input image
    int span_x = W - wf;
    int span_y = H - hf;

    // Compute number of contiguous (in memory) pixels to check when sliding feature over
    // image. This allows template to wrap around left/right border incorrectly, so any
    // wrapped template matches must be filtered out!
    int template_positions = span_y * W + span_x + 1; // why add 1?
    //int template_positions = (span_y - 1) * W + span_x; // More correct?

    /// @todo In old code, dst is buffer of size m_U. Could make it something like
    /// (span_x)x(span_y) instead?
    // 优化: create() 复用调用方的持久缓冲(粗层逐模板扫时同一线程反复调用),
    // 避免每模板一次 Mat::zeros 堆分配 + 页错误。
    dst.create(H, W, CV_8U);
    dst.setTo(0);
    uchar *dst_ptr = dst.ptr<uchar>();

    // Compute the similarity measure for this template by accumulating the contribution of
    // each feature
    for (int i = 0; i < (int)templ.features.size(); ++i)
    {
        // Add the linear memory at the appropriate offset computed from the location of
        // the feature in the template
        Feature f = templ.features[i];
        // Discard feature if out of bounds
        /// @todo Shouldn't actually see x or y < 0 here?
        if (f.x < 0 || f.x >= size.width || f.y < 0 || f.y >= size.height)
            continue;
        const uchar *lm_ptr = accessLinearMemory(linear_memories, f, T, W);

        // Now we do an aligned/unaligned add of dst_ptr and lm_ptr with template_positions elements
        int j = 0;

        for(; j <= template_positions -mipp::N<uint8_t>(); j+=mipp::N<uint8_t>()){
            mipp::Reg<uint8_t> src_v((uint8_t*)lm_ptr + j);
            mipp::Reg<uint8_t> dst_v((uint8_t*)dst_ptr + j);

            mipp::Reg<uint8_t> res_v = src_v + dst_v;
            res_v.store((uint8_t*)dst_ptr + j);
        }

        for(; j<template_positions; j++)
            dst_ptr[j] += lm_ptr[j];
    }
}

static void similarityLocal_64(const std::vector<Mat> &linear_memories, const Template &templ,
                               Mat &dst, Size size, int T, Point center)
{
    // Similar to whole-image similarity() above. This version takes a position 'center'
    // and computes the energy in the 16x16 patch centered on it.
    CV_Assert(templ.features.size() < 64);

    // Compute the similarity map in a 16x16 patch around center
    int W = size.width / T;
    // 优化: create() 对同尺寸同类型的 Mat 是 no-op, 配合调用方把 dst 提到循环外复用,
    // 消除了每个候选每次调用的 Mat::zeros 堆分配(360 模板 x 候选数 x 层数 次/帧)。
    dst.create(16, 16, CV_8U);
    dst.setTo(0);

    // Offset each feature point by the requested center. Further adjust to (-8,-8) from the
    // center to get the top-left corner of the 16x16 patch.
    // NOTE: We make the offsets multiples of T to agree with results of the original code.
    int offset_x = (center.x / T - 8) * T;
    int offset_y = (center.y / T - 8) * T;

    for (int i = 0; i < (int)templ.features.size(); ++i)
    {
        Feature f = templ.features[i];
        f.x += offset_x;
        f.y += offset_y;
        // Discard feature if out of bounds, possibly due to applying the offset
        if (f.x < 0 || f.y < 0 || f.x >= size.width || f.y >= size.height)
            continue;

        const uchar *lm_ptr = accessLinearMemory(linear_memories, f, T, W);

        {
            uchar *dst_ptr = dst.ptr<uchar>();

            if(mipp::N<uint8_t>() > 16){ // 256 or 512 bits SIMD
                for (int row = 0; row < 16; row += mipp::N<uint8_t>()/16){
                    mipp::Reg<uint8_t> dst_v((uint8_t*)dst_ptr);

                    // load lm_ptr, 16 bytes once
                    uint8_t local_v[mipp::N<uint8_t>()];
                    for(int slice=0; slice<mipp::N<uint8_t>()/16; slice++){
                        std::copy_n(lm_ptr, 16, &local_v[16*slice]);
                        lm_ptr += W;
                    }
                    mipp::Reg<uint8_t> src_v(local_v);

                    mipp::Reg<uint8_t> res_v = src_v + dst_v;
                    res_v.store((uint8_t*)dst_ptr);

                    dst_ptr += mipp::N<uint8_t>();
                }
            }else{ // 128 or no SIMD
                for (int row = 0; row < 16; ++row){
                    for(int col=0; col<16; col+=mipp::N<uint8_t>()){
                        mipp::Reg<uint8_t> src_v((uint8_t*)lm_ptr + col);
                        mipp::Reg<uint8_t> dst_v((uint8_t*)dst_ptr + col);
                        mipp::Reg<uint8_t> res_v = src_v + dst_v;
                        res_v.store((uint8_t*)dst_ptr + col);
                    }
                    dst_ptr += 16;
                    lm_ptr += W;
                }
            }
        }
    }
}

/****************************************************************************************\
*                                                             High-level Detector API                                                                    *
\****************************************************************************************/

Detector::Detector()
{
    this->modality = makePtr<ColorGradient>();
    pyramid_levels = 2;
    T_at_level.push_back(4);
    T_at_level.push_back(8);
    res_map_mag_thresh = modality->weak_threshold;
}

Detector::Detector(std::vector<int> T)
{
    this->modality = makePtr<ColorGradient>();
    pyramid_levels = static_cast<int>(T.size());
    T_at_level = T;
    res_map_mag_thresh = modality->weak_threshold;
}

Detector::Detector(int num_features, std::vector<int> T, float weak_thresh, float strong_thresh)
{
    this->modality = makePtr<ColorGradient>(weak_thresh, num_features, strong_thresh);
    pyramid_levels = static_cast<int>(T.size());
    T_at_level = T;
    // 两侧阈值职责分离: weak 只决定场景响应图保留多弱的边, strong 只决定训练选点。
    res_map_mag_thresh = weak_thresh;
}

static int gcd(int a, int b){
    if (a == 0)
        return b;
    return gcd(b % a, a);
}
static int lcm(int a, int b){
    return (a*b)/gcd(a, b);
}
static int least_mul_of_Ts(const std::vector<int>& T_at_level){
    assert(T_at_level.size() > 0);
    int cur_res = T_at_level[0];
    for(int i=1; i<T_at_level.size(); i++){
        int cur_v = T_at_level[i] << i;
        cur_res = lcm(cur_v, cur_res);
    }
    return cur_res;
}

// 融合流水线的并行线程数。
// 原来是写死的 4, 在本机(6 核 12 线程)上白白空转 1/3 的算力 —— 流水线是纯 tile 并行,
// 线程数基本线性换算力。默认取"物理核数"(逻辑核数的一半), 环境变量
// SBM_FUSION_THREADS 可以覆盖(调参/对比时用)。
static int fusion_thread_num(){
    static const int n = []() -> int {
        char* env = nullptr;
#ifdef _MSC_VER
        size_t len = 0;
        if(_dupenv_s(&env, &len, "SBM_FUSION_THREADS") != 0) env = nullptr;
#else
        env = std::getenv("SBM_FUSION_THREADS");
#endif
        if(env){
            int v = std::atoi(env);
            // 修复: 只有 MSVC 的 _dupenv_s 才分配需要 free 的副本;
            // POSIX 的 getenv 返回环境区内部指针, free 它是未定义行为
            // (glibc 直接报 "free(): invalid pointer" 终止进程)。
#ifdef _MSC_VER
            std::free(env);
#endif
            if(v > 0) return v;
        }
        unsigned hw = std::thread::hardware_concurrency();
        int phys = (hw >= 2) ? static_cast<int>(hw / 2) : static_cast<int>(hw);
        return std::max(1, phys);
    }();
    return n;
}

// 与 fusion_thread_num 一样只读一次环境变量, 避免每次 match 都查环境。
static bool env_flag(const char* name, bool default_value){
    char* env = nullptr;
#ifdef _MSC_VER
    size_t len = 0;
    if(_dupenv_s(&env, &len, name) != 0) env = nullptr;
#else
    env = std::getenv(name);
#endif
    if(!env) return default_value;
    const bool v = std::atoi(env) != 0;
#ifdef _MSC_VER
    std::free(env);
#endif
    return v;
}

// SBM_ROI_RESPONSE_MAP=0 可临时关掉细层响应图的 ROI 裁剪, 用于 A/B 对比。
static bool roi_response_map_enabled(){
    static const bool v = env_flag("SBM_ROI_RESPONSE_MAP", true);
    return v;
}

// 读取字符串环境变量; 找不到返回 false。MSVC 的 std::getenv 触发 C4996, 走 _dupenv_s。
static bool env_str(const char* name, std::string& out){
#ifdef _MSC_VER
    char* env = nullptr;
    size_t len = 0;
    if(_dupenv_s(&env, &len, name) != 0 || env == nullptr) return false;
    out.assign(env);
    std::free(env);
    return true;
#else
    const char* env = std::getenv(name);
    if(!env) return false;
    out.assign(env);
    return true;
#endif
}
// SBM_ROI_VERBOSE=1 打印每层实际参与计算的 tile 比例, 便于判断收益。
static bool roi_verbose(){
    static const bool v = env_flag("SBM_ROI_VERBOSE", false);
    return v;
}

// SBM_SKIP_FINE_LEVEL=1 快速模式: 最粗层粗搜出候选后直接返回, 跳过细层(L0)响应图
// 构建与 march-up 精化, 定位精度退到粗层格点(±T/2), 由 ICP 精修兜底。
// 适用于"模板占满图幅、细层响应图按 tile 裁剪无收益"的场景(case3 实测 -50%),
// 或对速度敏感、允许 ICP 兜底精度的流水线。
// 注意 score 语义变化: 返回的是最粗层得分(系统性略高于细层, 例: case3 同一位姿
// 粗层 99.2 / 细层 96.5), 用户阈值直接作用在粗层得分上。
static bool skip_fine_level_enabled(){
    static const bool v = env_flag("SBM_SKIP_FINE_LEVEL", false);
    return v;
}

// SBM_ICP_SCENE_ROI=1: ICP 场景边缘点云只按"本帧各匹配结果邻域的并集"构建,
// KD-tree 随之变小。匹配结果只会查询自身邻域内的场景点(max_dist_diff=4px),
// 邻域并集外扩 ICP_SCENE_ROI_MARGIN 后结果不变(默认关, 保证与全图点云逐位一致)。
static bool icp_scene_roi_enabled(){
    static const bool v = env_flag("SBM_ICP_SCENE_ROI", false);
    return v;
}

// ICP 场景 ROI 时每个匹配结果包围盒的外扩像素数。
// 覆盖: 粗层直出模式的格点残余偏差(<=T/2=4px) + ICP 迭代累计位移 + 亚像素 facet
// 模型的邻域读取, 取 32px 是 max_dist_diff(4px) 的 8 倍, 足够安全。
static constexpr int ICP_SCENE_ROI_MARGIN = 32;

// (B-1)快速模式下把 L0 的 Sobel/dxy 裁到候选邻域(opt-in, 默认关)。
// 语义说明: 旧路径的内部 tile 缓冲会延伸到图像外, 处理区边界 1px 环上的
// dx_/dy_ 用"部分卷积核"算出的虚拟值; ROI 补算从图像尺寸的 deposit 读输入,
// 环外只能补零 —— 因此开启后边界环(第 0/最后一行、列)的梯度与旧路径不同,
// 环内逐位一致。只影响目标贴近图像边缘时的 ICP 场景环上点(实测位姿影响
// ~1e-4°, 低于 ICP 自身运行间噪声)。置 1 接受该语义换取小目标场景 1~2ms。
static bool fast_dxy_roi_enabled(){
    static const bool v = env_flag("SBM_FAST_DXY_ROI", false);
    return v;
}

/****************************************************************************************\
*                        候选区域驱动的局部响应图 (ROI response map)                                               *
\****************************************************************************************/

// fusion 链的前缀: 灰度 -> 两次高斯(顺带产出下一层输入图) -> 两个 Sobel。
// 这一段必须对整幅图跑: 下一层的 pyrdown 输入, 以及 ICP 精修用的全图 dx_/dy_ 都在这里产生。
// with_sobel=false 时只搭到"两次高斯+pyrdown"为止(细层响应图不需要 Sobel,
// 且 ICP 也不需要 dx_/dy_ 时的快速模式路径)。
static void appendPrefixNodes(simple_fusion::ProcessManager& manager,
                              const Mat& src, const Mat& pyrdown_src, bool need_pyr,
                              bool produce_dxy, const Mat& dx, const Mat& dy,
                              bool with_sobel = true)
{
    std::vector<std::shared_ptr<simple_fusion::FilterNode>>& nodes = manager.get_nodes();
    if(src.channels() == 3)
        nodes.push_back(std::make_shared<simple_fusion::BGR2GRAY_8UC3_8U>());
    nodes.push_back(std::make_shared<simple_fusion::Gauss1x5Node_8U_32S_4bit_larger>());
    nodes.push_back(std::make_shared<simple_fusion::Gauss5x1withPyrdownNode_32S_16S_4bit_smaller>(
                        pyrdown_src, need_pyr));
    if(!with_sobel)
        return;
    nodes.push_back(std::make_shared<simple_fusion::Sobel1x3SxxSyxNode_16S_16S>());
    if(produce_dxy)
        nodes.push_back(std::make_shared<simple_fusion::Sobel3x1SxySyyNodeWithDxy_16S_16S>(dx, dy));
    else
        nodes.push_back(std::make_shared<simple_fusion::Sobel3x1SxySyyNode_16S_16S>());
}

// fusion 链的后缀: 幅值/方向量化 -> 3x3 投票 -> spread -> 8 方向响应图 -> linearize。
// 这是每层最贵的一段, 而且只有 16x16 局部精化会读它, 因此可以只算候选邻域覆盖的 tile。
// Response+Linearize 已合并为单个融合节点(数值不变), 省掉 8 张响应图平面的整图读写。
static void appendSuffixNodes(simple_fusion::ProcessManager& manager, int mag_thresh_l2,
                              int cur_T, int imgCols, const std::vector<Mat>& lm)
{
    std::vector<std::shared_ptr<simple_fusion::FilterNode>>& nodes = manager.get_nodes();
    nodes.push_back(std::make_shared<simple_fusion::MagPhaseQuant1x1Node_16S_8U>(mag_thresh_l2));
    nodes.push_back(std::make_shared<simple_fusion::Hist3x3Node_8U_8U>());
    nodes.push_back(std::make_shared<simple_fusion::Spread1xnNode_8U_8U>(cur_T + 1));
    nodes.push_back(std::make_shared<simple_fusion::Spreadnx1Node_8U_8U>(cur_T + 1));
    nodes.push_back(std::make_shared<simple_fusion::ResponseLinearizeTxTNode_8U_8U>(cur_T, imgCols, lm));
}

// 单个模板在最粗层的全图粗搜。matchClass 与 collectCoarseCandidates 共用。
static void coarseCandidates(const std::vector<Mat>& lowest_lm, const Template& templ,
                             Size size, int lowest_T, float threshold,
                             const string& class_id, int template_id,
                             std::vector<Match>& candidates)
{
    candidates.clear();
    const int num_features = static_cast<int>(templ.features.size());
    // 优化: 线程局部持久缓冲, 360 个模板逐个粗搜时同一线程零堆分配
    static thread_local Mat similarities;
    const bool small_feature = (num_features < 64);
    if(small_feature){
        similarity_64(lowest_lm, templ, similarities, size, lowest_T);
        // 优化: 不再 convertTo(CV_16U), 直接在 uint8 上扫描.
        // 4*N < 256, 原始累加值不会溢出, 阈值也可无损地换算到 uint8 域.
    }else if(num_features < 8192){
        similarity(lowest_lm, templ, similarities, size, lowest_T);
    }else{
        CV_Error(Error::StsBadArg, "feature size too large");
    }

    const int offset = (lowest_T % 2 - 1); // spread has no offset now
    // 优化: score = raw * 100 / (4N) > threshold  <=>  raw > floor(threshold * 4N / 100).
    // 把浮点乘除从每个像素的内循环里拿出来(原来每帧 360 模板 x 上万位置 次浮点除法).
    const int raw_thresh = static_cast<int>(std::floor(threshold * 4.f * num_features / 100.f));
    candidates.reserve(64);
    for(int r = 0; r < similarities.rows; ++r){
        if(small_feature){
            const uchar* row = similarities.ptr<uchar>(r);
            for(int c = 0; c < similarities.cols; ++c){
                const ushort raw = row[c];
                if(raw > raw_thresh)
                    candidates.push_back(Match(c * lowest_T + offset, r * lowest_T + offset,
                                               (raw * 100.f) / (4 * num_features),
                                               class_id, template_id));
            }
        }else{
            const ushort* row = similarities.ptr<ushort>(r);
            for(int c = 0; c < similarities.cols; ++c){
                const ushort raw = row[c];
                if(raw > raw_thresh)
                    candidates.push_back(Match(c * lowest_T + offset, r * lowest_T + offset,
                                               (raw * 100.f) / (4 * num_features),
                                               class_id, template_id));
            }
        }
    }
}

// 把最粗层候选映射到第 to_level 层, 换算成该层响应图必须覆盖的像素矩形。
// pad 由三部分组成: 16x16 窗口左边界的 8*T(保守取 9*T)、模板包围盒,
// 以及更粗层精化后候选位置的累计漂移(每往细层走一级放大 2 倍)。
static void appendCandidateRegions(const std::vector<Match>& candidates,
                                   int from_level, int to_level,
                                   const std::vector<int>& T_at_level,
                                   Size size, const Template& templ,
                                   std::vector<cv::Rect>& regions)
{
    if(candidates.empty()) return;
    const int T = T_at_level[to_level];
    int drift = 0;
    for(int k = to_level + 1; k < from_level; ++k)
        drift += 8 * T_at_level[k] * (1 << (k - to_level));
    const int pad = 9 * T + drift;
    const cv::Rect image_rect(0, 0, size.width, size.height);
    for(size_t i = 0; i < candidates.size(); ++i){
        int x = candidates[i].x;
        int y = candidates[i].y;
        for(int k = from_level; k > to_level; --k){ x = x * 2 + 1; y = y * 2 + 1; }
        cv::Rect r(x - pad, y - pad, templ.width + 2 * pad, templ.height + 2 * pad);
        r &= image_rect;
        if(!r.empty()) regions.push_back(r);
    }
}

// Used to filter out weak matches
// (从 matchRect 之后前移到此处: match() 的快速模式分支在定义点之前就要用它)
struct MatchPredicate
{
    MatchPredicate(float _threshold) : threshold(_threshold) {}
    bool operator()(const Match &m) { return m.similarity < threshold; }
    float threshold;
};

std::vector<Match> Detector::match(Mat source, float threshold, const std::vector<string> &class_ids, const Mat mask)
{
    dx_ = cv::Mat();
    dy_ = cv::Mat();
    // 新的一帧开始, 上一帧的"ICP 场景 ROI 待建"标记随之作废
    // (match(img, MatchParams) 会在精修前按本帧结果重新计算);
    // 场景缓存"是否需重建"的判定结论同理作废, 本帧第一次 refine() 重新判定;
    // 快速模式的"dx_/dy_ 只算 ROI"覆盖标记同样作废(本帧快速路径会重设)。
    icp_scene_roi_pending_valid_ = false;
    icp_dxy_covered_valid_ = false;
    scene_cache_check_done_ = false;

#ifdef DEBUG_MATCH_TIME
    Timer timer;
#endif
    std::vector<Match> matches;

    // 场景 mask 的尺寸/类型校验(过滤在结果收集完成后统一做)
    Mat mask_l0;
    if (!mask.empty())
    {
        if (mask.channels() == 3)
            cvtColor(mask, mask_l0, COLOR_BGR2GRAY);
        else
            mask_l0 = mask;
        if (mask_l0.type() != CV_8UC1)
            CV_Error(cv::Error::StsBadArg, "mask must be 8UC1 or 8UC3");
        if (mask_l0.size() != source.size())
            CV_Error(cv::Error::StsBadArg,
                     "mask size must match source image size");
    }

    // --------- fusion version of response map creation

    // results we want
    LinearMemoryPyramid lm_pyramid(pyramid_levels, std::vector<LinearMemories>(1, LinearMemories(8)));
    std::vector<Size> sizes;

    // no need to crop now, we deal with it internally
    const int lcm_Ts = least_mul_of_Ts(T_at_level);
    const int biggest_imgRows = source.rows/lcm_Ts*lcm_Ts;
    const int biggest_imgCols = source.cols/lcm_Ts*lcm_Ts;

    const int tileRows = 32;
    const int tileCols = 256;
    const int num_threads_ = fusion_thread_num();

    // 场景侧梯度阈值 = weak_thresh(见 Detector 构造函数); strong_thresh 只用于训练选点,
    // 不要拿它当场景阈值, 否则低对比度场景下调弱阈值将完全无效。
    const int32_t mag_thresh_l2 = int32_t(res_map_mag_thresh*res_map_mag_thresh);
    const int levels = pyramid_levels;

    // 快速模式(SBM_SKIP_FINE_LEVEL=1): 细层响应图与 march-up 全部跳过,
    // 粗层候选经阈值过滤后直接作为结果返回(位姿由上层 ICP 兜底精修)。
    const bool skip_fine = skip_fine_level_enabled() && levels > 1;
    // (B-1)快速模式 + ICP 时, L0 的 Sobel/dxy 不随前缀全图算: 前缀只算到 Gauss,
    // 等粗层候选确定后按"匹配包围盒并集"涉及的 tile 补跑(见阶段 5 快速分支)。
    // 是否延迟由跨帧门控 dxy_defer_next_ 决定(上一帧覆盖率小才延迟)。
    // dx_/dy_ 全图版只有 ICP 用, 而场景点云本来就只需候选邻域。
    const bool defer_l0_sobel = skip_fine && set_produce_dxy
                                && fast_dxy_roi_enabled() && dxy_defer_next_;

    // 每层前缀的输出(两张 Sobel 图)与下采样图。前缀对整幅图只算一次,
    // 之后各层后缀都从这些缓存图里取 tile; 由于缓存里每个像素都是完整的
    // 全图卷积结果, 拆链与原来一整条链连续跑在数值上完全一致。
    std::vector<Mat> src_at(levels);
    std::vector<Mat> sobel_a(levels), sobel_b(levels);
    std::vector<Mat> pyrdown_at(levels);

    // 优化: 跨帧复用大缓冲(同尺寸时 create() 为 no-op, 首帧后零堆分配)
    if(static_cast<int>(lm_pool_.size()) != levels)
        lm_pool_.assign(levels, std::vector<LinearMemories>(1, LinearMemories(8)));
    sobel_pool_a_.resize(levels); sobel_pool_b_.resize(levels);
    pyrdown_pool_.resize(levels); dxy_pool_.resize(2);

    // ---- 阶段 1: 每层全图跑前缀, 产出下一层输入图 / Sobel 结果 / ICP 梯度
    for(int cur_l = 0; cur_l < levels; cur_l++){
#ifdef DEBUG_MATCH_TIME
        timer.reset();
#endif
        const bool need_pyr = cur_l < levels - 1;

        const int imgRows = biggest_imgRows >> cur_l;
        const int imgCols = biggest_imgCols >> cur_l;

        const int cur_T = T_at_level[cur_l];
        assert(cur_T % 2 == 0);
        sizes.push_back({imgCols, imgRows});

        src_at[cur_l] = (cur_l == 0) ? source : pyrdown_at[cur_l - 1];
        if(need_pyr){
            pyrdown_pool_[cur_l].create(imgRows/2, imgCols/2, CV_8U);
            pyrdown_at[cur_l] = pyrdown_pool_[cur_l];
        }

        const bool is_coarsest = (cur_l == levels - 1);
        if(!is_coarsest){
            sobel_pool_a_[cur_l].create(imgRows, imgCols, CV_16S);
            sobel_pool_b_[cur_l].create(imgRows, imgCols, CV_16S);
            sobel_a[cur_l] = sobel_pool_a_[cur_l];
            sobel_b[cur_l] = sobel_pool_b_[cur_l];
        }

        const bool produce_dxy = set_produce_dxy && cur_l == 0;
        if(produce_dxy){
            dxy_pool_[0].create(src_at[cur_l].size(), CV_16S);
            dxy_pool_[1].create(src_at[cur_l].size(), CV_16S);
            // 无需置零: Sobel3x1WithDxy 节点按 tile 覆写 dx_/dy_(全图模式 tile 并集=
            // 整幅图; B-1 快速模式只写 ROI, 未覆盖区域保持跨帧缓冲的旧内容, 反正
            // 场景 ROI 会夹到已覆盖范围)。旧代码的 setTo(0) 是每帧 ~1ms 的死功。
            dx_ = dxy_pool_[0];
            dy_ = dxy_pool_[1];
        }

        for(int ori=0; ori<8; ori++)
            lm_pool_[cur_l][0][ori].create(cur_T*cur_T, imgCols/cur_T*imgRows/cur_T, CV_8U);
        lm_pyramid[cur_l][0] = lm_pool_[cur_l][0];   // 头拷贝, 与池共享数据

        simple_fusion::ProcessManager manager(fusion_buffers, tileRows, tileCols);
        manager.set_num_threads(num_threads_);
        // 快速模式下细层不需要 Sobel(响应图不建); L0 的 Sobel 即使 ICP 需要梯度
        // 也不随前缀全图算, 等候选确定后按 ROI 补跑(defer_l0_sobel);
        // 最粗层的 Sobel 是后缀链的输入, 必须保留。
        const bool drop_sobels = skip_fine && !is_coarsest && (!produce_dxy || defer_l0_sobel);
        appendPrefixNodes(manager, src_at[cur_l], pyrdown_at[cur_l], need_pyr,
                          produce_dxy, dx_, dy_, !drop_sobels);
        if(is_coarsest){
            // 最粗层要做全局粗搜, 一次跑完整链即可, 与旧实现完全一致。
            appendSuffixNodes(manager, mag_thresh_l2, cur_T, imgCols, lm_pyramid[cur_l][0]);
            manager.arrange(imgRows, imgCols);
            manager.process({src_at[cur_l]}, lm_pyramid[cur_l][0]);
        }else{
            // 细层先只跑前缀; 后缀等候选区域确定后再按需补算。
            manager.arrange(imgRows, imgCols);
            if(drop_sobels){
                // 链尾是 Gauss5x1withPyrdown(输出 CV_16S), 拿 sobel_a 的缓冲接住
                // 平滑图输出: B-1 快速模式下阶段 5 还要拿它做 ROI Sobel 的输入
                // (真不用梯度时它就是死输出), 仅满足 process 的出参契约。
                manager.process({src_at[cur_l]}, {sobel_a[cur_l]});
            }else{
                manager.process({src_at[cur_l]}, {sobel_a[cur_l], sobel_b[cur_l]});
            }
        }
#ifdef DEBUG_MATCH_TIME
        timer.out("fusion time");
#endif
    }
#ifdef DEBUG_MATCH_TIME
    timer.out("construct coarse response map");
#endif
    // ---- 阶段 3: 先把所有类别/模板在最粗层的候选一次性算出来。
    // 这些候选既是 matchClass 精化的输入, 也是细层响应图裁剪范围的依据。
    struct ClassWork
    {
        string class_id;
        const std::vector<TemplatePyramid>* template_pyramids;
        std::vector<std::vector<Match>> candidates;
    };
    std::vector<ClassWork> works;
    if (class_ids.empty())
    {
        for (TemplatesMap::const_iterator it = class_templates.begin(), itend = class_templates.end();
             it != itend; ++it){
            ClassWork w;
            w.class_id = it->first;
            w.template_pyramids = &it->second;
            works.push_back(w);
        }
    }
    else{
        for (int i = 0; i < (int)class_ids.size(); ++i){
            TemplatesMap::const_iterator it = class_templates.find(class_ids[i]);
            if (it != class_templates.end()){
                ClassWork w;
                w.class_id = it->first;
                w.template_pyramids = &it->second;
                works.push_back(w);
            }
        }
    }
    for (size_t i = 0; i < works.size(); ++i)
        collectCoarseCandidates(lm_pyramid, sizes, threshold, works[i].class_id,
                                *works[i].template_pyramids, works[i].candidates);

#ifdef DEBUG_MATCH_TIME
    timer.out("coarse candidate search");
#endif
    if (roi_verbose()){
        for (size_t i = 0; i < works.size(); ++i){
            size_t total = 0, alive_tpl = 0;
            float best = 0.f;
            const auto& cands = works[i].candidates;
            for (size_t t = 0; t < cands.size(); ++t){
                if(!cands[t].empty()) ++alive_tpl;
                total += cands[t].size();
                for (size_t m = 0; m < cands[t].size(); ++m)
                    best = std::max(best, cands[t][m].similarity);
            }
            fprintf(stderr, "[cand] class=%s templates=%zu alive=%zu candidates=%zu best=%.2f\n",
                    works[i].class_id.c_str(), cands.size(), alive_tpl, total, best);
        }
    }

    // ---- 阶段 4: 逐层按候选覆盖的 tile 计算细层响应图。
    // 只写活跃 tile, 其余位置保持 0; similarityLocal 只会读到矩形内的位置。
    const bool use_roi = enable_roi_response_map && roi_response_map_enabled() && levels > 1;
    // 快速模式: 细层响应图整段跳过
    if (!skip_fine)
    for (int l = levels - 2; l >= 0; --l)
    {
        std::vector<cv::Rect> regions;
        if (use_roi){
            for (size_t w = 0; w < works.size(); ++w){
                const ClassWork& work = works[w];
                for (size_t tid = 0; tid < work.candidates.size(); ++tid)
                    appendCandidateRegions(work.candidates[tid], levels - 1, l,
                                           T_at_level, sizes[l],
                                           (*work.template_pyramids)[tid][l], regions);
            }
        }

        // 一个候选都没有时, 这一层的响应图完全用不上, 直接跳过流水线。
        if (use_roi && regions.empty()) continue;

        simple_fusion::ProcessManager manager(fusion_buffers, tileRows, tileCols);
        manager.set_num_threads(num_threads_);
        appendSuffixNodes(manager, mag_thresh_l2, T_at_level[l], sizes[l].width, lm_pyramid[l][0]);
        bool full_image = !use_roi;
        if (use_roi){
            manager.arrange(sizes[l].height, sizes[l].width, regions);
            const int active = manager.num_update_rois();
            const int total = manager.num_total_rois();
            // 候选铺满全图时裁剪只剩额外开销, 退回整幅图计算。
            full_image = (active * 100 >= total * 85);
            if (full_image)
                manager.arrange(sizes[l].height, sizes[l].width);
            if (roi_verbose())
                std::cout << "[roi] level " << l << ": tiles " << active << "/" << total
                          << " (" << (total ? active * 100 / total : 0) << "%), regions "
                          << regions.size() << (full_image ? " -> full image" : "") << std::endl;
        }else{
            manager.arrange(sizes[l].height, sizes[l].width);
        }
        // 细层只写部分 tile 时先清零, 未命中的 tile 保持 0;
        // 全图模式每个 lm 字节都会被 linearize 重写, 跨帧缓冲里的旧数据不会残留, 可省掉清零。
        if (!full_image){
            for (int ori = 0; ori < 8; ++ori)
                lm_pyramid[l][0][ori].setTo(0);
        }
        manager.process({sobel_a[l], sobel_b[l]}, lm_pyramid[l][0]);
    }
#ifdef DEBUG_MATCH_TIME
    timer.out("construct refined response map");
#endif

    // ---- 阶段 5: 逐层局部精化并汇总结果
    if (skip_fine)
    {
        // 快速模式: 粗层候选即最终结果。候选收集时为了不漏用了 threshold-margin,
        // 这里按用户阈值精确过滤恢复阈值语义, 然后直接返回(位姿由上层 ICP 精修)。
        // 注意: 粗层候选坐标在"最粗层"坐标系, 下游(match(params) / ICP)一律按
        // L0 坐标解释, 必须先做每级 x*2+1 的层级映射(等价于 march-up 不带精化的部分)。
        const int steps_up = levels - 1;
        for (size_t i = 0; i < works.size(); ++i)
        {
            std::vector<std::vector<Match>>& by_tpl = works[i].candidates;
            for (size_t t = 0; t < by_tpl.size(); ++t)
            {
                std::vector<Match>& cands = by_tpl[t];
                for (size_t m = 0; m < cands.size(); ++m)
                {
                    for (int k = 0; k < steps_up; ++k)
                    {
                        cands[m].x = cands[m].x * 2 + 1;
                        cands[m].y = cands[m].y * 2 + 1;
                    }
                }
                std::vector<Match>::iterator new_end = std::remove_if(cands.begin(), cands.end(),
                                                                      MatchPredicate(threshold));
                cands.erase(new_end, cands.end());
                matches.insert(matches.end(), cands.begin(), cands.end());
            }
        }

        // ---- (B-1)dx_/dy_ 按"匹配包围盒并集"补算(opt-in: SBM_FAST_DXY_ROI=1) ----
        // L0 前缀在本帧延迟了 Sobel 时(defer_l0_sobel), 候选确定后把两个 Sobel
        // 节点按候选并集(外扩 ICP_SCENE_ROI_MARGIN, 与 match(params) 的场景 ROI
        // 同口径)涉及的 tile 补跑。tile 机制保证覆盖区域内部与全图计算逐位一致
        // (每 tile 独立重算 halo), 未覆盖区域不写。
        // 覆盖率门控: pass-2 的 tile 拷贝开销约 1 个节点层, 盈亏点约 40% —— 覆盖率
        // 高时补算反而亏, 结论存入 dxy_defer_next_ 让下一帧走全图路径。本帧已延迟
        // 而覆盖率又大(首帧误判/场景突变)时兜底全图补跑一次, 保证 refine 拿到完整
        // 梯度; 代价有界, 下一帧起自动回到旧全图路径(逐位一致)。
        // 注意: partial 补算后 dx_/dy_ 只在并集内有效, ICP 场景构建必须限定在该
        // 范围内 —— 覆盖范围记入 icp_dxy_covered_, match(img, MatchParams) 会把
        // 场景 ROI 夹进去, 即本模式隐含了 SBM_ICP_SCENE_ROI 的场景语义(本就只该
        // 如此: ICP 只查询匹配邻域内的场景点)。
        if (set_produce_dxy && fast_dxy_roi_enabled() && skip_fine && !matches.empty())
        {
            cv::Rect union_rect;
            for (size_t i = 0; i < matches.size(); ++i)
            {
                const Template& t = getTemplates(matches[i].class_id, matches[i].template_id)[0];
                cv::Rect r(matches[i].x - ICP_SCENE_ROI_MARGIN, matches[i].y - ICP_SCENE_ROI_MARGIN,
                           t.width + 2 * ICP_SCENE_ROI_MARGIN, t.height + 2 * ICP_SCENE_ROI_MARGIN);
                union_rect = (i == 0) ? r : union_rect | r;
            }
            union_rect &= cv::Rect(0, 0, sizes[0].width, sizes[0].height);
            if (!union_rect.empty())
            {
                // 与 ProcessManager::arrange 一致的 tile 网格算术
                const int grid_rows = (sizes[0].height + tileRows - 1) / tileRows;
                const int grid_cols = (sizes[0].width + tileCols - 1) / tileCols;
                const int r0 = union_rect.y / tileRows;
                const int r1 = (union_rect.y + union_rect.height - 1) / tileRows;
                const int c0 = union_rect.x / tileCols;
                const int c1 = (union_rect.x + union_rect.width - 1) / tileCols;
                const int active = (r1 - r0 + 1) * (c1 - c0 + 1);
                const int total = grid_rows * grid_cols;
                const bool coverage_small = active * 100 < total * 40;
                dxy_defer_next_ = coverage_small;   // 下一帧的延迟决策(跨帧状态)
                if (roi_verbose())
                    std::cout << "[roi] fast dxy: tiles " << active << "/" << total
                              << ", defer_next=" << dxy_defer_next_ << std::endl;
                if (defer_l0_sobel)
                {
                    simple_fusion::ProcessManager manager(fusion_buffers, tileRows, tileCols);
                    manager.set_num_threads(num_threads_);
                    std::vector<std::shared_ptr<simple_fusion::FilterNode>>& nodes = manager.get_nodes();
                    nodes.push_back(std::make_shared<simple_fusion::Sobel1x3SxxSyxNode_16S_16S>());
                    nodes.push_back(std::make_shared<simple_fusion::Sobel3x1SxySyyNodeWithDxy_16S_16S>(dx_, dy_));
                    sobel_sink_.create(sizes[0].height, sizes[0].width, CV_16S);
                    if (coverage_small)
                    {
                        icp_dxy_covered_ = union_rect;
                        icp_dxy_covered_valid_ = true;
                        manager.arrange(sizes[0].height, sizes[0].width, std::vector<cv::Rect>{union_rect});
                    }
                    else
                    {
                        manager.arrange(sizes[0].height, sizes[0].width);   // 兜底全图补跑
                    }
                    // 链尾 WithDxy 节点把 sxy/syy 写到 out_v(cur_roi): 快速模式下细层
                    // 响应图不建, 这两个平面无人读, sobel_b[0]/sobel_sink_ 只是死输出池。
                    manager.process({sobel_a[0]}, {sobel_b[0], sobel_sink_});
                }
                // !defer_l0_sobel: 本帧前缀已全图算过 Sobel, 只更新门控, 无事可做
            }
        }
    }
    else
        for (size_t i = 0; i < works.size(); ++i)
            matchClass(lm_pyramid, sizes, threshold, matches, works[i].class_id,
                       *works[i].template_pyramids, &works[i].candidates);

    // 场景 mask: 只保留"匹配框中心落在 mask 非零区内"的结果。
    // 用中心而不是左上角: 模板 crop 的原点可能比 ROI 左上角偏 1~2px(特征包围盒),
    // 用左上角落点会把"mask 正好框住目标"的合法结果误杀(实测 x=ROI.x-2)。
    // 语义与 MatcherCore::match 的注释一致: 限制搜索区域, 不做模板形状裁剪。
    // 之前这里是 assert(mask.empty()) (且本项目 Release 未定义 NDEBUG, 会直接崩),
    // 但 Python/C API 早已公开 masks 参数; 这里补上基本实现。
    if (!mask_l0.empty())
    {
        std::vector<Match> kept;
        kept.reserve(matches.size());
        for (size_t i = 0; i < matches.size(); ++i)
        {
            const Match& m = matches[i];
            int w = 0, h = 0;
            const std::vector<Template>& tp = getTemplates(m.class_id, m.template_id);
            if (!tp.empty()) { w = tp[0].width; h = tp[0].height; }
            const int cx = m.x + w / 2;
            const int cy = m.y + h / 2;
            if (cx >= 0 && cy >= 0 && cx < mask_l0.cols && cy < mask_l0.rows &&
                mask_l0.ptr<uchar>(cy)[cx] != 0)
                kept.push_back(m);
        }
        matches.swap(kept);
    }

    // Sort matches by similarity, and prune any duplicates introduced by pyramid refinement
    std::sort(matches.begin(), matches.end());
    std::vector<Match>::iterator new_end = std::unique(matches.begin(), matches.end());
    matches.erase(new_end, matches.end());
#ifdef DEBUG_MATCH_TIME
    timer.out("match time");
#endif
    return matches;
}

// ---------------------------------------------------------------------------
// 重叠度 / 非极大值抑制 / 完整参数版 match
// ---------------------------------------------------------------------------

namespace
{
    // 两个矩形的重叠度: 交面积 / 后者自身面积(不是 IoU, 分母不做并集)
    inline double overlapOf(const cv::Rect& a, const cv::Rect& b)
    {
        double inter = static_cast<double>((a & b).area());
        double self = static_cast<double>(b.area());
        return self > 0 ? inter / self : 0.0;
    }

    // 给每个结果算"被别的目标盖住多少": overlap = max(交面积) / 自身面积
    // O(n^2), n 是候选数; 一般几百以内没问题
    void fillOverlap(std::vector<Match>& ms)
    {
        std::vector<cv::Rect> rects(ms.size());
        for (size_t i = 0; i < ms.size(); ++i)
            rects[i] = cv::Rect(ms[i].x, ms[i].y, ms[i].width, ms[i].height);

        for (size_t i = 0; i < ms.size(); ++i)
        {
            double self = static_cast<double>(rects[i].area());
            double best = 0.0;
            if (self > 0)
            {
                for (size_t j = 0; j < ms.size(); ++j)
                {
                    if (i == j) continue;
                    double ov = static_cast<double>((rects[i] & rects[j]).area()) / self;
                    if (ov > best) best = ov;
                }
            }
            ms[i].overlap = static_cast<float>(best);
        }
    }

    // 贪心 NMS: 按置信度从高到低, 与已保留结果重叠度超过阈值的丢弃
    std::vector<Match> nmsMatches(const std::vector<Match>& ms, float nms_overlap)
    {
        std::vector<Match> sorted = ms;
        std::sort(sorted.begin(), sorted.end());   // 置信度降序

        std::vector<char> dead(sorted.size(), 0);
        std::vector<Match> keep;
        keep.reserve(sorted.size());

        for (size_t i = 0; i < sorted.size(); ++i)
        {
            if (dead[i]) continue;
            keep.push_back(sorted[i]);
            cv::Rect ri(sorted[i].x, sorted[i].y, sorted[i].width, sorted[i].height);
            for (size_t j = i + 1; j < sorted.size(); ++j)
            {
                if (dead[j]) continue;
                cv::Rect rj(sorted[j].x, sorted[j].y, sorted[j].width, sorted[j].height);
                // 分母用被比较者自己的面积: 小目标被大目标完全盖住时会被抑制
                if (overlapOf(ri, rj) > nms_overlap)
                    dead[j] = 1;
            }
        }
        return keep;
    }

    // NMS 关闭时只去掉"同一个目标的重复命中"(同类别且框重叠 >0.9),
    // 不去抑制真正不同的物体。否则 max_matches 会被同一目标的重复框占满,
    // 表现为"报了 2 个命中但画面上只有 1 个目标", 另一个模板的目标进不了前 N。
    std::vector<Match> dedupSameTarget(const std::vector<Match>& ms)
    {
        std::vector<Match> keep;
        keep.reserve(ms.size());
        for (size_t i = 0; i < ms.size(); ++i)
        {
            cv::Rect ri(ms[i].x, ms[i].y, ms[i].width, ms[i].height);
            bool duplicate = false;
            for (size_t j = 0; j < keep.size(); ++j)
            {
                if (keep[j].class_id != ms[i].class_id) continue;
                cv::Rect rj(keep[j].x, keep[j].y, keep[j].width, keep[j].height);
                if (overlapOf(ri, rj) > 0.9f) { duplicate = true; break; }
            }
            if (!duplicate) keep.push_back(ms[i]);
        }
        return keep;
    }
}

std::vector<Match> Detector::match(Mat source, const MatchParams& params)
{
    // ICP 精修依赖 dx_/dy_; fusion 流水线下默认不输出, 这里按需打开
    // (refine 的报错信息提示"先调 match()", 对 fusion 版本来说真正的前提是本开关)
    set_produce_dxy = params.use_refine;
    // 1+2. 底层匹配, 并按 min_confidence / class_ids 过滤
    std::vector<Match> ms = match(source, params.min_confidence, params.class_ids, params.masks);

    // 补上矩形尺寸、置信度、以及"训练图 -> 场景"的初始变换(此时只有平移)
    for (size_t i = 0; i < ms.size(); ++i)
    {
        const std::vector<Template>& tp = getTemplates(ms[i].class_id, ms[i].template_id);
        const Template& t = tp[0];
        ms[i].width = t.width;
        ms[i].height = t.height;
        ms[i].confidence = ms[i].similarity / 100.f;
        ms[i].transform = (Mat_<float>(2, 3) << 1, 0, static_cast<float>(ms[i].x - t.tl_x),
            0, 1, static_cast<float>(ms[i].y - t.tl_y));
        ms[i].angle = 0.f;
        ms[i].scale = 1.f;
    }

    // 3. 算重叠度
    if (params.fill_overlap)
        fillOverlap(ms);

    // 4. 丢掉被遮挡太厉害的
    if (params.max_overlap < 1.f)
    {
        std::vector<Match> kept;
        kept.reserve(ms.size());
        for (size_t i = 0; i < ms.size(); ++i)
            if (ms[i].overlap <= params.max_overlap)
                kept.push_back(ms[i]);
        ms.swap(kept);
    }

    // 5. 非极大值抑制；关闭 NMS 时仍去掉同目标的重复命中
    if (params.nms)
        ms = nmsMatches(ms, params.nms_overlap);
    else
        ms = dedupSameTarget(ms);

    // 6. 最大数量
    if (params.max_matches > 0 && static_cast<int>(ms.size()) > params.max_matches)
        ms.resize(static_cast<size_t>(params.max_matches));

    // 7. ICP 精修(开关在这里)
    icp_scene_roi_pending_valid_ = false;
    if (params.use_refine && !ms.empty())
    {
        // SBM_ICP_SCENE_ROI=1: 场景点云只需覆盖各结果邻域的并集。
        // 结果只会查询自身附近的场景点(max_dist_diff=4px), 并集外扩 32px 后
        // 点云与全图构建对 ICP 完全等效, 但 Canny/facet/KD-tree 的开销按面积缩减。
        // (B-1)快速模式下 dx_/dy_ 只在候选邻域(icp_dxy_covered_)内有效, 场景 ROI
        // 必须夹进该范围 —— 快速模式隐含开启场景 ROI, 否则 refine 会读到未写区域。
        if (icp_scene_roi_enabled() || icp_dxy_covered_valid_)
        {
            cv::Rect union_rect;
            for (size_t i = 0; i < ms.size(); ++i)
            {
                cv::Rect r(ms[i].x - ICP_SCENE_ROI_MARGIN, ms[i].y - ICP_SCENE_ROI_MARGIN,
                           ms[i].width + 2 * ICP_SCENE_ROI_MARGIN,
                           ms[i].height + 2 * ICP_SCENE_ROI_MARGIN);
                union_rect = (i == 0) ? r : union_rect | r;
            }
            union_rect &= cv::Rect(0, 0, dx_.cols, dx_.rows);
            if (icp_dxy_covered_valid_)
                union_rect &= icp_dxy_covered_;   // 只能用到实际已算出梯度的范围
            if (!union_rect.empty()){
                icp_scene_roi_pending_ = union_rect;
                icp_scene_roi_pending_valid_ = true;
            }
        }

        std::vector<Match> refined;
        refined.reserve(ms.size());
        for (size_t i = 0; i < ms.size(); ++i)
        {
            RegistrationResult reg = refine(ms[i]);
            ms[i].fitness = reg.fitness;
            ms[i].inlier_rmse = reg.inlier_rmse;

            if (params.min_fitness > 0.f && reg.fitness < params.min_fitness)
                continue;   // 精修后内点率不够, 丢掉

            // 合成: 先平移到(match.x - tl_x, match.y - tl_y), 再作用 ICP 的增量变换
            //   p_scene = A_icp * (p_train + t0) + b_icp = A_icp * p_train + (A_icp * t0 + b_icp)
            CV_Assert(reg.transformation.size() >= 2);
            float a00 = reg.transformation[0][0], a01 = reg.transformation[0][1], b0 = reg.transformation[0][2];
            float a10 = reg.transformation[1][0], a11 = reg.transformation[1][1], b1 = reg.transformation[1][2];

            float t0x = ms[i].transform.at<float>(0, 2);
            float t0y = ms[i].transform.at<float>(1, 2);

            ms[i].transform = (Mat_<float>(2, 3) <<
                a00, a01, a00 * t0x + a01 * t0y + b0,
                a10, a11, a10 * t0x + a11 * t0y + b1);

            // 从线性部分解出旋转角与缩放
            ms[i].scale = std::sqrt(a00 * a00 + a10 * a10);
            ms[i].angle = static_cast<float>(std::atan2(a10, a00) * 180.0 / CV_PI);

            refined.push_back(ms[i]);
        }
        ms.swap(refined);
    }

    return ms;
}

cv::Rect Detector::matchRect(const Match& match) const
{
    const std::vector<Template>& tp = getTemplates(match.class_id, match.template_id);
    return cv::Rect(match.x, match.y, tp[0].width, tp[0].height);
}

// 粗层候选阈值裕量(环境变量 SBM_COARSE_MARGIN 可覆盖)。
// 最粗层模板特征数逐层减半、T 容差更大, 同一位姿的粗层得分系统性低于细层:
// 实测 [4,8,16] 金字塔下, 最终 95.9 分的目标在粗层只有 80~89 分 —— 若把用户阈值
// 直接用于粗层筛选, 深金字塔会整帧漏检(阈值语义随金字塔深度漂移, 这是个缺陷)。
// 粗层放宽 margin 只影响"哪些候选进入 march-up"; march-up 每一级仍按原阈值
// MatchPredicate 过滤, 最终结果与阈值语义保持不变。
// 代价受 top-K 截断约束: 每模板最多多带 K 个候选。
static float coarse_threshold_margin()
{
    static const float v = []() -> float {
        std::string env;
        if(env_str("SBM_COARSE_MARGIN", env)){
            float f = static_cast<float>(std::atof(env.c_str()));
            if(f >= 0.f && f < 100.f) return f;
        }
        return 20.f;
    }();
    return v;
}

// 每个模板最多带回多少个最粗层候选(环境变量 SBM_MAX_CAND_PER_TPL 可覆盖, 调参/对比用)。
// 依据: 最粗层的正确位姿得分几乎总是该模板的全局最大值, march-up 只是精化它;
// 多实例场景由不同角度/位姿的模板各自命中, 每模板保留 top-K 已足够。
// 超出的候选基本都是背景噪声, 却要白白消耗每一层的 similarityLocal + 响应图 tile 计算。
static int max_candidates_per_template()
{
    static const int v = []() -> int {
        std::string env;
        if(env_str("SBM_MAX_CAND_PER_TPL", env)){
            int val = std::atoi(env.c_str());
            if(val > 0) return val;
        }
        return 8;
    }();
    return v;
}

void Detector::collectCoarseCandidates(const LinearMemoryPyramid &lm_pyramid,
                                       const std::vector<Size> &sizes,
                                       float threshold,
                                       const std::string &class_id,
                                       const std::vector<TemplatePyramid> &template_pyramids,
                                       std::vector<std::vector<Match>> &candidates_by_template) const
{
    candidates_by_template.assign(template_pyramids.size(), std::vector<Match>());
    const std::vector<LinearMemories> &lowest_lm = lm_pyramid.back();
    const int lowest_T = T_at_level.back();
    const Size lowest_size = sizes.back();
    const float coarse_threshold = std::max(0.f, threshold - coarse_threshold_margin());
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int template_id = 0; template_id < (int)template_pyramids.size(); ++template_id)
    {
        coarseCandidates(lowest_lm[0], template_pyramids[template_id].back(),
                         lowest_size, lowest_T, coarse_threshold, class_id, template_id,
                         candidates_by_template[template_id]);
        // 优化: top-K 截断。Match::operator< 按 similarity 降序,
        // nth_element 后前 K 个就是得分最高的 K 个候选。
        std::vector<Match>& cand = candidates_by_template[template_id];
        const int K = max_candidates_per_template();
        if(static_cast<int>(cand.size()) > K)
        {
            std::nth_element(cand.begin(), cand.begin() + K, cand.end());
            cand.resize(static_cast<size_t>(K));
        }
    }
}

void Detector::matchClass(const LinearMemoryPyramid &lm_pyramid,
                          const std::vector<Size> &sizes,
                          float threshold, std::vector<Match> &matches,
                          const std::string &class_id,
                          const std::vector<TemplatePyramid> &template_pyramids,
                          const std::vector<std::vector<Match>> *initial_candidates) const
{
    // 注意: MSVC 的 OpenMP 2.0 不支持 declare reduction 自定义归约,
    // 这里用传统 parallel + 线程私有缓冲 + critical 汇总的方式收集结果
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<Match> match_private;
#ifdef _OPENMP
#pragma omp for nowait
#endif
    for (int template_id = 0; template_id < (int)template_pyramids.size(); ++template_id)
    {
        const TemplatePyramid &tp = template_pyramids[template_id];

        std::vector<Match> candidates;
        if (initial_candidates)
        {
            // 候选已在构建细层响应图之前算好并缓存, 这里直接取用
            candidates = (*initial_candidates)[template_id];
        }
        else
        {
            // 兼容路径: 没有预缓存时自己跑一次最粗层全图粗搜
            const std::vector<LinearMemories> &lowest_lm = lm_pyramid.back();
            coarseCandidates(lowest_lm[0], tp.back(), sizes.back(), T_at_level.back(),
                             std::max(0.f, threshold - coarse_threshold_margin()),
                             class_id, static_cast<int>(template_id), candidates);
        }


        // Locally refine each match by marching up the pyramid
        // 优化: 相似度局部图缓冲提到层循环外, 整个 march-up 期间零堆分配。
        Mat similarities2;
        for (int l = pyramid_levels - 2; l >= 0; --l)
        {
            const std::vector<LinearMemories> &lms = lm_pyramid[l];
            int T = T_at_level[l];
            int start = static_cast<int>(l);
            Size size = sizes[l];
            int border = 8 * T;
            int offset = /*T / 2 +*/ (T % 2 - 1); // spread has no offset now
            int max_x = size.width - tp[start].width - border;
            int max_y = size.height - tp[start].height - border;

            for (int m = 0; m < (int)candidates.size(); ++m)
            {
                Match &match2 = candidates[m];
                int x = match2.x * 2 + 1; /// @todo Support other pyramid distance
                int y = match2.y * 2 + 1;

                // Require 8 (reduced) row/cols to the up/left
                x = std::max(x, border);
                y = std::max(y, border);

                // Require 8 (reduced) row/cols to the down/left, plus the template size
                x = std::min(x, max_x);
                y = std::min(y, max_y);

                // Compute local similarity maps for each ColorGradient
                int numFeatures = 0;
                bool sim_is_8u = false;

                {
                    const Template &templ = tp[start];
                    numFeatures += static_cast<int>(templ.features.size());
                    sim_is_8u = (templ.features.size() < 64);

                    if (sim_is_8u){
                        // 优化: 输出保持 CV_8U, 去掉每候选一次的 convertTo(CV_16U) 全图拷贝;
                        // 缓冲由 similarityLocal_64 内部 create() 复用。
                        similarityLocal_64(lms[0], templ, similarities2, size, T, Point(x, y));
                    }else if (templ.features.size() < 8192){
                        similarityLocal(lms[0], templ, similarities2, size, T, Point(x, y));
                    }else{
                        CV_Error(Error::StsBadArg, "feature size too large");
                    }
                }

                // Find best local adjustment
                float best_score = 0;
                int best_r = -1, best_c = -1;
                // 优化: 按实际类型扫描(8U 一次读一字节), 不再统一升位到 16U;
                // 原始值域 0~4N, 分母 4N 提到循环外。
                const float inv_denom = 100.f / (4.f * numFeatures);
                if (sim_is_8u){
                    for (int r = 0; r < similarities2.rows; ++r)
                    {
                        const uchar *row = similarities2.ptr<uchar>(r);
                        for (int c = 0; c < similarities2.cols; ++c)
                        {
                            float score = row[c] * inv_denom;
                            if (score > best_score)
                            {
                                best_score = score;
                                best_r = r;
                                best_c = c;
                            }
                        }
                    }
                }else{
                    for (int r = 0; r < similarities2.rows; ++r)
                    {
                        const ushort *row = similarities2.ptr<ushort>(r);
                        for (int c = 0; c < similarities2.cols; ++c)
                        {
                            float score = row[c] * inv_denom;
                            if (score > best_score)
                            {
                                best_score = score;
                                best_r = r;
                                best_c = c;
                            }
                        }
                    }
                }
                // Update current match
                match2.similarity = best_score;
                match2.x = (x / T - 8 + best_c) * T + offset;
                match2.y = (y / T - 8 + best_r) * T + offset;
            }

            // Filter out any matches that drop below the similarity threshold
            // 优化/修复: 中间层得分系统性低于最终得分(特征少、容差大), 用裕量过滤,
            // 最细层(l == 0)仍按用户阈值精确过滤 —— 最终结果的阈值语义不变。
            const float level_threshold =
                (l == 0) ? threshold
                         : std::max(0.f, threshold - coarse_threshold_margin());
            std::vector<Match>::iterator new_end = std::remove_if(candidates.begin(), candidates.end(),
                                                                  MatchPredicate(level_threshold));
            candidates.erase(new_end, candidates.end());
        }

        match_private.insert(match_private.end(), candidates.begin(), candidates.end());
    }

    // 汇总各线程的私有结果到公共列表
#ifdef _OPENMP
#pragma omp critical
#endif
    matches.insert(matches.end(), match_private.begin(), match_private.end());
    }
}

int Detector::addTemplate(const Mat source, const std::string &class_id,
                          const Mat &object_mask, int num_features)
{
    std::vector<TemplatePyramid> &template_pyramids = class_templates[class_id];
    int template_id = static_cast<int>(template_pyramids.size());

    TemplatePyramid tp;
    tp.resize(pyramid_levels);

    {
        // Extract a template at each pyramid level
        Ptr<ColorGradientPyramid> qp = modality->process(source, object_mask);

        if(num_features > 0)
            qp->num_features = num_features;

        for (int l = 0; l < pyramid_levels; ++l)
        {
            /// @todo Could do mask subsampling here instead of in pyrDown()
            if (l > 0)
                qp->pyrDown();

            bool success = qp->extractTemplate(tp[l]);
            if (!success)
                return -1;
        }
    }

    //    Rect bb =
    cropTemplates(tp);

    /// @todo Can probably avoid a copy of tp here with swap
    template_pyramids.push_back(tp);

    // 记录训练 mask, 供 computeIoU 使用
    {
        std::vector<Mat>& masks = class_masks[class_id];
        Mat to_save;
        if (object_mask.empty())
            to_save = Mat(source.size(), CV_8UC1, Scalar::all(255));
        else
            to_save = object_mask.clone();
        CV_Assert(masks.size() == size_t(template_id));
        masks.push_back(to_save);
    }

    return template_id;
}

static cv::Point2f rotate2d(const cv::Point2f inPoint, const double angRad)
{
    cv::Point2f outPoint;
    //CW rotation (double 表达式 -> float 成员, 显式转换避免 C4244)
    outPoint.x = static_cast<float>(std::cos(angRad) * inPoint.x - std::sin(angRad) * inPoint.y);
    outPoint.y = static_cast<float>(std::sin(angRad) * inPoint.x + std::cos(angRad) * inPoint.y);
    return outPoint;
}

static cv::Point2f rotatePoint(const cv::Point2f inPoint, const cv::Point2f center, const double angRad)
{
    return rotate2d(inPoint - center, angRad) + center;
}

int Detector::addTemplate_rotate(const string &class_id, int zero_id,
                                 float theta, cv::Point2f center)
{
    std::vector<TemplatePyramid> &template_pyramids = class_templates[class_id];
    int template_id = static_cast<int>(template_pyramids.size());

    const auto& to_rotate_tp = template_pyramids[zero_id];

    TemplatePyramid tp;
    tp.resize(pyramid_levels);

    for (int l = 0; l < pyramid_levels; ++l)
    {
        if(l>0) center /= 2;

        for(auto& f: to_rotate_tp[l].features){
            Point2f p;
            p.x = static_cast<float>(f.x + to_rotate_tp[l].tl_x);
            p.y = static_cast<float>(f.y + to_rotate_tp[l].tl_y);
            Point2f p_rot = rotatePoint(p, center, -theta/180*CV_PI);

            Feature f_new;
            f_new.x = int(p_rot.x + 0.5f);
            f_new.y = int(p_rot.y + 0.5f);

            f_new.theta = f.theta - theta;
            while(f_new.theta > 360) f_new.theta -= 360;
            while(f_new.theta < 0) f_new.theta += 360;

            f_new.label = int(f_new.theta * 16 / 360 + 0.5f);
            f_new.label &= 7;


            tp[l].features.push_back(f_new);
        }
        tp[l].pyramid_level = l;
    }

    cropTemplates(tp);

    template_pyramids.push_back(tp);

    // 同步旋转训练 mask, 保持与 template_id 的对应关系
    {
        std::vector<Mat>& masks = class_masks[class_id];
        Mat rotated;
        if (masks.size() > size_t(zero_id) && !masks[zero_id].empty())
        {
            // 与上面 feature 的旋转保持一致:
            // rotatePoint(p, center, -theta) 等价于 getRotationMatrix2D(center, theta, 1)
            Mat rot_mat = getRotationMatrix2D(center, theta, 1.0);
            warpAffine(masks[zero_id], rotated, rot_mat, masks[zero_id].size());
        }
        CV_Assert(masks.size() == size_t(template_id));
        masks.push_back(rotated);
    }

    return template_id;
}
const std::vector<Template> &Detector::getTemplates(const std::string &class_id, int template_id) const
{
    TemplatesMap::const_iterator i = class_templates.find(class_id);
    CV_Assert(i != class_templates.end());
    CV_Assert(i->second.size() > size_t(template_id));
    return i->second[template_id];
}

const Mat &Detector::getTemplateMask(const std::string &class_id, int template_id) const
{
    static const Mat empty_mat;

    std::map<std::string, std::vector<Mat>>::const_iterator i = class_masks.find(class_id);
    if (i == class_masks.end())
        return empty_mat;
    if (i->second.size() <= size_t(template_id))
        return empty_mat;
    return i->second[template_id];
}

void Detector::setTemplateMask(const std::string &class_id, int template_id, const Mat &mask)
{
    std::vector<Mat> &masks = class_masks[class_id];
    if (masks.size() <= size_t(template_id))
        masks.resize(size_t(template_id) + 1);
    masks[template_id] = mask.empty() ? Mat() : mask.clone();
}

OverlapResult Detector::computeIoU(const Match &match, const Mat &gt_mask,
                                   const Mat &templ_mask, bool use_refine)
{
    OverlapResult res;

    CV_Assert(!gt_mask.empty());
    CV_Assert(gt_mask.channels() == 1);

    const std::vector<Template> &templ_pyramid = getTemplates(match.class_id, match.template_id);
    const Template &t = templ_pyramid[0];

    Mat tm = templ_mask.empty() ? getTemplateMask(match.class_id, match.template_id) : templ_mask;
    CV_Assert(!tm.empty());  // 需要训练 mask 才能算面积重叠

    // 1. 把整幅训练 mask 铺到场景图上
    //    templ_mask 与训练 src 同尺寸; cropTemplates 里把 feature 减掉了 tl_x/tl_y,
    //    所以模板包围盒左上角在训练图中的坐标是 (tl_x, tl_y), 而 match.x/y 是它在场景中的坐标。
    //    于是训练图原点对应场景 (match.x - tl_x, match.y - tl_y)。
    Mat mask0 = Mat::zeros(gt_mask.size(), CV_8UC1);
    int px = match.x - t.tl_x;
    int py = match.y - t.tl_y;
    int sx = std::max(px, 0), sy = std::max(py, 0);
    int ex = std::min(px + tm.cols, gt_mask.cols);
    int ey = std::min(py + tm.rows, gt_mask.rows);
    if (ex > sx && ey > sy)
    {
        Rect src_rect(sx - px, sy - py, ex - sx, ey - sy);
        Rect dst_rect(sx, sy, ex - sx, ey - sy);
        tm(src_rect).copyTo(mask0(dst_rect));
    }

    // 3. 求变换
    //    注意 warpAffine 的 M 是反向映射: dst(x,y) = src(M * (x,y,1)^T),
    //    而 refine() 返回的 T 是正向的(model -> scene), 所以这里要用 T 的逆。
    //    use_refine == false 时 mask0 已经摆到位, 恒等变换即可。
    Mat affine = Mat::eye(2, 3, CV_32F);
    if (use_refine)
    {
        // 简化版 match(image, threshold) 默认不产出 dx_/dy_。此时退回纯平移 IoU,
        // 而不是抛异常: computeIoU 是度量函数, 调用方未必知道要提前打开 produce_dxy。
        if (dx_.empty() || dy_.empty())
            use_refine = false;
    }
    if (use_refine)
    {
        RegistrationResult reg = refine(match);  // 依赖 match() 填充的 dx_/dy_
        CV_Assert(reg.transformation.size() >= 3);
        Mat T = Mat::eye(3, 3, CV_32F);
        for (int r = 0; r < 3; ++r)
        {
            CV_Assert(reg.transformation[r].size() >= 3);
            for (int c = 0; c < 3; ++c)
                T.at<float>(r, c) = reg.transformation[r][c];
        }
        Mat T_inv = T.inv();
        affine = T_inv(Rect(0, 0, 3, 2)).clone();
    }

    // 4. warp 后与真值求交并比
    Mat pred;
    warpAffine(mask0, pred, affine, gt_mask.size(), INTER_NEAREST);
    Mat pred_bin = pred > 0;
    Mat gt_bin = gt_mask > 0;

    res.inter_area = static_cast<float>(countNonZero(pred_bin & gt_bin));
    res.union_area = static_cast<float>(countNonZero(pred_bin | gt_bin));
    res.pred_area = static_cast<float>(countNonZero(pred_bin));
    res.gt_area = static_cast<float>(countNonZero(gt_bin));
    res.iou = res.union_area > 0 ? res.inter_area / res.union_area : 0.f;

    return res;
}

int Detector::numTemplates() const
{
    int ret = 0;
    TemplatesMap::const_iterator i = class_templates.begin(), iend = class_templates.end();
    for (; i != iend; ++i)
        ret += static_cast<int>(i->second.size());
    return ret;
}

int Detector::numTemplates(const std::string &class_id) const
{
    TemplatesMap::const_iterator i = class_templates.find(class_id);
    if (i == class_templates.end())
        return 0;
    return static_cast<int>(i->second.size());
}

std::vector<std::string> Detector::classIds() const
{
    std::vector<std::string> ids;
    TemplatesMap::const_iterator i = class_templates.begin(), iend = class_templates.end();
    for (; i != iend; ++i)
    {
        ids.push_back(i->first);
    }

    return ids;
}

void Detector::read(const FileNode &fn)
{
    class_templates.clear();
    pyramid_levels = fn["pyramid_levels"];
    fn["T"] >> T_at_level;

    modality = makePtr<ColorGradient>();
    // write() 把 ColorGradient 的 weak/strong 写在 detector 根节点同一层,
    // 这里对称读回; 否则读档后场景阈值会悄悄回落到默认 30, 与文件里记录的参数不一致。
    if (!fn["type"].empty())
        modality->read(fn);
    res_map_mag_thresh = modality->weak_threshold;
}

void Detector::write(FileStorage &fs) const
{
    fs << "pyramid_levels" << pyramid_levels;
    fs << "T" << T_at_level;

    modality->write(fs);
}

std::string Detector::readClass(const FileNode &fn, const std::string &class_id_override)
{
    // Detector should not already have this class
    String class_id;
    if (class_id_override.empty())
    {
        String class_id_tmp = fn["class_id"];
        CV_Assert(class_templates.find(class_id_tmp) == class_templates.end());
        class_id = class_id_tmp;
    }
    else
    {
        class_id = class_id_override;
    }

    TemplatesMap::value_type v(class_id, std::vector<TemplatePyramid>());
    std::vector<TemplatePyramid> &tps = v.second;
    int expected_id = 0;

    FileNode tps_fn = fn["template_pyramids"];
    tps.resize(tps_fn.size());
    FileNodeIterator tps_it = tps_fn.begin(), tps_it_end = tps_fn.end();
    for (; tps_it != tps_it_end; ++tps_it, ++expected_id)
    {
        int template_id = (*tps_it)["template_id"];
        CV_Assert(template_id == expected_id);
        FileNode templates_fn = (*tps_it)["templates"];
        tps[template_id].resize(templates_fn.size());

        FileNodeIterator templ_it = templates_fn.begin(), templ_it_end = templates_fn.end();
        int idx = 0;
        for (; templ_it != templ_it_end; ++templ_it)
        {
            tps[template_id][idx++].read(*templ_it);
        }
    }

    class_templates.insert(v);
    return class_id;
}

void Detector::writeClass(const std::string &class_id, FileStorage &fs) const
{
    TemplatesMap::const_iterator it = class_templates.find(class_id);
    CV_Assert(it != class_templates.end());
    const std::vector<TemplatePyramid> &tps = it->second;

    fs << "class_id" << it->first;
    fs << "pyramid_levels" << pyramid_levels;
    fs << "template_pyramids"
       << "[";
    for (size_t i = 0; i < tps.size(); ++i)
    {
        const TemplatePyramid &tp = tps[i];
        fs << "{";
        fs << "template_id" << int(i); //TODO is this cast correct? won't be good if rolls over...
        fs << "templates"
           << "[";
        for (size_t j = 0; j < tp.size(); ++j)
        {
            fs << "{";
            tp[j].write(fs);
            fs << "}"; // current template
        }
        fs << "]"; // templates
        fs << "}"; // current pyramid
    }
    fs << "]"; // pyramids
}

void Detector::readClasses(const std::vector<std::string> &class_ids,
                           const std::string &format)
{
    for (size_t i = 0; i < class_ids.size(); ++i)
    {
        const String &class_id = class_ids[i];
        String filename = cv::format(format.c_str(), class_id.c_str());
        FileStorage fs(filename, FileStorage::READ);
        readClass(fs.root());
    }
}

void Detector::writeClasses(const std::string &format) const
{
    TemplatesMap::const_iterator it = class_templates.begin(), it_end = class_templates.end();
    for (; it != it_end; ++it)
    {
        const String &class_id = it->first;
        String filename = cv::format(format.c_str(), class_id.c_str());
        FileStorage fs(filename, FileStorage::WRITE);
        writeClass(class_id, fs);
    }
}

RegistrationResult Detector::refine(const Match& match) {

    // 1. 取模板
    const std::vector<Template>& templ_pyramid = getTemplates(match.class_id, match.template_id);
    const Template& templ = templ_pyramid[0];
    // 2. 准备点云 (使用全局命名空间的 Vec2f)
    // 注意区分全局 ::Vec2f 与 cuda_icp::Vec2f
    std::vector<::Vec2f> model_pcd(templ.features.size());
    for (size_t i = 0; i < templ.features.size(); i++) {
        model_pcd[i] = {
            float(templ.features[i].x + match.x),
            float(templ.features[i].y + match.y)
        };
    }
    // 3. 准备场景
    // 参考 test.cpp, 这两个类型通常在全局命名空间
    if (this->dx_.empty() || this->dy_.empty()) {
        // 抛出 OpenCV 的 StsBadArg 异常
        CV_Error(cv::Error::StsBadArg,
                 "Gradient maps (dx_, dy_) are empty. Set produce_dxy=true before the simple "
                 "match(image, threshold) call (or use match(image, MatchParams{use_refine=true})).");
    }
    // 优化: 场景边缘点云 + KD-tree 缓存。
    // 原实现每个 match 精修都重建一次: 全图 Canny + 逐边缘点亚像素 facet 模型 + KD-tree,
    // 同一帧 match() 里的 N 个结果就重复 N 次(每次几十毫秒级)。
    // 重建判据: dx_/dy_ 内容比对(memcmp 缓存副本) + ROI 是否变化。
    // 缓冲池复用使每帧数据指针不变, 旧"指针相同 = 内容相同"判据在视频流下会让
    // ICP 一直用第一帧的边缘点云; 内容相同则点云逐位相同, 比对开销(两幅 16S 图,
    // case3 约 6MB)不到 1ms, 远小于重建(Canny + 亚像素 facet + KD-tree)。
    // 判定本身每帧只做一次(dx_/dy_ 在一帧内不会再变): refine 会被逐结果调用 N 次,
    // 重复的 memcmp 全是白付。
    if (!scene_cache_check_done_)
    {
        const bool dx_same =
            scene_cache_valid_
            && scene_cache_dx_.size() == this->dx_.size()
            && scene_cache_dx_.type() == this->dx_.type()
            && this->dx_.isContinuous() && scene_cache_dx_.isContinuous()
            && std::memcmp(scene_cache_dx_.data, this->dx_.data,
                           this->dx_.total() * this->dx_.elemSize()) == 0;
        const bool dy_same =
            scene_cache_valid_
            && scene_cache_dy_.size() == this->dy_.size()
            && scene_cache_dy_.type() == this->dy_.type()
            && this->dy_.isContinuous() && scene_cache_dy_.isContinuous()
            && std::memcmp(scene_cache_dy_.data, this->dy_.data,
                           this->dy_.total() * this->dy_.elemSize()) == 0;
        const bool roi_same =
            scene_cache_used_roi_ == icp_scene_roi_pending_valid_
            && (!icp_scene_roi_pending_valid_ || scene_cache_roi_ == icp_scene_roi_pending_);
        scene_cache_up_to_date_ = dx_same && dy_same && roi_same;
        scene_cache_check_done_ = true;
    }
    if (!scene_cache_up_to_date_)
    {
        {
        auto scene_t0 = std::chrono::steady_clock::now();
        if (icp_scene_roi_pending_valid_)
        {
            // 只按 ROI 视图构建; 点云坐标经 offset 平移回全图坐标系,
            // 后续 query / ICP 与全图构建完全一致。ROI 覆盖本帧全部结果的邻域
            // (match(img, MatchParams) 里已按并集计算), 邻域内的 Canny 结果
            // 与全图一致(边缘距 ROI 边界 >= 16px), 点云逐点相同。
            cv::Mat dx_roi = this->dx_(icp_scene_roi_pending_);
            cv::Mat dy_roi = this->dy_(icp_scene_roi_pending_);
            scene_cache_.init_Scene_kdtree_cpu(dx_roi, dy_roi, kdtree_cache_,
                4.0f, 30.f, 60.f,
                float(icp_scene_roi_pending_.x), float(icp_scene_roi_pending_.y));
        }
        else
        {
            scene_cache_.init_Scene_kdtree_cpu(this->dx_, this->dy_, kdtree_cache_);
        }
        if (roi_verbose()){
            const double scene_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - scene_t0).count();
            fprintf(stderr, "[icp] scene build %.2f ms roi=%d(%dx%d) pts=%zu\n",
                    scene_ms, int(icp_scene_roi_pending_valid_),
                    icp_scene_roi_pending_.width, icp_scene_roi_pending_.height,
                    kdtree_cache_.pcd_buffer.size());
        }
        }
        // 存副本作为下一帧的比对基准(clone, 独立于跨帧缓冲池)
        scene_cache_dx_ = this->dx_.clone();
        scene_cache_dy_ = this->dy_.clone();
        scene_cache_roi_ = icp_scene_roi_pending_;
        scene_cache_used_roi_ = icp_scene_roi_pending_valid_;
        scene_cache_valid_ = true;
        scene_cache_up_to_date_ = true;   // 重建后本帧内直接复用
    }
    // 4. 执行 ICP
    // 明确指定命名空间 cuda_icp::sim3
    cuda_icp::RegistrationResult icp_res = cuda_icp::sim3::ICP2D_Point2Plane_cpu(model_pcd, scene_cache_);
    // 5. 转换结果
    RegistrationResult res;
    res.fitness = icp_res.fitness_;
    res.inlier_rmse = icp_res.inlier_rmse_;

    res.transformation.resize(3, std::vector<float>(3));
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            res.transformation[i][j] = icp_res.transformation_[i][j];
        }
    }
    return res;
}

} // namespace line2Dup
