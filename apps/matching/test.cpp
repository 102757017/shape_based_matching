#include "line2Dup.h"
#include <memory>
#include <iostream>
#include <assert.h>
#include <chrono>
#include <sstream>

#include "icp.h"

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
// Windows 下把命令行宽字符参数统一转成 UTF-8，
// 既保证中文路径能正确传给 imread，又能在 UTF-8 控制台正确显示。
static std::vector<std::string> getUtf8Args() {
    int n = 0;
    std::vector<std::string> out;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &n);
    if (wargv) {
        for (int i = 0; i < n; i++) {
            int sz = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(sz, '\0');
            WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &s[0], sz, nullptr, nullptr);
            s.pop_back(); // 去掉结尾的 '\0'
            out.push_back(s);
        }
        LocalFree(wargv);
    }
    return out;
}
#endif

using namespace std;
using namespace cv;

// 数据根目录现在由命令行 --data 指定（见 main），不再使用全局 prefix

// NMS, got from cv::dnn so we don't need opencv contrib
// just collapse it
namespace  cv_dnn {
namespace
{

template <typename T>
static inline bool SortScorePairDescend(const std::pair<float, T>& pair1,
                          const std::pair<float, T>& pair2)
{
    return pair1.first > pair2.first;
}

} // namespace

inline void GetMaxScoreIndex(const std::vector<float>& scores, const float threshold, const int top_k,
                      std::vector<std::pair<float, int> >& score_index_vec)
{
    for (size_t i = 0; i < scores.size(); ++i)
    {
        if (scores[i] > threshold)
        {
            score_index_vec.push_back(std::make_pair(scores[i], static_cast<int>(i)));
        }
    }
    std::stable_sort(score_index_vec.begin(), score_index_vec.end(),
                     SortScorePairDescend<int>);
    if (top_k > 0 && top_k < (int)score_index_vec.size())
    {
        score_index_vec.resize(top_k);
    }
}

template <typename BoxType>
inline void NMSFast_(const std::vector<BoxType>& bboxes,
      const std::vector<float>& scores, const float score_threshold,
      const float nms_threshold, const float eta, const int top_k,
      std::vector<int>& indices, float (*computeOverlap)(const BoxType&, const BoxType&))
{
    CV_Assert(bboxes.size() == scores.size());
    std::vector<std::pair<float, int> > score_index_vec;
    GetMaxScoreIndex(scores, score_threshold, top_k, score_index_vec);

    // Do nms.
    float adaptive_threshold = nms_threshold;
    indices.clear();
    for (size_t i = 0; i < score_index_vec.size(); ++i) {
        const int idx = score_index_vec[i].second;
        bool keep = true;
        for (int k = 0; k < (int)indices.size() && keep; ++k) {
            const int kept_idx = indices[k];
            float overlap = computeOverlap(bboxes[idx], bboxes[kept_idx]);
            keep = overlap <= adaptive_threshold;
        }
        if (keep)
            indices.push_back(idx);
        if (keep && eta < 1 && adaptive_threshold > 0.5) {
          adaptive_threshold *= eta;
        }
    }
}


// copied from opencv 3.4, not exist in 3.0
template<typename _Tp> static inline
double jaccardDistance__(const Rect_<_Tp>& a, const Rect_<_Tp>& b) {
    _Tp Aa = a.area();
    _Tp Ab = b.area();

    if ((Aa + Ab) <= std::numeric_limits<_Tp>::epsilon()) {
        // jaccard_index = 1 -> distance = 0
        return 0.0;
    }

    double Aab = (a & b).area();
    // distance = 1 - jaccard_index
    return 1.0 - Aab / (Aa + Ab - Aab);
}

template <typename T>
static inline float rectOverlap(const T& a, const T& b)
{
    return 1.f - static_cast<float>(jaccardDistance__(a, b));
}

void NMSBoxes(const std::vector<Rect>& bboxes, const std::vector<float>& scores,
                          const float score_threshold, const float nms_threshold,
                          std::vector<int>& indices, const float eta=1, const int top_k=0)
{
    NMSFast_(bboxes, scores, score_threshold, nms_threshold, eta, top_k, indices, rectOverlap);
}

}

// Timer 类已在 line2Dup.h 中定义(fusion 合并引入, 带 record/display 功能), 这里直接使用

void angle_test(const std::string& mode, bool viewICP,
                const std::string& dataDir, const std::string& caseName,
                const std::string& sceneImg, const std::string& trainImg,
                const cv::Rect& trainRoi, const std::string& classId,
                const std::vector<float>& angleRange = {0.f, 360.f},
                float angleStep = 1.f,
                const std::vector<int>& pyramidT = {4, 8},
                int numFeatures = 128,
                float weakThresh = 30.f, float strongThresh = 60.f,
                int repeat = 1){
    line2Dup::Detector detector(numFeatures, pyramidT, weakThresh, strongThresh);
    detector.set_produce_dxy = true;  // 让 match() 输出 dx_/dy_ 供后续 ICP 精修使用

    std::cout << "mode=" << mode << " dataDir=" << dataDir
              << " case=" << caseName << " class=" << classId << std::endl;

//    mode = "test";
    if(mode == "train"){
        std::string trainPath = trainImg.empty() ? (dataDir + caseName + "/train.png") : trainImg;
        Mat img = imread(trainPath);
        assert(!img.empty() && "check your img path");

        img = img(trainRoi).clone();
        Mat mask = Mat(img.size(), CV_8UC1, {255});

        // padding to avoid rotating out
        int padding = 100;
        cv::Mat padded_img = cv::Mat(img.rows + 2*padding, img.cols + 2*padding, img.type(), cv::Scalar::all(0));
        img.copyTo(padded_img(Rect(padding, padding, img.cols, img.rows)));

        cv::Mat padded_mask = cv::Mat(mask.rows + 2*padding, mask.cols + 2*padding, mask.type(), cv::Scalar::all(0));
        mask.copyTo(padded_mask(Rect(padding, padding, img.cols, img.rows)));

        shape_based_matching::shapeInfo_producer shapes(padded_img, padded_mask);
        shapes.angle_range = angleRange;
        shapes.angle_step = angleStep;
        shapes.produce_infos();
        std::vector<shape_based_matching::shapeInfo_producer::Info> infos_have_templ;
        string class_id = classId;
        for(auto& info: shapes.infos){
            if(viewICP){
                imshow("train", shapes.src_of(info));
                waitKey(1);
            }

            std::cout << "\ninfo.angle: " << info.angle << std::endl;
            int templ_id = detector.addTemplate(shapes.src_of(info), class_id, shapes.mask_of(info));
            std::cout << "templ_id: " << templ_id << std::endl;
            if(templ_id != -1){
                infos_have_templ.push_back(info);
            }
        }
        detector.writeClasses(dataDir + caseName + "/%s_templ.yaml");
        shapes.save_infos(infos_have_templ, dataDir + caseName + "/test_info.yaml");
        std::cout << "train end" << std::endl << std::endl;
    }else if(mode=="test"){
        std::vector<std::string> ids;
        ids.push_back(classId);
        detector.readClasses(ids, dataDir + caseName + "/%s_templ.yaml");

        // angle & scale are saved here, fetched by match id
        auto infos = shape_based_matching::shapeInfo_producer::load_infos(dataDir + caseName + "/test_info.yaml");

        std::string scenePath = sceneImg.empty() ? (dataDir + caseName + "/train.png") : sceneImg;
        Mat test_img = imread(scenePath);
        assert(!test_img.empty() && "check your img path");

        int padding = 100;
        cv::Mat padded_img = cv::Mat(test_img.rows + 2*padding,
                                     test_img.cols + 2*padding, test_img.type(), cv::Scalar::all(0));
        test_img.copyTo(padded_img(Rect(padding, padding, test_img.cols, test_img.rows)));

        int stride = 16;
        int n = padded_img.rows/stride;
        int m = padded_img.cols/stride;
        Rect roi(0, 0, stride*m , stride*n);
        Mat img = padded_img(roi).clone();
        assert(img.isContinuous());

//        cvtColor(img, img, COLOR_BGR2GRAY);

        std::cout << "test img size: " << img.rows * img.cols << std::endl << std::endl;

        // 计时口径说明:
        //   1) 纯 match: 只统计 detector.match 本体(use_refine=false);
        //   2) match+ICP: use_refine=true, 与 C# 端 sbm_match(use_refine=1)
        //      同一条代码路径 —— match() 内部会对每个结果跑 ICP 精修。
        // 重要陷阱: ICP 精修首次会在 line2Dup::refine() 里构建"场景边缘 kdtree"
        // 缓存(全图 Canny + 亚像素 facet + KD-tree), 一次性开销约 +35ms;
        // 之后同帧/同进程命中缓存只需几毫秒。所以下面先做一次"热身"
        // (不计时), 让后续计时反映稳定态(稳态才与 C# 长会话内第 2 次及以后一致)。
        // --repeat > 1 时取多次的最小值, 避开 CPU 频率波动/调度抖动(建议 --repeat 10)。
        // 另: 若 C# 每次都在新进程里跑(调试/单次作业), 则每次都是冷启动, 直接对应
        // 下面的第一次(match+icp, thr=90)冷值, 而非稳态值。
        std::vector<line2Dup::Match> matches;
        auto timed_match = [&](float thresh, bool use_refine,
                               std::vector<line2Dup::Match>& out) -> double {
            line2Dup::MatchParams params;
            params.class_ids = ids;
            params.min_confidence = thresh;
            params.use_refine = use_refine;
            double best = 1e9;
            std::vector<line2Dup::Match> best_ms_rep;
            for(int rep = 0; rep < std::max(1, repeat); rep++){
                Timer timer;
                auto ms_rep = detector.match(img, params);
                double ms = timer.elapsed() * 1000.0;
                if(ms < best){ best = ms; best_ms_rep.swap(ms_rep); }
            }
            out.swap(best_ms_rep);
            return best;
        };

        // 热身: 不计入耗时, 触发场景 kdtree 冷构建, 使后续计时进入稳态
        {
            line2Dup::MatchParams wp;
            wp.class_ids = ids; wp.min_confidence = 90.f; wp.use_refine = true;
            detector.match(img, wp);
        }

        double ms_match_only = timed_match(90.f, false, matches);
        std::cout << "match time (no icp, thr=90, warm): " << ms_match_only << " ms"
                  << (repeat > 1 ? (" (min of " + std::to_string(repeat) + ")") : "")
                  << std::endl;

        double ms_match_icp90 = timed_match(90.f, true, matches);
        std::cout << "match time (match+icp, thr=90, warm): " << ms_match_icp90 << " ms"
                  << (repeat > 1 ? (" (min of " + std::to_string(repeat) + ")") : "")
                  << std::endl;

        double ms_match_icp75 = timed_match(75.f, true, matches);
        std::cout << "match time (match+icp, thr=75, warm): " << ms_match_icp75 << " ms"
                  << (repeat > 1 ? (" (min of " + std::to_string(repeat) + ")") : "")
                  << std::endl << std::endl;

        // 可视化沿用与 C# 最接近的口径(thr=90 + icp)的结果


        std::cout << "matches.size(): " << matches.size() << std::endl;
        size_t top5 = 5;
        if(top5>matches.size()) top5=matches.size();

        // construct scene

        // buffer idx to query
//        Scene_edge scene;
//        vector<::Vec2f> pcd_buffer, normal_buffer;
//        scene.init_Scene_edge_cpu(detector.dx_, detector.dy_, pcd_buffer, normal_buffer);

        // use kdtree to query, expected to be faster
        Scene_kdtree scene;
        KDTree_cpu kdtree;
        scene.init_Scene_kdtree_cpu(detector.dx_, detector.dy_, kdtree);

        if(img.channels() == 1) cvtColor(img, img, COLOR_GRAY2BGR);

        cv::Mat edge_global;  // get edge
        {
            cv::Mat gray;
            if(img.channels() > 1){
                cv::cvtColor(img, gray, COLOR_BGR2GRAY);
            }else{
                gray = img;
            }

            cv::Mat smoothed = gray;
            cv::Canny(smoothed, edge_global, 100, 200);

            if(edge_global.channels() == 1) cvtColor(edge_global, edge_global, COLOR_GRAY2BGR);
        }

        for(int i=static_cast<int>(top5)-1; i>=0; i--)
        {
            Mat edge = edge_global.clone();

            auto match = matches[i];
            auto templ = detector.getTemplates("test",
                                               match.template_id);

            // 270 is width of template image
            // 100 is padding when training
            // tl_x/y: template croping topleft corner when training

//            float r_scaled = 270/2.0f*infos[match.template_id].scale;

            // scaling won't affect this, because it has been determined by warpAffine
            // cv::warpAffine(src, dst, rot_mat, src.size()); last param
//            float train_img_half_width = 270/2.0f + 100;

            // center x,y of train_img in test img
//            float x =  match.x - templ[0].tl_x + train_img_half_width;
//            float y =  match.y - templ[0].tl_y + train_img_half_width;

            vector<::Vec2f> model_pcd(templ[0].features.size());
            for(int i=0; i<templ[0].features.size(); i++){
                auto& feat = templ[0].features[i];
                model_pcd[i] = {
                    float(feat.x + match.x),
                    float(feat.y + match.y)
                };
            }

            // subpixel
//            cuda_icp::RegistrationResult result = cuda_icp::ICP2D_Point2Plane_cpu(model_pcd, scene);

            // subpixel, also refine scale
            cuda_icp::RegistrationResult result = cuda_icp::sim3::ICP2D_Point2Plane_cpu(model_pcd, scene);

            cv::Vec3b randColor;
            randColor[0] = 0;
            randColor[1] = 0;
            randColor[2] = 255;
            for(int i=0; i<templ[0].features.size(); i++){
                auto feat = templ[0].features[i];
                cv::circle(edge, {feat.x+match.x, feat.y+match.y}, 2, randColor, -1);
            }

            if(viewICP){
                imshow("icp", edge);
                waitKey(0);
            }


            randColor[0] = 0;
            randColor[1] = 255;
            randColor[2] = 0;
            for(int i=0; i<templ[0].features.size(); i++){
                auto feat = templ[0].features[i];
                float x = float(feat.x + match.x);
                float y = float(feat.y + match.y);
                float new_x = result.transformation_[0][0]*x + result.transformation_[0][1]*y + result.transformation_[0][2];
                float new_y = result.transformation_[1][0]*x + result.transformation_[1][1]*y + result.transformation_[1][2];

                cv::circle(edge, {int(new_x+0.5f), int(new_y+0.5f)}, 2, randColor, -1);
            }
            if(viewICP){
                imshow("icp", edge);
                waitKey(0);
            }

            double init_angle = infos[match.template_id].angle;
            init_angle = init_angle >= 180 ? (init_angle-360) : init_angle;

            double ori_diff_angle = std::abs(init_angle);
            double icp_diff_angle = std::abs(-std::asin(result.transformation_[1][0])/CV_PI*180 +
                    init_angle);
            double improved_angle = ori_diff_angle - icp_diff_angle;

            std::cout << "\n---------------" << std::endl;
            std::cout << "init diff angle: " << ori_diff_angle << std::endl;
            std::cout << "improved angle: " << improved_angle << std::endl;
            std::cout << "scale: " << std::sqrt(result.transformation_[0][0]*result.transformation_[0][0] +
                    result.transformation_[1][0]*result.transformation_[1][0]) << std::endl;
            std::cout << "match.template_id: " << match.template_id << std::endl;
            std::cout << "match.similarity: " << match.similarity << std::endl;
        }

        std::cout << "test end" << std::endl << std::endl;
    }
}

void MIPP_test(){
    std::cout << "MIPP tests" << std::endl;
    std::cout << "----------" << std::endl << std::endl;

    std::cout << "Instr. type:       " << mipp::InstructionType                  << std::endl;
    std::cout << "Instr. full type:  " << mipp::InstructionFullType              << std::endl;
    std::cout << "Instr. version:    " << mipp::InstructionVersion               << std::endl;
    std::cout << "Instr. size:       " << mipp::RegisterSizeBit       << " bits" << std::endl;
    std::cout << "Instr. lanes:      " << mipp::Lanes                            << std::endl;
    std::cout << "64-bit support:    " << (mipp::Support64Bit    ? "yes" : "no") << std::endl;
    std::cout << "Byte/word support: " << (mipp::SupportByteWord ? "yes" : "no") << std::endl;

#ifndef has_max_int8_t
        std::cout << "in this SIMD, int8 max is not inplemented by MIPP" << std::endl;
#endif

#ifndef has_shuff_int8_t
        std::cout << "in this SIMD, int8 shuff is not inplemented by MIPP" << std::endl;
#endif

    std::cout << "----------" << std::endl << std::endl;
}

static std::string ensureTrailingSlash(const std::string& s){
    if(s.empty()) return s;
    if(s.back()=='/' || s.back()=='\\') return s;
    return s + "/";
}

// 解析逗号分隔的数字列表, 例如 "-45,90" -> {-45, 90}; "4,8" -> {4, 8}
static std::vector<float> parseFloats(const std::string& s){
    std::vector<float> out; std::istringstream iss(s); std::string tok;
    while(std::getline(iss, tok, ',')){ if(!tok.empty()) out.push_back(std::stof(tok)); }
    return out;
}
static std::vector<int> parseInts(const std::string& s){
    std::vector<int> out; std::istringstream iss(s); std::string tok;
    while(std::getline(iss, tok, ',')){ if(!tok.empty()) out.push_back(std::stoi(tok)); }
    return out;
}

static void printUsage(){
    std::cout
        << "用法: shape_based_matching_test.exe [选项]\n"
        << "  --mode <train|test>  运行模式 (默认 test)\n"
        << "  --data <dir>         数据根目录 (默认 test/ 或编译宏 TEST_DATA_DIR)\n"
        << "  --case <name>        case 子目录名 (默认 case1)\n"
        << "  --scene <image>      test 模式的场景图路径 (默认 <data>/<case>/train.png)\n"
        << "  --train-img <image>  train 模式的物体图路径 (默认 <data>/<case>/train.png)\n"
        << "  --roi x,y,w,h        train 模式裁剪 ROI (默认 130,110,270,270)\n"
        << "  --angle-range a,b   训练角度范围(度), 支持单值或区间 (默认 0,360)\n"
        << "  --angle-step s      训练角度步长(度) (默认 1)\n"
        << "  --pyramid t1,t2     金字塔容差 T (默认 4,8)\n"
        << "  --num-features n    每模板最大特征点数 (默认 128)\n"
        << "  --weak w            场景侧弱阈值 weak_thresh (默认 30; 只影响匹配, 不影响训练选点)\n"
        << "  --strong s          训练侧强阈值 strong_thresh (默认 60; 只影响训练选点)\n"
        << "  --class <id>         类别 id (默认 test)\n"
        << "  --view               显示 ICP 可视化 (默认即显示，可省略)\n"
        << "  --no-view            不显示 ICP 可视化 (避免 waitKey 阻塞)\n"
        << "  --repeat n           test 模式重复匹配 n 次, 报告最小值 (测性能用, 默认 1)\n"
        << "  --help               显示本帮助\n";
}

int main(int argc, char** argv){
#ifdef _WIN32
    // 把控制台切换到 UTF-8，避免中文帮助/日志乱码
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    std::vector<std::string> args = getUtf8Args();
#else
    std::vector<std::string> args(argv, argv + argc);
#endif
    int nargs = (int)args.size();

    std::string mode = "test";
    std::string dataDir;
    std::string caseName = "case1";
    std::string sceneImg, trainImg, classId = "test";
    bool viewICP = true;   // 默认显示结果图（与原 angle_test("test", true) 行为一致）
    cv::Rect trainRoi(130, 110, 270, 270);
    std::vector<float> angleRange = {0.f, 360.f};
    float angleStep = 1.f;
    std::vector<int> pyramidT = {4, 8};
    int numFeatures = 128;
    float weakThresh = 30.f, strongThresh = 60.f;
    int repeat = 1;

    for(int i = 1; i < nargs; i++){
        std::string a = args[i];
        auto nextArg = [&]() -> std::string {
            if(i + 1 < nargs) return std::string(args[++i]);
            return std::string();
        };
        if(a == "--mode")          mode = nextArg();
        else if(a == "--data")     dataDir = nextArg();
        else if(a == "--case")     caseName = nextArg();
        else if(a == "--scene")    sceneImg = nextArg();
        else if(a == "--train-img") trainImg = nextArg();
        else if(a == "--class")    classId = nextArg();
        else if(a == "--roi"){
            std::string s = nextArg();
            int x, y, w, h; char c1, c2, c3;
            std::istringstream iss(s);
            if((iss >> x >> c1 >> y >> c2 >> w >> c3 >> h) && c1==',' && c2==',' && c3==',')
                trainRoi = cv::Rect(x, y, w, h);
            else
                std::cerr << "无法解析 --roi: " << s << " (应为 x,y,w,h)\n";
        }
        else if(a == "--view")     viewICP = true;    // 显式开启（默认即开启，可省略）
        else if(a == "--no-view")  viewICP = false;   // 关闭可视化，避免 waitKey 阻塞
        else if(a == "--angle-range") angleRange = parseFloats(nextArg());
        else if(a == "--angle-step")   angleStep = std::stof(nextArg());
        else if(a == "--pyramid")      pyramidT = parseInts(nextArg());
        else if(a == "--num-features") numFeatures = std::stoi(nextArg());
        else if(a == "--weak")         weakThresh = std::stof(nextArg());
        else if(a == "--strong")       strongThresh = std::stof(nextArg());
        else if(a == "--repeat")       repeat = std::stoi(nextArg());
        else if(a == "--help" || a == "-h"){ printUsage(); return 0; }
        else { std::cerr << "未知参数: " << a << "\n"; printUsage(); return 1; }
    }

    if(dataDir.empty()){
#ifdef TEST_DATA_DIR
        dataDir = TEST_DATA_DIR;
#else
        dataDir = "test/";
#endif
    }
    dataDir = ensureTrailingSlash(dataDir);

    MIPP_test();
    angle_test(mode, viewICP, dataDir, caseName, sceneImg, trainImg, trainRoi, classId,
               angleRange, angleStep, pyramidT, numFeatures, weakThresh, strongThresh, repeat);
    return 0;
}
