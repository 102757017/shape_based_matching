#ifndef CXXLINEMOD_H
#define CXXLINEMOD_H
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <vector>
#include <functional>
#include "mipp.h"  // for SIMD in different platforms

#include "../cuda_icp/scene/kdtree_scene/kdtree_scene.h"  // refine() 的场景缓存需要 Scene_kdtree/KDTree_cpu 完整类型

#include <chrono>
class Timer
{
public:
    Timer() : beg_(clock_::now()) {}
    void reset() { beg_ = clock_::now(); }
    double elapsed() const
    {
        return std::chrono::duration_cast<second_>(clock_::now() - beg_).count();
    }
    double out(std::string message = "")
    {
        double t = elapsed();
        std::cout << message << "\nelasped time:" << t << "s\n"
                  << std::endl;
        reset();
        return t;
    }
    void record(std::string message = "")
    {
        if (str_time_map.find(message) == str_time_map.end())
        {
            str_time_map[message] = elapsed();
        }
        else
        {
            str_time_map[message] += elapsed();
        }
        reset();
    }
    void display(std::string message = "")
    {
        if (message == "")
        {
            for (auto item : str_time_map)
            {
                std::cout << item.first << "\nelasped time:" << item.second << "s\n"
                          << std::endl;
            }
        }
        else
        {
            std::cout << message << "\nelasped time:" << str_time_map[message] << "s\n"
                      << std::endl;
        }
    }

private:
    typedef std::chrono::high_resolution_clock clock_;
    typedef std::chrono::duration<double, std::ratio<1>> second_;
    std::chrono::time_point<clock_> beg_;

    std::map<std::string, double> str_time_map;
};

class ScopeTimer: public Timer{
    ScopeTimer(std::string out_str_): out_str(out_str_){}
    ~ScopeTimer(){out(out_str);}
    std::string out_str;
};

namespace line2Dup
{

    struct Feature
    {
        int x;
        int y;
        int label;
        float theta;

        void read(const cv::FileNode& fn);
        void write(cv::FileStorage& fs) const;

        Feature() : x(0), y(0), label(0) {}
        Feature(int x, int y, int label);
    };
    inline Feature::Feature(int _x, int _y, int _label) : x(_x), y(_y), label(_label) {}

    struct Template
    {
        int width;
        int height;
        int tl_x;
        int tl_y;
        int pyramid_level;
        std::vector<Feature> features;

        void read(const cv::FileNode& fn);
        void write(cv::FileStorage& fs) const;
    };

    struct RegistrationResult {
        std::vector<std::vector<float>> transformation; // 3x3 矩阵
        float fitness;
        float inlier_rmse;
    };

    // 匹配结果与实际目标的重叠度(mask 面积交并比)
    struct OverlapResult {
        float iou = 0.f;         // 交集 / 并集, 0~1
        float inter_area = 0.f;  // 交集像素数
        float union_area = 0.f;  // 并集像素数
        float pred_area = 0.f;   // 预测 mask 像素数(可用于 precision = inter/pred)
        float gt_area = 0.f;     // 真值 mask 像素数(可用于 recall = inter/gt)

        float precision() const { return pred_area > 0 ? inter_area / pred_area : 0.f; }
        float recall() const { return gt_area > 0 ? inter_area / gt_area : 0.f; }
    };

    class ColorGradientPyramid
    {
    public:
        ColorGradientPyramid(const cv::Mat& src, const cv::Mat& mask,
            float weak_threshold, size_t num_features,
            float strong_threshold);

        void quantize(cv::Mat& dst) const;

        bool extractTemplate(Template& templ) const;

        void pyrDown();
        void quantizedOrientations(const cv::Mat& src, cv::Mat& magnitude,
            cv::Mat& angle, cv::Mat& angle_ori, float threshold);
    public:
        void update();
        /// Candidate feature with a score
        struct Candidate
        {
            Candidate(int x, int y, int label, float score);

            /// Sort candidates with high score to the front
            bool operator<(const Candidate& rhs) const
            {
                return score > rhs.score;
            }

            Feature f;
            float score;
        };

        bool has_pydown = false;
        cv::Mat dx_, dy_;

        cv::Mat src;
        cv::Mat mask;

        int pyramid_level;
        cv::Mat angle;
        cv::Mat magnitude;
        cv::Mat angle_ori;

        float weak_threshold;
        size_t num_features;
        float strong_threshold;
        static bool selectScatteredFeatures(const std::vector<Candidate>& candidates,
            std::vector<Feature>& features,
            size_t num_features, float distance);
    };
    inline ColorGradientPyramid::Candidate::Candidate(int x, int y, int label, float _score) : f(x, y, label), score(_score) {}

    class ColorGradient
    {
    public:
        ColorGradient();
        ColorGradient(float weak_threshold, size_t num_features, float strong_threshold);

        std::string name() const;

        float weak_threshold;
        size_t num_features;
        float strong_threshold;
        void read(const cv::FileNode& fn);
        void write(cv::FileStorage& fs) const;

        cv::Ptr<ColorGradientPyramid> process(const cv::Mat src, const cv::Mat& mask = cv::Mat()) const
        {
            return cv::makePtr<ColorGradientPyramid>(src, mask, weak_threshold, num_features, strong_threshold);
        }
    };

    // fusion 流水线的节点基础设施(来自 fusion_fix_memo 分支):
    // 描述一个 SIMD 融合算子的滚动缓冲区与父子连接关系
    struct FilterNode
    {
        std::vector<cv::Mat> buffers;

        int num_buf = 1;
        int buffer_rows = 0;
        int buffer_cols = 0;
        int padded_rows = 0;
        int padded_cols = 0;

        int anchor_row = 0;  // anchor: where topleft is in full img
        int anchor_col = 0;

        int prepared_row = 0; // where have been calculated in full img
        int prepared_col = 0;
        int parent = -1;

        std::string op_name;
        int op_type = CV_16U;
        int op_r, op_c;

        int simd_step = mipp::N<int16_t>();
        bool use_simd = true;

        template <class T>
        T *ptr(int r, int c, int buf_idx = 0)
        {
            r -= anchor_row;  // from full img to buffer img
            c -= anchor_col;
            return &buffers[buf_idx].at<T>(r, c);
        }

        std::function<int(int, int, int, int)> simple_update;  // update start_r end_r start_c end_c
        std::function<int(int, int, int, int)> simd_update;

        void backward_rc(std::vector<FilterNode>& nodes, int rows, int cols, int cur_padded_rows, int cur_padded_cols) // calculate paddings
        {
            if (rows > buffer_rows){
                buffer_rows = rows;
                padded_rows = cur_padded_rows;
            }
            if (cols > buffer_cols){
                buffer_cols = cols;
                padded_cols = cur_padded_cols;
            }
            if (parent >= 0)
                nodes[parent].backward_rc(nodes, buffer_rows+op_r - 1, cols+op_c - 1,
                                          cur_padded_rows+op_r/2, cur_padded_cols+op_c/2);
        }
    };

    /**
     * \brief 一次匹配的结果
     *
     * 术语约定(与工业视觉 / halcon 一致, 两者语义不同, 不要混用):
     *
     *   置信度 (confidence / similarity)
     *       = 匹配上的特征点数 / 模板总特征点数, 取值 0~1(库中 similarity 是它的百分制 0~100)
     *       回答"这个结果有多像模板"。
     *
     *   重叠度 (overlap)
     *       = 本目标矩形 mask 与其它目标矩形 mask 的重叠面积 / 自身面积, 取值 0~1
     *       回答"这个结果有多大一块被别人盖住了"。
     *       注意: 不是 IoU! IoU 的分母是并集(交/并), 这里的分母是自身面积(交/自身),
     *       所以同样两块区域, overlap 通常比 IoU 大, 它衡量的是"被遮挡/被重复检测"的程度。
     */
    struct Match
    {
        Match();

        Match(int x, int y, float similarity, const std::string& class_id, int template_id);

        /// Sort matches with high similarity to the front
        bool operator<(const Match& rhs) const
        {
            // Secondarily sort on template_id for the sake of duplicate removal
            if (similarity != rhs.similarity)
                return similarity > rhs.similarity;
            else
                return template_id < rhs.template_id;
        }

        bool operator==(const Match& rhs) const
        {
            return x == rhs.x && y == rhs.y && similarity == rhs.similarity && class_id == rhs.class_id;
        }

        // ---- 位置 ----
        int x;              // 模板包围盒左上角在场景图中的 x
        int y;              // 模板包围盒左上角在场景图中的 y
        int width;          // 目标矩形 mask 的宽(= 模板包围盒宽, 未精修时)
        int height;         // 目标矩形 mask 的高

        // ---- 置信度 ----
        float similarity;   // 置信度的百分制形式, 0~100(= confidence * 100)
        std::string class_id;
        int template_id;

        // ---- 扩展信息(由 match(img, MatchParams) 填充) ----
        float confidence;   // 置信度 0~1, 即 similarity / 100
        float overlap;      // 重叠度 0~1: 与其它目标的矩形 mask 重叠面积 / 自身面积,
                            //            0 表示没有和任何目标相交。是"被遮挡比例", 不是 IoU

        cv::Mat transform;  // 2x3 CV_32F 仿射变换, 训练图(模板)坐标系 -> 场景图坐标系。
                            //    用法: cv::warpAffine(模板图/mask, dst, m.transform, 场景图.size())
                            //    即可把模板轮廓画到匹配位置。未精修时退化为纯平移+训练时的旋转缩放
        float angle;        // 从 transform 解出的旋转角(度), 相对训练时用的那一版模板
        float scale;        // 从 transform 解出的缩放系数

        float fitness;      // ICP 内点率 0~1(精修后有效, 未精修为 -1): 模板点中在场景边缘上找到对应点的比例
        float inlier_rmse;  // ICP 内点残差(像素), 未精修为 -1
    };

    inline Match::Match()
        : x(0), y(0), width(0), height(0), similarity(0), template_id(0),
        confidence(0), overlap(0), angle(0), scale(1), fitness(-1), inlier_rmse(-1)
    {
    }

    inline Match::Match(int _x, int _y, float _similarity, const std::string& _class_id, int _template_id)
        : x(_x), y(_y), width(0), height(0), similarity(_similarity), class_id(_class_id),
        template_id(_template_id), confidence(_similarity / 100.f), overlap(0),
        angle(0), scale(1), fitness(-1), inlier_rmse(-1)
    {
    }

    /**
     * \brief 匹配参数集合, 一次把"匹配 + 过滤 + 精修"说清楚
     *
     * 过滤的执行顺序(见 Detector::match(img, MatchParams)):
     *   1. class_ids        只匹配指定类别
     *   2. min_confidence   丢掉置信度不够的
     *   3. 计算每个结果的重叠度 overlap
     *   4. max_overlap      丢掉被遮挡太厉害的
     *   5. nms              非极大值抑制, 同一目标只留置信度最高的那个
     *   6. max_matches      截断到最大数量
     *   7. use_refine       对活下来的结果做 ICP 精修, 再按 min_fitness 过滤
     */
    struct MatchParams
    {
        // ---------- 类别 ----------
        std::vector<std::string> class_ids;  // 只匹配这些类别; 空 = 匹配全部类别

        // ---------- 置信度 ----------
        float min_confidence = 90.f;         // 置信度下限, 0~100(对应旧接口的 threshold)

        // ---------- 数量 ----------
        int max_matches = 0;                 // 最多返回几个结果, 0 = 不限

        // ---------- ICP 精修开关 ----------
        bool use_refine = false;             // true: 匹配后自动对每个结果跑 ICP, 填 transform/angle/scale/fitness
                                             // false: 不做精修, 速度快, transform 只有平移部分
        float min_fitness = 0.f;             // 精修后的内点率下限 0~1, 低于就丢弃(仅 use_refine 时生效)

        // ---------- 重叠度 ----------
        float max_overlap = 1.f;             // 重叠度上限 0~1; 超过说明该结果大部分被别的目标盖住, 丢弃
                                             // 1.0 = 不过滤, 0.5 = 自身一半以上被盖住就不要

        // ---------- 非极大值抑制 ----------
        bool nms = true;                     // 是否做 NMS(同一目标被多个模板/角度重复命中时只留最好的)
        float nms_overlap = 0.5f;            // NMS 的重叠度阈值 0~1; 与已保留结果重叠超过它就被抑制
                                             // 0 = 只要相交就抑制, 1 = 几乎不抑制

        // ---------- 其它 ----------
        cv::Mat masks;                       // 场景 mask, 只保留"匹配框中心在非零区内"的结果; 空 = 整幅图
        bool fill_overlap = true;            // 是否计算 overlap(关闭可省一点点时间)
    };

    class Detector
    {
    public:
        /**
             * \brief Empty constructor, initialize with read().
             */
        Detector();

        Detector(std::vector<int> T);
        /**
         * \brief 构造检测器
         * \param num_features  每个模板最多取多少个特征点(越大越准、越慢)。
         *                      注意: 它同时决定了置信度的分母 —— 置信度 = 匹配上的点数 / 总点数。
         *                      实际取不到这么多时会退化成"有多少用多少"(<=4 个点则放弃该模板)
         * \param T             金字塔每层的"位移容差"(像素)。T 越大越能容忍形变/噪声, 但定位越粗;
         *                      每层至少 4, 一般给 {4, 8}; 层数 = T.size()
         * \param weak_thresh   场景侧阈值(min_det_contrast): 场景梯度响应图只保留幅值超过它的边,
         *                      低于它的像素不参与匹配。调高可以抗噪声, 调低可以在低对比度图上找到目标。
         *                      它只影响匹配, 不参与训练选点。
         * \param strong_thresh 训练侧阈值(min_train_contrast): 只有梯度幅值超过它的点才会被选为模板特征点。
         *                      它只影响训练, 不参与场景响应图。
         */
        Detector(int num_features, std::vector<int> T, float weak_thresh = 30.0f, float strong_thresh = 60.0f);

        /**
         * \brief 在场景图上做匹配(完整参数版)
         * \param sources 场景图, 单通道灰度; 尺寸需为 16 的倍数(否则自己补边)
         * \param params  见 MatchParams: 类别 / 置信度 / 重叠度 / NMS / 最大数量 / ICP 开关
         * \return 过滤后的结果, 默认按置信度降序; 每个结果带 confidence / overlap / transform
         */
        std::vector<Match> match(cv::Mat sources, const MatchParams& params);

        /**
         * \brief 简化版, 等价于只设了 min_confidence 和 class_ids 的 MatchParams(不做 NMS、不精修)
         * \param threshold 置信度下限(0~100), 与 MatchParams::min_confidence 同义
         * \param class_ids 只匹配这些类别, 空 = 全部
         * \param masks     场景 mask(CV_8UC1/8UC3, 尺寸与 source 相同), 只保留匹配框中心在非零区内的结果
         */
        std::vector<Match> match(cv::Mat sources, float threshold,
            const std::vector<std::string>& class_ids = std::vector<std::string>(),
            const cv::Mat masks = cv::Mat());

        /**
         * \brief 训练一个模板
         * \param sources     训练图(灰度)
         * \param class_id    类别名, 匹配时可按类别过滤
         * \param object_mask 训练区域 mask(CV_8UC1, 非零处参与), 用来"涂抹掉"不想要的区域。
         *                    传空 = 整幅图都参与。注意内部会先 erode 1 像素, 避免取到区域边界外的梯度
         * \param num_features 覆盖构造时的 num_features; 0 = 用构造时的值
         * \return template_id(该类别内从 0 递增), 失败返回 -1
         */
        int addTemplate(const cv::Mat sources, const std::string& class_id,
            const cv::Mat& object_mask, int num_features = 0);

        int addTemplate_rotate(const std::string& class_id, int zero_id, float theta, cv::Point2f center);

        const cv::Ptr<ColorGradient>& getModalities() const { return modality; }

        int getT(int pyramid_level) const { return T_at_level[pyramid_level]; }

        int pyramidLevels() const { return pyramid_levels; }

        const std::vector<Template>& getTemplates(const std::string& class_id, int template_id) const;

        // 训练时用的 mask, 与 template_id 一一对应(空表示未记录, 例如从 yaml 读入的模板)
        const cv::Mat& getTemplateMask(const std::string& class_id, int template_id) const;
        // 从 yaml 读入模板后, 可用它补登记对应的 mask
        void setTemplateMask(const std::string& class_id, int template_id, const cv::Mat& mask);

        /**
         * \brief 计算某个 match 与真值 mask 的重叠度(IoU)
         * \param match        match() 返回的结果
         * \param gt_mask      场景图中目标的真值 mask(CV_8UC1, 非0即前景)
         * \param templ_mask   该 template 对应的训练 mask, 应与当时的训练 src 同尺寸;
         *                     留空则用 Detector 内部缓存的那份(addTemplate 时自动记录)
         * \param use_refine   true: 先跑 icp 精修再算; false: 只用 match 的平移
         * \return OverlapResult, 若失败(无 mask / 尺寸不符)返回全 0
         */
        OverlapResult computeIoU(const Match& match, const cv::Mat& gt_mask,
            const cv::Mat& templ_mask = cv::Mat(), bool use_refine = true);

        int numTemplates() const;
        int numTemplates(const std::string& class_id) const;
        int numClasses() const { return static_cast<int>(class_templates.size()); }

        std::vector<std::string> classIds() const;

        void read(const cv::FileNode& fn);
        void write(cv::FileStorage& fs) const;

        std::string readClass(const cv::FileNode& fn, const std::string& class_id_override = "");
        void writeClass(const std::string& class_id, cv::FileStorage& fs) const;

        void readClasses(const std::vector<std::string>& class_ids,
            const std::string& format = "templates_%s.yml.gz");
        void writeClasses(const std::string& format = "templates_%s.yml.gz") const;

        // ---- fusion 流水线相关(来自 fusion_fix_memo 分支) ----
        // true 时 match() 会在第 0 层额外输出 sobel 的 dx_/dy_(供 ICP 精修使用)
        bool set_produce_dxy = false;
        // true(默认)时, 除最粗层外的响应图只在粗层候选邻域涉及的 tile 上计算。
        // 置 false 可退回"每层全图算"的旧行为, 便于做 A/B 性能对比。
        bool enable_roi_response_map = true;
        // fusion ProcessManager 的滚动缓冲区, 跨 match() 调用复用避免重复分配
        std::vector<std::vector<char>> fusion_buffers;
        // 场景响应图构建的梯度幅值阈值 = 场景侧弱阈值(来自 ColorGradient::weak_threshold)。
        // weak 只在匹配侧生效, strong 只在训练侧选点生效, 两者职责不重叠。
        float res_map_mag_thresh = 30.0f;

        // 添加 clear_classes 方法(同时清掉训练 mask 缓存)
        void clear_classes() { class_templates.clear(); class_masks.clear(); }

        // 移除单个类别(重训/替换模板用): 类别不存在时静默返回, 不报错
        // 配合 MatcherCore::add_template_class 实现"同名类别重新加载 = 替换"语义,
        // 否则 readClass 的 CV_Assert 会让同句柄二次加载静默失败, 旧模板一直参与匹配
        void remove_class(const std::string& class_id)
        {
            class_templates.erase(class_id);
            class_masks.erase(class_id);
        }

        cv::Mat dx_, dy_; // dx dy recorded for icp

        // ---- ICP 场景缓存(优化): dx_/dy_ 内容不变时, 边缘点云 + KD-tree 只建一次。
        // 判据是内容比对(memcmp 当前 dx_/dy_ 与缓存副本): dx_/dy_ 走跨帧缓冲池后每帧
        // 数据指针不变, "指针相同 = 内容相同"的旧判据在视频流下会让 ICP 一直用第一帧
        // 的边缘点云; 而纯"每帧必重建"又让静态图重复匹配白付 ~10ms。内容相同则点云
        // 逐位相同, 两种负载下都严格正确(比对开销 ~0.6ms, 远小于重建)。
        // 注意: Detector 本身非线程安全(fusion_buffers 等成员已共享), 缓存同样如此。
        ::Scene_kdtree scene_cache_;
        ::KDTree_cpu kdtree_cache_;
        cv::Mat scene_cache_dx_, scene_cache_dy_;
        bool scene_cache_valid_ = false;
        // 本帧 ICP 场景点云只需覆盖各匹配结果的邻域(环境变量 SBM_ICP_SCENE_ROI 开启)。
        // match(img, MatchParams) 在精修循环前把所有结果的包围盒(外扩 ICP_SCENE_ROI_MARGIN)
        // 的并集存到这里, refine() 构建点云时只用 ROI 视图 + 坐标平移, 结果不变、点云变小。
        cv::Rect icp_scene_roi_pending_;
        bool icp_scene_roi_pending_valid_ = false;
        // 缓存实际使用的 ROI(内容相同但 ROI 变了也要重建)
        cv::Rect scene_cache_roi_;
        bool scene_cache_used_roi_ = false;
        // (B-1)快速模式下 dx_/dy_ 只补算"匹配包围盒并集"涉及的 tile 时, 这里记录
        // 实际有效的范围。match(img, MatchParams) 据此把 ICP 场景 ROI 夹到已覆盖
        // 范围内(refine 永远读不到未写区域); 全图补算/非快速模式下保持 invalid。
        cv::Rect icp_dxy_covered_;
        bool icp_dxy_covered_valid_ = false;
        // (B-1)跨帧自适应门控: 上一帧的"匹配并集 tile 覆盖率"是否小到值得延迟
        // Sobel(盈亏点约 40%, 低于它才省得多于 pass-2 的 tile 拷贝开销)。
        // 只影响性能决策不影响正确性; 视频流/重复匹配下覆盖率稳定, 一帧后即收敛。
        bool dxy_defer_next_ = true;
        // "点云是否需要重建"的判定(refine 里的内容比对 + ROI 对比)每帧只做一次:
        // refine 会被逐结果/逐用途调用多次, N 个结果重复 N 次 6MB 级 memcmp 是白付。
        // 低层 match() 开新帧时把 check_done_ 置回 false, 本帧第一次 refine() 做
        // 判定并把结论存 up_to_date_, 后续调用直接复用。
        bool scene_cache_check_done_ = false;
        bool scene_cache_up_to_date_ = false;

        /**
         * \brief 对单个 match 做 ICP 精修(手动版)
         *
         * ICP 的开关有两种用法:
         *   1. 自动: MatchParams::use_refine = true, match() 内部会对过滤后留下来的结果逐个精修
         *   2. 手动: 关闭 use_refine, 自己挑几个重要的结果再调本函数
         *
         * 返回的 transformation 是 3x3 相似变换(旋转+缩放+平移), 是**增量**矩阵:
         *   它作用在"模板点已经摆到 (match.x, match.y) 之后"的全局坐标上, 即 model -> scene 的修正量。
         *   想直接把模板画到场景上, 用 Match::transform(已合成好平移), 不用自己拼。
         *
         * 注意: 必须在 match() 之后调用, 它依赖 match() 填充的 dx_ / dy_, 否则抛 StsBadArg。
         *       fitness = 内点数 / 模板点数, 即"ICP 意义上的置信度"。
         */
        RegistrationResult refine(const Match& match);

        /// 某个 match 对应的目标矩形(模板包围盒摆到 match.x/y)
        cv::Rect matchRect(const Match& match) const;


    protected:
        cv::Ptr<ColorGradient> modality;
        int pyramid_levels;
        std::vector<int> T_at_level;

        typedef std::vector<Template> TemplatePyramid;
        typedef std::map<std::string, std::vector<TemplatePyramid>> TemplatesMap;
        TemplatesMap class_templates;

        // 与 class_templates 平行的训练 mask 缓存: [class_id][template_id]
        std::map<std::string, std::vector<cv::Mat>> class_masks;

        typedef std::vector<cv::Mat> LinearMemories;
        // Indexed as [pyramid level][ColorGradient][quantized label]
        typedef std::vector<std::vector<LinearMemories>> LinearMemoryPyramid;

        // ---- 跨帧缓冲池(优化): match() 每帧原本都要重新分配响应图/中间结果,
        // 同尺寸连续视频流下 create() 是 no-op, 直接复用, 省掉每帧 ~10MB 的堆分配。
        // 注意: Detector 非线程安全(与 fusion_buffers 同理), 单实例串行使用。
        std::vector<std::vector<LinearMemories>> lm_pool_;   // [level][0][ori]
        std::vector<cv::Mat> sobel_pool_a_, sobel_pool_b_, pyrdown_pool_, dxy_pool_;
        // (B-1)快速模式 ROI 补算 Sobel 时的死输出(Sxy 平面, 快速模式无人读,
        // 仅为满足 process 的出参契约), 跨帧复用避免每帧分配
        cv::Mat sobel_sink_;

        // 只在最粗层做全图粗搜, 把每个模板的候选缓存下来。
        // 候选需要在构建细层响应图之前就拿到, 因此从 matchClass 里提前了出来。
        void collectCoarseCandidates(const LinearMemoryPyramid& lm_pyramid,
            const std::vector<cv::Size>& sizes,
            float threshold,
            const std::string& class_id,
            const std::vector<TemplatePyramid>& template_pyramids,
            std::vector<std::vector<Match>>& candidates_by_template) const;

        // initial_candidates 非空时跳过粗搜, 直接用预先缓存的候选做逐层精化。
        void matchClass(const LinearMemoryPyramid& lm_pyramid,
            const std::vector<cv::Size>& sizes,
            float threshold, std::vector<Match>& matches,
            const std::string& class_id,
            const std::vector<TemplatePyramid>& template_pyramids,
            const std::vector<std::vector<Match>>* initial_candidates = nullptr) const;
    };

} // namespace line2Dup

namespace shape_based_matching {
    class shapeInfo_producer {
    public:
        cv::Mat src;
        cv::Mat mask;

        std::vector<float> angle_range;
        std::vector<float> scale_range;

        float angle_step = 15;
        float scale_step = 0.5;
        float eps = 0.00001f;

        class Info {
        public:
            float angle;
            float scale;

            Info() : angle(0), scale(1) {}  // 添加默认构造函数
            Info(float angle_, float scale_) {
                angle = angle_;
                scale = scale_;
            }
        };
        std::vector<Info> infos;

        // 添加默认构造函数
        shapeInfo_producer() {}

        shapeInfo_producer(cv::Mat src, cv::Mat mask = cv::Mat()) {
            this->src = src;
            if (mask.empty()) {
                // make sure we have masks
                this->mask = cv::Mat(src.size(), CV_8UC1, { 255 });
            }
            else {
                this->mask = mask;
            }
        }

        static cv::Mat transform(cv::Mat src, float angle, float scale) {
            cv::Mat dst;

            cv::Point2f center(src.cols / 2.0f, src.rows / 2.0f);
            cv::Mat rot_mat = cv::getRotationMatrix2D(center, angle, scale);
            cv::warpAffine(src, dst, rot_mat, src.size());

            return dst;
        }
        static void save_infos(std::vector<shapeInfo_producer::Info>& infos, std::string path = "infos.yaml") {
            cv::FileStorage fs(path, cv::FileStorage::WRITE);

            fs << "infos"
                << "[";
            for (int i = 0; i < infos.size(); i++)
            {
                fs << "{";
                fs << "angle" << infos[i].angle;
                fs << "scale" << infos[i].scale;
                fs << "}";
            }
            fs << "]";
        }
        static std::vector<Info> load_infos(std::string path = "info.yaml") {
            cv::FileStorage fs(path, cv::FileStorage::READ);

            std::vector<Info> infos;

            cv::FileNode infos_fn = fs["infos"];
            cv::FileNodeIterator it = infos_fn.begin(), it_end = infos_fn.end();
            for (int i = 0; it != it_end; ++it, i++)
            {
                infos.emplace_back(float((*it)["angle"]), float((*it)["scale"]));
            }
            return infos;
        }

        /// 沿 [lo, hi] 以 step 铺格点, 并强制补上两类"必须存在但单方向步进会漏掉"的值:
        ///   - 上端点 hi: 步长不整除区间长度时, `v <= hi + eps` 会把 hi 悄悄丢掉;
        ///   - 恒等档: 尺度 1.0 / 角度 0(以及区间内其它 360 的整数倍), 只要它落在区间内。
        ///
        /// 为什么恒等档是硬要求: 起点与步长一配合就会跳过它 ——
        ///   0.90~1.10 / step 0.15 -> {0.90, 1.05}      (没有 1.0, 差 5%)
        ///   -45~45   / step 2    -> {-45,-43,...,45}  (没有 0, 最近的是 ±1)
        /// 模板与目标差一点角度/尺度, 特征点就沿径向外漂: 漂移量 ≈ 半径 × 偏差。
        /// ROI 一大就致命 —— 1375px 宽的 ROI 差 1 度, 两端特征点漂 ≈12px, 远超金字塔
        /// 容差 T(4,8), 响应直接塌陷: 训练图自匹配都只剩 81 分(实测), 尺度差 5% 更狠。
        std::vector<float> spread_axis(float lo, float hi, float step, bool is_scale)
        {
            std::vector<float> vals;
            for (float v = lo; v <= hi + eps; v += step) vals.push_back(v);
            if (vals.empty()) vals.push_back(lo);

            auto push_if_new = [&vals](float v) {
                for (float e : vals) if (std::fabs(e - v) < 1e-4f) return;
                vals.push_back(v);
            };

            push_if_new(hi);                       // 上端点
            if (is_scale) {                        // 尺度恒等档 = 1.0
                if (lo - 1e-4f <= 1.f && 1.f <= hi + 1e-4f) push_if_new(1.f);
            } else {                               // 角度恒等档 = 0 (mod 360)
                int k0 = static_cast<int>(std::ceil((lo - 1e-4f) / 360.f));
                int k1 = static_cast<int>(std::floor((hi + 1e-4f) / 360.f));
                for (int k = k0; k <= k1; ++k) push_if_new(360.f * static_cast<float>(k));
            }
            std::sort(vals.begin(), vals.end());
            return vals;
        }

        void produce_infos() {
            infos.clear();

            assert(angle_range.size() <= 2);
            assert(scale_range.size() <= 2);
            assert(angle_step > eps * 10);
            assert(scale_step > eps * 10);

            // make sure range not empty
            if (angle_range.size() == 0) {
                angle_range.push_back(0);
            }
            if (scale_range.size() == 0) {
                scale_range.push_back(1);
            }

            // 单元素 = "只有这一档", 原样使用(不铺格点); 双元素 = 区间, 铺格点并补恒等档/端点
            std::vector<float> angles, scales;
            if (angle_range.size() == 1) {
                angles = {angle_range[0]};
            } else {
                assert(angle_range[1] > angle_range[0]);
                angles = spread_axis(angle_range[0], angle_range[1], angle_step, false);
            }
            if (scale_range.size() == 1) {
                scales = {scale_range[0]};
            } else {
                assert(scale_range[1] > scale_range[0]);
                scales = spread_axis(scale_range[0], scale_range[1], scale_step, true);
            }

            // 尺度外层 / 角度内层, 与旧实现的枚举顺序保持一致
            for (float scale : scales) {
                for (float angle : angles) {
                    infos.emplace_back(angle, scale);
                }
            }
        }

        cv::Mat src_of(const Info& info) {
            return transform(src, info.angle, info.scale);
        }

        cv::Mat mask_of(const Info& info) {
            return (transform(mask, info.angle, info.scale) > 0);
        }
    };

}

#endif