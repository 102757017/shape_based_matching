#ifndef SBM_COMPAT_H
#define SBM_COMPAT_H
/* ============================================================================
 * sbm_compat.h - 与 shape_based_matching (icp_refined 分支) C ABI 对齐的接口子集
 *
 * 本头文件的类型名/结构体布局/函数签名与上游
 *   https://github.com/102757017/shape_based_matching (icp_refined)
 *   bindings/c_api/matcher_c.h  保持一致 (BSD-2-Clause)。
 * 原本链接 sbm C ABI 的调用方 (C/C++/C# P/Invoke/Rust) 只需把头文件换成
 * 本文件、动态库换成 libsteger_match.so 即可编译链接 (椭圆检测 API 除外,
 * 见下方"未对齐项")。
 *
 * 内核: C. Steger 形状匹配 (本库自研零依赖实现), 对应海康 VisionMaster
 *       高精度匹配/快速匹配; 由 src/SbmCompat.cpp 适配到 sbm 语义。
 *
 * ============================ 已对齐项 =====================================
 *   1. 模板身份: 字符串 class_id (UTF-8, 中文可用), 一类一个模板
 *   2. 模板持久化: sbm_train 落盘 <base>.yaml + <base>.info.json + <base>.jpg;
 *      sbm_add_template_class 传 yaml/info.json/json 任意一份即可加载,
 *      要求同目录两份文件齐备 (与上游同一契约)
 *   3. 训练侧屏蔽: exclusion_zones(矩形/椭圆) + positive_mask(白名单涂抹,
 *      非0=参与) + negative_mask(黑名单涂抹, 非0=排除), 组合顺序与上游一致:
 *      正向白名单(缺省=整个 ROI) -> 负向清零 -> 排除区清零
 *   4. 搜索侧屏蔽: masks 非0=参与 (上游语义; 内部转为本库 0=屏蔽的 dysm)
 *   5. 匹配管线顺序: 阈值过滤 -> fill_overlap(交/自身面积, 轴对齐框) ->
 *      max_overlap 过滤 -> NMS(贪心, 分母=被抑制者自身面积) / 关闭时同目标
 *      去重(>0.9) -> max_matches 截断 -> ICP 精修 -> min_fitness 过滤
 *   6. 结果字段: class_id/template_id/score(0~100)/x,y(模板原点)/
 *      refined_x,y(命中框中心)/refined_angle(正=屏幕逆时针, OpenCV 口径)/
 *      refined_box_points(4角点)/matched_features(场景坐标特征点)/
 *      fitness/overlap/grasp_points/angle, scale(命中模板训练角/缩放),
 *      refined_scale(ICP 额外缩放; 最终大小 = scale * refined_scale)
 *   7. 评分口径: confidence = 匹配特征点比例 0~1, score = 百分制 0~100;
 *      score_threshold 同为 0~100
 *
 * ============================ 未对齐项 (原因) ==============================
 *   a. 椭圆检测 API (sbm_detect_ellipses / sbm_aamed_*): 上游集成的是两套
 *      独立的第三方椭圆检测算法, 与形状匹配无关, 本库不复刻。
 *   b. yaml/info.json 内容不跨库互换: 模板特征表示不同 (上游 line2Dup 量化
 *      方向短码 vs 本库连续梯度方向向量), 文件 schema 相同但数值只被本库
 *      解释; 反之亦然。跨库迁移请用 sbm_train 重新训练。
 *   c. template_id 恒为 0: 上游按 angle_step/scale_step 逐个训练旋转/缩放
 *      模板变体 (templates[tid] 各带 angle/scale), 本库单模板连续搜索
 *      角度/缩放, 等价于"只有一个 angle=0/scale=1 的基础模板",
 *      位姿差异全部体现在 refined_angle/refined_scale 里。
 *   d. padding: 上游训练时给模板图加 padding 以容纳旋转/缩放变体, 框/重叠
 *      计算含 padding; 本库无需 padding, 框即 ROI 本体 (角度 0、缩放 1 时
 *      两者只差一个常数边距, NMS 行为一致)。
 *   e. pyramid_levels: 上游是"每层位移容差 T"列表 (如 [4,8] = 2 层), 与金字塔层数
 *      没有对应关系; 本库不据此定层数, 层数与各层步长一律按模型尺寸自动推导。
 *   h. angle_step / scale_step: 上游是离散模板变体之间的间隔 (习惯值 15° / 0.05~0.1),
 *      比本内核搜索所需的第 0 层步长粗 1~2 个数量级, 照搬会让偏离网格的位姿丢匹配;
 *      本库不据此定步长 (自动推导), 落盘 / 回显 / override 仍保留调用方的原值。
 *   f. weak/strong_thresh 梯度幅值尺度: 上游用原始 3x3 Sobel 幅值, 本库
 *      Sobel 有 /4 归一化, 换算系数 4 (thresh_sbm ~= 4 * thresh_sm);
 *      对齐层内已自动换算, 调用方无感。
 *   g. estimate_thresholds: 输出口径一致 (含退化场景鲁棒分), 但候选搜索
 *      用本库的 VM 式自动参数 (梯度分位撒点 + 退化自匹配校验), 不是上游
 *      的逐候选全量扫描。
 *
 * 其余约定与上游一致: cdecl; 返回 0/负错误码; 返回指针的函数失败返回 NULL;
 * 结果里的 const char* / const double* 指向库内部缓冲, 下一次调用或
 * sbm_destroy() 前有效, 调用方不要 free。
 * 线程约定: 同一句柄不支持并发调用; 不同句柄可并发。
 * ==========================================================================*/

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
    #if defined(SBM_BUILD)
        #define SBM_API __declspec(dllexport)
    #elif defined(SBM_STATIC)
        #define SBM_API
    #else
        #define SBM_API __declspec(dllimport)
    #endif
#else
    #define SBM_API __attribute__((visibility("default")))
#endif

/* ---------------- 图像: 行优先, channels=1 灰度 / 3 为 BGR ---------------- */
typedef struct sbm_image_t {
    const unsigned char* data;
    int width;
    int height;
    int channels;                /* 1 或 3 */
    int step;                    /* 每行字节数; 0 表示 width*channels */
} sbm_image_t;

/* ---------------- 训练参数 ---------------- */
#define SBM_MAX_PYRAMID_LEVELS 8
typedef struct sbm_train_params_t {
    int feature_num;             /* 特征点数 (映射为本库 L0 模型点上限) */
    int pyramid_level_count;     /* >0 时作为金字塔层数 */
    int pyramid_levels[SBM_MAX_PYRAMID_LEVELS];
    double weak_thresh;          /* 场景侧阈值 (内部 /4 映射到本库尺度; <=0 自动) */
    double strong_thresh;        /* 训练侧阈值 (同上; <=0 自动) */
    double angle_start;
    double angle_extent;         /* <=0 = 不训练旋转 */
    double angle_step;
    double scale_start;
    double scale_end;            /* == scale_start 时关闭缩放搜索 */
    double scale_step;
} sbm_train_params_t;

/* ---------------- 排除区 ---------------- */
typedef struct sbm_exclusion_zone_t {
    const char* type;   /* "exclude_rect" 或 "exclude_ellipse" */
    int x, y, w, h;
} sbm_exclusion_zone_t;

/* ---------------- 训练结果 ---------------- */
typedef struct sbm_train_result_t {
    const char* yaml_path;
    const char* info_path;
    const char* preview_path;    /* 本库不产预览文件, 恒为 NULL */
    const char* save_dir;
    const char* base_name;
    int template_count;          /* 本库连续搜索, 恒为 1 */
    sbm_image_t features_image;  /* ROI 原图 + 特征点红点, 3 通道 BGR,
                                  * 指向库内部缓冲, 下次调用前有效 */
} sbm_train_result_t;

/* ---------------- 阈值自动探测参数 ---------------- */
typedef struct sbm_threshold_search_params_t {
    int feature_num;                            /* <=0 -> 100 */
    int pyramid_level_count;                    /* <=0 -> [4, 8] (只影响自检) */
    int pyramid_levels[SBM_MAX_PYRAMID_LEVELS];
    double scale_end;                           /* <=0 -> 1.0 */
    double weak_ratio;                          /* <=0 -> 0.5 */
    double strong_min;                          /* <=0 -> 4.0 */
    double strong_max;                          /* <=0 -> 255.0 */
    int run_self_check;                         /* 0=默认(开) */
} sbm_threshold_search_params_t;

/* ---------------- 阈值自动探测结果 ---------------- */
typedef struct sbm_threshold_estimate_t {
    double weak_thresh;             /* 建议弱阈值: 场景侧 */
    double strong_thresh;           /* 建议强阈值: 训练侧 */
    int ok;                         /* 1 = 建议值可信 */
    int mask_pixels;                /* 参与训练的有效像素数 */
    int requested_features;         /* 期望特征点数 */
    int candidates;                 /* 该阈值下的候选点数 */
    int features;                   /* 该阈值下实际取到的特征点数 */
    double median_gradient;         /* 有效区梯度中位数 (上游 Sobel 尺度) */
    double p95_gradient;
    double robust_score;            /* 退化场景自匹配最低置信度 (0~100) */
    double self_score;              /* 原图自匹配得分, -1 = 未计算 */
    const char* note;               /* 库内部缓冲 */
    sbm_image_t features_image;     /* ROI 原图 + 特征点红点, BGR */
} sbm_threshold_estimate_t;

/* ---------------- 匹配结果 ---------------- */
typedef struct sbm_match_result_t {
    const char* class_id;
    int template_id;             /* 恒为 0 (见头注释 c 项) */
    double score;                /* 百分制 0~100 */
    double x, y;                 /* 模板原点 (ROI 左上角) 的场景坐标 */
    int icp_refined;             /* 1 = 本次匹配请求了 ICP 精修 */
    double box[8];               /* 旋转外框 4 角点: x0,y0,x1,y1,x2,y2,x3,y3 */
    int feature_count;
    const double* features;      /* 匹配特征点: x,y,... 共 2*feature_count */
    double refined_x, refined_y, refined_angle;
    double fitness;              /* ICP 内点比例, 未精修 -1 */
    double overlap;              /* 被(其他结果)遮挡率: max(交/自身面积) */
    int grasp_count;
    const double* grasp_points;  /* 抓取点: x,y,... */
    double angle;                /* 命中模板训练角 (本库恒 0) */
    double scale;                /* 命中模板训练缩放 (本库恒 1) */
    double refined_scale;        /* 最终大小 = scale * refined_scale */
} sbm_match_result_t;

/* ============================ 句柄 ============================ */

SBM_API void* sbm_create(void);
SBM_API void  sbm_destroy(void* handle);
SBM_API void  sbm_clear(void* handle);   /* 清空已加载的模板 */

/* 填一份默认训练参数 (feature_num=100, pyramid=[4,8], weak=30, strong=60,
 * angle_step=15, scale 1..1/0.5 —— 与上游 sbm_train_params_init 一致) */
SBM_API void  sbm_train_params_init(sbm_train_params_t* params);

/* ============================ 训练 ============================ */
/* 训练并落盘: <save_dir>/<base>.yaml + <base>.info.json + <base>.jpg。
 * 注: <base>.jpg 内容为 PNG 编码的灰度模板 ROI (零依赖实现), OpenCV
 *     cv2.imdecode 按内容识别, 不受扩展名影响。
 * positive/negative mask: 整图或 ROI 尺寸, 非0语义见头注释 3/4 项。
 * 返回 0 成功, 负数为错误码。 */
SBM_API int   sbm_train(void* handle,
                        const sbm_image_t* image,
                        const int roi[4],            /* x, y, w, h */
                        const char* class_id,        /* UTF-8, 中文可用 */
                        const sbm_train_params_t* params,
                        const char* save_dir,        /* UTF-8, 中文可用 */
                        const sbm_exclusion_zone_t* zones,   /* 可为 NULL */
                        int zone_count,
                        const sbm_image_t* positive_mask,    /* 可为 NULL */
                        const sbm_image_t* negative_mask,    /* 可为 NULL */
                        sbm_train_result_t* out);

/* ============================ 加载 ============================ */
/* path 可为 <base>.yaml / <base>.info.json / <base>.json, 自动推算同目录
 * 另一份, 两份齐备才能加载 (与上游一致)。加载 = 用落盘的模板图按记录参数
 * 重训 (本库建模确定性, 结果与训练时一致)。角度/缩放步长取 info.json 的
 * sm_angle_step / sm_scale_step (旧版文件回退读 yaml), 均无记录则按自动步长。
 * override 传 NULL 表示不覆盖; 可覆盖字段与上游相同:
 *   feature_num / pyramid_levels / weak_thresh / strong_thresh。
 * 返回 class_id (库内部缓冲), 失败返回 NULL。 */
SBM_API const char* sbm_add_template_class(void* handle,
                                           const char* path,
                                           const sbm_train_params_t* override_params,
                                           sbm_train_params_t* out_final_params);

SBM_API int         sbm_loaded_class_count(void* handle);
SBM_API const char* sbm_loaded_class_id(void* handle, int index);

/* 某类别训练时主模板的特征点 (ROI 坐标); 返回写入点数, 负数为错误码。
 * out_xy 传 NULL 表示"只要数量"。 */
SBM_API int sbm_base_features(void* handle, const char* class_id,
                              double* out_xy, int max_points);

/* ============================ 阈值自动探测 ============================ */
SBM_API void  sbm_threshold_search_params_init(sbm_threshold_search_params_t* params);

SBM_API int   sbm_estimate_thresholds(void* handle,
                                      const sbm_image_t* image,
                                      const int roi[4],
                                      const sbm_threshold_search_params_t* params,
                                      const sbm_exclusion_zone_t* zones,
                                      int zone_count,
                                      const sbm_image_t* positive_mask,
                                      const sbm_image_t* negative_mask,
                                      sbm_threshold_estimate_t* out);

/* ============================ 匹配 ============================ */
/* 抓取点配置: {class_id -> [[x,y],...]} (ROI 坐标), count=0 清除该类别配置。
 * 必须在 sbm_match 之前调用; 未设置则抓取点退化为精修中心。 */
SBM_API int sbm_set_grasp_points(void* handle, const char* class_id,
                                 const double* xy, int count);

/* 返回匹配到的结果个数 (可能为 0), 负数为错误码。
 * class_ids 传 NULL 或 count<=0 表示匹配全部已加载类别。
 * masks 非0=参与匹配 (上游语义)。结果经 sbm_match_result 逐条取出。 */
SBM_API int sbm_match(void* handle,
                      const sbm_image_t* image,
                      double score_threshold,          /* 0~100 */
                      const char* const* class_ids,
                      int class_id_count,
                      int use_nms, double nms_threshold,
                      int max_matches, double min_fitness, int use_refine,
                      double max_overlap,
                      const sbm_image_t* masks,        /* 可为 NULL */
                      int fill_overlap);

/* 取第 index 个匹配结果 (0 <= index < sbm_match 的返回值) */
SBM_API int sbm_match_result(void* handle, int index, sbm_match_result_t* out);

/* ============================ 错误 ============================ */
SBM_API const char* sbm_last_error(void* handle);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* SBM_COMPAT_H */
