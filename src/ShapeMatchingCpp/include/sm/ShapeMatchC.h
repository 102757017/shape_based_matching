/* ===========================================================================
 * ShapeMatchC.h - 形状匹配 C ABI 高层接口 (纯 C, 无 C++ 依赖, 可用于 FFI)
 *
 * 接口设计参考 shape_based_matching (icp_refined) 项目的对外风格:
 *   line2Dup::Detector::addTemplate(img, class_id, mask)   -> smc_add_template
 *     (多模板登记 + 模板侧掩膜)
 *   line2Dup::Detector::match(img, score, ids, masks)      -> smc_match
 *     (多模板匹配 + 搜索侧屏蔽区域 dysm)
 *   shape_based_matching::shapeInfo_producer (angle/scale range) -> SmcTplParams
 *   cuda_icp::ICP2D_Point2Plane_cpu + RegistrationResult   -> smc_refine_icp
 *     (ICP 位姿精化 + fitness/rmse 质量指标)
 *
 * 核心算法: C. Steger 形状匹配 (梯度方向特征 + 图像金字塔 + 贪心早停 +
 *           亚像素抛物线), 对应海康 VisionMaster 高精度匹配/快速匹配;
 *           支持旋转 0~360°、缩放、多目标、多模板、屏蔽区域。
 *
 * 依赖: 零第三方库 (构建可选 stb_image 支持读 JPG/PNG, 接口本身只收内存图像)。
 *
 * 线程约定: 同一 smc_matcher 句柄不支持并发调用 (可跨线程顺序使用);
 *           不同句柄可并发。
 * =========================================================================== */
#ifndef SM_SHAPE_MATCH_C_H
#define SM_SHAPE_MATCH_C_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- 版本 ---- */
#define SM_C_API_VERSION 1

/* ---- 错误码 (负值) ---- */
#define SM_OK              0
#define SM_ERR_INVALID    (-1)   /* 空指针/非法参数 */
#define SM_ERR_TEMPLATE   (-2)   /* 模板创建失败 (见 smc_last_error) */
#define SM_ERR_NOT_FOUND  (-3)   /* 模板 id 不存在 */
#define SM_ERR_MATCH      (-4)   /* 匹配失败 (见 smc_last_error) */
#define SM_ERR_NOMEM      (-5)   /* 内存不足 */
#define SM_ERR_OVERFLOW   (-6)   /* 输出缓冲不足 (结果已截断到 max_out) */
#define SM_ERR_UNSUPPORTED (-7)  /* 不支持的参数组合 */

/* 不透明句柄: 多模板管理器 */
typedef struct smc_matcher smc_matcher;

/* ---------------- 数据结构 ---------------- */

/* 单个匹配结果 */
typedef struct SmcMatch {
    int    template_id;      /* 命中的模板 id */
    double x, y;             /* 模板 ROI 中心在搜索图中的亚像素位置 (随旋转/缩放) */
    double ox, oy;           /* 旋转中心 (模板特征质心) 在搜索图中的位置 */
    double angle_deg;        /* 旋转角 [-180,180), 图像坐标系 y 向下, 正值=屏幕顺时针 */
    double scale;            /* 缩放系数 (模板 -> 图像) */
    double score;            /* 相似度得分 [0,1] */
    double ncc;              /* 回投 NCC 验证值 (verify_ncc=1 时有效, 否则 -2) */
    double icp_fitness;      /* ICP 内点比例 [0,1] (use_icp=1 时有效, 否则 -1) */
    double icp_rmse;         /* ICP 内点 RMSE (px) */
    int    icp_applied;      /* ICP 精化位姿是否被采纳 (0/1) */
} SmcMatch;

/* 模板创建参数 (全部 0/-1 = 使用内置自动参数, VM 风格由模板图自动计算) */
typedef struct SmcTplParams {
    int    num_levels;          /* 金字塔层数; 0=自动 */
    double angle_start;         /* 模板训练角度起始 (度); 0=自动 (-180) */
    double angle_extent;        /* 模板训练角度范围 (度); 0=自动 (360) */
    double angle_step_deg;      /* 第 0 层角度步长 (度); 0=自动 */
    int    use_scale;           /* -1=默认(开), 0=关, 1=开 */
    double scale_min;           /* 最小缩放; 0=自动 (0.9) */
    double scale_max;           /* 最大缩放; 0=自动 (1.1) */
    double scale_step;          /* 第 0 层缩放步长; 0=自动 */
    double min_contrast;        /* 最小对比度 (模板侧特征筛选); 0=自动 */
    double search_min_contrast; /* 搜索侧梯度清零阈值; 0=自动 (1.5) */
    int    min_edge_len;        /* 最短边缘段 (px); 0=自动 */
    int    max_points_l0;       /* 第 0 层最大特征点数; 0=自动 (高精度 2200/快速 1200) */
    int    precise;             /* -1=默认(高精度), 1=高精度模式, 0=快速模式 */
    int    robust_check;        /* -1=默认(开), 0=关, 1=开: 退化自匹配鲁棒性自检 */
    char   name[64];            /* 模板名 (可空, 空 = "tpl_<id>") */
} SmcTplParams;

/* 匹配参数 (0 值 = 沿用模板创建值 / 自动) */
typedef struct SmcMatchParams {
    double min_score;           /* 0 = 模板自动建议值 */
    int    max_matches;         /* 0 = 1 */
    double max_overlap;         /* 0 = 0.25 */
    double angle_start;         /* 运行期角度范围 (angle_extent>0 时生效, 可窄化) */
    double angle_extent;        /* 0 = 沿用模板训练范围 */
    int    use_scale;           /* -1=沿用模板, 0=关, 1=开 */
    double scale_min;           /* 0 = 沿用模板 */
    double scale_max;           /* 0 = 沿用模板 */
    int    threads;             /* 0 = 自动 */
    int    use_icp;             /* 1 = ICP 位姿精化 (icp_refined 风格) */
    int    icp_max_iter;        /* 0 = 20 */
    double icp_max_corr_dist;   /* ICP 对应点最大距离 (px); 0 = 自动 (直径/8) */
    double icp_min_fitness;     /* ICP fitness 采纳下限; 0 = 0.55 */
    int    verify_ncc;          /* 1 = 回投 NCC 验证 */
} SmcMatchParams;

/* 模板信息 (自动参数报告) */
typedef struct SmcTplInfo {
    int    levels;              /* 金字塔层数 */
    int    roi[4];              /* 模板 ROI {x,y,w,h} (模板原图坐标) */
    double diameter;            /* 模型直径 (px) */
    double angle_step0;         /* 第 0 层角度步长 (度) */
    double angle_step_top;      /* 顶层角度步长 (度) */
    double scale_step0;         /* 第 0 层缩放步长 */
    double min_contrast;        /* 最小对比度 */
    int    points_l0;           /* 第 0 层实际特征点数 */
    int    max_points_l0;
    int    min_edge_len;
    double suggest_min_score;   /* 区分度分析建议 minScore */
    double robust_score;        /* 鲁棒性自检分 (-1 = 未计算) */
    char   name[64];
} SmcTplInfo;

/* ICP 精化结果 (对应 icp_refined 的 RegistrationResult) */
typedef struct SmcIcpResult {
    double dx, dy, dtheta_deg;  /* 相对输入位姿的增量 */
    double x, y;                /* 精化后的 ROI 中心 */
    double ox, oy;              /* 精化后的旋转中心 */
    double angle_deg;           /* 精化后的角度 */
    double fitness;             /* 内点比例 [0,1] */
    double rmse;                /* 内点 RMSE (px) */
    int    iters;               /* 迭代次数 */
    int    applied;             /* 是否采纳 (fitness/幅度校验通过) */
} SmcIcpResult;

/* ---------------- 生命周期 ---------------- */

/* 创建多模板匹配器句柄; 失败返回 NULL */
smc_matcher* smc_create(void);

/* 销毁句柄 (可传 NULL) */
void smc_destroy(smc_matcher* m);

/* ---------------- 多模板管理 ---------------- */

/* 登记模板。
 *   img/img_stride : 8 位灰度模板图 (stride<=0 时按 w)
 *   mask/mask_stride: 同尺寸 8 位掩膜, 0=排除区域 (不参与特征提取与 NCC),
 *                     NULL=整图有效; 对应 VM "模板屏蔽区域"
 *   roi: 可选 {x,y,w,h} 模板 ROI, NULL=自动提取 (Otsu+最大暗色连通域)
 *   p  : 可选创建参数 (NULL=全部自动)
 *   out_id: 成功时写入模板 id (>=0)
 * 返回 SM_OK 或负错误码。 */
int smc_add_template(smc_matcher* m,
                     const uint8_t* img, int w, int h, int img_stride,
                     const uint8_t* mask, int mask_stride,
                     const int* roi,
                     const SmcTplParams* p,
                     int* out_id);

/* 删除模板; 返回 SM_OK / SM_ERR_NOT_FOUND */
int smc_remove_template(smc_matcher* m, int template_id);

/* 当前模板数 */
int smc_num_templates(const smc_matcher* m);

/* 列出全部模板 id (out_ids 至少 smc_num_templates() 个); 返回写入数或负错误码 */
int smc_template_ids(const smc_matcher* m, int* out_ids, int max_n);

/* 查询模板信息 (自动参数报告); 返回 SM_OK / SM_ERR_NOT_FOUND */
int smc_get_template_info(const smc_matcher* m, int template_id, SmcTplInfo* out);

/* 查询模板训练时的角度/缩放范围 (写入 out_angle[0]=start,out[1]=extent;
 * out_scale[0]=min,out[1]=max); 返回 SM_OK / SM_ERR_NOT_FOUND */
int smc_get_template_range(const smc_matcher* m, int template_id,
                           double* out_angle, double* out_scale);

/* ---------------- 匹配 ---------------- */

/* 多模板匹配。
 *   img: 8 位灰度搜索图
 *   dysm: 搜索侧屏蔽区域掩膜 (同 img 尺寸), 0=屏蔽 (该区域梯度不参与评分,
 *         位姿覆盖屏蔽区的比例越高得分越低), NULL=整图可搜索;
 *         对应 VM "搜索屏蔽区域" / line2Dup match() 的 masks 参数
 *   ids/n_ids: 参与的模板子集 (NULL/0 = 全部模板)
 *   p: 可选匹配参数 (NULL=默认)
 *   out_matches: 输出数组 (调用方分配)
 *   max_out: 数组容量; 结果按得分降序写入, 超出容量截断 (返回 SM_ERR_OVERFLOW
 *            但仍写入 max_out 个)
 *   out_n: 实际结果数 (可空)
 * 返回: >=0 结果数, 负错误码。 */
int smc_match(smc_matcher* m,
              const uint8_t* img, int w, int h, int img_stride,
              const uint8_t* dysm, int dysm_stride,
              const int* ids, int n_ids,
              const SmcMatchParams* p,
              SmcMatch* out_matches, int max_out, int* out_n);

/* 对单条结果 (或外部来源的位姿) 做 ICP 精化, icp_refined 用法:
 *   SmcMatch m = ...;   (来自 smc_match 或外部位姿: x,y/ox,oy/angle_deg/scale)
 *   smc_refine_icp(h, tpl_id, img, w, h, stride, &m, &p, &icp_result);
 * 返回 SM_OK 表示精化位姿已采纳; SM_ERR_MATCH 表示未采纳 (结果仍返回 fitness);
 * out 可空。 */
int smc_refine_icp(smc_matcher* m, int template_id,
                   const uint8_t* img, int w, int h, int img_stride,
                   SmcMatch* match /*in-out*/,
                   const SmcMatchParams* p /*可空*/,
                   SmcIcpResult* out /*可空*/);

/* ---------------- 诊断 ---------------- */

/* 最近一次错误描述 (线程局部); 无错误返回空串 */
const char* smc_last_error(const smc_matcher* m);

/* 版本串 "shape_match_c <api>.<core>" */
int smc_version(char* buf, int buflen);

/* 参数初始化辅助: 填默认值 (0/-1 = 自动) */
void smc_tpl_params_init(SmcTplParams* p);
void smc_match_params_init(SmcMatchParams* p);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* SM_SHAPE_MATCH_C_H */
