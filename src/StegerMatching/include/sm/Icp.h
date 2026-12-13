// ============================================================================
// Icp.h - 2D 点到面 ICP 位姿精化 (借鉴 shape_based_matching icp_refined 的
//         cuda_icp::ICP2D_Point2Plane_cpu 接口语义)
//
// 用途: 形状匹配给出的候选位姿 (角度/平移) 用 ICP 对齐到搜索图强边缘点云,
//       消除金字塔网格量化的残余误差, 输出更精细的位姿与质量指标
//       (fitness 内点比例 / rmse 内点均方根误差)。
//
// 接口对应关系 (icp_refined -> 本实现):
//   cuda_icp::ICPConvergenceCriteria -> IcpCriteria
//   cuda_icp::RegistrationResult     -> IcpResult (transformation -> dtheta/dtx/dty)
//   Scene_edge.init_Scene_edge_cpu   -> IcpScene::build
//   ICP2D_Point2Plane_cpu            -> icp2DPoint2Plane
// ============================================================================
#pragma once
#include "ImgProc.h"
#include <vector>

namespace sm {

// ICP 收敛准则
struct IcpCriteria {
    int    maxIter     = 20;     // 最大迭代次数
    double maxCorrDist = 20.0;   // 对应点最大距离 (px); 超出视为外点不参与求解
    double relRmseTol  = 1e-3;   // RMSE 相对变化 < 该值视为收敛
    double deltaTol    = 1e-4;   // 增量收敛阈值 (px / rad)
};

// ICP 精化结果
struct IcpResult {
    double dtheta = 0;           // 相对初始角度的增量 (rad)
    double dtx = 0, dty = 0;     // 相对初始平移的增量 (px)
    double fitness = 0;          // 内点比例 [0,1]: 建立有效对应的模型点占比
    double rmse = 0;             // 内点 RMSE (px)
    int    iters = 0;            // 实际迭代次数
    bool   ok = false;           // 是否正常收敛 (对应点充足且方程可解)
};

// 场景边缘点云 (搜索图强边缘点, 法向 = 梯度方向), 均匀网格加速最近邻查询
struct IcpScene {
    int n = 0;
    std::vector<float> x, y, nx, ny;
    // 均匀网格: 单元边长 = maxCorrDist, 查询 3x3 邻域
    double cell = 20.0;
    int gw = 0, gh = 0;
    double gx0 = 0, gy0 = 0;     // 网格原点 (点云包围盒 - cell)
    std::vector<int32_t> head;   // 网格单元 -> 首点索引 (-1 空)
    std::vector<int32_t> next;   // 单链表

    void build(const EdgePointSet& pts, double maxCorrDist);
    // 最近邻查询 (3x3 网格邻域), 返回是否找到 maxDist2 内的对应点
    bool queryNN(float px, float py, float maxDist2,
                 float& qx, float& qy, float& qnx, float& qny) const;
};

// 2D 点到面 ICP: 精化位姿 (angleRad0, ox0, oy0)。
// 模型点 (mx,my) 为相对旋转中心的模版坐标; 缩放固定不参与精化
// (scale 已由抛物线亚像素给出; 与 icp_refined 的 so3 版本语义一致)。
// 输出精化后的角度/平移 (angleRadOut/oxOut/oyOut) 与质量指标。
IcpResult icp2DPoint2Plane(const IcpScene& scene,
                           const std::vector<float>& mx, const std::vector<float>& my,
                           double angleRad0, double ox0, double oy0,
                           const IcpCriteria& crit,
                           double& angleRadOut, double& oxOut, double& oyOut);

}  // namespace sm
