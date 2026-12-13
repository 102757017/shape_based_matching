// ============================================================================
// Icp.cpp - 2D 点到面 ICP 实现
//
// 数学: 模型点 p 变换为 p' = R(theta)·p + t, 残差 e = n·(q - p') (点到面距离)。
// 线性化 dR/dtheta·p = (-p'_y, p'_x) (绕旋转中心的角增量):
//   J = [n·(-p'_y, p'_x), n_x, n_y],  b = n·(q - p')
// 每轮累计 3x3 正规方程 ATA·delta = ATb, 解出 (dtheta, dtx, dty) 后
// R <- R(dtheta)·R, t <- t + (dtx, dty), 直至收敛。
// ============================================================================
#include "sm/Icp.h"
#include <cmath>
#include <cstring>

namespace sm {

static const double k2PiWrap = 3.14159265358979323846;

static inline double wrapPi(double a) {
    while (a > k2PiWrap) a -= 2 * k2PiWrap;
    while (a < -k2PiWrap) a += 2 * k2PiWrap;
    return a;
}

// ---------------- 场景构建 ----------------
void IcpScene::build(const EdgePointSet& pts, double maxCorrDist) {
    n = (int)pts.size();
    x.resize(n); y.resize(n); nx.resize(n); ny.resize(n);
    double minX = 1e18, minY = 1e18, maxX = -1e18, maxY = -1e18;
    for (int i = 0; i < n; ++i) {
        x[i] = pts.x[i]; y[i] = pts.y[i];
        nx[i] = pts.gx[i]; ny[i] = pts.gy[i];
        minX = std::min(minX, (double)x[i]); maxX = std::max(maxX, (double)x[i]);
        minY = std::min(minY, (double)y[i]); maxY = std::max(maxY, (double)y[i]);
    }
    cell = std::max(4.0, maxCorrDist);
    gx0 = minX - cell; gy0 = minY - cell;
    gw = std::max(1, (int)((maxX - minX) / cell) + 3);
    gh = std::max(1, (int)((maxY - minY) / cell) + 3);
    head.assign((size_t)gw * gh, -1);
    next.assign(n, -1);
    for (int i = 0; i < n; ++i) {
        int cx = (int)(((double)x[i] - gx0) / cell);
        int cy = (int)(((double)y[i] - gy0) / cell);
        cx = std::min(gw - 1, std::max(0, cx));
        cy = std::min(gh - 1, std::max(0, cy));
        const size_t k = (size_t)cy * gw + cx;
        next[i] = head[k];
        head[k] = i;
    }
}

bool IcpScene::queryNN(float px, float py, float maxDist2,
                       float& qx, float& qy, float& qnx, float& qny) const {
    if (n <= 0) return false;
    int cx = (int)(((double)px - gx0) / cell);
    int cy = (int)(((double)py - gy0) / cell);
    cx = std::min(gw - 1, std::max(0, cx));
    cy = std::min(gh - 1, std::max(0, cy));
    float bestD2 = maxDist2;
    int bestI = -1;
    for (int dy = -1; dy <= 1; ++dy) {
        const int yy = cy + dy;
        if (yy < 0 || yy >= gh) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            const int xx = cx + dx;
            if (xx < 0 || xx >= gw) continue;
            for (int i = head[(size_t)yy * gw + xx]; i >= 0; i = next[i]) {
                const float ddx = px - x[i], ddy = py - y[i];
                const float d2 = ddx * ddx + ddy * ddy;
                if (d2 < bestD2) { bestD2 = d2; bestI = i; }
            }
        }
    }
    if (bestI < 0) return false;
    qx = x[bestI]; qy = y[bestI]; qnx = nx[bestI]; qny = ny[bestI];
    return true;
}

// ---------------- ICP 主循环 ----------------
IcpResult icp2DPoint2Plane(const IcpScene& scene,
                           const std::vector<float>& mx, const std::vector<float>& my,
                           double angleRad0, double ox0, double oy0,
                           const IcpCriteria& crit,
                           double& angleRadOut, double& oxOut, double& oyOut) {
    IcpResult res;
    angleRadOut = angleRad0; oxOut = ox0; oyOut = oy0;
    const int np = (int)mx.size();
    if (np <= 0 || scene.n <= 0) return res;

    const float d2max = (float)(crit.maxCorrDist * crit.maxCorrDist);
    const int minCorr = std::max(20, np / 5);
    double ca = std::cos(angleRad0), sa = std::sin(angleRad0);
    double tx = ox0, ty = oy0;

    double prevRmse = -1;
    for (int iter = 0; iter < std::max(1, crit.maxIter); ++iter) {
        // ---- 累计正规方程 ----
        double A[6] = {0, 0, 0, 0, 0, 0};   // 对称下三角: 00 01 02 11 12 22
        double b[3] = {0, 0, 0};
        int ncorr = 0;
        double sse = 0;
        for (int i = 0; i < np; ++i) {
            const double rx = ca * mx[i] - sa * my[i];
            const double ry = sa * mx[i] + ca * my[i];
            const float px = (float)(rx + tx), py = (float)(ry + ty);
            float qx, qy, qnx, qny;
            if (!scene.queryNN(px, py, d2max, qx, qy, qnx, qny)) continue;
            const double e = (double)qnx * ((double)qx - px) + (double)qny * ((double)qy - py);
            const double J0 = -(double)qnx * ry + (double)qny * rx;  // n·(-ry, rx)
            const double J1 = qnx, J2 = qny;
            A[0] += J0 * J0; A[1] += J0 * J1; A[2] += J0 * J2;
            A[3] += J1 * J1; A[4] += J1 * J2; A[5] += J2 * J2;
            b[0] += J0 * e; b[1] += J1 * e; b[2] += J2 * e;
            sse += e * e;
            ++ncorr;
        }
        res.iters = iter + 1;
        if (ncorr < minCorr) { res.ok = false; break; }
        const double rmse = std::sqrt(sse / (double)ncorr);
        res.rmse = rmse;
        res.fitness = (double)ncorr / (double)np;
        res.ok = true;

        // ---- 解 3x3 对称方程 (高斯消元 + 部分主元; 加微小阻尼保数值稳定) ----
        double M[3][4] = {
            {A[0] + 1e-9, A[1], A[2], b[0]},
            {A[1], A[3] + 1e-9, A[4], b[1]},
            {A[2], A[4], A[5] + 1e-9, b[2]}
        };
        double dth = 0, dx = 0, dy = 0;
        bool solvable = true;
        for (int col = 0; col < 3 && solvable; ++col) {
            int piv = col;
            for (int r = col + 1; r < 3; ++r)
                if (std::fabs(M[r][col]) > std::fabs(M[piv][col])) piv = r;
            if (std::fabs(M[piv][col]) < 1e-12) { solvable = false; break; }
            if (piv != col) for (int c = col; c < 4; ++c) std::swap(M[col][c], M[piv][c]);
            for (int r = col + 1; r < 3; ++r) {
                const double f = M[r][col] / M[col][col];
                for (int c = col; c < 4; ++c) M[r][c] -= f * M[col][c];
            }
        }
        if (solvable) {
            for (int r = 2; r >= 0; --r) {
                double s = M[r][3];
                for (int c = r + 1; c < 3; ++c) s -= M[r][c] * ((c == 0) ? dth : (c == 1) ? dx : dy);
                double v = s / M[r][r];
                if (r == 0) dth = v; else if (r == 1) dx = v; else dy = v;
            }
        }
        if (!solvable || !std::isfinite(dth) || !std::isfinite(dx) || !std::isfinite(dy)) break;

        // ---- 更新位姿: R <- R(dth)·R, t += (dx, dy) ----
        const double cd = std::cos(dth), sd = std::sin(dth);
        const double nca = cd * ca - sd * sa, nsa = sd * ca + cd * sa;
        ca = nca; sa = nsa;
        tx += dx; ty += dy;

        // ---- 收敛判定 ----
        if (prevRmse >= 0 && std::fabs(prevRmse - rmse) < crit.relRmseTol * std::max(prevRmse, 1e-6)) break;
        if (std::fabs(dth) < crit.deltaTol && std::fabs(dx) < crit.deltaTol && std::fabs(dy) < crit.deltaTol) break;
        prevRmse = rmse;
    }

    const double angOut = std::atan2(sa, ca);
    res.dtheta = wrapPi(angOut - angleRad0);
    res.dtx = tx - ox0;
    res.dty = ty - oy0;
    angleRadOut = angOut;
    oxOut = tx;
    oyOut = ty;
    return res;
}

}  // namespace sm
