/* ===========================================================================
 * c_demo.c - ShapeMatchC C ABI 使用示例
 *
 * 演示功能 (对应 icp_refined / VM 的典型用法):
 *   1. 多模板登记 (含模板侧掩膜: 屏蔽模板中不想要的区域)
 *   2. 多模板匹配 (一次调用返回全部模板的结果, 跨模板排序去重)
 *   3. 搜索侧屏蔽区域 (dysm): 屏蔽图中不想要的区域
 *   4. ICP 位姿精化 (icp_refined 风格) + 回投 NCC 验证
 *   5. 极性设置 (模板参数): 场景亮度整体反转后, "相反"极性的模板仍能找到目标
 *
 * 构建: 见 CMakeLists 的 sm_c_demo 目标, 或
 *   gcc examples/c_demo/main.c -Iinclude -Lbuild -lsteger_match -o build/sm_c_demo -lm -lpthread
 * =========================================================================== */
#ifndef _WIN32
#define _POSIX_C_SOURCE 199309L
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "sm/ShapeMatchC.h"

/* ---------------- 计时 (毫秒) ---------------- */
static double demo_now_ms(void) {
#ifdef _WIN32
    /* Windows 无 clock_gettime, 示例计时用 clock() 即可 */
    return (double)clock() * 1000.0 / CLOCKS_PER_SEC;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#endif
}

/* ---------------- 极简 BMP 读取 (8位灰度/24位, 仅示例用) ---------------- */
static uint8_t* load_bmp_gray(const char* path, int* w, int* h) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    unsigned char hdr[54];
    if (fread(hdr, 1, 54, f) != 54) { fclose(f); return NULL; }
    if (hdr[0] != 'B' || hdr[1] != 'M') { fclose(f); return NULL; }
    const int dataOff = (int)(hdr[10] | (hdr[11] << 8) | ((unsigned)hdr[12] << 16) | ((unsigned)hdr[13] << 24));
    const int dibSize = (int)(hdr[14] | (hdr[15] << 8) | ((unsigned)hdr[16] << 16) | ((unsigned)hdr[17] << 24));
    const int iw = (int)(hdr[18] | (hdr[19] << 8) | ((unsigned)hdr[20] << 16) | ((unsigned)hdr[21] << 24));
    const int ihRaw = (int)(hdr[22] | (hdr[23] << 8) | ((unsigned)hdr[24] << 16) | ((unsigned)hdr[25] << 24));
    const short bpp = (short)(hdr[28] | (hdr[29] << 8));
    const short planes = (short)(hdr[26] | (hdr[27] << 8));
    if (planes != 1 || (bpp != 8 && bpp != 24 && bpp != 32)) { fclose(f); return NULL; }
    const int ih = ihRaw > 0 ? ihRaw : -ihRaw;         /* 负 = top-down */
    const int topDown = ihRaw < 0;
    *w = iw; *h = ih;
    uint8_t* gray = (uint8_t*)malloc((size_t)iw * ih);
    if (!gray) { fclose(f); return NULL; }

    if (bpp == 8) {
        unsigned char pal[1024];
        const int palOff = 14 + dibSize;
        fseek(f, palOff, SEEK_SET);
        const int palBytes = (dataOff - palOff < 1024) ? (dataOff - palOff) : 1024;
        if (palBytes > 0 && fread(pal, 1, (size_t)palBytes, f) != (size_t)palBytes) { free(gray); fclose(f); return NULL; }
        fseek(f, dataOff, SEEK_SET);
        const int rowBytes = ((iw + 3) / 4) * 4;
        unsigned char* row = (unsigned char*)malloc((size_t)rowBytes);
        for (int y = 0; y < ih; ++y) {
            if (fread(row, 1, (size_t)rowBytes, f) != (size_t)rowBytes) { free(row); free(gray); fclose(f); return NULL; }
            const int dy = topDown ? y : (ih - 1 - y);
            for (int x = 0; x < iw; ++x) {
                const int pi = row[x] * 4;
                gray[(size_t)dy * iw + x] = (uint8_t)((pal[pi] * 299 + pal[pi + 1] * 587 + pal[pi + 2] * 114) / 1000);
            }
        }
        free(row);
    } else {
        fseek(f, dataOff, SEEK_SET);
        const int rowBytes = ((iw * (bpp / 8) + 3) / 4) * 4;
        unsigned char* row = (unsigned char*)malloc((size_t)rowBytes);
        for (int y = 0; y < ih; ++y) {
            if (fread(row, 1, (size_t)rowBytes, f) != (size_t)rowBytes) { free(row); free(gray); fclose(f); return NULL; }
            const int dy = topDown ? y : (ih - 1 - y);
            for (int x = 0; x < iw; ++x) {
                const unsigned char* p = row + x * (bpp / 8);   /* BGR(A) */
                gray[(size_t)dy * iw + x] = (uint8_t)((p[0] * 299 + p[1] * 587 + p[2] * 114) / 1000);
            }
        }
        free(row);
    }
    fclose(f);
    return gray;
}

static void print_match(const SmcMatch* m, int idx) {
    printf("  #%d tpl=%d score=%.3f x=%.2f y=%.2f ang=%+.2f scale=%.3f ncc=%.3f "
           "icp(fit=%.3f rmse=%.2fpx applied=%d) polarity=%+d(agree=%.2f)\n",
           idx, m->template_id, m->score, m->x, m->y, m->angle_deg, m->scale,
           m->ncc, m->icp_fitness, m->icp_rmse, m->icp_applied,
           m->polarity, m->polarity_agreement);
}

int main(int argc, char** argv) {
    const char* tplPath = argc > 1 ? argv[1] : "data/model.bmp";
    const char* scenePath = argc > 2 ? argv[2] : "results/compose_scene.bmp";

    /* ---- 读图 ---- */
    int tw, th, sw, sh;
    uint8_t* timg = load_bmp_gray(tplPath, &tw, &th);
    uint8_t* simg = load_bmp_gray(scenePath, &sw, &sh);
    if (!timg || !simg) {
        fprintf(stderr, "load %s / %s failed\n", tplPath, scenePath);
        return 1;
    }
    printf("template %dx%d | scene %dx%d\n", tw, th, sw, sh);

    /* ---- 创建匹配器 ---- */
    smc_matcher* m = smc_create();
    if (!m) { fprintf(stderr, "smc_create failed\n"); return 1; }
    char ver[64];
    smc_version(ver, sizeof(ver));
    printf("version: %s\n", ver);

    /* ---- 模板 1: 全图 (自动 ROI + 自动参数, VM 风格) ---- */
    SmcTplParams tp;
    smc_tpl_params_init(&tp);
    strcpy(tp.name, "part_full");
    int idFull = -1;
    int rc = smc_add_template(m, timg, tw, th, tw, NULL, 0, NULL, &tp, &idFull);
    printf("add_template full -> rc=%d id=%d\n", rc, idFull);
    if (rc != SM_OK) { fprintf(stderr, "err: %s\n", smc_last_error(m)); return 1; }

    /* ---- 模板 2: 带模板侧掩膜 (屏蔽右侧 40%, 模拟反光/易变区域不参与建模) ---- */
    uint8_t* tmask = (uint8_t*)malloc((size_t)tw * th);
    memset(tmask, 255, (size_t)tw * th);
    for (int y = 0; y < th; ++y)
        for (int x = (tw * 3) / 5; x < tw; ++x)
            tmask[(size_t)y * tw + x] = 0;
    SmcTplParams tp2;
    smc_tpl_params_init(&tp2);
    strcpy(tp2.name, "part_masked");
    int idMasked = -1;
    rc = smc_add_template(m, timg, tw, th, tw, tmask, tw, NULL, &tp2, &idMasked);
    printf("add_template masked -> rc=%d id=%d\n", rc, idMasked);
    if (rc != SM_OK) { fprintf(stderr, "err: %s\n", smc_last_error(m)); return 1; }

    /* ---- 模板信息 (自动参数报告) ---- */
    SmcTplInfo info;
    if (smc_get_template_info(m, idFull, &info) == SM_OK) {
        printf("tpl[%d] levels=%d roi=(%d,%d,%d,%d) diameter=%.0f angStep0=%.3fdeg "
               "minContrast=%.1f ptsL0=%d suggestMinScore=%.2f robust=%.2f\n",
               idFull, info.levels, info.roi[0], info.roi[1], info.roi[2], info.roi[3],
               info.diameter, info.angle_step0, info.min_contrast, info.points_l0,
               info.suggest_min_score, info.robust_score);
    }
    double angRange[2], sclRange[2];
    smc_get_template_range(m, idFull, angRange, sclRange);
    printf("tpl[%d] train range: angle [%g,+%g) scale [%g,%g]\n",
           idFull, angRange[0], angRange[1], sclRange[0], sclRange[1]);

    /* ---- 匹配参数: 全部模板 + ICP 精化 + NCC 验证 ---- */
    SmcMatchParams mp;
    smc_match_params_init(&mp);
    mp.max_matches = 4;
    mp.use_icp = 1;
    mp.verify_ncc = 1;

    /* ---- 场景 A: 无屏蔽, 全部模板 ---- */
    SmcMatch out[8];
    int nOut = 0;
    rc = smc_match(m, simg, sw, sh, sw, NULL, 0, NULL, 0, &mp, out, 8, &nOut);
    printf("\n[A] match all templates, no dysm -> rc=%d n=%d\n", rc, nOut);
    for (int i = 0; i < nOut && i < 8; ++i) print_match(&out[i], i + 1);

    /* ---- 场景 B: 屏蔽区域 (挡住右下实例区域, 该处目标应被抑制) ---- */
    uint8_t* dysm = (uint8_t*)malloc((size_t)sw * sh);
    memset(dysm, 255, (size_t)sw * sh);
    const int bx0 = 500, by0 = 400, bx1 = 760, by1 = 600;
    for (int y = by0; y < by1; ++y)
        for (int x = bx0; x < bx1; ++x)
            dysm[(size_t)y * sw + x] = 0;
    SmcMatchParams mp2 = mp;
    mp2.min_score = 0.5;   /* 过滤弱峰 (该零件具近似 180° 旋转对称性) */
    int nOut2 = 0;
    rc = smc_match(m, simg, sw, sh, sw, dysm, sw, NULL, 0, &mp2, out, 8, &nOut2);
    printf("\n[B] match with dysm block (%d,%d)-(%d,%d) -> rc=%d n=%d\n",
           bx0, by0, bx1, by1, rc, nOut2);
    for (int i = 0; i < nOut2 && i < 8; ++i) print_match(&out[i], i + 1);

    /* ---- 场景 B2: 搜索区域 —— 同一块掩膜改为"只限定结果中心", 不屏蔽梯度。
     * 中心落在掩膜为 0 处的目标被直接排除, 其余结果的得分与 [A] 完全一致 */
    {
        SmcMatchParams mp2r = mp2;
        mp2r.dysm_as_region = 1;
        int nOut2r = 0;
        rc = smc_match(m, simg, sw, sh, sw, dysm, sw, NULL, 0, &mp2r, out, 8, &nOut2r);
        printf("\n[B2] same mask as search region (dysm_as_region=1) -> rc=%d n=%d\n", rc, nOut2r);
        for (int i = 0; i < nOut2r && i < 8; ++i) print_match(&out[i], i + 1);
    }

    /* ---- 场景 C: 极性 —— 场景亮度整体反转 (暗零件变亮零件) ---- */
    /* 角度/缩放范围属于模板训练参数, 匹配期不再窄化; 这里演示模板参数里的极性:
     * "相同"极性的模板在反转场景上找不到, "相反"极性的模板能找到且结果 polarity=-1 */
    {
        uint8_t* inv = (uint8_t*)malloc((size_t)sw * sh);
        for (int i = 0; i < sw * sh; ++i) inv[i] = (uint8_t)(255 - simg[i]);

        SmcTplParams tpInv;
        smc_tpl_params_init(&tpInv);
        tpInv.polarity = SM_POLARITY_OPPOSITE;
        strcpy(tpInv.name, "part_opposite");
        int idOpp = -1;
        rc = smc_add_template(m, timg, tw, th, tw, NULL, 0, NULL, &tpInv, &idOpp);
        printf("add_template opposite polarity -> rc=%d id=%d\n", rc, idOpp);
        if (rc != SM_OK) { fprintf(stderr, "err: %s\n", smc_last_error(m)); return 1; }

        SmcMatchParams mpS;
        smc_match_params_init(&mpS);
        mpS.max_matches = 2;
        int ids[1];
        int nOut3 = 0;
        ids[0] = idFull;   /* 极性"相同" */
        rc = smc_match(m, inv, sw, sh, sw, NULL, 0, ids, 1, &mpS, out, 8, &nOut3);
        printf("\n[C1] inverted scene, polarity=same -> rc=%d n=%d (expect 0)\n", rc, nOut3);
        for (int i = 0; i < nOut3 && i < 8; ++i) print_match(&out[i], i + 1);
        ids[0] = idOpp;    /* 极性"相反" */
        rc = smc_match(m, inv, sw, sh, sw, NULL, 0, ids, 1, &mpS, out, 8, &nOut3);
        printf("[C2] inverted scene, polarity=opposite -> rc=%d n=%d\n", rc, nOut3);
        for (int i = 0; i < nOut3 && i < 8; ++i) print_match(&out[i], i + 1);
        free(inv);
    }

    /* ---- 场景 D: 独立 ICP 精化 (对场景 A 的首个结果, icp_refined 用法) ---- */
    if (nOut > 0) {
        /* 先做一次无 ICP 的匹配, 拿原始位姿 */
        SmcMatchParams mp0;
        smc_match_params_init(&mp0);
        mp0.max_matches = 1;
        SmcMatch raw[1]; int nRaw = 0;
        smc_match(m, simg, sw, sh, sw, NULL, 0, NULL, 0, &mp0, raw, 1, &nRaw);
        if (nRaw > 0) {
            SmcMatch mm = raw[0];
            SmcMatchParams mp4;
            smc_match_params_init(&mp4);
            SmcIcpResult icp;
            rc = smc_refine_icp(m, mm.template_id, simg, sw, sh, sw, &mm, &mp4, &icp);
            printf("\n[D] smc_refine_icp -> rc=%d applied=%d d=(%.3f,%.3f)px dtheta=%.4fdeg "
                   "fitness=%.3f rmse=%.2fpx iters=%d\n",
                   rc, icp.applied,
                   icp.ox - raw[0].ox, icp.oy - raw[0].oy,
                   icp.angle_deg - raw[0].angle_deg, icp.fitness, icp.rmse, icp.iters);
            printf("    pose: (%.3f,%.3f) ang=%+.4f -> (%.3f,%.3f) ang=%+.4f\n",
                   raw[0].ox, raw[0].oy, raw[0].angle_deg, mm.ox, mm.oy, mm.angle_deg);
        }
    }

    /* ---- 性能: 连续匹配 20 次取中位 (视频流场景, 共享缓冲复用) ---- */
    {
        const int reps = 20;
        double times[32];
        int lastN = 0;
        for (int r = 0; r < reps; ++r) {
            const double t0 = demo_now_ms();
            smc_match(m, simg, sw, sh, sw, NULL, 0, NULL, 0, &mp, out, 8, &nOut);
            times[r] = demo_now_ms() - t0;
            lastN = nOut;
        }
        for (int i = 1; i < reps; ++i) {   /* 插入排序 (少量样本) */
            double v = times[i]; int j = i - 1;
            while (j >= 0 && times[j] > v) { times[j + 1] = times[j]; --j; }
            times[j + 1] = v;
        }
        printf("\n[E] multi-template match (2 templates, icp+ncc, n=%d) median of %d reps: %.1f ms\n",
               lastN, reps, times[reps / 2]);
    }

    smc_destroy(m);
    free(timg); free(simg); free(tmask); free(dysm);
    printf("\ndemo done\n");
    return 0;
}
