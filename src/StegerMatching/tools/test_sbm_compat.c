/* ============================================================================
 * test_sbm_compat.c - sbm_* C ABI (icp_refined 对齐层) 端到端测试
 *
 * 覆盖: train 落盘 -> clear -> add_template_class 重载 -> match 全字段 ->
 *       masks 语义(非0=参与) -> grasp_points -> estimate_thresholds ->
 *       base_features -> 错误路径
 * 编译: gcc -std=c11 -O2 -Iinclude tools/test_sbm_compat.c \
 *       build/libsteger_match.a -o build/test_sbm_compat -lpthread
 * ============================================================================ */
#include "sm/sbm_compat.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- 8 位调色板 BMP 读取 (仅测试用) ---------------- */
static unsigned char* load_bmp8(const char* path, int* w, int* h) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    unsigned char hdr[54];
    if (fread(hdr, 1, 54, f) != 54) { fclose(f); return NULL; }
    if (hdr[0] != 'B' || hdr[1] != 'M') { fclose(f); return NULL; }
    unsigned int data_off = *(unsigned int*)(hdr + 10);
    int ih = *(int*)(hdr + 22);
    unsigned short bpp = *(unsigned short*)(hdr + 28);
    int iw = *(int*)(hdr + 18);
    int height = ih > 0 ? ih : -ih;
    if (bpp != 8) { fclose(f); return NULL; }
    unsigned char pal[1024];
    fseek(f, 14 + hdr[14], SEEK_SET);   /* DIB 大小在 hdr[14] */
    if (fread(pal, 1, 1024, f) != 1024) { fclose(f); return NULL; }
    (void)data_off;
    unsigned int pal_off = 14 + *(unsigned int*)(hdr + 14);
    fseek(f, pal_off + 1024, SEEK_SET);
    int row = (iw + 3) / 4 * 4;
    unsigned char* out = (unsigned char*)malloc((size_t)iw * height);
    unsigned char* rowbuf = (unsigned char*)malloc((size_t)row);
    for (int y = 0; y < height; ++y) {
        if (fread(rowbuf, 1, row, f) != (size_t)row) { fclose(f); free(out); free(rowbuf); return NULL; }
        int dy = (ih > 0) ? height - 1 - y : y;
        for (int x = 0; x < iw; ++x) {
            unsigned char idx = rowbuf[x];
            /* 灰度调色板直取; 彩色调色板按亮度 */
            unsigned char b = pal[idx * 4], g = pal[idx * 4 + 1], r = pal[idx * 4 + 2];
            out[dy * iw + x] = (unsigned char)((r * 299 + g * 587 + b * 114) / 1000);
        }
    }
    free(rowbuf);
    fclose(f);
    *w = iw; *h = height;
    return out;
}

static int g_fail = 0;
#define CHECK(cond, msg)                                                     \
    do {                                                                     \
        if (cond) printf("  [PASS] %s\n", msg);                              \
        else { printf("  [FAIL] %s\n", msg); g_fail++; }                     \
    } while (0)

int main(int argc, char** argv) {
    const char* tpl_path = argc > 1 ? argv[1] : "data/model.bmp";
    const char* scene_path = argc > 2 ? argv[2] : "data/test/20261210200315.bmp";
    const char* save_dir = argc > 3 ? argv[3] : "/tmp/sbm_tpl_test";

    int tw, th, sw, sh;
    unsigned char* timg = load_bmp8(tpl_path, &tw, &th);
    unsigned char* simg = load_bmp8(scene_path, &sw, &sh);
    if (!timg || !simg) { printf("cannot load BMPs\n"); return 1; }
    printf("template %dx%d | scene %dx%d\n", tw, th, sw, sh);

    sbm_image_t ti; ti.data = timg; ti.width = tw; ti.height = th; ti.channels = 1; ti.step = tw;
    sbm_image_t si; si.data = simg; si.width = sw; si.height = sh; si.channels = 1; si.step = sw;

    void* h = sbm_create();
    CHECK(h != NULL, "sbm_create");

    /* ---- 1. 训练 (全图 ROI, 360 度 + 缩放 0.9~1.1) ---- */
    sbm_train_params_t tp;
    sbm_train_params_init(&tp);
    tp.angle_start = -180.0;
    tp.angle_extent = 360.0;
    tp.angle_step = 15.0;
    tp.scale_start = 0.9;
    tp.scale_end = 1.1;
    tp.scale_step = 0.05;
    /* 数据集已知: 基准程序自动 ROI = [99,157,521,267], 真值 center≈(396,271)
     * angle≈0.36° scale≈0.962 (见 README/回归基准输出) */
    int roi[4] = {99, 157, 521, 267};
    sbm_train_result_t tr;
    int rc = sbm_train(h, &ti, roi, "part", &tp, save_dir, NULL, 0, NULL, NULL, &tr);
    CHECK(rc == 0, "sbm_train rc==0");
    CHECK(rc == 0 && tr.features_image.width == roi[2] && tr.features_image.height == roi[3],
          "train features_image 尺寸 = ROI");
    CHECK(rc == 0 && tr.template_count == 1, "template_count==1");
    if (rc != 0) { printf("train error: %s\n", sbm_last_error(h)); return 1; }
    {
        FILE* f;
        char p[512];
        snprintf(p, 512, "%s/part.yaml", save_dir);
        f = fopen(p, "rb"); CHECK(f != NULL, "<base>.yaml 落盘"); if (f) fclose(f);
        snprintf(p, 512, "%s/part.info.json", save_dir);
        f = fopen(p, "rb"); CHECK(f != NULL, "<base>.info.json 落盘"); if (f) fclose(f);
        snprintf(p, 512, "%s/part.jpg", save_dir);
        f = fopen(p, "rb"); CHECK(f != NULL, "<base>.jpg 落盘"); if (f) fclose(f);
    }
    CHECK(sbm_loaded_class_count(h) == 1, "loaded_class_count==1");

    /* ---- 2. 清空后从磁盘重载 ---- */
    char yaml_path[512];
    snprintf(yaml_path, 512, "%s/part.yaml", save_dir);
    sbm_clear(h);
    sbm_train_params_t final_params;
    const char* cid = sbm_add_template_class(h, yaml_path, NULL, &final_params);
    CHECK(cid != NULL && strcmp(cid, "part") == 0, "add_template_class 返回 class_id");
    CHECK(sbm_loaded_class_count(h) == 1, "重载后 class_count==1");
    CHECK(final_params.pyramid_level_count == 2, "final_params.levels 恢复");

    /* ---- 3. 匹配 (全字段校验) ---- */
    int n = sbm_match(h, &si, 55.0, NULL, 0, 1, 0.5, 5, 0.0, 1, 1.0, NULL, 1);
    CHECK(n >= 1, "match 找到 >=1 个结果");
    if (n >= 1) {
        sbm_match_result_t mr;
        CHECK(sbm_match_result(h, 0, &mr) == 0, "match_result(0)");
        CHECK(mr.class_id && strcmp(mr.class_id, "part") == 0, "class_id==\"part\"");
        CHECK(mr.score >= 55.0 && mr.score <= 100.0, "score 在 0~100 百分制");
        /* 真值: 基准输出 center≈(396,271) angle≈0.36 scale≈0.962 */
        CHECK(fabs(mr.refined_x - 396.0) < 15 && fabs(mr.refined_y - 271.0) < 15,
              "refined_x/y 命中 (396,271)±15");
        CHECK(fabs(fabs(mr.refined_angle) - 0.36) < 3.0, "refined_angle 幅值 ≈0.36°(±3)");
        CHECK(fabs(mr.scale * mr.refined_scale - 0.962) < 0.03, "scale*refined_scale ≈0.962");
        CHECK(mr.refined_scale > 0.9 && mr.refined_scale < 1.1, "refined_scale 为实际缩放");
        CHECK(mr.angle == 0.0 && mr.scale == 1.0, "angle/scale = 训练模板姿态(0/1)");
        CHECK(mr.icp_refined == 1, "icp_refined==1 (use_refine=1)");
        /* 旋转框: 4 角点围绕 refined 中心 */
        double bx = 0, by = 0;
        for (int i = 0; i < 4; ++i) { bx += mr.box[i * 2]; by += mr.box[i * 2 + 1]; }
        bx /= 4; by /= 4;
        CHECK(fabs(bx - mr.refined_x) < 1e-6 && fabs(by - mr.refined_y) < 1e-6,
              "box 4 角点均值 = refined 中心");
        CHECK(mr.feature_count > 0 && mr.features != NULL, "matched_features 非空");
        int feats_ok = 1;
        for (int i = 0; i < mr.feature_count; ++i) {
            double fx = mr.features[i * 2], fy = mr.features[i * 2 + 1];
            if (fx < bx - 400 || fx > bx + 400 || fy < by - 400 || fy > by + 400) feats_ok = 0;
        }
        CHECK(feats_ok, "特征点落在命中框附近");
        CHECK(mr.grasp_count >= 1 && mr.grasp_points != NULL, "grasp_points 默认=中心");
        CHECK(fabs(mr.grasp_points[0] - mr.refined_x) < 1e-6, "grasp[0].x == refined_x");
        CHECK(mr.overlap >= 0.0 && mr.overlap <= 1.0, "overlap ∈ [0,1]");
        printf("    result: score=%.1f center=(%.1f,%.1f) ang=%.2f scale=%.3f feat=%d fitness=%.3f overlap=%.2f\n",
               mr.score, mr.refined_x, mr.refined_y, mr.refined_angle,
               mr.scale * mr.refined_scale, mr.feature_count, mr.fitness, mr.overlap);
    }

    /* ---- 4. masks 语义: 非0=参与 ---- */
    {
        unsigned char* m = (unsigned char*)calloc((size_t)sw * sh, 1);
        /* 只允许 x<500 区域参与 (目标中心 x≈396 在内) */
        for (int y = 0; y < sh; ++y)
            for (int x = 500; x < sw; ++x) m[y * sw + x] = 255;   /* 非0=排除? 不: 非0=参与 */
        /* 修正: 非0=参与 -> 想排除右侧就保持右侧为 0, 左侧非0 */
        memset(m, 0, (size_t)sw * sh);
        for (int y = 0; y < sh; ++y)
            for (int x = 0; x < 500; ++x) m[y * sw + x] = 255;
        sbm_image_t mi; mi.data = m; mi.width = sw; mi.height = sh; mi.channels = 1; mi.step = sw;
        int n1 = sbm_match(h, &si, 55.0, NULL, 0, 1, 0.5, 5, 0.0, 0, 1.0, &mi, 0);
        CHECK(n1 >= 1, "masks 左半参与 -> 仍找到目标");
        memset(m, 0, (size_t)sw * sh);
        for (int y = 0; y < sh; ++y)
            for (int x = 500; x < sw; ++x) m[y * sw + x] = 255;   /* 只有右侧参与 */
        int n2 = sbm_match(h, &si, 55.0, NULL, 0, 1, 0.5, 5, 0.0, 0, 1.0, &mi, 0);
        CHECK(n2 == 0, "masks 仅右侧参与 -> 目标(左半)被屏蔽");
        free(m);
    }

    /* ---- 5. grasp_points 投影 ---- */
    {
        double gp[2] = {(double)roi[2] * 0.25, (double)roi[3] * 0.25};   /* ROI 相对坐标 */
        CHECK(sbm_set_grasp_points(h, "part", gp, 1) == 0, "set_grasp_points");
        int ng = sbm_match(h, &si, 55.0, NULL, 0, 0, 0.5, 1, 0.0, 0, 1.0, NULL, 0);
        CHECK(ng >= 1, "grasp match >=1");
        if (ng >= 1) {
            sbm_match_result_t mr;
            sbm_match_result(h, 0, &mr);
            CHECK(mr.grasp_count == 1, "grasp_count==1");
            /* 目标缩放 ~0.962, 抓取点 = ROI(0.25w,0.25h) 经位姿投影 */
            printf("    grasp=(%.1f,%.1f) center=(%.1f,%.1f)\n",
                   mr.grasp_points[0], mr.grasp_points[1], mr.refined_x, mr.refined_y);
        }
        sbm_set_grasp_points(h, "part", NULL, 0);   /* 清除 */
    }

    /* ---- 6. estimate_thresholds ---- */
    {
        sbm_threshold_search_params_t sp;
        sbm_threshold_search_params_init(&sp);
        sbm_threshold_estimate_t te;
        int re = sbm_estimate_thresholds(h, &ti, roi, &sp, NULL, 0, NULL, NULL, &te);
        CHECK(re == 0, "estimate_thresholds rc==0");
        CHECK(te.ok == 1 && te.features > 0, "estimate ok && features>0");
        CHECK(te.strong_thresh >= sp.strong_min && te.strong_thresh <= sp.strong_max,
              "strong_thresh 在搜索范围内");
        CHECK(te.weak_thresh < te.strong_thresh, "weak < strong");
        CHECK(te.robust_score >= 0.0, "robust_score >= 0");
        CHECK(te.mask_pixels > 0, "mask_pixels>0");
        CHECK(te.features_image.channels == 3, "estimate features_image 3 通道 BGR");
        printf("    estimate: weak=%.1f strong=%.1f feats=%d robust=%.1f self=%.1f med=%.1f p95=%.1f\n",
               te.weak_thresh, te.strong_thresh, te.features, te.robust_score,
               te.self_score, te.median_gradient, te.p95_gradient);
        printf("    note: %s\n", te.note ? te.note : "(null)");
    }

    /* ---- 7. base_features ---- */
    {
        int cnt = sbm_base_features(h, "part", NULL, 0);
        CHECK(cnt > 0, "base_features 数量>0");
        if (cnt > 0) {
            double* xy = (double*)malloc(sizeof(double) * (size_t)cnt * 2);
            int w = sbm_base_features(h, "part", xy, cnt);
            CHECK(w == cnt, "base_features 写回数量一致");
            free(xy);
        }
    }

    /* ---- 8. 错误路径 ---- */
    {
        const char* unknown[1] = {"no_such"};
        int ne = sbm_match(h, &si, 55.0, unknown, 1, 1, 0.5, 5, 0.0, 0, 1.0, NULL, 0);
        CHECK(ne == 0, "未知 class 过滤 -> 0 结果");
        const char* bad = sbm_add_template_class(h, "/tmp/no_such_file.yaml", NULL, NULL);
        CHECK(bad == NULL, "不存在的模板文件 -> NULL");
    }

    /* ---- 9. 训练侧屏蔽: negative_mask 排除一半特征区 ---- */
    {
        sbm_clear(h);
        unsigned char* neg = (unsigned char*)calloc((size_t)tw * th, 1);
        for (int y = 0; y < th; ++y)
            for (int x = tw / 2; x < tw; ++x) neg[y * tw + x] = 255;   /* 非0=排除 */
        sbm_image_t ni; ni.data = neg; ni.width = tw; ni.height = th; ni.channels = 1; ni.step = tw;
        sbm_train_result_t tr2;
        int rc2 = sbm_train(h, &ti, roi, "half", &tp, save_dir, NULL, 0, NULL, &ni, &tr2);
        CHECK(rc2 == 0, "negative_mask 训练成功");
        if (rc2 == 0) {
            int ncnt = sbm_base_features(h, "half", NULL, 0);
            int fcnt = sbm_base_features(h, "part", NULL, 0);
            /* "part" 已被 clear; 重新加载检查 */
            CHECK(ncnt > 0, "屏蔽后仍有特征点");
            (void)fcnt;
        }
        /* exclusion_zones (矩形) */
        sbm_exclusion_zone_t z;
        z.type = "exclude_rect"; z.x = tw / 2; z.y = 0; z.w = tw / 2; z.h = th;
        sbm_train_result_t tr3;
        int rc3 = sbm_train(h, &ti, roi, "zoned", &tp, save_dir, &z, 1, NULL, NULL, &tr3);
        CHECK(rc3 == 0, "exclude_rect 训练成功");
        if (rc3 == 0) {
            int zcnt = sbm_base_features(h, "zoned", NULL, 0);
            CHECK(zcnt > 0, "排除区训练后仍有特征点");
        }
        /* 椭圆排除区 */
        sbm_exclusion_zone_t e;
        e.type = "exclude_ellipse"; e.x = 0; e.y = 0; e.w = tw; e.h = th;
        sbm_train_result_t tr4;
        int rc4 = sbm_train(h, &ti, roi, "ellip", &tp, save_dir, &e, 1, NULL, NULL, &tr4);
        CHECK(rc4 == 0, "exclude_ellipse 训练成功");
    }

    free(timg);
    free(simg);
    sbm_destroy(h);
    printf("\n%s (%d failed)\n", g_fail == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
