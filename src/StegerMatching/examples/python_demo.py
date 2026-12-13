#!/usr/bin/env python3
# ===========================================================================
# python_demo.py - ShapeMatchC C ABI 的 Python ctypes 调用示例
#
# 功能与 examples/c_demo/main.c 相同: 多模板 + 模板掩膜 + 搜索屏蔽区域 +
# ICP 精化 + NCC 验证 + 极性设置, 证明该 C ABI 可从任意支持 FFI 的语言调用。
#
# 运行: 先构建共享库 (见 README), 然后
#   python3 examples/python_demo.py [model.bmp] [compose_scene.bmp]
# ===========================================================================
import ctypes as C
import os
import sys
import time

_DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
# 仓库内构建产物在 build/bin, 独立构建时在模块自己的 build/ 下
_LIB_CANDIDATES = [
    os.path.join(_DEMO_DIR, "..", "..", "..", "build", "bin", "steger_match.dll"),
    os.path.join(_DEMO_DIR, "..", "..", "..", "build", "bin", "libsteger_match.so"),
    os.path.join(_DEMO_DIR, "..", "build", "steger_match.dll"),
    os.path.join(_DEMO_DIR, "..", "build", "libsteger_match.so"),
]
LIB = next((p for p in _LIB_CANDIDATES if os.path.exists(p)), _LIB_CANDIDATES[-1])


# ---------------- 结构体定义 (与 ShapeMatchC.h 一致, API v2) ----------------
class SmcMatch(C.Structure):
    _fields_ = [
        ("template_id", C.c_int),
        ("x", C.c_double), ("y", C.c_double),
        ("ox", C.c_double), ("oy", C.c_double),
        ("angle_deg", C.c_double), ("scale", C.c_double),
        ("score", C.c_double), ("ncc", C.c_double),
        ("icp_fitness", C.c_double), ("icp_rmse", C.c_double),
        ("icp_applied", C.c_int),
        ("polarity", C.c_int), ("polarity_agreement", C.c_double),
    ]


class SmcTplParams(C.Structure):
    _fields_ = [
        ("num_levels", C.c_int),
        ("angle_start", C.c_double), ("angle_extent", C.c_double),
        ("angle_step_deg", C.c_double),
        ("use_scale", C.c_int),
        ("scale_min", C.c_double), ("scale_max", C.c_double),
        ("scale_step", C.c_double),
        ("polarity", C.c_int),
        ("min_contrast", C.c_double), ("search_min_contrast", C.c_double),
        ("min_edge_len", C.c_int), ("max_points_l0", C.c_int),
        ("precise", C.c_int), ("robust_check", C.c_int),
        ("name", C.c_char * 64),
    ]


class SmcMatchParams(C.Structure):
    _fields_ = [
        ("min_score", C.c_double), ("max_matches", C.c_int),
        ("max_overlap", C.c_double),
        ("use_icp", C.c_int), ("icp_max_iter", C.c_int),
        ("icp_max_corr_dist", C.c_double), ("icp_min_fitness", C.c_double),
        ("verify_ncc", C.c_int), ("dysm_as_region", C.c_int),
    ]


class SmcTplInfo(C.Structure):
    _fields_ = [
        ("levels", C.c_int),
        ("roi", C.c_int * 4),
        ("diameter", C.c_double),
        ("angle_step0", C.c_double), ("angle_step_top", C.c_double),
        ("scale_step0", C.c_double),
        ("min_contrast", C.c_double),
        ("points_l0", C.c_int), ("max_points_l0", C.c_int),
        ("min_edge_len", C.c_int),
        ("suggest_min_score", C.c_double), ("robust_score", C.c_double),
        ("polarity", C.c_int),
        ("origin_x", C.c_double), ("origin_y", C.c_double),
        ("name", C.c_char * 64),
    ]


class SmcIcpResult(C.Structure):
    _fields_ = [
        ("dx", C.c_double), ("dy", C.c_double), ("dtheta_deg", C.c_double),
        ("x", C.c_double), ("y", C.c_double),
        ("ox", C.c_double), ("oy", C.c_double),
        ("angle_deg", C.c_double),
        ("fitness", C.c_double), ("rmse", C.c_double),
        ("iters", C.c_int), ("applied", C.c_int),
    ]


# ---------------- BMP 读取 (8位/24位灰度) ----------------
def load_bmp_gray(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] != b"BM":
        raise ValueError("not BMP")
    data_off = int.from_bytes(data[10:14], "little")
    dib = int.from_bytes(data[14:18], "little")
    w = int.from_bytes(data[18:22], "little")
    ih_raw = int.from_bytes(data[22:26], "little")
    bpp = int.from_bytes(data[28:30], "little")
    h = ih_raw if ih_raw > 0 else -ih_raw
    top_down = ih_raw < 0
    if bpp == 8:
        pal_off = 14 + dib
        pal = data[pal_off:pal_off + 1024]
        row_bytes = (w + 3) // 4 * 4
        out = bytearray(w * h)
        for y in range(h):
            dy = y if top_down else h - 1 - y
            row = data[data_off + y * row_bytes: data_off + y * row_bytes + w]
            for x in range(w):
                pi = row[x] * 4
                out[dy * w + x] = (pal[pi] * 299 + pal[pi + 1] * 587 + pal[pi + 2] * 114) // 1000
        return bytes(out), w, h
    elif bpp in (24, 32):
        bpp_bytes = bpp // 8
        row_bytes = (w * bpp_bytes + 3) // 4 * 4
        out = bytearray(w * h)
        for y in range(h):
            dy = y if top_down else h - 1 - y
            base = data_off + y * row_bytes
            for x in range(w):
                o = base + x * bpp_bytes
                b, g, r = data[o], data[o + 1], data[o + 2]
                out[dy * w + x] = (b * 299 + g * 587 + r * 114) // 1000
        return bytes(out), w, h
    raise ValueError("unsupported bpp %d" % bpp)


def main():
    tpl_path = sys.argv[1] if len(sys.argv) > 1 else "data/model.bmp"
    scene_path = sys.argv[2] if len(sys.argv) > 2 else "results/compose_scene.bmp"

    lib = C.CDLL(LIB)
    # 必须声明 argtypes: 句柄是指针 (64 位), 不声明时 ctypes 按 32 位 int 传参会 OverflowError
    _H, _P = C.c_void_p, C.c_char_p          # 句柄 / 图像字节缓冲 (bytes 或 None)
    _IP = C.POINTER(C.c_int)
    lib.smc_create.restype = _H
    lib.smc_destroy.argtypes = [_H]
    lib.smc_tpl_params_init.argtypes = [C.POINTER(SmcTplParams)]
    lib.smc_match_params_init.argtypes = [C.POINTER(SmcMatchParams)]
    lib.smc_add_template.argtypes = [_H, _P, C.c_int, C.c_int, C.c_int, _P, C.c_int, _IP,
                                     C.POINTER(SmcTplParams), _IP]
    lib.smc_add_template.restype = C.c_int
    lib.smc_match.argtypes = [_H, _P, C.c_int, C.c_int, C.c_int, _P, C.c_int, _IP, C.c_int,
                              C.POINTER(SmcMatchParams), C.POINTER(SmcMatch), C.c_int, _IP]
    lib.smc_match.restype = C.c_int
    lib.smc_get_template_info.argtypes = [_H, C.c_int, C.POINTER(SmcTplInfo)]
    lib.smc_get_template_info.restype = C.c_int
    lib.smc_get_template_range.argtypes = [_H, C.c_int, C.POINTER(C.c_double), C.POINTER(C.c_double)]
    lib.smc_get_template_range.restype = C.c_int
    lib.smc_refine_icp.argtypes = [_H, C.c_int, _P, C.c_int, C.c_int, C.c_int,
                                   C.POINTER(SmcMatch), C.POINTER(SmcMatchParams), C.POINTER(SmcIcpResult)]
    lib.smc_refine_icp.restype = C.c_int
    lib.smc_last_error.argtypes = [_H]
    lib.smc_last_error.restype = C.c_char_p
    lib.smc_version.argtypes = [C.c_char_p, C.c_int]
    lib.smc_version.restype = C.c_int

    timg, tw, th = load_bmp_gray(tpl_path)
    simg, sw, sh = load_bmp_gray(scene_path)
    print("template %dx%d | scene %dx%d" % (tw, th, sw, sh))

    m = lib.smc_create()
    ver = C.create_string_buffer(64)
    lib.smc_version(ver, 64)
    print("version:", ver.value.decode())

    # 模板 1: 全图
    tp = SmcTplParams()
    lib.smc_tpl_params_init(C.byref(tp))
    tp.name = b"part_full"
    tid1 = C.c_int(-1)
    rc = lib.smc_add_template(m, timg, tw, th, tw, None, 0, None, C.byref(tp), C.byref(tid1))
    print("add full -> rc=%d id=%d" % (rc, tid1.value))

    # 模板 2: 模板侧掩膜 (右侧 40% 排除)
    tmask = bytearray(b"\xff" * (tw * th))
    for y in range(th):
        for x in range(tw * 3 // 5, tw):
            tmask[y * tw + x] = 0
    tp2 = SmcTplParams()
    lib.smc_tpl_params_init(C.byref(tp2))
    tp2.name = b"part_masked"
    tid2 = C.c_int(-1)
    rc = lib.smc_add_template(m, timg, tw, th, tw, bytes(tmask), tw, None,
                              C.byref(tp2), C.byref(tid2))
    print("add masked -> rc=%d id=%d" % (rc, tid2.value))

    info = SmcTplInfo()
    if lib.smc_get_template_info(m, tid1.value, C.byref(info)) == 0:
        print("tpl[%d] levels=%d diameter=%.0f minContrast=%.1f ptsL0=%d suggest=%.2f robust=%.2f"
              % (tid1.value, info.levels, info.diameter, info.min_contrast,
                 info.points_l0, info.suggest_min_score, info.robust_score))
    ang = (C.c_double * 2)()
    scl = (C.c_double * 2)()
    lib.smc_get_template_range(m, tid1.value, ang, scl)
    print("train range: angle [%g,+%g) scale [%g,%g]" % (ang[0], ang[1], scl[0], scl[1]))

    # 匹配参数
    mp = SmcMatchParams()
    lib.smc_match_params_init(C.byref(mp))
    mp.max_matches = 4
    mp.use_icp = 1
    mp.verify_ncc = 1

    out = (SmcMatch * 8)()
    n_out = C.c_int(0)

    # A: 无屏蔽, 全部模板
    rc = lib.smc_match(m, simg, sw, sh, sw, None, 0, None, 0, C.byref(mp), out, 8, C.byref(n_out))
    print("\n[A] match all -> rc=%d n=%d" % (rc, n_out.value))
    for i in range(min(n_out.value, 8)):
        r = out[i]
        print("  #%d tpl=%d score=%.3f x=%.2f y=%.2f ang=%+.2f scale=%.3f ncc=%.3f icp(fit=%.3f applied=%d)"
              % (i + 1, r.template_id, r.score, r.x, r.y, r.angle_deg, r.scale,
                 r.ncc, r.icp_fitness, r.icp_applied))

    # B: 搜索侧屏蔽区域
    dysm = bytearray(b"\xff" * (sw * sh))
    for y in range(400, 600):
        for x in range(500, 760):
            dysm[y * sw + x] = 0
    mp2 = SmcMatchParams.from_buffer_copy(mp)
    mp2.min_score = 0.5
    rc = lib.smc_match(m, simg, sw, sh, sw, bytes(dysm), sw, None, 0,
                       C.byref(mp2), out, 8, C.byref(n_out))
    print("\n[B] match with dysm block (500,400)-(760,600) -> rc=%d n=%d" % (rc, n_out.value))
    for i in range(min(n_out.value, 8)):
        r = out[i]
        print("  #%d tpl=%d score=%.3f x=%.2f y=%.2f ang=%+.2f" %
              (i + 1, r.template_id, r.score, r.x, r.y, r.angle_deg))

    # B2: 搜索区域 —— 同一块掩膜改为"只限定结果中心", 不屏蔽梯度。
    #     中心落在掩膜为 0 处的目标被直接排除, 其余结果的得分与 [A] 完全一致
    mp2r = SmcMatchParams.from_buffer_copy(mp2)
    mp2r.dysm_as_region = 1
    rc = lib.smc_match(m, simg, sw, sh, sw, bytes(dysm), sw, None, 0,
                       C.byref(mp2r), out, 8, C.byref(n_out))
    print("\n[B2] same mask as search region (dysm_as_region=1) -> rc=%d n=%d" % (rc, n_out.value))
    for i in range(min(n_out.value, 8)):
        r = out[i]
        print("  #%d tpl=%d score=%.3f x=%.2f y=%.2f ang=%+.2f" %
              (i + 1, r.template_id, r.score, r.x, r.y, r.angle_deg))

    # C: 极性 —— 场景亮度整体反转后, "相反"极性的模板仍能找到目标
    #    (角度/缩放范围属于模板训练参数, 匹配期不再窄化)
    tp3 = SmcTplParams()
    lib.smc_tpl_params_init(C.byref(tp3))
    tp3.polarity = 2                       # SM_POLARITY_OPPOSITE
    tp3.name = b"part_opposite"
    tid3 = C.c_int(-1)
    rc = lib.smc_add_template(m, timg, tw, th, tw, None, 0, None, C.byref(tp3), C.byref(tid3))
    inv = bytes(255 - b for b in simg)
    mp3 = SmcMatchParams()                   # 与 c_demo 一致: 不开 ICP/NCC, 看内核位姿
    lib.smc_match_params_init(C.byref(mp3))
    mp3.max_matches = 4
    ids1 = (C.c_int * 1)(tid1.value)       # 极性"相同"
    rc = lib.smc_match(m, inv, sw, sh, sw, None, 0, ids1, 1, C.byref(mp3), out, 8, C.byref(n_out))
    print("\n[C1] inverted scene, polarity=same -> rc=%d n=%d (expect 0)" % (rc, n_out.value))
    ids3 = (C.c_int * 1)(tid3.value)       # 极性"相反"
    rc = lib.smc_match(m, inv, sw, sh, sw, None, 0, ids3, 1, C.byref(mp3), out, 8, C.byref(n_out))
    print("[C2] inverted scene, polarity=opposite -> rc=%d n=%d" % (rc, n_out.value))
    for i in range(min(n_out.value, 8)):
        r = out[i]
        print("  #%d tpl=%d score=%.3f x=%.2f y=%.2f ang=%+.2f scale=%.3f polarity=%+d(agree=%.2f)"
              % (i + 1, r.template_id, r.score, r.x, r.y, r.angle_deg, r.scale,
                 r.polarity, r.polarity_agreement))

    # D: 独立 ICP 精化
    mp0 = SmcMatchParams()
    lib.smc_match_params_init(C.byref(mp0))
    mp0.max_matches = 1
    raw = (SmcMatch * 1)()
    n_raw = C.c_int(0)
    lib.smc_match(m, simg, sw, sh, sw, None, 0, None, 0, C.byref(mp0), raw, 1, C.byref(n_raw))
    if n_raw.value > 0:
        icp = SmcIcpResult()
        rc = lib.smc_refine_icp(m, raw[0].template_id, simg, sw, sh, sw,
                                C.byref(raw[0]), C.byref(mp0), C.byref(icp))
        print("\n[D] refine_icp -> rc=%d applied=%d d=(%.3f,%.3f)px dtheta=%.4fdeg fitness=%.3f rmse=%.2f iters=%d"
              % (rc, icp.applied, icp.dx, icp.dy, icp.dtheta_deg, icp.fitness, icp.rmse, icp.iters))

    # E: 性能 (中位)
    reps = 10
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        lib.smc_match(m, simg, sw, sh, sw, None, 0, None, 0, C.byref(mp), out, 8, C.byref(n_out))
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    print("\n[E] 2-template match (icp+ncc) median: %.1f ms" % times[reps // 2])

    lib.smc_destroy(m)
    print("\ndemo done")


if __name__ == "__main__":
    main()
