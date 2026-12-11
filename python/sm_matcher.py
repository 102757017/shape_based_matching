# -*- coding: utf-8 -*-
"""ShapeMatchingCpp 内核的旧版 Matcher 接口兼容门面。

本文件是 sm_ui.py 与 ShapeMatchingCpp 内核之间的"瘦门面":
  - sm_ui.py 通过 from sm_matcher import ... 使用本模块
  - 底层通过 ctypes 调用 shape_match.dll / libshape_match.so 的 sbm_* C ABI
    (与 icp_refined bindings/c_api/matcher_c.h 对齐的接口子集)

与上游行为对齐的要点:
  - train() 落盘 <base>.yaml + <base>.info.json + <base>.jpg (PNG 内容灰度),
    add_template_class() 传任意一份即可加载 (要求两份齐备)
  - match() 返回 dict 列表, 字段与旧版一致: class_id / template_id / score(0~100) /
    x, y / icp_refined / refined_box_points / matched_features / refined_x, y /
    refined_angle / angle / scale / refined_scale / fitness / overlap /
    grasp_points / grasp_point
  - score 口径: line2Dup LUT 投票 (同 bin=4, 相邻 bin=3, 无响应=0) 百分制
  - masks: 场景掩膜, 非0=参与 (上游语义, 内部自动转换)
  - estimate_thresholds: 输出口径一致 (weak/strong/ok/note/features_image/...),
    候选搜索用本库 VM 式自动参数 (梯度分位撒点 + 退化自匹配), 非逐候选全扫描

运行前: 先构建 build/bin/shape_match.dll 或 build/bin/libshape_match.so (见 README)。
"""
import ctypes as C
import logging
import os
import re
import sys
from pathlib import Path

import numpy as np

# ---------------- 库加载 ----------------
_project_root = Path(__file__).resolve().parent.parent


def _env_path(name):
    value = os.environ.get(name, "").strip()
    return Path(value) if value else None


_LIB_CANDIDATES = [
    _env_path("SBM_SHAPE_MATCH_DLL"),
    _env_path("SBM_COMPAT_LIB"),
    _project_root / "build" / "bin" / "shape_match.dll",
    _project_root / "build" / "bin" / "libshape_match.so",
    _project_root / "build" / "bin" / "libshape_match.dylib",
    _project_root / "build" / "shape_match.dll",
    _project_root / "build" / "libshape_match.so",
    _project_root / "build" / "libshape_match.dylib",
]
_lib = None
for _cand in _LIB_CANDIDATES:
    if _cand and Path(_cand).exists():
        _lib = C.CDLL(str(_cand))
        break
if _lib is None:
    raise ImportError(
        "找不到 shape_match 动态库, 请先构建 (见 README), "
        "或用 SBM_SHAPE_MATCH_DLL 环境变量指定路径")

SBM_MAX_PYRAMID_LEVELS = 8


# ---------------- ctypes 结构 (与 include/sm/sbm_compat.h 一致) ----------------
class SbmImageT(C.Structure):
    _fields_ = [("data", C.POINTER(C.c_ubyte)),
                ("width", C.c_int), ("height", C.c_int),
                ("channels", C.c_int), ("step", C.c_int)]


class SbmTrainParamsT(C.Structure):
    _fields_ = [("feature_num", C.c_int),
                ("pyramid_level_count", C.c_int),
                ("pyramid_levels", C.c_int * SBM_MAX_PYRAMID_LEVELS),
                ("weak_thresh", C.c_double), ("strong_thresh", C.c_double),
                ("angle_start", C.c_double), ("angle_extent", C.c_double),
                ("angle_step", C.c_double),
                ("scale_start", C.c_double), ("scale_end", C.c_double),
                ("scale_step", C.c_double)]


class SbmExclusionZoneT(C.Structure):
    _fields_ = [("type", C.c_char_p),
                ("x", C.c_int), ("y", C.c_int), ("w", C.c_int), ("h", C.c_int)]


class SbmTrainResultT(C.Structure):
    _fields_ = [("yaml_path", C.c_char_p), ("info_path", C.c_char_p),
                ("preview_path", C.c_char_p), ("save_dir", C.c_char_p),
                ("base_name", C.c_char_p), ("template_count", C.c_int),
                ("features_image", SbmImageT)]


class SbmThresholdSearchParamsT(C.Structure):
    _fields_ = [("feature_num", C.c_int),
                ("pyramid_level_count", C.c_int),
                ("pyramid_levels", C.c_int * SBM_MAX_PYRAMID_LEVELS),
                ("scale_end", C.c_double), ("weak_ratio", C.c_double),
                ("strong_min", C.c_double), ("strong_max", C.c_double),
                ("run_self_check", C.c_int)]


class SbmThresholdEstimateT(C.Structure):
    _fields_ = [("weak_thresh", C.c_double), ("strong_thresh", C.c_double),
                ("ok", C.c_int), ("mask_pixels", C.c_int),
                ("requested_features", C.c_int), ("candidates", C.c_int),
                ("features", C.c_int),
                ("median_gradient", C.c_double), ("p95_gradient", C.c_double),
                ("robust_score", C.c_double), ("self_score", C.c_double),
                ("note", C.c_char_p),
                ("features_image", SbmImageT)]


class SbmMatchResultT(C.Structure):
    _fields_ = [("class_id", C.c_char_p), ("template_id", C.c_int),
                ("score", C.c_double), ("x", C.c_double), ("y", C.c_double),
                ("icp_refined", C.c_int), ("box", C.c_double * 8),
                ("feature_count", C.c_int), ("features", C.POINTER(C.c_double)),
                ("refined_x", C.c_double), ("refined_y", C.c_double),
                ("refined_angle", C.c_double),
                ("fitness", C.c_double), ("overlap", C.c_double),
                ("grasp_count", C.c_int), ("grasp_points", C.POINTER(C.c_double)),
                ("angle", C.c_double), ("scale", C.c_double),
                ("refined_scale", C.c_double)]


# ---------------- 函数原型 ----------------
_lib.sbm_create.restype = C.c_void_p
_lib.sbm_create.argtypes = []
_lib.sbm_destroy.restype = None
_lib.sbm_destroy.argtypes = [C.c_void_p]
_lib.sbm_clear.restype = None
_lib.sbm_clear.argtypes = [C.c_void_p]
_lib.sbm_train_params_init.restype = None
_lib.sbm_train_params_init.argtypes = [C.POINTER(SbmTrainParamsT)]
_lib.sbm_train.restype = C.c_int
_lib.sbm_train.argtypes = [C.c_void_p, C.POINTER(SbmImageT), C.POINTER(C.c_int),
                           C.c_char_p, C.POINTER(SbmTrainParamsT), C.c_char_p,
                           C.POINTER(SbmExclusionZoneT), C.c_int,
                           C.POINTER(SbmImageT), C.POINTER(SbmImageT),
                           C.POINTER(SbmTrainResultT)]
_lib.sbm_add_template_class.restype = C.c_char_p
_lib.sbm_add_template_class.argtypes = [C.c_void_p, C.c_char_p,
                                        C.POINTER(SbmTrainParamsT),
                                        C.POINTER(SbmTrainParamsT)]
_lib.sbm_loaded_class_count.restype = C.c_int
_lib.sbm_loaded_class_count.argtypes = [C.c_void_p]
_lib.sbm_loaded_class_id.restype = C.c_char_p
_lib.sbm_loaded_class_id.argtypes = [C.c_void_p, C.c_int]
_lib.sbm_base_features.restype = C.c_int
_lib.sbm_base_features.argtypes = [C.c_void_p, C.c_char_p,
                                   C.POINTER(C.c_double), C.c_int]
_lib.sbm_threshold_search_params_init.restype = None
_lib.sbm_threshold_search_params_init.argtypes = [C.POINTER(SbmThresholdSearchParamsT)]
_lib.sbm_estimate_thresholds.restype = C.c_int
_lib.sbm_estimate_thresholds.argtypes = [C.c_void_p, C.POINTER(SbmImageT),
                                         C.POINTER(C.c_int),
                                         C.POINTER(SbmThresholdSearchParamsT),
                                         C.POINTER(SbmExclusionZoneT), C.c_int,
                                         C.POINTER(SbmImageT), C.POINTER(SbmImageT),
                                         C.POINTER(SbmThresholdEstimateT)]
_lib.sbm_set_grasp_points.restype = C.c_int
_lib.sbm_set_grasp_points.argtypes = [C.c_void_p, C.c_char_p,
                                      C.POINTER(C.c_double), C.c_int]
_lib.sbm_match.restype = C.c_int
_lib.sbm_match.argtypes = [C.c_void_p, C.POINTER(SbmImageT), C.c_double,
                           C.POINTER(C.c_char_p), C.c_int,
                           C.c_int, C.c_double, C.c_int, C.c_double, C.c_int,
                           C.c_double, C.POINTER(SbmImageT), C.c_int]
_lib.sbm_match_result.restype = C.c_int
_lib.sbm_match_result.argtypes = [C.c_void_p, C.c_int, C.POINTER(SbmMatchResultT)]
_lib.sbm_last_error.restype = C.c_char_p
_lib.sbm_last_error.argtypes = [C.c_void_p]


# ---------------- 工具 (与上游 matcher.py 同名, ui.py 直接 import) ----------------

# 还原后只允许出现: ASCII + 中文标点 + 常用汉字(含全角字符), 否则视为误判
_CJK_ONLY_RE = re.compile('[\\x00-\\x7F\\u3000-\\u303F\\u4E00-\\u9FFF\\uFF00-\\uFFEF]*'
                          '[\\u4E00-\\u9FFF\\u3000-\\u303F\\uFF00-\\uFFEF]+'
                          '[\\x00-\\x7F\\u3000-\\u303F\\uFF00-\\uFFEF]*')


def repair_mojibake(text: str) -> str:
    """修复"UTF-8 字节被 GBK/GB18030 误解码"产生的乱码 (与上游实现一致)。"""
    if not text:
        return text
    try:
        repaired = text.encode('gbk').decode('utf-8')
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text
    if repaired == text:
        return text
    if not _CJK_ONLY_RE.fullmatch(repaired):
        return text
    return repaired


def safe_file_name(name: str, default: str = 'template') -> str:
    """把类别名转成安全的模板文件名(修复乱码 + 过滤 Windows 非法字符)。"""
    cleaned = repair_mojibake(str(name).strip())
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]', '_', cleaned).strip().strip('.')
    return cleaned or default


# ---------------- numpy <-> sbm_image_t ----------------

def _make_image(arr):
    """numpy (h,w) 灰度或 (h,w,3) BGR -> (SbmImageT, 持有引用防 GC)"""
    if arr is None:
        return None, None
    a = np.ascontiguousarray(arr)
    if a.dtype != np.uint8:
        a = a.astype(np.uint8)
    h, w = a.shape[:2]
    if a.ndim == 2:
        ch, step = 1, w
    elif a.ndim == 3 and a.shape[2] == 3:
        ch, step = 3, w * 3
    else:
        raise ValueError("图像必须是 (h,w) 灰度或 (h,w,3) BGR")
    ptr = a.ctypes.data_as(C.POINTER(C.c_ubyte))
    img = SbmImageT(data=ptr, width=w, height=h, channels=ch, step=step)
    return img, a   # a 必须被调用方持有, 否则指针悬空


def _image_to_numpy(view):
    """库内 BGR 图 (sbm_image_t) -> numpy (h,w,3) BGR (cv2 口径, 拷贝独立数组)"""
    h, w, ch = view.height, view.width, view.channels
    n = h * w * ch
    buf = (C.c_ubyte * n)()
    C.memmove(buf, view.data, n)
    a = np.frombuffer(buf, dtype=np.uint8, count=n).reshape(h, w, ch)
    return a.copy()


def _last_error(handle):
    msg = _lib.sbm_last_error(handle)
    return msg.decode("utf-8", "replace") if msg else ""


class Matcher:
    """内部核心匹配引擎的薄壳 (签名与上游 matcher.Matcher 一致, ui.py 零修改)。"""

    def __init__(self):
        self._h = _lib.sbm_create()
        if not self._h:
            raise RuntimeError("sbm_create 失败")

    def clear(self):
        """清空所有已加载的模板。"""
        _lib.sbm_clear(C.c_void_p(self._h))
        logging.info("Matcher已清空。")

    def train(self, train_image, roi_rect_tuple, class_id, train_params,
              save_dir=".", exclusion_zones=None, positive_mask=None, negative_mask=None):
        """训练并保存单个模板。所有产物写到 save_dir, 文件名前缀为类别名。

        :param roi_rect_tuple: (x, y, w, h)
        :param save_dir: 模板保存目录, 支持中文路径
        :param exclusion_zones: 排除区域字典列表,
            每项形如 {'type': 'exclude_rect'/'exclude_ellipse', 'rect': [x, y, w, h]}
        :param positive_mask: ROI 尺寸 (h,w) uint8 掩码或 None。非0处才参与特征提取
        :param negative_mask: ROI 尺寸 (h,w) uint8 掩码或 None。非0处排除
        """
        img_view, img_ref = _make_image(train_image)
        x, y, w, h = [int(v) for v in roi_rect_tuple]
        roi = (C.c_int * 4)(x, y, w, h)

        params = SbmTrainParamsT()
        _lib.sbm_train_params_init(C.byref(params))
        tp = dict(train_params or {})
        params.feature_num = int(tp.get('feature_num') or 0)
        levels = list(tp.get('pyramid_levels') or [])
        params.pyramid_level_count = min(len(levels), SBM_MAX_PYRAMID_LEVELS)
        for i, lv in enumerate(levels[:SBM_MAX_PYRAMID_LEVELS]):
            params.pyramid_levels[i] = int(lv)
        params.weak_thresh = float(tp.get('weak_thresh') or 0)
        params.strong_thresh = float(tp.get('strong_thresh') or 0)
        params.angle_start = float(tp.get('angle_start') or 0)
        params.angle_extent = float(tp.get('angle_extent') or 0)
        params.angle_step = float(tp.get('angle_step') or 0)
        params.scale_start = float(tp.get('scale_start') or 0)
        params.scale_end = float(tp.get('scale_end') or 0)
        params.scale_step = float(tp.get('scale_step') or 0)

        zones = []
        zone_refs = []
        for z in (exclusion_zones or []):
            zt = str(z.get('type', 'exclude_rect')).encode('utf-8')
            zx, zy, zw, zh = z.get('rect', z.get('ellipse', [0, 0, 0, 0]))
            zone_refs.append(zt)   # 保活
            zones.append(SbmExclusionZoneT(type=zt, x=int(zx), y=int(zy),
                                           w=int(zw), h=int(zh)))
        zone_arr = (SbmExclusionZoneT * len(zones))(*zones) if zones else None

        pm_view, pm_ref = _make_image(positive_mask) if positive_mask is not None else (None, None)
        nm_view, nm_ref = _make_image(negative_mask) if negative_mask is not None else (None, None)

        result = SbmTrainResultT()
        rc = _lib.sbm_train(C.c_void_p(self._h), C.byref(img_view) if img_view else None, roi,
                            str(class_id).encode('utf-8'), C.byref(params),
                            str(save_dir).encode('utf-8'),
                            zone_arr, len(zones),
                            C.byref(pm_view) if pm_view else None,
                            C.byref(nm_view) if nm_view else None,
                            C.byref(result))
        if rc != 0:
            raise RuntimeError(f"训练失败: {_last_error(self._h)}")

        return {
            'yaml_path': result.yaml_path.decode('utf-8', 'replace'),
            'info_path': result.info_path.decode('utf-8', 'replace'),
            'preview_path': (result.preview_path.decode('utf-8', 'replace')
                             if result.preview_path else None),
            'save_dir': result.save_dir.decode('utf-8', 'replace'),
            'base_name': result.base_name.decode('utf-8', 'replace'),
            'template_count': result.template_count,
            'features_image': _image_to_numpy(result.features_image),
        }

    def add_template_class(self, yaml_path, override_params=None):
        """加载模板类别。yaml_path 可传 xxx.yaml / xxx.info.json / xxx.json。
        返回 (class_id, 最终使用的参数字典)。"""
        override = None
        ov = dict(override_params or {})
        if ov:
            override = SbmTrainParamsT()
            _lib.sbm_train_params_init(C.byref(override))
            if ov.get('feature_num'):
                override.feature_num = int(ov['feature_num'])
            levels = list(ov.get('pyramid_levels') or [])
            if levels:
                override.pyramid_level_count = min(len(levels), SBM_MAX_PYRAMID_LEVELS)
                for i, lv in enumerate(levels[:SBM_MAX_PYRAMID_LEVELS]):
                    override.pyramid_levels[i] = int(lv)
            if ov.get('weak_thresh'):
                override.weak_thresh = float(ov['weak_thresh'])
            if ov.get('strong_thresh'):
                override.strong_thresh = float(ov['strong_thresh'])

        final = SbmTrainParamsT()
        cid = _lib.sbm_add_template_class(C.c_void_p(self._h),
                                          str(yaml_path).encode('utf-8'),
                                          C.byref(override) if override else None,
                                          C.byref(final))
        if not cid:
            raise RuntimeError(f"加载模板失败: {_last_error(self._h)}")
        params = {
            'feature_num': final.feature_num,
            'pyramid_levels': [final.pyramid_levels[i] for i in range(final.pyramid_level_count)],
            'weak_thresh': final.weak_thresh,
            'strong_thresh': final.strong_thresh,
            'angle_start': final.angle_start, 'angle_extent': final.angle_extent,
            'angle_step': final.angle_step,
            'scale_start': final.scale_start, 'scale_end': final.scale_end,
            'scale_step': final.scale_step,
        }
        return cid.decode('utf-8', 'replace'), params

    def get_loaded_class_ids(self):
        n = _lib.sbm_loaded_class_count(C.c_void_p(self._h))
        return [_lib.sbm_loaded_class_id(C.c_void_p(self._h), i).decode('utf-8', 'replace')
                for i in range(max(0, n))]

    def get_base_template_features(self, class_id):
        """某类别训练时主模板的特征点 (ROI 坐标)。"""
        cid = str(class_id).encode('utf-8')
        n = _lib.sbm_base_features(C.c_void_p(self._h), cid, None, 0)
        if n <= 0:
            return []
        buf = (C.c_double * (n * 2))()
        _lib.sbm_base_features(C.c_void_p(self._h), cid, buf, n)
        return [[buf[i * 2], buf[i * 2 + 1]] for i in range(n)]

    def estimate_thresholds(self, train_image, roi_rect_tuple, feature_num=None,
                            positive_mask=None, negative_mask=None, exclusion_zones=None,
                            scale_end=None, weak_ratio=0.5, robust_margin=10.0,
                            robust_floor=40.0, run_self_check=True):
        """自动探测这张训练图(ROI 区域)合适的弱/强阈值 (输出口径与上游一致)。"""
        img_view, img_ref = _make_image(train_image)
        x, y, w, h = [int(v) for v in roi_rect_tuple]
        roi = (C.c_int * 4)(x, y, w, h)
        sp = SbmThresholdSearchParamsT()
        _lib.sbm_threshold_search_params_init(C.byref(sp))
        if feature_num:
            sp.feature_num = int(feature_num)
        if scale_end:
            sp.scale_end = float(scale_end)
        if weak_ratio:
            sp.weak_ratio = float(weak_ratio)
        sp.run_self_check = 1 if run_self_check else 0

        zones = []
        zone_refs = []
        for z in (exclusion_zones or []):
            zt = str(z.get('type', 'exclude_rect')).encode('utf-8')
            zx, zy, zw, zh = z.get('rect', z.get('ellipse', [0, 0, 0, 0]))
            zone_refs.append(zt)
            zones.append(SbmExclusionZoneT(type=zt, x=int(zx), y=int(zy),
                                           w=int(zw), h=int(zh)))
        zone_arr = (SbmExclusionZoneT * len(zones))(*zones) if zones else None
        pm_view, pm_ref = _make_image(positive_mask) if positive_mask is not None else (None, None)
        nm_view, nm_ref = _make_image(negative_mask) if negative_mask is not None else (None, None)

        out = SbmThresholdEstimateT()
        rc = _lib.sbm_estimate_thresholds(C.c_void_p(self._h),
                                          C.byref(img_view) if img_view else None, roi,
                                          C.byref(sp), zone_arr, len(zones),
                                          C.byref(pm_view) if pm_view else None,
                                          C.byref(nm_view) if nm_view else None,
                                          C.byref(out))
        if rc != 0:
            raise RuntimeError(f"阈值探测失败: {_last_error(self._h)}")
        return {
            'weak_thresh': out.weak_thresh,
            'strong_thresh': out.strong_thresh,
            'ok': bool(out.ok),
            'mask_pixels': out.mask_pixels,
            'requested_features': out.requested_features,
            'candidates': out.candidates,
            'features': out.features,
            'median_gradient': out.median_gradient,
            'p95_gradient': out.p95_gradient,
            'robust_score': out.robust_score,
            'self_score': out.self_score,
            'note': out.note.decode('utf-8', 'replace') if out.note else "",
            'features_image': _image_to_numpy(out.features_image),
        }

    def match(self, image, score_threshold, class_ids_to_match=None,
              use_nms=True, nms_threshold=0.5, grasp_points_config=None,
              max_matches=0, min_fitness=0.0,
              use_refine=True, max_overlap=1.0,
              masks=None, fill_overlap=True):
        """执行模板匹配，返回包含精确外框和特征点的结果列表 (字段与上游一致)。"""
        img_view, img_ref = _make_image(image)

        ids = list(class_ids_to_match) if class_ids_to_match else None
        id_arr = None
        id_refs = []
        if ids:
            arr = (C.c_char_p * len(ids))()
            for i, cid in enumerate(ids):
                b = str(cid).encode('utf-8')
                id_refs.append(b)
                arr[i] = b
            id_arr = arr

        # 抓取点配置 (必须在 match 前设置)
        for cid, pts in (grasp_points_config or {}).items():
            flat = []
            for p in pts:
                flat.extend([float(p[0]), float(p[1])])
            parr = (C.c_double * len(flat))(*flat)
            _lib.sbm_set_grasp_points(C.c_void_p(self._h), str(cid).encode('utf-8'),
                                      parr, len(pts))

        m_view, m_ref = _make_image(masks) if masks is not None else (None, None)

        n = _lib.sbm_match(C.c_void_p(self._h),
                           C.byref(img_view) if img_view else None,
                           float(score_threshold),
                           id_arr, len(ids) if ids else 0,
                           1 if use_nms else 0, float(nms_threshold),
                           int(max_matches), float(min_fitness),
                           1 if use_refine else 0, float(max_overlap),
                           C.byref(m_view) if m_view else None,
                           1 if fill_overlap else 0)
        if n < 0:
            raise RuntimeError(f"匹配失败: {_last_error(self._h)}")

        results = []
        for i in range(n):
            mr = SbmMatchResultT()
            if _lib.sbm_match_result(C.c_void_p(self._h), i, C.byref(mr)) != 0:
                continue
            box = [[mr.box[k * 2], mr.box[k * 2 + 1]] for k in range(4)]
            feats = [[mr.features[k * 2], mr.features[k * 2 + 1]]
                     for k in range(mr.feature_count)] if mr.features else []
            grasp = [[mr.grasp_points[k * 2], mr.grasp_points[k * 2 + 1]]
                     for k in range(mr.grasp_count)] if mr.grasp_points else []
            gp = grasp[0] if grasp else [mr.refined_x, mr.refined_y]
            results.append({
                'class_id': mr.class_id.decode('utf-8', 'replace') if mr.class_id else "",
                'template_id': mr.template_id,
                'score': mr.score,
                'x': mr.x, 'y': mr.y,
                'icp_refined': bool(mr.icp_refined),
                'refined_box_points': box,
                'matched_features': feats,
                'refined_x': mr.refined_x, 'refined_y': mr.refined_y,
                'refined_angle': mr.refined_angle,
                'angle': mr.angle, 'scale': mr.scale,
                'refined_scale': mr.refined_scale,
                'fitness': mr.fitness,
                'overlap': mr.overlap,
                'grasp_points': grasp,
                'grasp_point': gp,
            })
        return results
