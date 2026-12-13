# -*- coding: utf-8 -*-
"""StegerMatching（连续梯度形状匹配）的 Python ctypes 原生门面。

本模块只保留一个门面: ShapeMatcher —— 本库原生门面 (smc_*, 见 include/sm/ShapeMatchC.h),
StegerUI.py 使用。参数与内核语义一一对应, 不做任何上游换算:
  - 训练参数 (模板属性)  <-> SmcTplParams : 金字塔层数 / 角度范围与步长 / 缩放范围与步长 /
    极性 (相同·任意·相反) / 最小对比度 / 最短边缘段 / 特征点数 / 匹配模式 / 鲁棒自检
  - 匹配参数 (搜索行为)  <-> SmcMatchParams: 最小分数 / 最大匹配数 / 最大重叠率 / ICP / NCC /
    搜索侧最小对比度 (0 = 自动按当前搜索图推导, ADR-0003)
  - 位姿搜索范围与极性只在训练参数里指定; 线程数固定取硬件逻辑核数
  - 所有 "0 / None" 一律表示自动 (由内核按模板推导)
  - 图像可直接传 (h,w,3) BGR: 经 smc_*_ex 在 C++ 内部转灰度, 与 Python 侧旧口径逐位一致,
    省掉 Python float64 全图临时数组 (752×480 实测端到端 ~26.6ms -> ~14.1ms)
train() 落盘 <base>.tpl.json + <base>.tpl.png [+ <base>.tpl.mask.png], load() 据此确定性重训;
也能导入旧版门面训练出的 <base>.yaml / <base>.info.json。

运行前: 先构建 build/bin/steger_match.dll 或 build/bin/libsteger_match.so (见 README)。
"""
import ctypes as C
import json
import os
import re
from pathlib import Path

import numpy as np

# ---------------- 库加载 ----------------
_project_root = Path(__file__).resolve().parent.parent


def _env_path(name):
    value = os.environ.get(name, "").strip()
    return Path(value) if value else None


_LIB_CANDIDATES = [
    _env_path("STEGER_MATCH_DLL"),
    _env_path("SBM_COMPAT_LIB"),
    _project_root / "build" / "bin" / "steger_match.dll",
    _project_root / "build" / "bin" / "libsteger_match.so",
    _project_root / "build" / "bin" / "libsteger_match.dylib",
    _project_root / "build" / "steger_match.dll",
    _project_root / "build" / "libsteger_match.so",
    _project_root / "build" / "libsteger_match.dylib",
]
_lib = None
for _cand in _LIB_CANDIDATES:
    if _cand and Path(_cand).exists():
        _lib = C.CDLL(str(_cand))
        break
if _lib is None:
    raise ImportError(
        "找不到 steger_match 动态库, 请先构建 (见 README), "
        "或用 STEGER_MATCH_DLL 环境变量指定路径")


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


# ==============================================================================
# 原生门面 ShapeMatcher (smc_* C ABI, 与 include/sm/ShapeMatchC.h 的 API v3 对应)
# ==============================================================================
SMC_API_VERSION = 3            # 必须与 DLL 的 SM_C_API_VERSION 相同, 否则结构体布局对不上
SM_ERR_OVERFLOW = -6           # 结果数超过缓冲容量 (仍已写入容量内的结果)

POLARITY_SAME = 0              # 相同: 场景边缘极性须与模板一致
POLARITY_IGNORE = 1            # 任意: 逐点忽略极性
POLARITY_OPPOSITE = 2          # 相反: 只找极性整体反转的目标
POLARITY_NAMES = {POLARITY_SAME: '相同', POLARITY_IGNORE: '任意', POLARITY_OPPOSITE: '相反'}

TEMPLATE_FORMAT = "shape_match_cpp.template"

# 参数表: 键 -> (类型, 默认值)。默认值即内核 MatcherParams / MultiMatchParams 的默认值;
# 0 / None = 自动。出现在这里之外的键一律报错 (不静默忽略拼写错误的参数)。
# 注意 (ADR-0003): 搜索侧最小对比度属匹配参数 (search_min_contrast), 不在训练参数里。
TRAIN_DEFAULTS = (
    ('num_levels', int, 0),                 # 金字塔层数; 0 = 自动
    ('angle_start', float, 0.0),            # 起始角 (度); 仅 angle_extent >= 0 (非全角度) 时有意义
    ('angle_extent', float, -1.0),          # 角度范围 (度); -1 = 自动 (全角度), 0 = 不搜索旋转, >0 = 自定义
    ('angle_step', float, 0.0),             # 第 0 层角度步长 (度); 0 = 自动
    ('use_scale', bool, True),              # 是否搜索缩放 (False = 只按原尺寸 1.0 匹配)
    ('scale_min', float, 0.9),
    ('scale_max', float, 1.1),
    ('scale_step', float, 0.0),             # 第 0 层缩放步长; 0 = 自动
    ('polarity', int, POLARITY_SAME),       # 见 POLARITY_*
    ('min_contrast', float, 0.0),           # 最小对比度 (模板侧特征筛选); 0 = 自动
    ('min_edge_len', int, 0),               # 最短边缘段 (px); 0 = 自动
    ('max_points', int, 0),                 # 第 0 层特征点数上限; 0 = 自动
    ('precise', bool, True),                # True = 高精度匹配, False = 快速匹配
    ('robust_check', bool, True),           # 建模时做退化自匹配鲁棒性自检
)
MATCH_DEFAULTS = (
    ('min_score', float, 0.0),              # 最小分数 [0,1]; 0 = 模板自动建议值
    ('max_matches', int, 1),                # 最大匹配数
    ('max_overlap', float, 0.25),           # 中心距 < max_overlap*模型直径 且角度差<15° 抑制
    ('use_icp', bool, False),               # ICP 位姿精化
    ('icp_max_iter', int, 0),               # 0 = 20
    ('icp_max_corr_dist', float, 0.0),      # ICP 对应点最大距离 (px); 0 = 自动
    ('icp_min_fitness', float, 0.0),        # ICP fitness 采纳下限; 0 = 默认 0.70
    ('verify_ncc', bool, False),            # 回投 NCC 验证
    ('search_min_contrast', float, 0.0),    # 搜索侧梯度清零阈值; 0 = 自动 (按当前搜索图推导,
                                            #   夹在 [1.0,4.0], 同帧所有模板共享; 手动值优先)
)
TRAIN_KEYS = tuple(k for k, _t, _d in TRAIN_DEFAULTS)
MATCH_KEYS = tuple(k for k, _t, _d in MATCH_DEFAULTS)


def _resolve_params(given, defaults, what):
    """把调用方给的参数字典补齐默认值并转成对应类型; 未知键直接报错。"""
    out = {k: d for k, _t, d in defaults}
    types = {k: t for k, t, _d in defaults}
    for key, value in (given or {}).items():
        if key not in types:
            raise TypeError(f"未知的{what}: '{key}' (可用: {', '.join(types)})")
        out[key] = types[key](value)
    return out


def _as_gray_u8(arr):
    """(h,w) 灰度 / (h,w,3) BGR -> (h,w) uint8 连续数组。

    smc_* 接口只收 8 位灰度图, 所以转灰度在这里做: 权重与取整沿用兼容层
    (SbmCompat.cpp 的 (R*299+G*587+B*114)/1000 四舍五入), 保证与旧版落盘的模板口径一致。
    """
    a = np.ascontiguousarray(arr)
    if a.ndim == 3:
        if a.shape[2] == 1:
            a = a[..., 0]
        elif a.shape[2] == 3:
            f = a.astype(np.float64)
            a = np.floor((f[..., 2] * 299.0 + f[..., 1] * 587.0 + f[..., 0] * 114.0) / 1000.0 + 0.5)
        else:
            raise ValueError("图像必须是 (h,w) 灰度或 (h,w,3) BGR")
    if a.ndim != 2:
        raise ValueError("图像必须是 (h,w) 灰度或 (h,w,3) BGR")
    return np.ascontiguousarray(a.astype(np.uint8))


def _as_image_u8(arr):
    """(h,w) 灰度 / (h,w,3) BGR -> (连续 uint8 数组, 通道数 1 或 3)。

    不做灰度转换: 3 通道图原样交给 C++ 的 smc_*_ex 内部转灰度, 省掉 Python 侧
    float64 全图临时数组与多次扫描 (实测 752×480 BGR 从 ~13ms 降到 ~3.4ms),
    且转换权重/取整与 _as_gray_u8 逐位一致。非 uint8 输入沿用 _as_gray_u8 的
    旧口径先转灰度 (channels=1), 以免改变既有取整语义。
    """
    a = np.ascontiguousarray(arr)
    if a.dtype != np.uint8:
        return _as_gray_u8(a), 1
    if a.ndim == 2:
        return a, 1
    if a.ndim == 3 and a.shape[2] == 1:
        return np.ascontiguousarray(a[..., 0]), 1
    if a.ndim == 3 and a.shape[2] == 3:
        return a, 3
    raise ValueError("图像必须是 (h,w) 灰度或 (h,w,3) BGR")


# ---------------- ctypes 结构 (与 include/sm/ShapeMatchC.h 一致) ----------------

class SmcTplParamsT(C.Structure):
    # search_min_contrast 自 ABI v3 废弃: 字段保留为维持 v2 二进制布局的历史偏移,
    # 内核不再读它; 搜索侧阈值改在 SmcMatchParamsT.search_min_contrast 里指定。
    _fields_ = [("num_levels", C.c_int),
                ("angle_start", C.c_double), ("angle_extent", C.c_double),
                ("angle_step_deg", C.c_double),
                ("use_scale", C.c_int),
                ("scale_min", C.c_double), ("scale_max", C.c_double),
                ("scale_step", C.c_double),
                ("polarity", C.c_int),
                ("min_contrast", C.c_double), ("search_min_contrast", C.c_double),
                ("min_edge_len", C.c_int), ("max_points_l0", C.c_int),
                ("precise", C.c_int), ("robust_check", C.c_int),
                ("name", C.c_char * 64)]


class SmcMatchParamsT(C.Structure):
    _fields_ = [("min_score", C.c_double), ("max_matches", C.c_int),
                ("max_overlap", C.c_double),
                ("use_icp", C.c_int), ("icp_max_iter", C.c_int),
                ("icp_max_corr_dist", C.c_double), ("icp_min_fitness", C.c_double),
                ("verify_ncc", C.c_int), ("dysm_as_region", C.c_int),
                ("search_min_contrast", C.c_double)]   # v3 新增; 0 = 自动


class SmcMatchT(C.Structure):
    _fields_ = [("template_id", C.c_int),
                ("x", C.c_double), ("y", C.c_double),
                ("ox", C.c_double), ("oy", C.c_double),
                ("angle_deg", C.c_double), ("scale", C.c_double),
                ("score", C.c_double), ("ncc", C.c_double),
                ("icp_fitness", C.c_double), ("icp_rmse", C.c_double),
                ("icp_applied", C.c_int),
                ("polarity", C.c_int), ("polarity_agreement", C.c_double)]


class SmcTplInfoT(C.Structure):
    _fields_ = [("levels", C.c_int),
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
                # ---- v3 末尾追加字段 (前面字段偏移不变) ----
                ("search_min_contrast", C.c_double),   # 本次搜索实际采用的搜索侧阈值
                ("min_contrast_auto", C.c_int),        # 模板侧最小对比度是否自动
                ("min_edge_len_auto", C.c_int)]        # 最短边缘段是否自动


_smc_bound = False


def _smc_bind():
    """绑定 smc_* 原型并校验 DLL 的 C ABI 版本 (首次使用 ShapeMatcher 时调用)。

    ctypes 结构体布局必须与 DLL 一致, 所以版本不符时直接报错, 而不是带着错位的结构体继续跑。
    """
    global _smc_bound
    if _smc_bound:
        return
    if not hasattr(_lib, "smc_version") or not hasattr(_lib, "smc_match_ex"):
        raise RuntimeError("steger_match 动态库过旧: 缺少 smc_* / smc_*_ex 接口, 请重新构建")
    h, vp, ip = C.c_void_p, C.c_void_p, C.POINTER(C.c_int)
    _lib.smc_create.restype = h
    _lib.smc_create.argtypes = []
    _lib.smc_destroy.argtypes = [h]
    _lib.smc_tpl_params_init.argtypes = [C.POINTER(SmcTplParamsT)]
    _lib.smc_match_params_init.argtypes = [C.POINTER(SmcMatchParamsT)]
    _lib.smc_add_template.argtypes = [h, vp, C.c_int, C.c_int, C.c_int, vp, C.c_int, ip,
                                      C.POINTER(SmcTplParamsT), ip]
    _lib.smc_add_template_ex.argtypes = [h, vp, C.c_int, C.c_int, C.c_int, C.c_int,
                                         vp, C.c_int, ip, C.POINTER(SmcTplParamsT), ip]
    _lib.smc_remove_template.argtypes = [h, C.c_int]
    _lib.smc_get_template_info.argtypes = [h, C.c_int, C.POINTER(SmcTplInfoT)]
    _lib.smc_get_template_range.argtypes = [h, C.c_int, C.POINTER(C.c_double), C.POINTER(C.c_double)]
    _lib.smc_get_template_points.argtypes = [h, C.c_int, C.POINTER(C.c_double), C.c_int]
    _lib.smc_match.argtypes = [h, vp, C.c_int, C.c_int, C.c_int, vp, C.c_int, ip, C.c_int,
                               C.POINTER(SmcMatchParamsT), C.POINTER(SmcMatchT), C.c_int, ip]
    _lib.smc_match_ex.argtypes = [h, vp, C.c_int, C.c_int, C.c_int, C.c_int,
                                  vp, C.c_int, ip, C.c_int,
                                  C.POINTER(SmcMatchParamsT), C.POINTER(SmcMatchT), C.c_int, ip]
    _lib.smc_last_error.argtypes = [h]
    _lib.smc_last_error.restype = C.c_char_p
    _lib.smc_version.argtypes = [C.c_char_p, C.c_int]
    _lib.smc_version.restype = C.c_int
    buf = C.create_string_buffer(64)
    _lib.smc_version(buf, 64)
    ver = buf.value.decode("ascii", "replace")          # 形如 "steger_match_c <api>.<core>"
    try:
        api = int(ver.split()[1].split(".")[0])
    except (IndexError, ValueError):
        api = -1
    if api != SMC_API_VERSION:
        raise RuntimeError(
            f"steger_match 动态库的 C ABI 版本与 StegerMatcher.py 不一致: "
            f"DLL='{ver}' (需要 API v{SMC_API_VERSION}); 请重新构建 DLL 或更新 StegerMatcher.py")
    _smc_bound = True


def _compose_template_mask(roi, exclusion_zones, positive_mask, negative_mask):
    """模板掩膜 (ROI 尺寸, 0 = 排除), 组合顺序: 正向白名单 -> 负向清零 -> 排除区清零。

    涂抹掩膜可以是 ROI 尺寸或整图尺寸; 排除区坐标相对主 ROI。
    """
    _x, _y, w, h = roi

    def crop(mask):
        m = np.ascontiguousarray(mask)
        if m.ndim == 3:
            m = m[..., 0]
        return m != 0

    m = np.full((h, w), True, np.bool_)
    if positive_mask is not None:
        pm = crop(positive_mask)
        if pm.shape == (h, w) and pm.any():
            m &= pm                                 # 有正向涂抹: 只有涂到的区域参与
        elif pm.shape != (h, w) and pm.any():
            raise ValueError(f"正向涂抹掩码尺寸 {pm.shape[1]}×{pm.shape[0]} 与主 ROI {w}×{h} 不一致")
    if negative_mask is not None:
        nm = crop(negative_mask)
        if nm.shape != (h, w):
            raise ValueError(f"负向涂抹掩码尺寸 {nm.shape[1]}×{nm.shape[0]} 与主 ROI {w}×{h} 不一致")
        m &= ~nm
    for z in (exclusion_zones or []):
        zx, zy, zw, zh = (int(v) for v in z.get('rect', z.get('ellipse', (0, 0, 0, 0))))
        x0, y0, x1, y1 = max(0, zx), max(0, zy), min(w, zx + zw), min(h, zy + zh)
        if x1 <= x0 or y1 <= y0:
            continue
        if str(z.get('type', 'exclude_rect')).lower() == 'exclude_ellipse':
            a, b = zw * 0.5, zh * 0.5
            if a <= 0 or b <= 0:
                continue
            cx, cy = zx + a, zy + b
            ys, xs = np.mgrid[y0:y1, x0:x1]
            inside = ((xs + 0.5 - cx) / a) ** 2 + ((ys + 0.5 - cy) / b) ** 2 <= 1.0
            m[y0:y1, x0:x1][inside] = False
        else:
            m[y0:y1, x0:x1] = False
    return np.where(m, 255, 0).astype(np.uint8)


class ShapeMatcher:
    """连续梯度形状匹配内核的原生门面 (smc_* C ABI)。

    坐标与角度约定同内核: x 向右、y 向下; 角度正值 = 屏幕顺时针, 范围 [-180, 180);
    scale 为模板 -> 图像的缩放系数。模板用 class_id (UTF-8 字符串) 标识, 同名重训 = 替换。
    """

    TPL_SUFFIX = ".tpl.json"

    def __init__(self):
        _smc_bind()
        self._h = _lib.smc_create()
        if not self._h:
            raise RuntimeError("smc_create 失败")
        self._classes = {}        # class_id -> {'template_id', 'train_params', 'info', 'points'}
        self._by_id = {}          # template_id -> class_id

    def __del__(self):
        h = getattr(self, "_h", None)
        self._h = None
        if h:
            try:
                _lib.smc_destroy(h)
            except Exception:      # 解释器退出阶段模块可能已卸载
                pass

    # ---------------- 内部工具 ----------------

    def _last_error(self):
        msg = _lib.smc_last_error(self._h)
        return msg.decode("utf-8", "replace") if msg else ""

    def _entry(self, class_id):
        try:
            return self._classes[class_id]
        except KeyError:
            raise KeyError(f"模板类别 '{class_id}' 未加载 (已加载: {self.get_loaded_class_ids()})") from None

    def _refresh(self, class_id):
        e = self._classes[class_id]
        info = SmcTplInfoT()
        rc = _lib.smc_get_template_info(self._h, e['template_id'], C.byref(info))
        if rc != 0:
            raise RuntimeError(f"读取模板 '{class_id}' 信息失败: {self._last_error()}")
        ang = (C.c_double * 2)()
        scl = (C.c_double * 2)()
        _lib.smc_get_template_range(self._h, e['template_id'], ang, scl)
        tp = e['train_params']
        e['info'] = {
            'class_id': class_id, 'template_id': e['template_id'],
            'name': info.name.decode("utf-8", "replace"),
            'levels': info.levels,                       # 金字塔层数 (实际使用)
            'roi': list(info.roi),                       # 模型 ROI {x,y,w,h} (传入的模板图坐标; 加载的模板为裁剪图坐标)
            'diameter': info.diameter,                   # 模型直径 (px)
            'angle_step0': info.angle_step0,             # 第 0 层角度步长 (度)
            'angle_step_top': info.angle_step_top,       # 顶层角度步长 (度)
            'scale_step0': info.scale_step0,             # 第 0 层缩放步长
            'min_contrast': info.min_contrast,           # 最小对比度 (实际使用)
            'points_l0': info.points_l0,                 # 第 0 层实际特征点数
            'max_points_l0': info.max_points_l0,
            'min_edge_len': info.min_edge_len,           # 最短边缘段 (实际使用)
            'suggest_min_score': info.suggest_min_score, # 建议最小分数 (min_score=0 时生效)
            'robust_score': info.robust_score,           # 退化自匹配鲁棒分 (-1 = 未计算)
            'search_min_contrast': info.search_min_contrast,  # 搜索侧实际阈值 (最近一次搜索;
                                                              #   训练后未匹配时 = 内部回退 1.5)
            'min_contrast_auto': bool(info.min_contrast_auto),   # 模板侧最小对比度是否自动
            'min_edge_len_auto': bool(info.min_edge_len_auto),   # 最短边缘段是否自动
            'polarity': info.polarity,
            'origin_x': info.origin_x,                   # 旋转中心 (ROI 坐标)
            'origin_y': info.origin_y,
            'angle_start': ang[0], 'angle_extent': ang[1],
            'scale_min': scl[0] if tp['use_scale'] else 1.0,   # 不搜索缩放时实际只按 1.0 匹配
            'scale_max': scl[1] if tp['use_scale'] else 1.0,
        }
        e['points'] = None
        return e['info']

    def _points(self, class_id):
        """模板第 0 层特征点 (ROI 坐标), (N,2) float 数组; 按类别缓存。"""
        e = self._entry(class_id)
        if e['points'] is None:
            tid = e['template_id']
            n = _lib.smc_get_template_points(self._h, tid, None, 0)
            if n < 0:
                raise RuntimeError(f"读取模板 '{class_id}' 特征点失败: {self._last_error()}")
            buf = (C.c_double * (max(0, n) * 2))()
            if n > 0:
                _lib.smc_get_template_points(self._h, tid, buf, n)
            e['points'] = np.frombuffer(buf, dtype=np.float64, count=n * 2).reshape(n, 2).copy()
        return e['points']

    def _register(self, class_id, image, channels, roi, mask, params):
        """登记模板 (同名替换) 并刷新信息。image 为 (h,w) 或 (h,w,3) 的连续 uint8 图;
        mask 与 image 同尺寸, 0 = 排除, 可为 None。"""
        h, w = image.shape[:2]
        tp = SmcTplParamsT()
        _lib.smc_tpl_params_init(C.byref(tp))
        tp.num_levels = params['num_levels']
        tp.angle_start = params['angle_start']
        tp.angle_extent = params['angle_extent']
        tp.angle_step_deg = params['angle_step']
        tp.use_scale = 1 if params['use_scale'] else 0
        tp.scale_min = params['scale_min'] if params['use_scale'] else 0.0
        tp.scale_max = params['scale_max'] if params['use_scale'] else 0.0
        tp.scale_step = params['scale_step'] if params['use_scale'] else 0.0
        tp.polarity = params['polarity']
        tp.min_contrast = params['min_contrast']
        # tp.search_min_contrast 已废弃 (v3): 保持 0, 不再从训练参数映射
        tp.min_edge_len = params['min_edge_len']
        tp.max_points_l0 = params['max_points']
        tp.precise = 1 if params['precise'] else 0
        tp.robust_check = 1 if params['robust_check'] else 0
        tp.name = class_id.encode('utf-8')[:63]
        tid = C.c_int(-1)
        rc = _lib.smc_add_template_ex(self._h, image.ctypes.data, w, h, w * channels, channels,
                                      mask.ctypes.data if mask is not None else None, w,
                                      (C.c_int * 4)(*roi), C.byref(tp), C.byref(tid))
        if rc != 0:
            raise RuntimeError(f"模板 '{class_id}' 创建失败: {self._last_error()}")
        old = self._classes.pop(class_id, None)      # 同名重训 = 替换 (新模板建成功后才移除旧的)
        if old is not None:
            _lib.smc_remove_template(self._h, old['template_id'])
            self._by_id.pop(old['template_id'], None)
        _x, _y, _w, _h = roi
        self._classes[class_id] = {
            'template_id': tid.value, 'train_params': dict(params),
            'info': None, 'points': None,
            'image': _as_gray_u8(image[_y:_y + _h, _x:_x + _w]),   # 模板 ROI 灰度图 (落盘用)
            'mask': None if mask is None else np.array(mask[_y:_y + _h, _x:_x + _w], copy=True),
        }
        self._by_id[tid.value] = class_id
        return self._refresh(class_id)

    # ---------------- 模板管理 ----------------

    def clear(self):
        """清空所有已加载的模板。"""
        for class_id in list(self._classes):
            self.remove(class_id)

    def remove(self, class_id):
        """移除一个模板类别。"""
        e = self._classes.pop(class_id, None)
        if e is not None:
            _lib.smc_remove_template(self._h, e['template_id'])
            self._by_id.pop(e['template_id'], None)

    def get_loaded_class_ids(self):
        return list(self._classes)

    def get_template_info(self, class_id):
        """模板信息 (内核自动参数报告): 层数 / 步长 / 对比度 / 特征点数 / 建议最小分数 / 鲁棒分 /
        搜索侧实际阈值等。每次调用都从内核重新读取: 匹配会更新搜索侧实际采用的阈值,
        缓存值会滞后 (ADR-0003 推导值回填)。"""
        self._refresh(class_id)
        return dict(self._entry(class_id)['info'])

    def get_train_params(self, class_id):
        """创建该模板时实际使用的训练参数 (已补默认值; 自动项为其自动取值, 如 angle_extent=-1)。"""
        return dict(self._entry(class_id)['train_params'])

    def get_template_image(self, class_id):
        """(模板 ROI 灰度图, 模板掩膜或 None), 均为 ROI 尺寸 uint8; 掩膜 0 = 排除。"""
        e = self._entry(class_id)
        return e['image'].copy(), (None if e['mask'] is None else e['mask'].copy())

    def get_base_template_features(self, class_id):
        """模板第 0 层特征点 (ROI 坐标), [[x, y], ...]。"""
        return self._points(class_id).tolist()

    def save(self, class_id, save_dir):
        """把已登记的模板落盘为 <base>.tpl.json + <base>.tpl.png [+ .tpl.mask.png], 返回清单路径。

        加载 = 按清单里的训练参数 + 模板图确定性重训, 所以落盘内容与当前内存中的模板等价。
        """
        return self._save(class_id, save_dir)

    def train(self, train_image, roi_rect_tuple, class_id, train_params=None, save_dir=None,
              exclusion_zones=None, positive_mask=None, negative_mask=None):
        """用训练图的 ROI 创建模板; save_dir 非空时同时落盘。

        :param roi_rect_tuple: 训练图上的模板区域 (x, y, w, h)
        :param train_params: 训练参数字典, 键见 TRAIN_KEYS, 省略的取默认值 (0 = 自动)
        :param save_dir: 模板保存目录 (支持中文路径)
        :param exclusion_zones: 排除区域列表, 每项 {'type': 'exclude_rect'/'exclude_ellipse',
            'rect': [x, y, w, h]} (坐标相对 ROI)
        :param positive_mask: ROI 尺寸 uint8 掩码或 None, 非 0 处才参与特征提取
        :param negative_mask: ROI 尺寸 uint8 掩码或 None, 非 0 处排除
        :return: {'class_id', 'template_id', 'roi', 'train_params', 'info' (自动参数报告),
                  'features_image' (ROI 原图 + 特征点红点, BGR), 'path' (落盘清单, 未保存则无)}
        """
        params = _resolve_params(train_params, TRAIN_DEFAULTS, "训练参数")
        if params['polarity'] not in POLARITY_NAMES:
            raise ValueError(f"polarity 取值非法: {params['polarity']} (0=相同 1=任意 2=相反)")
        if params['angle_extent'] < -1.0:
            raise ValueError(f"angle_extent 取值非法: {params['angle_extent']} (-1=自动 0=不搜索旋转 >0=范围)")
        if params['use_scale'] and params['scale_min'] > params['scale_max']:
            raise ValueError(f"缩放下限 {params['scale_min']} 大于上限 {params['scale_max']}")
        image, channels = _as_image_u8(train_image)
        ih, iw = image.shape[:2]
        x, y, rw, rh = (int(v) for v in roi_rect_tuple)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(iw, x + rw), min(ih, y + rh)
        roi = (x0, y0, x1 - x0, y1 - y0)
        if roi[2] < 24 or roi[3] < 24:
            raise ValueError(f"模板区域过小: {roi[2]}×{roi[3]} 像素 (内核要求至少 24×24)")

        tpl_mask = _compose_template_mask(roi, exclusion_zones, positive_mask, negative_mask)
        has_mask = not bool(tpl_mask.all())
        full_mask = None
        if has_mask:
            full_mask = np.zeros((ih, iw), np.uint8)
            full_mask[y0:y1, x0:x1] = tpl_mask

        info = self._register(class_id, image, channels, roi, full_mask, params)
        result = {
            'class_id': class_id, 'template_id': self._classes[class_id]['template_id'],
            'roi': roi, 'train_params': dict(params), 'info': info,
            'features_image': self._feature_preview(train_image, roi, class_id),
        }
        if save_dir:
            result['path'] = self.save(class_id, save_dir)
        return result

    def _feature_preview(self, color_image, roi, class_id):
        """ROI 原图 (BGR) + 特征点 (红十字带黑边), 与训练返回的 features_image 同一口径。"""
        x, y, w, h = roi
        src = np.ascontiguousarray(color_image)
        if src.ndim == 2:
            src = np.repeat(src[..., None], 3, axis=2)
        crop = np.array(src[y:y + h, x:x + w, :3], dtype=np.uint8, copy=True)
        pts = self._points(class_id)
        if len(pts):
            xi = np.rint(pts[:, 0]).astype(int)
            yi = np.rint(pts[:, 1]).astype(int)
            for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):      # 中心 + 四邻: 红
                xs, ys = xi + dx, yi + dy
                ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
                crop[ys[ok], xs[ok]] = (30, 30, 230)
            for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):             # 四角: 黑
                xs, ys = xi + dx, yi + dy
                ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
                crop[ys[ok], xs[ok]] = (0, 0, 0)
        return crop

    def _save(self, class_id, save_dir):
        """落盘 <base>.tpl.json (+ .tpl.png [+ .tpl.mask.png]), 返回清单路径。"""
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("保存模板需要 opencv-python (编码 PNG)") from exc
        base = safe_file_name(class_id)
        os.makedirs(save_dir, exist_ok=True)
        stem = os.path.join(save_dir, base)
        e = self._classes[class_id]
        crop, tpl_mask = e['image'], e['mask']

        def write_png(path, arr):
            ok, buf = cv2.imencode(".png", np.ascontiguousarray(arr))
            if not ok:
                raise RuntimeError(f"PNG 编码失败: {path}")
            with open(path, "wb") as f:             # 用 Python 文件接口写, 中文路径可靠
                f.write(buf.tobytes())

        write_png(stem + ".tpl.png", crop)
        info = e['info']
        manifest = {
            "format": TEMPLATE_FORMAT, "api_version": SMC_API_VERSION, "class_id": class_id,
            "image": base + ".tpl.png", "mask": None,
            "roi": list(info['roi']),               # 模板 ROI {x,y,w,h}
            "train_params": e['train_params'],
            "auto": {k: info[k] for k in ('levels', 'angle_step0', 'angle_step_top', 'scale_step0',
                                          'min_contrast', 'min_edge_len', 'points_l0',
                                          'suggest_min_score', 'robust_score',
                                          'search_min_contrast')},
            # ↑ auto 段仅作人工参考快照 (含搜索侧阈值); 加载按 train_params 确定性重训, 不回读
        }
        if tpl_mask is not None:
            write_png(stem + ".tpl.mask.png", tpl_mask)
            manifest["mask"] = base + ".tpl.mask.png"
        path = stem + self.TPL_SUFFIX
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        return path

    def load(self, path, class_id=None, override_params=None):
        """加载模板并返回 class_id。加载 = 按记录参数 + 模板图确定性重训 (与训练时逐位一致)。

        :param path: 本门面落盘的 <base>.tpl.json; 或旧版门面 (sbm_*) 训练出的
            <base>.yaml / <base>.info.json (参数按兼容层同一规则换算后导入)
        :param class_id: 覆盖清单里记录的类别名 (可空)
        :param override_params: 覆盖部分训练参数的字典 (可空)
        """
        path = os.fspath(path)
        low = path.lower()
        if not low.endswith(self.TPL_SUFFIX):
            return self._load_legacy(path, class_id, override_params)
        with open(path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("format") != TEMPLATE_FORMAT:
            raise ValueError(f"不是本门面的模板清单: {path}")
        if manifest.get("api_version") != SMC_API_VERSION:
            raise ValueError(f"模板清单的 C ABI 版本 {manifest.get('api_version')} 与当前 "
                             f"v{SMC_API_VERSION} 不一致, 请重新训练: {path}")
        directory = os.path.dirname(os.path.abspath(path))
        crop = _imread_gray(os.path.join(directory, manifest["image"]))
        mask = (_imread_gray(os.path.join(directory, manifest["mask"]))
                if manifest.get("mask") else None)
        if mask is not None and mask.shape != crop.shape:
            raise ValueError(f"模板掩膜尺寸与模板图不一致: {path}")
        cid = class_id or manifest["class_id"]
        params = dict(manifest["train_params"])
        params.update(override_params or {})
        params = _resolve_params(params, TRAIN_DEFAULTS, "训练参数")
        self._register(cid, np.ascontiguousarray(crop), 1, (0, 0, crop.shape[1], crop.shape[0]),
                       mask, params)
        return cid

    def _load_legacy(self, path, class_id=None, override_params=None):
        """导入旧版门面 (sbm_* 兼容层) 训练出的模板: <base>.yaml + <base>.info.json + <base>.jpg。

        参数换算与兼容层 mapTrainParams 同一规则: 金字塔层数与角度/缩放步长交内核自动推导
        (上游的 T 容差与离散变体间隔没有对应关系), 阈值 ÷4 换到本库的 Sobel 尺度。
        """
        directory, name = os.path.split(path)
        stem = name[:-len(".info.json")] if name.lower().endswith(".info.json") else os.path.splitext(name)[0]
        info_path = os.path.join(directory, stem + ".info.json")
        if not os.path.exists(info_path):
            raise FileNotFoundError(f"找不到模板信息文件 (旧版模板需 yaml 与 info.json 齐备): {info_path}")
        with open(info_path, "r", encoding="utf-8") as f:
            info = json.load(f)
        tp = info.get("training_params") or {}
        ang = [float(v) for v in info.get("sm_angle_range", (0.0, 0.0))]
        scl = sorted(float(v) for v in info.get("sm_scale_range", (1.0, 1.0)))
        crop = _imread_gray(os.path.join(directory, stem + ".jpg"))
        mask_path = os.path.join(directory, stem + ".mask.png")
        # 旧参数的 weak_thresh 是搜索侧阈值, 自 v3 起归匹配参数 (search_min_contrast),
        # 不再随模板导入 —— 搜索阈值按当前搜索图自动推导或匹配时手动指定 (ADR-0003)
        params = {
            'angle_start': ang[0], 'angle_extent': ang[1],
            'use_scale': (scl[1] - scl[0]) > 1e-9, 'scale_min': scl[0], 'scale_max': scl[1],
            'min_contrast': float(tp.get('strong_thresh') or 0) / 4.0,
            'max_points': int(tp.get('feature_num') or 0),
        }
        params.update(override_params or {})
        params = _resolve_params(params, TRAIN_DEFAULTS, "训练参数")
        cid = class_id or info.get("class_id") or stem
        self._register(cid, np.ascontiguousarray(crop), 1, (0, 0, crop.shape[1], crop.shape[0]),
                       _imread_gray(mask_path) if os.path.exists(mask_path) else None, params)
        return cid

    # ---------------- 匹配 ----------------

    def match(self, image, class_ids_to_match=None, masks=None, shield_mask=None, **match_params):
        """在搜索图中查找目标, 返回按得分降序的 dict 列表。

        :param class_ids_to_match: 参与的类别列表; None / 空 = 全部已加载类别 (未加载的忽略)
        :param masks: 搜索区域掩码, 与搜索图同尺寸, 非 0 = 可搜索; None = 整图。
            只保留 ROI 中心 (x, y 取整到像素) 落在非 0 像素上的结果; 不屏蔽梯度,
            目标本体可以跨出区域
        :param shield_mask: 屏蔽区域掩码, 与搜索图同尺寸, 0 = 屏蔽; None = 不屏蔽。
            屏蔽区的梯度不参与评分, 位姿覆盖屏蔽区越多得分越低 (内核 / VM "屏蔽区域" 语义)
        :param match_params: 匹配参数, 键见 MATCH_KEYS, 省略的取默认值 (0 = 自动)
        masks 与 shield_mask 不能同时给 (C 接口的搜索侧掩膜只有一个入口)。
        :return: 每项 {'class_id', 'template_id' (内核模板 id, 同一句柄内唯一, 重新加载后会变,
                 外部请用 class_id 关联), 'score' [0,1], 'x', 'y' (ROI 中心),
                 'ox', 'oy' (旋转中心), 'angle' (度, 顺时针为正), 'scale',
                 'polarity' (+1 同模板极性 / -1 反极性 / 0 无法判断), 'polarity_agreement',
                 'ncc', 'icp_applied', 'icp_fitness', 'icp_rmse',
                 'box_points' (模板 ROI 四角在场景中的坐标), 'matched_features' (特征点场景坐标)}
        """
        p = _resolve_params(match_params, MATCH_DEFAULTS, "匹配参数")
        image, channels = _as_image_u8(image)
        h, w = image.shape[:2]
        if class_ids_to_match:
            ids = [self._classes[c]['template_id'] for c in class_ids_to_match if c in self._classes]
        else:
            ids = [e['template_id'] for e in self._classes.values()]
        if not ids:
            return []

        if masks is not None and shield_mask is not None:
            raise ValueError("masks (搜索区域) 与 shield_mask (屏蔽区域) 不能同时指定")
        dysm, as_region = None, 0
        if masks is not None or shield_mask is not None:
            src = masks if masks is not None else shield_mask
            mk = np.ascontiguousarray(src)
            if mk.ndim == 3:
                mk = mk[..., 0]
            if mk.shape[:2] != (h, w):
                raise ValueError(f"搜索侧掩膜尺寸 {mk.shape[1]}×{mk.shape[0]} 与搜索图 {w}×{h} 不一致")
            dysm = np.where(mk != 0, 255, 0).astype(np.uint8)
            as_region = 1 if masks is not None else 0

        mp = SmcMatchParamsT()
        _lib.smc_match_params_init(C.byref(mp))
        mp.min_score = min(max(p['min_score'], 0.0), 1.0)
        mp.max_matches = p['max_matches']
        mp.max_overlap = p['max_overlap']
        mp.use_icp = 1 if p['use_icp'] else 0
        mp.icp_max_iter = p['icp_max_iter']
        mp.icp_max_corr_dist = p['icp_max_corr_dist']
        mp.icp_min_fitness = p['icp_min_fitness']
        mp.verify_ncc = 1 if p['verify_ncc'] else 0
        mp.dysm_as_region = as_region
        mp.search_min_contrast = p['search_min_contrast']   # 0 = 自动按搜索图推导 (v3)

        id_arr = (C.c_int * len(ids))(*ids)
        cap = max(16, p['max_matches'])
        while True:
            out = (SmcMatchT * cap)()
            n = C.c_int(0)
            rc = _lib.smc_match_ex(self._h, image.ctypes.data, w, h, w * channels, channels,
                                   dysm.ctypes.data if dysm is not None else None, w,
                                   id_arr, len(ids), C.byref(mp), out, cap, C.byref(n))
            if rc >= 0:
                break
            if rc != SM_ERR_OVERFLOW or n.value <= cap:
                raise RuntimeError(f"匹配失败: {self._last_error()}")
            cap = n.value                             # 结果数超过容量: 按实际数量重取
        return [self._to_result(m) for m in out[:min(n.value, cap)]]

    def _to_result(self, m):
        class_id = self._by_id.get(m.template_id)
        info = self._classes[class_id]['info']
        a = np.deg2rad(m.angle_deg)
        ca, sa = float(np.cos(a)), float(np.sin(a))

        def project(pts):                             # ROI 坐标 -> 场景坐标
            dx = pts[:, 0] - info['origin_x']
            dy = pts[:, 1] - info['origin_y']
            return np.column_stack((m.ox + m.scale * (ca * dx - sa * dy),
                                    m.oy + m.scale * (sa * dx + ca * dy)))

        _rx, _ry, rw, rh = info['roi']
        corners = project(np.array([[0.0, 0.0], [rw, 0.0], [rw, rh], [0.0, rh]]))
        feats = project(self._points(class_id))
        return {
            'class_id': class_id,
            'template_id': m.template_id,
            'score': m.score,
            'x': m.x, 'y': m.y,
            'ox': m.ox, 'oy': m.oy,
            'angle': m.angle_deg,
            'scale': m.scale,
            'polarity': m.polarity,
            'polarity_agreement': m.polarity_agreement,
            'ncc': m.ncc,
            'icp_applied': bool(m.icp_applied),
            'icp_fitness': m.icp_fitness,
            'icp_rmse': m.icp_rmse,
            'box_points': corners.tolist(),
            'matched_features': feats.tolist(),
        }


def _imread_gray(path):
    """读 8 位灰度图 (中文路径可靠); cv2.imdecode 按内容识别格式。"""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("读写模板文件需要 opencv-python (解码 PNG)") from exc
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到模板文件: {path}")
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"无法解码图像: {path}")
    return img
