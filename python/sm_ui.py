# -*- coding: utf-8 -*-
#多类别模板匹配应用程序


import csv
import hashlib
import json
import logging
import os
import random
import sys
import time
import traceback
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRect, QSize, Qt, QTimer
from PySide6.QtGui import (QAction, QActionGroup, QBrush, QColor, QFont, QIcon,
                           QImage, QPainter, QPen, QPixmap)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox,
                               QDoubleSpinBox, QDialog, QDialogButtonBox,
                               QFileDialog, QFormLayout, QFrame,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QListWidget, QMainWindow, QMenu,
                               QPushButton, QScrollArea, QSizePolicy, QSpinBox,
                               QSplitter, QStatusBar, QStyle, QTabWidget,
                               QTableWidget, QTableWidgetItem, QToolBar,
                               QToolButton, QVBoxLayout, QWidget)

try:
    from sm_matcher import Matcher, repair_mojibake, safe_file_name
except ImportError:
    print("错误: 找不到 'sm_matcher.py' 文件。请确保它与 sm_ui.py 在同一目录下。")
    sys.exit(1)


def excepthook(exc_type, exc_value, exc_tb):
    print(f"未捕获的主线程异常: {exc_type.__name__}: {exc_value}")
    traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.exit(1)

sys.excepthook = excepthook

# 匹配极性校验（口径与 C# 工具 PolarityCheck 一致）：内核把梯度按 180° 折叠，
# 天生极性无关；这里在命中后把模板梯度搬到场景逐点比方向，钝角占多数就剔除。
# (与旧版一致, 逻辑未动)
POLARITY_MIN_AGREEMENT = 0.5
POLARITY_MIN_GRADIENT = 30.0
POLARITY_MIN_VOTES = 8
POLARITY_BBOX_MARGIN = 4

# 绘图模式注册表: mode -> (显示名, 主题色, 操作提示)。
# 画布上方模式条与左侧面板的区域按钮全部由此驱动。
MODES = {
    'none':             ('平移视图',   '#5B6B7C', '左键拖动平移, 滚轮缩放'),
    'roi':              ('主ROI',     '#2FA36B', '在训练图上拖动框选特征提取区域'),
    'exclude_rect':     ('排除矩形',   '#D64545', '在主ROI内拖动, 训练时忽略该矩形区域'),
    'exclude_ellipse':  ('排除椭圆',   '#D64545', '在主ROI内拖动, 训练时忽略该椭圆区域'),
    'brush_positive':   ('涂抹识别区', '#2FA36B', '左键涂抹, 右键擦除; 绿色区域才参与特征提取'),
    'brush_negative':   ('涂抹排除区', '#D64545', '左键涂抹, 右键擦除; 红色区域排除特征点'),
    'match_roi':        ('匹配ROI',   '#E8853A', '在测试图上拖动, 匹配时只在该区域内搜索'),
}

# 一次性绘图模式 (画完自动回到平移); 涂抹模式是持续模式, 笔画结束不退出
ONE_SHOT_MODES = ('roi', 'exclude_rect', 'exclude_ellipse', 'match_roi')
BRUSH_MODES = ('brush_positive', 'brush_negative')

IMAGE_FILE_FILTER = "Image Files (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
DROP_IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

APP_STYLE = """
* { font-family: "Microsoft YaHei UI","Microsoft YaHei","PingFang SC","Noto Sans SC","Segoe UI",sans-serif; }
QMainWindow, QDialog { background: #EEF1F5; }
QWidget { color: #22303F; font-size: 12px; }
QToolTip { background: #FFF8E6; color: #5A4A00; border: 1px solid #E0C97A; padding: 4px 8px; }

/* ---------- 主工具栏 ---------- */
QToolBar { background: #FFFFFF; border: none; border-bottom: 1px solid #D5DBE3; padding: 5px 10px; spacing: 4px; }
QToolBar QToolButton { background: transparent; border: 1px solid transparent; border-radius: 4px; padding: 4px 10px; }
QToolBar QToolButton:hover { background: #F0F6FF; border-color: #B9D2F0; }
QToolBar QToolButton:pressed { background: #E2EEFC; }
QToolBar::separator { background: #DCE2EA; width: 1px; margin: 4px 6px; }

/* ---------- 按钮 ---------- */
QPushButton { background: #FFFFFF; border: 1px solid #C9D2DC; border-radius: 4px; padding: 4px 12px; min-height: 20px; }
QPushButton:hover { background: #F0F6FF; border-color: #1F6FD0; color: #154F9E; }
QPushButton:pressed { background: #E2EEFC; }
QPushButton:focus { border-color: #1F6FD0; }
QPushButton:disabled { color: #9AA7B4; background: #F4F6F8; border-color: #DDE3EA; }
QPushButton:checked { background: #E3EEFB; border-color: #1F6FD0; color: #154F9E; font-weight: 600; }
QPushButton[primary="true"] { background: #1F6FD0; border-color: #1763BC; color: #FFFFFF; font-weight: 600; padding: 5px 18px; }
QPushButton[primary="true"]:hover { background: #1A5FB4; }
QPushButton[primary="true"]:pressed { background: #174F99; }

/* ---------- 画布模式条 ---------- */
QWidget#modeBar { background: #FFFFFF; border: 1px solid #DCE2EA; border-radius: 6px; }
QWidget#modeBar QToolButton { background: transparent; border: 1px solid transparent; border-radius: 4px; padding: 3px 9px; }
QWidget#modeBar QToolButton:hover { background: #F0F6FF; border-color: #B9D2F0; }
QWidget#modeBar QToolButton:checked { background: #E3EEFB; border-color: #1F6FD0; color: #154F9E; font-weight: 600; }
QToolButton[modeBtn="true"] { background: #FFFFFF; border: 1px solid #C9D2DC; border-radius: 4px; padding: 4px 12px; min-height: 20px; }
QToolButton[modeBtn="true"]:hover { background: #F0F6FF; border-color: #1F6FD0; color: #154F9E; }
QToolButton[modeBtn="true"]:checked { background: #E3EEFB; border-color: #1F6FD0; color: #154F9E; font-weight: 600; }

/* ---------- 左侧 Tab 与分组卡片 ---------- */
QTabWidget::pane { border: 1px solid #DCE2EA; border-radius: 6px; background: #FFFFFF; top: -1px; }
QTabBar { font-size: 13px; }
QTabBar::tab { background: transparent; color: #5B6B7C; padding: 7px 20px; margin-right: 4px; border: 1px solid transparent; border-bottom: none; border-radius: 5px 5px 0 0; }
QTabBar::tab:hover { color: #1F6FD0; }
QTabBar::tab:selected { background: #FFFFFF; color: #1F6FD0; border-color: #DCE2EA; font-weight: 700; }
QGroupBox { background: #FFFFFF; border: 1px solid #DCE2EA; border-radius: 6px; margin-top: 12px; padding: 6px 4px 4px 4px; font-weight: 700; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 10px; top: 1px; padding: 0 4px; color: #1F6FD0; }

/* ---------- 输入控件 ---------- */
QLineEdit, QSpinBox, QDoubleSpinBox { background: #FFFFFF; border: 1px solid #C9D2DC; border-radius: 4px; padding: 2px 6px; min-height: 20px; selection-background-color: #B9D2F0; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #1F6FD0; background: #F7FAFF; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled { background: #F4F6F8; color: #9AA7B4; }

/* ---------- 列表 / 表格 ---------- */
QListWidget { background: #FFFFFF; border: 1px solid #C9D2DC; border-radius: 4px; padding: 2px; }
QListWidget::item { padding: 3px 6px; border-radius: 3px; }
QListWidget::item:hover { background: #F0F6FF; }
QListWidget::item:selected { background: #D6E7FA; color: #123A66; }
QTableWidget { background: #FFFFFF; border: 1px solid #C9D2DC; border-radius: 4px; gridline-color: #E7ECF2; alternate-background-color: #F8FAFC; }
QTableWidget::item:selected { background: #D6E7FA; color: #123A66; }
QHeaderView::section { background: #F1F4F8; color: #44566B; border: none; border-right: 1px solid #E0E6ED; border-bottom: 1px solid #D5DBE3; padding: 4px 6px; font-weight: 600; }

/* ---------- 画布 / 滚动条 / 分隔条 ---------- */
QScrollArea#canvasArea { border: 1px solid #C9D2DC; border-radius: 6px; background: #14171B; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: #C4CEDA; border-radius: 5px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #A9B6C4; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:horizontal { background: #C4CEDA; border-radius: 5px; min-width: 30px; }
QScrollBar::handle:horizontal:hover { background: #A9B6C4; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QSplitter::handle { background: #DCE2EA; }
QSplitter::handle:horizontal { width: 3px; }
QSplitter::handle:vertical { height: 3px; }
QSplitter::handle:hover { background: #B9C6D6; }

/* ---------- 状态栏 / 文字徽标 ---------- */
QStatusBar { background: #FFFFFF; border-top: 1px solid #D5DBE3; }
QStatusBar QLabel { padding: 0 4px; }
QLabel#statusPill { color: #FFFFFF; padding: 2px 12px; border-radius: 9px; font-weight: 700; }
QLabel#statusMsg { color: #22303F; }
QLabel#timeLabel { color: #44566B; font-weight: 600; }
QLabel#posLabel { color: #44566B; font-family: "Consolas","JetBrains Mono","Courier New",monospace; }
QLabel#zoomLabel { color: #44566B; font-weight: 700; padding: 0 6px; }
QLabel#imgInfo { color: #6B7A8C; }
QLabel#modeChip { color: #FFFFFF; padding: 2px 10px; border-radius: 4px; font-weight: 700; }
QLabel#hintText { color: #7A8794; }
QCheckBox { spacing: 6px; }

/* ---------- 右键菜单 ---------- */
QMenu { background: #FFFFFF; border: 1px solid #C9D2DC; border-radius: 6px; padding: 4px; }
QMenu::item { padding: 5px 24px 5px 16px; border-radius: 4px; }
QMenu::item:selected { background: #E3EEFB; color: #154F9E; }
QMenu::separator { height: 1px; background: #E4E9EF; margin: 4px 8px; }
"""


def template_fingerprint(params, roi, image, positive_mask, negative_mask, exclusion_zones):
    """训练指纹：参数 + ROI + 训练图尺寸 + 掩码 + 排除区，任一变化都需要重训。"""
    def mask_digest(mask):
        return hashlib.md5(np.ascontiguousarray(mask).tobytes()).hexdigest() if mask is not None else "-"
    parts = [
        json.dumps(params or {}, sort_keys=True, default=str),
        str(tuple(roi) if roi else None),
        ("%dx%dx%d" % image.shape[:3]) if (image is not None and image.ndim >= 3)
        else ("none" if image is None else "%dx%d" % image.shape[:2]),
        mask_digest(positive_mask), mask_digest(negative_mask),
        json.dumps(exclusion_zones or [], sort_keys=True, default=str),
    ]
    return "|".join(parts)


def build_gradient_field(image):
    """灰度/BGR -> (gx, gy)，5x5 高斯 + Sobel 3x3，边界复制。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blur = cv2.GaussianBlur(gray, (5, 5), 0, borderType=cv2.BORDER_REPLICATE)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3, scale=1, delta=0, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3, scale=1, delta=0, borderType=cv2.BORDER_REPLICATE)
    return gx, gy


def sample_gradient(gx, gy, x, y):
    """双线性采样；落在图外 2px 以内夹到边界，再远返回 None。"""
    h, w = gx.shape[:2]
    if x < -2.0 or y < -2.0 or x > w + 1.0 or y > h + 1.0:
        return None
    cx = min(max(0.0, float(x)), w - 1.0)
    cy = min(max(0.0, float(y)), h - 1.0)
    x0, y0 = int(np.floor(cx)), int(np.floor(cy))
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    fx, fy = cx - x0, cy - y0
    def interp(m):
        return ((m[y0, x0] * (1 - fx) + m[y0, x1] * fx) * (1 - fy)
                + (m[y1, x0] * (1 - fx) + m[y1, x1] * fx) * fy)
    return float(interp(gx)), float(interp(gy))


def make_mode_icon(mode: str, size: int = 18) -> QIcon:
    """为绘图模式绘制 18x18 小图标 (纯 QPainter, 无外部图片依赖)。"""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    c = size / 2.0
    color = QColor(MODES[mode][1])
    if mode == 'none':
        # 四向平移箭头
        pen = QPen(QColor('#5B6B7C'), 1.5)
        p.setPen(pen)
        p.drawLine(QPointF(c, 3.0), QPointF(c, size - 3.0))
        p.drawLine(QPointF(3.0, c), QPointF(size - 3.0, c))
        for (x1, y1, x2, y2) in ((c, 3.0, c - 2.6, 6.2), (c, 3.0, c + 2.6, 6.2),
                                 (c, size - 3.0, c - 2.6, size - 6.2), (c, size - 3.0, c + 2.6, size - 6.2),
                                 (3.0, c, 6.2, c - 2.6), (3.0, c, 6.2, c + 2.6),
                                 (size - 3.0, c, size - 6.2, c - 2.6), (size - 3.0, c, size - 6.2, c + 2.6)):
            p.drawLine(QPointF(x1, y1), QPointF(x2, y2))
    elif mode == 'roi':
        p.setPen(QPen(color, 2))
        p.drawRect(QRect(3, 4, size - 6, size - 8))
        p.setBrush(QBrush(color))
        for pt in ((3, 4), (size - 4, 4), (3, size - 5), (size - 4, size - 5)):
            p.drawRect(QRect(pt[0] - 1, pt[1] - 1, 2, 2))
    elif mode == 'exclude_rect':
        pen = QPen(color, 2, Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.drawRect(QRect(3, 4, size - 6, size - 8))
    elif mode == 'exclude_ellipse':
        pen = QPen(color, 2, Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.drawEllipse(QRect(3, 4, size - 6, size - 8))
    elif mode in ('brush_positive', 'brush_negative'):
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 70)))
        p.drawEllipse(QPointF(c, c), 7.0, 7.0)
        p.setBrush(QBrush(color))
        p.drawEllipse(QPointF(c, c), 4.0, 4.0)
    elif mode == 'match_roi':
        p.setPen(QPen(color, 2))
        p.drawLine(3, 3, 8, 3); p.drawLine(3, 3, 3, 8)
        p.drawLine(size - 4, 3, size - 9, 3); p.drawLine(size - 4, 3, size - 4, 8)
        p.drawLine(3, size - 4, 8, size - 4); p.drawLine(3, size - 4, 3, size - 9)
        p.drawLine(size - 4, size - 4, size - 9, size - 4); p.drawLine(size - 4, size - 4, size - 4, size - 9)
        p.setPen(QPen(color, 1, Qt.PenStyle.DotLine))
        p.drawRect(QRect(5, 5, size - 10, size - 10))
    p.end()
    return QIcon(pm)


class ImageScrollArea(QScrollArea):
    """图像画布容器: 支持把图片文件直接拖放进来打开 (画布空白处也可拖放)。

    拖放落地后交给主窗口 open_dropped_image(), 由当前 Tab 决定作为训练图还是测试图。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = None
        self.setAcceptDrops(True)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # 空状态时让画布铺满视口, 空提示文字居中显示
        lbl = self.widget()
        if lbl is not None and getattr(lbl, 'original_pixmap', None) is None:
            lbl.update_pixmap_display()

    @staticmethod
    def _image_files(md) -> List[str]:
        if not md.hasUrls():
            return []
        return [u.toLocalFile() for u in md.urls()
                if u.isLocalFile() and u.toLocalFile().lower().endswith(DROP_IMAGE_EXTS)]

    def dragEnterEvent(self, event):
        if self._image_files(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if self._image_files(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        files = self._image_files(event.mimeData())
        if files and self.main_window is not None:
            self.main_window.open_dropped_image(files[0])
            event.acceptProposedAction()


class ZoomableROIImageLabel(QLabel):
    """可缩放 / 平移 / 绘制 ROI 的图像画布 (交互逻辑与旧版一致, 模式由主窗口统一管理)。

    本控件只负责:
      - 坐标映射 (标签坐标 <-> 图像坐标);
      - 滚轮缩放 (以鼠标为锚点) / 左键拖动平移 / 适配窗口与缩放控制;
      - 一次性绘图 (主ROI / 匹配ROI / 排除区) 与笔刷涂抹事件上报给主窗口。
    模式切换统一走主窗口 set_drawing_mode(), 保证模式条 / 面板按钮 / 状态提示同步。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_window = parent
        self.scroll_area = None  # 主窗口注入, 供缩放/平移取视口与滚动条
        self.setMouseTracking(True)
        self.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet("background-color: #14171B; color: #98A5B3;")

        self.drawing_mode = 'none'  # 'none' + MODES 各键
        self.is_drawing = False
        self.draw_start_point = QPoint()
        self.draw_end_point = QPoint()

        self.zoom_factor = 1.0
        self.original_pixmap = None
        self.panning = False
        self.last_mouse_pos = QPoint()
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        # 笔刷涂抹状态 (brush_positive / brush_negative 模式)
        self.brushing = False        # 笔画进行中
        self.brush_erase = False     # 当前笔画是否为擦除 (右键)
        self.last_brush_pt = None    # 上一个图像坐标点 (轨迹插值)

    # ---------------- 缩放与平移 ----------------

    def setPixmap(self, pixmap):
        self.original_pixmap = pixmap
        self.update_pixmap_display()

    def update_pixmap_display(self):
        mw = getattr(self, 'main_window', None)
        if self.original_pixmap is None:
            # 无图: 铺满视口并绘制空状态提示 (见 paintEvent)
            super().setPixmap(QPixmap())
            if self.scroll_area is not None:
                vp = self.scroll_area.viewport().size()
                self.setFixedSize(max(240, vp.width()), max(180, vp.height()))
            else:
                self.setFixedSize(0, 0)
            self.update()
            if mw is not None and hasattr(mw, 'on_zoom_changed'):
                mw.on_zoom_changed()
            return
        scaled_pixmap = self.original_pixmap.scaled(
            int(self.original_pixmap.width() * self.zoom_factor),
            int(self.original_pixmap.height() * self.zoom_factor),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        super().setPixmap(scaled_pixmap)
        self.setFixedSize(scaled_pixmap.size())
        if mw is not None and hasattr(mw, 'on_zoom_changed'):
            mw.on_zoom_changed()

    def apply_zoom(self, factor: float, anchor: Optional[QPoint] = None):
        """按倍率缩放, 以 anchor (图像坐标) 或视口中心为不动点。"""
        if self.original_pixmap is None:
            return
        old = self.zoom_factor
        self.zoom_factor = max(0.05, min(self.zoom_factor * factor, 10.0))
        if self.zoom_factor == old:
            return
        self.update_pixmap_display()
        self._adjust_scroll_after_zoom(anchor)

    def set_zoom(self, factor: float):
        """直接设置缩放倍率 (以视口中心为不动点)。"""
        if self.original_pixmap is None:
            return
        self.zoom_factor = max(0.05, min(float(factor), 10.0))
        self.update_pixmap_display()
        self._adjust_scroll_after_zoom(None)

    def fit_to_window(self):
        """适配窗口: 整张图刚好放进画布视口 (留少量边距)。"""
        if self.original_pixmap is None or self.scroll_area is None:
            return
        vp = self.scroll_area.viewport().size()
        iw, ih = self.original_pixmap.width(), self.original_pixmap.height()
        if iw <= 0 or ih <= 0 or vp.width() <= 24 or vp.height() <= 24:
            return
        factor = min((vp.width() - 16) / iw, (vp.height() - 16) / ih)
        self.zoom_factor = max(0.05, min(factor, 10.0))
        self.update_pixmap_display()
        self.scroll_area.horizontalScrollBar().setValue(0)
        self.scroll_area.verticalScrollBar().setValue(0)

    def _adjust_scroll_after_zoom(self, anchor: Optional[QPoint]):
        """缩放后调整滚动条, 让不动点 (anchor 图像坐标 / 视口中心) 保持在原位。"""
        if self.original_pixmap is None or self.scroll_area is None:
            return
        view = self.scroll_area.viewport()
        center = QPoint(view.width() // 2, view.height() // 2)
        if anchor is None:
            anchor = self.map_label_point_to_image(center)
        if anchor is None:
            return
        new_label = self.map_image_point_to_label(anchor)
        if new_label is None:
            return
        h_bar = self.scroll_area.horizontalScrollBar()
        v_bar = self.scroll_area.verticalScrollBar()
        h_bar.setValue(int(h_bar.value() + new_label.x() - center.x()))
        v_bar.setValue(int(v_bar.value() + new_label.y() - center.y()))

    # ---------------- 模式与坐标映射 ----------------

    def set_drawing_mode(self, mode: str):
        """仅切换本控件的光标与模式字段; 完整的模式切换入口在主窗口。"""
        self.drawing_mode = mode
        if mode != 'none':
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    def map_label_point_to_image(self, label_point):
        if self.original_pixmap is None or self.pixmap().isNull() or self.pixmap().width() == 0: return None
        scaled_pixmap_width = self.pixmap().width()
        scaled_pixmap_height = self.pixmap().height()
        img_x = int(label_point.x() * (self.original_pixmap.width() / scaled_pixmap_width))
        img_y = int(label_point.y() * (self.original_pixmap.height() / scaled_pixmap_height))
        return QPoint(img_x, img_y)

    def map_image_point_to_label(self, image_point):
        if self.original_pixmap is None or self.pixmap().isNull() or self.original_pixmap.width() == 0: return None
        scaled_pixmap_width = self.pixmap().width()
        scaled_pixmap_height = self.pixmap().height()
        label_x = int(image_point.x() * (scaled_pixmap_width / self.original_pixmap.width()))
        label_y = int(image_point.y() * (scaled_pixmap_height / self.original_pixmap.height()))
        return QPoint(label_x, label_y)

    # ---------------- 事件 ----------------

    def keyPressEvent(self, event):
        # Esc 退出当前绘图模式 (任意模式, 统一走主窗口)
        if event.key() == Qt.Key.Key_Escape and self.drawing_mode != 'none':
            if self.main_window is not None:
                self.main_window.set_drawing_mode('none')
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        if self.original_pixmap is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        # 以鼠标所在图像点为不动点缩放 (与旧版一致的手感)
        self.apply_zoom(1.1 if delta > 0 else 1 / 1.1,
                        anchor=self.map_label_point_to_image(event.position().toPoint()))

    def mousePressEvent(self, event):
        if self.drawing_mode in BRUSH_MODES:
            img_pt = self.map_label_point_to_image(event.position().toPoint())
            if img_pt is not None:
                self.brushing = True
                self.brush_erase = (event.button() == Qt.MouseButton.RightButton)
                self.last_brush_pt = img_pt
                self.main_window.paint_brush_stroke(img_pt, img_pt, self.brush_erase)
                self.update()
            return
        if self.drawing_mode != 'none' and event.button() == Qt.MouseButton.LeftButton:
            self.is_drawing = True
            self.draw_start_point = event.position().toPoint()
            self.draw_end_point = event.position().toPoint()
            self.update()
        elif event.button() == Qt.MouseButton.LeftButton:
            self.panning = True
            self.last_mouse_pos = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        image_pos = self.map_label_point_to_image(event.position().toPoint())
        if image_pos is not None: self.main_window.update_status_bar_pos(image_pos.x(), image_pos.y())

        if self.brushing and event.buttons() & (Qt.MouseButton.LeftButton | Qt.MouseButton.RightButton):
            # 笔刷涂抹: 沿轨迹插值, 保证快速拖动不断线
            img_pt = self.map_label_point_to_image(event.position().toPoint())
            if img_pt is not None:
                self.main_window.paint_brush_stroke(self.last_brush_pt or img_pt, img_pt, self.brush_erase)
                self.last_brush_pt = img_pt
                self.update()
            return
        if self.is_drawing and event.buttons() & Qt.MouseButton.LeftButton:
            self.draw_end_point = event.position().toPoint()
            self.update()
        elif self.panning and event.buttons() & Qt.MouseButton.LeftButton:
            delta = event.position().toPoint() - self.last_mouse_pos
            self.last_mouse_pos = event.position().toPoint()
            if self.scroll_area is not None:
                h_bar, v_bar = self.scroll_area.horizontalScrollBar(), self.scroll_area.verticalScrollBar()
                h_bar.setValue(h_bar.value() - delta.x())
                v_bar.setValue(v_bar.value() - delta.y())

    def mouseReleaseEvent(self, event):
        if self.drawing_mode in BRUSH_MODES:
            # 涂抹是持续模式: 一次笔画结束不退出, 直到 Esc / 再点按钮
            self.brushing = False
            self.last_brush_pt = None
            return
        if self.is_drawing and event.button() == Qt.MouseButton.LeftButton:
            start_img_pt = self.map_label_point_to_image(self.draw_start_point)
            end_img_pt = self.map_label_point_to_image(self.draw_end_point)

            if start_img_pt is not None and end_img_pt is not None:
                rect_in_image_coords = QRect(start_img_pt, end_img_pt).normalized()

                if self.drawing_mode == 'roi':
                    self.main_window.set_main_roi(rect_in_image_coords)
                elif self.drawing_mode == 'match_roi':
                    self.main_window.set_match_roi(rect_in_image_coords)
                elif self.drawing_mode in ('exclude_rect', 'exclude_ellipse'):
                    if self.main_window.roi_rect:
                        main_roi_tl = self.main_window.roi_rect.topLeft()
                        relative_rect = rect_in_image_coords.translated(-main_roi_tl)
                        self.main_window.add_exclusion_zone(self.drawing_mode, relative_rect.getRect())
                    else:
                        self.main_window.update_status("请先设置主ROI区域", "fail")

            self.is_drawing = False
            # 一次性绘图完成: 统一回到平移模式 (同步模式条与面板按钮)
            self.main_window.set_drawing_mode('none')
            self.update()

        elif self.panning and event.button() == Qt.MouseButton.LeftButton:
            self.panning = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    def leaveEvent(self, event): self.main_window.update_status_bar_pos(None, None)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)

        # 0. 空状态提示 (未加载任何图像时)
        if self.original_pixmap is None or self.original_pixmap.isNull():
            painter.setPen(QColor('#8FA1B3'))
            font = QFont()
            font.setPointSize(11)
            painter.setFont(font)
            painter.drawText(self.rect(),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                             '将图像文件直接拖到此处打开\n(训练 Tab = 训练图, 匹配 Tab = 测试图)\n'
                             '或点击左上角「打开训练图 / 打开测试图」')
            painter.end()
            return

        # 1. 绘制主ROI (绿色)
        if self.main_window.roi_rect and not self.main_window.roi_rect.isNull():
            pen = QPen(QColor('#2FA36B'), 2, Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            start_point_scaled = self.map_image_point_to_label(self.main_window.roi_rect.topLeft())
            end_point_scaled = self.map_image_point_to_label(self.main_window.roi_rect.bottomRight())
            if start_point_scaled is not None and end_point_scaled is not None:
                painter.drawRect(QRect(start_point_scaled, end_point_scaled).normalized())

        # 2. 绘制匹配ROI (橙色实线, 匹配时只在该区域内找目标)
        if self.main_window.match_roi_rect and not self.main_window.match_roi_rect.isNull():
            pen = QPen(QColor('#E8853A'), 2, Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            start_scaled = self.map_image_point_to_label(self.main_window.match_roi_rect.topLeft())
            end_scaled = self.map_image_point_to_label(self.main_window.match_roi_rect.bottomRight())
            if start_scaled is not None and end_scaled is not None:
                painter.drawRect(QRect(start_scaled, end_scaled).normalized())

        # 3. 绘制排除区域 (半透明红色)
        if self.main_window.roi_rect and self.main_window.exclusion_zones:
            painter.save()
            pen = QPen(QColor(255, 0, 0, 200), 1, Qt.PenStyle.DashLine)
            brush = QBrush(QColor(255, 0, 0, 100))
            painter.setPen(pen)
            painter.setBrush(brush)

            main_roi_tl = self.main_window.roi_rect.topLeft()

            for zone in self.main_window.exclusion_zones:
                zone_rect_relative = QRect(*zone['rect'])
                zone_rect_global = zone_rect_relative.translated(main_roi_tl)

                start_scaled = self.map_image_point_to_label(zone_rect_global.topLeft())
                end_scaled = self.map_image_point_to_label(zone_rect_global.bottomRight())

                if start_scaled is not None and end_scaled is not None:
                    scaled_rect = QRect(start_scaled, end_scaled).normalized()
                    if zone['type'] == 'exclude_rect':
                        painter.drawRect(scaled_rect)
                    elif zone['type'] == 'exclude_ellipse':
                        painter.drawEllipse(scaled_rect)
            painter.restore()

        # 4. 绘制当前正在画的形状 (红色虚线)
        if self.is_drawing and not self.draw_start_point.isNull() and not self.draw_end_point.isNull():
            pen = QPen(Qt.GlobalColor.red, 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            rect = QRect(self.draw_start_point, self.draw_end_point)
            if self.drawing_mode in ('roi', 'exclude_rect'):
                painter.drawRect(rect)
            elif self.drawing_mode == 'exclude_ellipse':
                painter.drawEllipse(rect)

        # 5. 绘制涂抹掩码叠加 (半透明: 绿=识别区, 红=排除区)
        overlay = self.main_window.build_mask_overlay()
        if overlay is not None:
            h, w = overlay.shape[:2]
            qimg = QImage(overlay.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
            tl_scaled = self.map_image_point_to_label(QPoint(0, 0))
            br_scaled = self.map_image_point_to_label(QPoint(w - 1, h - 1))
            # 注意: QPoint(0,0) 的布尔值是 False (PySide6 零点为假),
            # 必须用 is not None 判断, 否则 ROI 从图像原点开始时叠加永远不渲染
            if tl_scaled is not None and br_scaled is not None:
                painter.drawImage(QRect(tl_scaled, br_scaled).normalized(), qimg)

        painter.end()


class TemplateMatchingApp(QMainWindow):
    """主窗口: 布局与交互重构版 (业务逻辑与旧版一致)。

    布局:
      [主工具栏] 打开训练图 | 打开测试图 | 运行(训练/匹配) | 适配 | 1:1 | + - | 缩放% ... 关闭
      [左栏 Tab: 模板训练 / 模板匹配 (步骤化卡片)]  |  [模式条 + 画布 / 结果表 (垂直分隔)]
      [状态栏] 状态灯 | 最近消息 ... 耗时 | X/Y/VAL
    """

    RESULTS_TABLE_HEADERS = ["#", "类别", "得分", "中心X", "中心Y", "角度(°)", "尺度", "模板ID", "特征点", "ICP内点率", "重叠度"]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("多类别模板匹配应用程序")
        self.setStyleSheet(APP_STYLE)
        self.setGeometry(80, 60, 1440, 900)
        self.setMinimumSize(1080, 700)

        # 涂抹掩码状态 (ROI 尺寸 uint8, 0/255):
        #   positive_mask: 识别区(正向) - 非0处才参与特征提取, 未涂=屏蔽; None=未使用(整 ROI 参与)
        #   negative_mask: 排除区(负向) - 非0处排除特征点(干扰点), 未涂=参与
        self.positive_mask = None
        self.negative_mask = None

        self.train_image, self.test_image, self.current_cv_image, self.original_image_for_display, self.roi_rect = None, None, None, None, None
        self.exclusion_zones = []   # 存储 {'type': str, 'rect': [x, y, w, h]}
        self.match_roi_rect = None  # 匹配阶段的有效区域 (对应 MatchParams.masks)
        self.matcher = Matcher()
        self.match_results = []      # 最近一次匹配的全部结果 (结果表格数据源)
        self.match_base_image = None # 叠加前的原始测试图, 用于表格选中时重绘高亮
        self.highlight_index = -1    # 表格中被选中、需要在图上高亮的结果下标
        self.class_color_map = {}
        # 模板管理器条目: [{'class_id', 'path', 'train_params', 'roi', 'train_image', ...}]
        self.template_entries = []
        self.template_paths = {}
        self.template_gradients = {}   # class_id -> (gx, gy)，极性校验用
        self.timer = QTimer(self); self.timer.timeout.connect(self.update_runtime); self.start_time = None

        self.init_ui()

    # ==================================================================
    # UI 构建
    # ==================================================================

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        v_layout = QVBoxLayout(main_widget)
        v_layout.setContentsMargins(0, 0, 0, 0)
        v_layout.setSpacing(0)

        self._create_toolbar()
        v_layout.addWidget(self.toolbar)

        # 模式条先于两个 Tab 创建: Tab 内的区域按钮要通过 setDefaultAction 引用这里的 QAction
        self.mode_bar = self._create_mode_bar()

        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(10, 10, 10, 8)
        body_layout.setSpacing(0)

        # 左右可拖动分隔: 左参数面板 | 右画布区
        self.body_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.body_splitter.setChildrenCollapsible(False)
        self.body_splitter.setHandleWidth(6)

        # --- 左栏: 训练 / 匹配两个 Tab ---
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 6, 0)
        self.tabs = QTabWidget()
        self.train_tab = self.create_train_tab()
        self.match_tab = self.create_match_tab()
        self.tabs.addTab(self.train_tab, "模板训练")
        self.tabs.addTab(self.match_tab, "模板匹配")
        self.tabs.currentChanged.connect(lambda _i: self._update_run_button())
        left_layout.addWidget(self.tabs)
        left.setMinimumWidth(400)
        left.setMaximumWidth(620)

        # --- 右栏: 模式条 + (画布 / 结果表) 垂直分隔 ---
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setSpacing(6)
        right_layout.addWidget(self.mode_bar)

        self.image_label = ZoomableROIImageLabel(self)
        self.scroll_area = ImageScrollArea()
        self.scroll_area.setObjectName("canvasArea")
        self.scroll_area.main_window = self
        self.image_label.scroll_area = self.scroll_area  # 画布经此引用取视口/滚动条
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.setWidget(self.image_label)
        self.scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll_area.setMinimumHeight(240)

        self.view_splitter = QSplitter(Qt.Orientation.Vertical)
        self.view_splitter.setChildrenCollapsible(False)
        self.view_splitter.setHandleWidth(6)
        self.view_splitter.addWidget(self.scroll_area)
        self.view_splitter.addWidget(self.create_results_table())
        self.view_splitter.setStretchFactor(0, 1)
        self.view_splitter.setStretchFactor(1, 0)
        self.view_splitter.setSizes([640, 210])
        right_layout.addWidget(self.view_splitter)

        self.body_splitter.addWidget(left)
        self.body_splitter.addWidget(right)
        self.body_splitter.setStretchFactor(0, 0)
        self.body_splitter.setStretchFactor(1, 1)
        self.body_splitter.setSizes([432, 1000])
        body_layout.addWidget(self.body_splitter)
        v_layout.addWidget(body, 1)

        self._create_status_bar()
        self._update_run_button()
        self._update_mode_hint('none')
        # 首次布局后让空画布铺满视口并绘制拖放提示
        QTimer.singleShot(0, self.image_label.update_pixmap_display)

    def _create_toolbar(self):
        """顶部主工具栏: 图像源 / 运行 / 缩放控制 / 关闭。"""
        self.toolbar = QToolBar("主工具栏")
        self.toolbar.setMovable(False)
        self.toolbar.setFloatable(False)
        self.toolbar.setIconSize(QSize(16, 16))
        self.toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        style = self.style()

        self.act_open_train = QAction(style.standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton), "打开训练图", self)
        self.act_open_train.setToolTip("选择训练图像 (也可把图片直接拖放到画布)")
        self.act_open_train.triggered.connect(lambda: self.load_image('train'))
        self.act_open_test = QAction(style.standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton), "打开测试图", self)
        self.act_open_test.setToolTip("选择测试图像 (也可把图片直接拖放到画布)")
        self.act_open_test.triggered.connect(lambda: self.load_image('test'))
        self.toolbar.addAction(self.act_open_train)
        self.toolbar.addAction(self.act_open_test)
        self.toolbar.addSeparator()

        # 「运行」按钮: 随当前 Tab 显示将要执行的动作, 不再有隐藏语义
        self.run_button = QPushButton("运行训练")
        self.run_button.setProperty("primary", True)
        self.run_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_button.setToolTip("执行当前 Tab 的动作: 模板训练 Tab = 训练模板, 模板匹配 Tab = 开始匹配")
        self.run_button.clicked.connect(self.run_process)
        self.toolbar.addWidget(self.run_button)
        self.toolbar.addSeparator()

        # 缩放控制
        self.act_fit = QAction("适配窗口", self)
        self.act_fit.setToolTip("缩放到整张图刚好放进画布")
        self.act_fit.triggered.connect(self.image_label_fit)
        self.act_100 = QAction("1:1", self)
        self.act_100.setToolTip("按原始像素尺寸显示 (100%)")
        self.act_100.triggered.connect(self.image_label_actual_size)
        self.act_zoom_in = QAction("+", self)
        self.act_zoom_in.setToolTip("放大 (滚轮也可缩放)")
        self.act_zoom_in.triggered.connect(lambda: self.image_label.apply_zoom(1.25))
        self.act_zoom_out = QAction("-", self)
        self.act_zoom_out.setToolTip("缩小 (滚轮也可缩放)")
        self.act_zoom_out.triggered.connect(lambda: self.image_label.apply_zoom(1 / 1.25))
        self.toolbar.addAction(self.act_fit)
        self.toolbar.addAction(self.act_100)
        self.toolbar.addAction(self.act_zoom_in)
        self.toolbar.addAction(self.act_zoom_out)
        self.zoom_label = QLabel("100%")
        self.zoom_label.setObjectName("zoomLabel")
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_label.setFixedWidth(54)
        self.toolbar.addWidget(self.zoom_label)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.toolbar.addWidget(spacer)

        self.close_button = QPushButton("关闭应用")
        self.close_button.clicked.connect(self.close)
        self.toolbar.addWidget(self.close_button)

    def _create_mode_bar(self):
        """画布上方模式条: 七个互斥绘图模式 + 笔刷直径 + 当前模式提示。

        面板里的「创建主ROI / 排除矩形 / ...」按钮通过 setDefaultAction 共用这里的
        QAction, 两处按钮状态永远一致。
        """
        bar = QWidget()
        bar.setObjectName("modeBar")
        bar.setMinimumHeight(34)
        h = QHBoxLayout(bar)
        h.setContentsMargins(8, 4, 8, 4)
        h.setSpacing(4)

        self.mode_actions = {}
        self._mode_group = QActionGroup(self)
        self._mode_group.setExclusive(True)
        for mode in ('none', 'roi', 'exclude_rect', 'exclude_ellipse',
                     'brush_positive', 'brush_negative', 'match_roi'):
            label, _color, hint = MODES[mode]
            act = QAction(make_mode_icon(mode), label, self)
            act.setCheckable(True)
            act.setChecked(mode == 'none')
            act.setToolTip(f"{label}: {hint}" + (" | Esc 退出" if mode != 'none' else ""))
            act.triggered.connect(lambda _checked, m=mode: self.set_drawing_mode(m))
            self._mode_group.addAction(act)
            self.mode_actions[mode] = act
            btn = QToolButton()
            btn.setDefaultAction(act)
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            h.addWidget(btn)

        h.addSpacing(8)
        self.brush_size_label = QLabel("笔刷")
        self.brush_size_label.setObjectName("hintText")
        self.brush_size_spin = QSpinBox()
        self.brush_size_spin.setRange(2, 200)
        self.brush_size_spin.setValue(20)
        self.brush_size_spin.setFixedWidth(64)
        self.brush_size_spin.setToolTip("笔刷直径 (像素), 仅涂抹模式可用")
        self.brush_size_label.setVisible(False)
        self.brush_size_spin.setVisible(False)
        h.addWidget(self.brush_size_label)
        h.addWidget(self.brush_size_spin)

        h.addStretch()
        self.mode_chip = QLabel(MODES['none'][0])
        self.mode_chip.setObjectName("modeChip")
        self.mode_hint = QLabel(MODES['none'][2])
        self.mode_hint.setObjectName("hintText")
        h.addWidget(self.mode_chip)
        h.addWidget(self.mode_hint)
        return bar

    def _create_status_bar(self):
        """状态栏: 状态灯 + 常驻消息 | 耗时 + 坐标取色。"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_pill = QLabel("READY")
        self.status_pill.setObjectName("statusPill")
        self.status_msg = QLabel("就绪 - 加载训练图后按 ①②③④ 步骤操作")
        self.status_msg.setObjectName("statusMsg")
        self.status_bar.addWidget(self.status_pill)
        self.status_bar.addWidget(self.status_msg, 1)
        self.time_label = QLabel("耗时 0.00s")
        self.time_label.setObjectName("timeLabel")
        self.pos_label = QLabel("X:---- Y:---- | VAL:---")
        self.pos_label.setObjectName("posLabel")
        self.status_bar.addPermanentWidget(self.time_label)
        self.status_bar.addPermanentWidget(self.pos_label)

    # ------------------------------------------------------------------
    # 左侧面板: 训练 Tab (步骤化卡片)
    # ------------------------------------------------------------------

    def create_train_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # ① 图像源
        img_source_group = QGroupBox("① 图像源")
        img_source_layout = QVBoxLayout(img_source_group)
        img_source_layout.setSpacing(6)
        self.btn_load_train_img = QPushButton("加载训练图…")
        self.btn_load_train_img.setToolTip("选择用于制作模板的图像 (也可直接拖放到画布)")
        self.btn_load_train_img.clicked.connect(lambda: self.load_image('train'))
        self.img_info_train = QLabel("未加载训练图")
        self.img_info_train.setObjectName("imgInfo")
        self.img_info_train.setWordWrap(True)
        img_source_layout.addWidget(self.btn_load_train_img)
        img_source_layout.addWidget(self.img_info_train)
        layout.addWidget(img_source_group)

        # ② 区域与涂抹
        roi_group = QGroupBox("② 区域与涂抹")
        roi_layout = QVBoxLayout(roi_group)
        roi_layout.setSpacing(6)
        main_roi_layout = QHBoxLayout()
        main_roi_layout.setSpacing(6)
        self.btn_create_roi = QToolButton()
        self.btn_create_roi.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_create_roi.setProperty("modeBtn", True)
        self.btn_create_roi.setDefaultAction(self.mode_actions['roi'])
        self.btn_create_roi.setToolTip("在训练图上拖动框选特征提取区域")
        self.btn_clear_roi = QPushButton("清除主ROI")
        self.btn_clear_roi.clicked.connect(self.clear_roi)
        main_roi_layout.addWidget(self.btn_create_roi)
        main_roi_layout.addWidget(self.btn_clear_roi)
        roi_layout.addLayout(main_roi_layout)

        exclusion_layout = QHBoxLayout()
        exclusion_layout.setSpacing(6)
        self.btn_add_exclude_rect = QToolButton()
        self.btn_add_exclude_rect.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_add_exclude_rect.setProperty("modeBtn", True)
        self.btn_add_exclude_rect.setDefaultAction(self.mode_actions['exclude_rect'])
        self.btn_add_exclude_ellipse = QToolButton()
        self.btn_add_exclude_ellipse.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_add_exclude_ellipse.setProperty("modeBtn", True)
        self.btn_add_exclude_ellipse.setDefaultAction(self.mode_actions['exclude_ellipse'])
        self.btn_clear_exclusions = QPushButton("清除所有排除区")
        self.btn_clear_exclusions.clicked.connect(self.clear_exclusion_zones)
        exclusion_layout.addWidget(self.btn_add_exclude_rect)
        exclusion_layout.addWidget(self.btn_add_exclude_ellipse)
        exclusion_layout.addWidget(self.btn_clear_exclusions)
        roi_layout.addLayout(exclusion_layout)

        brush_layout = QHBoxLayout()
        brush_layout.setSpacing(6)
        self.btn_brush_positive = QToolButton()
        self.btn_brush_positive.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_brush_positive.setProperty("modeBtn", True)
        self.btn_brush_positive.setDefaultAction(self.mode_actions['brush_positive'])
        self.btn_brush_positive.setToolTip(
            "正向涂抹模式: 涂过的区域才参与特征提取, 未涂抹区域全部屏蔽。\n"
            "进入后可用画布上方「笔刷」调节直径; 左键涂抹, 右键擦除, Esc 退出")
        self.btn_brush_negative = QToolButton()
        self.btn_brush_negative.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_brush_negative.setProperty("modeBtn", True)
        self.btn_brush_negative.setDefaultAction(self.mode_actions['brush_negative'])
        self.btn_brush_negative.setToolTip(
            "负向涂抹模式: 涂过的区域排除特征点(干扰点), 未涂抹区域全部参与。\n"
            "进入后可用画布上方「笔刷」调节直径; 左键涂抹, 右键擦除, Esc 退出")
        self.btn_clear_brush = QPushButton("清除涂抹")
        self.btn_clear_brush.clicked.connect(self.clear_brush_masks)
        brush_layout.addWidget(self.btn_brush_positive)
        brush_layout.addWidget(self.btn_brush_negative)
        brush_layout.addWidget(self.btn_clear_brush)
        roi_layout.addLayout(brush_layout)

        roi_tip = QLabel("排除区相对主ROI定位; 涂抹模式: 左键涂 / 右键擦 / Esc 退出")
        roi_tip.setObjectName("imgInfo")
        roi_tip.setWordWrap(True)
        roi_layout.addWidget(roi_tip)
        layout.addWidget(roi_group)

        # ③ 训练参数
        create_group = QGroupBox("③ 训练参数")
        create_layout = QFormLayout(create_group)
        create_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        create_layout.setVerticalSpacing(6)
        create_layout.setHorizontalSpacing(10)

        self.create_angle_start = QSpinBox(); self.create_angle_start.setRange(-180, 180); self.create_angle_start.setValue(-10)
        self.create_angle_extent = QSpinBox(); self.create_angle_extent.setRange(0, 360); self.create_angle_extent.setValue(10)
        self.create_angle_step = QDoubleSpinBox(); self.create_angle_step.setRange(0.1, 10.0); self.create_angle_step.setValue(2.0); self.create_angle_step.setSingleStep(0.1)
        self.create_scale_start = QDoubleSpinBox(); self.create_scale_start.setRange(0.1, 5.0); self.create_scale_start.setValue(0.9); self.create_scale_start.setSingleStep(0.1)
        self.create_scale_end = QDoubleSpinBox(); self.create_scale_end.setRange(0.1, 5.0); self.create_scale_end.setValue(1.1); self.create_scale_end.setSingleStep(0.01)
        self.create_scale_step = QDoubleSpinBox(); self.create_scale_step.setRange(0.01, 1.0); self.create_scale_step.setValue(0.1); self.create_scale_step.setSingleStep(0.01)
        self.create_feature_num = QSpinBox(); self.create_feature_num.setRange(10, 500); self.create_feature_num.setValue(128)
        self.create_weak_thresh = QDoubleSpinBox(); self.create_weak_thresh.setRange(0.0, 255.0); self.create_weak_thresh.setValue(30.0); self.create_weak_thresh.setSingleStep(1.0)
        self.create_weak_thresh.setToolTip("场景侧阈值: 只影响匹配, 调低可在低对比度场景找到目标; 不参与训练选点")
        self.create_strong_thresh = QDoubleSpinBox(); self.create_strong_thresh.setRange(0.0, 255.0); self.create_strong_thresh.setValue(60.0); self.create_strong_thresh.setSingleStep(1.0)
        self.create_strong_thresh.setToolTip("训练侧阈值: 只决定训练图上哪些点成为模板特征点; 不参与场景响应图")
        self.pyramid_levels_input = QLineEdit("4,8"); self.pyramid_levels_input.setPlaceholderText("每层位移容差T(>=4), 逗号分隔, 例如: 4,8")
        self.pyramid_levels_input.setToolTip("金字塔每层的位移容差 T，逗号分隔（默认 4,8）。\n每层不得小于 4，最多 8 层；改后需重新训练模板才会生效。")

        create_layout.addRow("起始角度:", self.create_angle_start)
        create_layout.addRow("扩展角度:", self.create_angle_extent)
        create_layout.addRow("角度步长:", self.create_angle_step)
        create_layout.addRow("起始尺度:", self.create_scale_start)
        create_layout.addRow("结束尺度:", self.create_scale_end)
        create_layout.addRow("尺度步长:", self.create_scale_step)
        create_layout.addRow("特征点数量:", self.create_feature_num)
        create_layout.addRow("弱阈值:", self.create_weak_thresh)
        create_layout.addRow("强阈值:", self.create_strong_thresh)
        create_layout.addRow("金字塔容差 (T):", self.pyramid_levels_input)

        # 阈值自动探测: 免去逐张图手调弱/强阈值
        self.create_weak_ratio = QDoubleSpinBox(); self.create_weak_ratio.setRange(0.1, 0.9)
        self.create_weak_ratio.setValue(0.5); self.create_weak_ratio.setSingleStep(0.05)
        self.create_weak_ratio.setToolTip(
            "弱阈值 = 该比例 x 强阈值 (弱阈值只参与场景图梯度过滤)。\n"
            "只是候选阈值之间的比例约定; 探测时会在此基础上判断哪组能扛住现场退化。")
        self.btn_estimate_thresh = QPushButton("按当前训练图自动探测阈值")
        self.btn_estimate_thresh.setToolTip(
            "按当前训练图 + ROI + 涂抹掩码自动给出弱/强阈值并回填。\n"
            "原理: 沿 ROI 内梯度幅值的分位数撒候选强阈值, 每个候选真实跑一遍训练 + 匹配;\n"
            "匹配场景不是训练图本身, 而是训练图合成退化(离焦模糊 + 暗光降对比)后的几档副本 ——\n"
            "只有扛得住这种退化的阈值才算数, 再在其中取强阈值最大的那组。\n"
            "这样可以避免阈值一路顶到“模板图独有的极端高光/反光边缘”上, 现场一离焦就匹配不上。")
        self.btn_estimate_thresh.clicked.connect(self.estimate_thresholds)
        detect_layout = QHBoxLayout()
        detect_layout.setSpacing(6)
        detect_layout.addWidget(self.btn_estimate_thresh)
        detect_layout.addWidget(QLabel("弱/强比例:"))
        detect_layout.addWidget(self.create_weak_ratio)
        detect_layout.addStretch()
        create_layout.addRow(detect_layout)
        layout.addWidget(create_group)

        # ④ 类别命名与保存
        class_group = QGroupBox("④ 类别命名")
        class_layout = QVBoxLayout(class_group)
        class_layout.setSpacing(6)
        self.class_id_input = QLineEdit("template_model")
        self.class_id_input.setPlaceholderText("为模板指定一个类别名称")
        self.class_id_input.setToolTip("模板文件 (yaml/info.json/preview) 将以该名称命名")
        class_tip = QLabel("运行训练时选择保存目录, 产物以类别名命名并自动加入模板管理")
        class_tip.setObjectName("imgInfo")
        class_tip.setWordWrap(True)
        class_layout.addWidget(self.class_id_input)
        class_layout.addWidget(class_tip)
        layout.addWidget(class_group)

        layout.addStretch()
        return tab

    # ------------------------------------------------------------------
    # 左侧面板: 匹配 Tab (步骤化卡片)
    # ------------------------------------------------------------------

    def create_match_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # ① 模板管理
        template_group = QGroupBox("① 模板管理")
        template_layout = QVBoxLayout(template_group)
        template_layout.setSpacing(6)
        self.template_list_widget = QListWidget()
        self.template_list_widget.setFixedHeight(120)
        # 多选模式: 选中项作为类别过滤, 全不选 = 匹配所有已加载类别
        self.template_list_widget.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.template_list_widget.setToolTip(
            "按住Ctrl多选, 匹配时只匹配选中的类别;\n一个都不选 = 匹配全部已加载类别\n"
            "右键菜单可回填参数 / 应用参数 / 删除等")
        self.template_list_widget.itemSelectionChanged.connect(self.on_template_selection_changed)
        self.template_list_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.template_list_widget.customContextMenuRequested.connect(self._show_template_context_menu)
        template_layout.addWidget(QLabel("已加载的模板类别 (选中项=类别过滤, 不选=全部):"))
        template_layout.addWidget(self.template_list_widget)
        self.template_info_label = QLabel("未选择模板 (匹配全部类别)")
        self.template_info_label.setObjectName("imgInfo")
        self.template_info_label.setWordWrap(True)
        template_layout.addWidget(self.template_info_label)

        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(6)
        self.btn_add_template = QPushButton("添加模板文件")
        self.btn_add_template.clicked.connect(self.add_template_class)
        self.btn_load_template_dir = QPushButton("载入模板目录")
        self.btn_load_template_dir.clicked.connect(self.load_template_dir)
        self.btn_clear_templates = QPushButton("清空所有")
        self.btn_clear_templates.clicked.connect(self.clear_all_templates)
        btn_layout.addWidget(self.btn_add_template)
        btn_layout.addWidget(self.btn_load_template_dir)
        btn_layout.addWidget(self.btn_clear_templates)

        btn_layout2 = QHBoxLayout()
        btn_layout2.setSpacing(6)
        self.btn_delete_template = QPushButton("删除选中")
        self.btn_delete_template.clicked.connect(self.delete_selected_templates)
        self.btn_move_up = QPushButton("上移")
        self.btn_move_up.clicked.connect(lambda: self.move_template(-1))
        self.btn_move_down = QPushButton("下移")
        self.btn_move_down.clicked.connect(lambda: self.move_template(1))
        self.btn_reuse_params = QPushButton("参数回填")
        self.btn_reuse_params.setToolTip("把选中模板的训练参数/训练图铺回训练面板")
        self.btn_reuse_params.clicked.connect(self.reuse_selected_template_params)
        self.btn_apply_params = QPushButton("参数应用到选中")
        self.btn_apply_params.setToolTip("把训练面板当前参数提交给选中模板; 指纹变了会在下次运行时自动重训")
        self.btn_apply_params.clicked.connect(self.apply_params_to_selected)
        btn_layout2.addWidget(self.btn_delete_template)
        btn_layout2.addWidget(self.btn_move_up)
        btn_layout2.addWidget(self.btn_move_down)
        btn_layout2.addWidget(self.btn_reuse_params)
        btn_layout2.addWidget(self.btn_apply_params)
        template_layout.addLayout(btn_layout)
        template_layout.addLayout(btn_layout2)
        layout.addWidget(template_group)

        # ② 图像源与匹配ROI
        img_source_group = QGroupBox("② 图像源与匹配ROI")
        img_source_layout = QVBoxLayout(img_source_group)
        img_source_layout.setSpacing(6)
        self.btn_load_test_img = QPushButton("加载测试图…")
        self.btn_load_test_img.setToolTip("选择要在其中找目标的场景图像 (也可直接拖放到画布)")
        self.btn_load_test_img.clicked.connect(lambda: self.load_image('test'))
        self.img_info_test = QLabel("未加载测试图")
        self.img_info_test.setObjectName("imgInfo")
        self.img_info_test.setWordWrap(True)
        match_roi_layout = QHBoxLayout()
        match_roi_layout.setSpacing(6)
        self.btn_create_match_roi = QToolButton()
        self.btn_create_match_roi.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_create_match_roi.setProperty("modeBtn", True)
        self.btn_create_match_roi.setDefaultAction(self.mode_actions['match_roi'])
        self.btn_create_match_roi.setToolTip("在测试图上拖动画框, 匹配时只在该区域内找目标 (对应 MatchParams.masks)")
        self.btn_clear_match_roi = QPushButton("清除匹配ROI")
        self.btn_clear_match_roi.clicked.connect(self.clear_match_roi)
        match_roi_layout.addWidget(self.btn_create_match_roi)
        match_roi_layout.addWidget(self.btn_clear_match_roi)
        match_roi_layout.addStretch()
        img_source_layout.addWidget(self.btn_load_test_img)
        img_source_layout.addWidget(self.img_info_test)
        img_source_layout.addLayout(match_roi_layout)
        layout.addWidget(img_source_group)

        # ③ 匹配参数
        search_group = QGroupBox("③ 匹配参数")
        search_layout = QFormLayout(search_group)
        search_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        search_layout.setVerticalSpacing(6)
        search_layout.setHorizontalSpacing(10)
        self.search_score = QSpinBox(); self.search_score.setRange(0, 100); self.search_score.setValue(80)
        self.search_num_matches = QSpinBox(); self.search_num_matches.setRange(1, 500); self.search_num_matches.setValue(20)
        self.search_num_matches.setToolTip("对应匹配接口的 max_matches, 在 C++ 侧截断结果数量")
        self.max_overlap_spinbox = QDoubleSpinBox(); self.max_overlap_spinbox.setRange(0.0, 1.0); self.max_overlap_spinbox.setValue(1.0); self.max_overlap_spinbox.setSingleStep(0.05)
        self.max_overlap_spinbox.setToolTip("重叠度上限: 结果被其它目标遮挡超过该比例(交/自身面积, 非IoU)则丢弃;\n1.0 = 不过滤, 0.5 = 一半以上被盖住就不要")
        self.enable_nms_checkbox = QCheckBox("启用NMS"); self.enable_nms_checkbox.setChecked(True)
        self.nms_threshold_spinbox = QDoubleSpinBox(); self.nms_threshold_spinbox.setRange(0.0, 1.0); self.nms_threshold_spinbox.setValue(0.5); self.nms_threshold_spinbox.setSingleStep(0.05)
        self.enable_nms_checkbox.stateChanged.connect(lambda state: self.nms_threshold_spinbox.setEnabled(state == Qt.CheckState.Checked.value))
        self.enable_icp_checkbox = QCheckBox("启用ICP精修"); self.enable_icp_checkbox.setChecked(True)
        self.enable_icp_checkbox.setToolTip("关闭后跳过ICP精修, 返回粗匹配位置 (更快), 结果中 fitness = -1")
        self.min_fitness_spinbox = QDoubleSpinBox(); self.min_fitness_spinbox.setRange(0.0, 1.0); self.min_fitness_spinbox.setValue(0.0); self.min_fitness_spinbox.setSingleStep(0.05)
        self.min_fitness_spinbox.setToolTip("ICP 内点率(0~1)下限, 低于该值的结果被丢弃;\n0 = 不过滤。仅启用ICP精修时生效")
        self.enable_icp_checkbox.stateChanged.connect(lambda state: self.min_fitness_spinbox.setEnabled(state == Qt.CheckState.Checked.value))
        self.polarity_checkbox = QCheckBox("考虑极性 (剔除边缘走向相反的命中)")
        self.polarity_checkbox.setToolTip(
            "内核按 180° 折叠梯度方向，天生区分不了亮底暗物/暗底亮物。\n"
            "开启后在命中后校验模板与场景的边缘走向，剔除极性相反的候选；不需要重训模板。")
        self.result_font_size = QDoubleSpinBox(); self.result_font_size.setRange(0.3, 2.0)
        self.result_font_size.setValue(0.5); self.result_font_size.setSingleStep(0.1)
        self.result_font_size.setToolTip("结果图上类别/得分标注的字号 (类似 C# 工具的「显示字号」)")

        search_layout.addRow("最小分数:", self.search_score)
        search_layout.addRow("最大匹配数量:", self.search_num_matches)
        search_layout.addRow("重叠度上限:", self.max_overlap_spinbox)
        search_layout.addRow(self.enable_nms_checkbox)
        search_layout.addRow("NMS 阈值:", self.nms_threshold_spinbox)
        search_layout.addRow(self.enable_icp_checkbox)
        search_layout.addRow("精修内点率下限:", self.min_fitness_spinbox)
        search_layout.addRow(self.polarity_checkbox)
        search_layout.addRow("结果标注字号:", self.result_font_size)
        layout.addWidget(search_group)

        layout.addStretch()
        return tab

    # ------------------------------------------------------------------
    # 结果表 (画布下方, 高度可拖动)
    # ------------------------------------------------------------------

    def create_results_table(self):
        self.results_table = QTableWidget(0, len(self.RESULTS_TABLE_HEADERS))
        self.results_table.setHorizontalHeaderLabels(self.RESULTS_TABLE_HEADERS)
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.results_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setMinimumHeight(140)
        self.results_table.doubleClicked.connect(self.copy_row_to_clipboard)
        # 点击表格行 -> 在预览图上高亮对应目标
        self.results_table.itemSelectionChanged.connect(self.on_result_row_selected)
        # 右键菜单: 复制 / 导出 CSV
        self.results_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.results_table.customContextMenuRequested.connect(self._show_results_context_menu)
        hh = self.results_table.horizontalHeader()
        for col in range(len(self.RESULTS_TABLE_HEADERS)):
            hh.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        last = len(self.RESULTS_TABLE_HEADERS) - 1
        hh.setSectionResizeMode(last, QHeaderView.ResizeMode.Stretch)

        group = QGroupBox("匹配结果表 (0)")
        vbox = QVBoxLayout(group)
        vbox.setContentsMargins(8, 4, 8, 8)
        vbox.addWidget(self.results_table)
        self.results_group = group
        return group

    # ==================================================================
    # 绘图模式管理 (统一入口)
    # ==================================================================

    def set_drawing_mode(self, mode: str):
        """统一的模式切换入口: 模式条 / 面板按钮 / Esc / 画布完成绘图都走这里。

        - 再次点击当前模式 = 退出 (回到平移);
        - 带前置校验: 未加载训练图不能画主ROI/排除区/涂抹, 未加载测试图不能画匹配ROI;
        - 同步模式条 QAction、模式提示条与笔刷直径显隐。
        """
        prev = self.image_label.drawing_mode
        if mode == prev:
            mode = 'none'  # 再次点击同一模式 = 退出
        need_train = ('roi', 'exclude_rect', 'exclude_ellipse') + BRUSH_MODES
        need_roi = ('exclude_rect', 'exclude_ellipse') + BRUSH_MODES
        if mode in need_train and self.train_image is None:
            self.update_status("请先加载训练图", "fail")
            self._sync_mode_actions()
            return
        if mode in need_roi and self.roi_rect is None:
            self.update_status("请先创建主ROI区域, 该操作只在主ROI内有效", "fail")
            self._sync_mode_actions()
            return
        if mode == 'match_roi' and self.test_image is None:
            self.update_status("请先加载测试图", "fail")
            self._sync_mode_actions()
            return
        self.image_label.set_drawing_mode(mode)
        if mode in BRUSH_MODES:
            self.image_label.setFocus()
        self._sync_mode_actions()
        self._update_mode_hint(mode)
        label, _color, hint = MODES[mode]
        if mode == 'none':
            if prev != 'none':
                self.update_status("已退出绘图模式", "success")
        else:
            self.update_status(f"{label}: {hint}" + (" | Esc 退出" if mode not in BRUSH_MODES else ""),
                               "running")
        self.image_label.update()

    def _sync_mode_actions(self):
        """让模式条/面板按钮的勾选状态与画布当前模式保持一致。"""
        mode = self.image_label.drawing_mode
        for m, act in self.mode_actions.items():
            act.setChecked(m == mode)

    def _update_mode_hint(self, mode: str):
        """更新模式条右侧的提示区 + 笔刷直径显隐。"""
        label, color, hint = MODES[mode]
        self.mode_chip.setText(label)
        self.mode_chip.setStyleSheet(f"background-color: {color};")
        if mode == 'none':
            self.mode_hint.setText(hint)
        else:
            self.mode_hint.setText(f"{hint} | Esc 退出")
        is_brush = mode in BRUSH_MODES
        self.brush_size_label.setVisible(is_brush)
        self.brush_size_spin.setVisible(is_brush)

    def _update_run_button(self):
        """「运行」按钮随当前 Tab 显示将要执行的动作, 消除隐式语义。"""
        is_train = self.tabs.currentWidget() == self.train_tab
        self.run_button.setText("运行训练" if is_train else "运行匹配")

    # ------------------------------------------------------------------
    # 缩放控制 (工具栏)
    # ------------------------------------------------------------------

    def image_label_fit(self):
        if self.image_label.original_pixmap is None:
            self.update_status("请先加载图像", "fail"); return
        self.image_label.fit_to_window()

    def image_label_actual_size(self):
        if self.image_label.original_pixmap is None:
            self.update_status("请先加载图像", "fail"); return
        self.image_label.set_zoom(1.0)

    def on_zoom_changed(self):
        """画布缩放回调: 刷新工具栏缩放百分比。"""
        if hasattr(self, 'zoom_label'):
            self.zoom_label.setText(f"{int(round(self.image_label.zoom_factor * 100))}%")

    # ==================================================================
    # 模板管理 (逻辑与旧版一致)
    # ==================================================================

    def _add_template_path(self, path, train_params=None, roi=None, train_image=None,
                           positive_mask=None, negative_mask=None, exclusion_zones=None):
        """把一个模板 yaml 加入句柄与管理器, 返回 class_id; 重复类别直接复用已有条目。"""
        class_id, _ = self.matcher.add_template_class(path)
        if class_id in self.template_paths:
            # 同名类别重新训练: 指纹/路径/训练图用新产物覆盖，而不是留着旧条目
            if train_params is not None and train_image is not None:
                fp = template_fingerprint(train_params, roi, train_image,
                                          positive_mask, negative_mask, exclusion_zones)
                entry = next(e for e in self.template_entries if e['class_id'] == class_id)
                entry.update({
                    'path': path, 'train_params': dict(train_params),
                    'roi': tuple(roi) if roi else None, 'train_image': train_image.copy(),
                    'positive_mask': None if positive_mask is None else positive_mask.copy(),
                    'negative_mask': None if negative_mask is None else negative_mask.copy(),
                    'exclusion_zones': list(exclusion_zones or []),
                    'fingerprint': fp, 'loaded_fingerprint': fp, 'needs_retrain': False,
                })
                self.template_paths[class_id] = path
                self.template_gradients.pop(class_id, None)
            return class_id
        self.template_paths[class_id] = path
        fp = template_fingerprint(train_params, roi, train_image,
                                  positive_mask, negative_mask, exclusion_zones)
        self.template_entries.append({
            'class_id': class_id, 'path': path,
            'train_params': dict(train_params) if train_params else None,
            'roi': tuple(roi) if roi else None,
            'train_image': None if train_image is None else train_image.copy(),
            'positive_mask': None if positive_mask is None else positive_mask.copy(),
            'negative_mask': None if negative_mask is None else negative_mask.copy(),
            'exclusion_zones': list(exclusion_zones or []),
            'fingerprint': fp, 'loaded_fingerprint': fp, 'needs_retrain': False,
        })
        self.template_list_widget.addItem(class_id)
        return class_id

    def _template_info(self, class_id):
        """从模板的 info.json 读回训练参数, 供选中条目时回显。"""
        path = self.template_paths.get(class_id)
        if not path: return None
        info_path = os.path.splitext(path)[0] + ".info.json"
        if not os.path.exists(info_path): return None
        try:
            with open(info_path, "r", encoding="utf-8") as f:
                return json.load(f).get("training_params")
        except Exception:
            return None

    def _push_entry_params(self, class_id, switch_tab=False):
        """把某条模板自己的训练参数/训练图铺到训练面板 (选中行即切换编辑对象)。"""
        entry = next((e for e in self.template_entries if e['class_id'] == class_id), None)
        params = (entry or {}).get('train_params') or self._template_info(class_id) or {}
        mapping = {
            'feature_num': self.create_feature_num, 'weak_thresh': self.create_weak_thresh,
            'strong_thresh': self.create_strong_thresh, 'angle_start': self.create_angle_start,
            'angle_extent': self.create_angle_extent, 'angle_step': self.create_angle_step,
            'scale_start': self.create_scale_start, 'scale_end': self.create_scale_end,
            'scale_step': self.create_scale_step,
        }
        for key, widget in mapping.items():
            if key in params:
                widget.setValue(float(params[key]))
        if 'pyramid_levels' in params:
            levels = params['pyramid_levels']
            text = ",".join(str(int(v)) for v in levels) if isinstance(levels, (list, tuple)) else str(levels)
            self.pyramid_levels_input.setText(text)
        self.class_id_input.setText(class_id)
        if entry and entry['train_image'] is not None:
            self.train_image = entry['train_image'].copy()
            self.original_image_for_display = self.train_image.copy()
            self.current_cv_image = self.train_image.copy()
            if entry['roi']: self.roi_rect = QRect(*entry['roi'])
            self.display_image(self.current_cv_image)
            h, w = self.train_image.shape[:2]
            self.img_info_train.setText(f"已回填模板 '{class_id}' 的训练图 | {w} × {h} px")
        if switch_tab:
            self.tabs.setCurrentWidget(self.train_tab)

    def on_template_selection_changed(self):
        items = self.template_list_widget.selectedItems()
        if not items:
            self.template_info_label.setText("未选择模板 (匹配全部类别)")
            return
        class_id = items[0].text()
        self._push_entry_params(class_id)
        entry = next((e for e in self.template_entries if e['class_id'] == class_id), None)
        params = (entry or {}).get('train_params') or self._template_info(class_id) or {}
        parts = [f"类别: {class_id}"]
        if entry and entry['roi']: parts.append(f"ROI: {entry['roi']}")
        if params:
            parts.append("训练参数: " + " ".join(
                f"{k}={v}" for k, v in params.items() if k in
                ('pyramid_levels', 'weak_thresh', 'strong_thresh', 'feature_num',
                 'angle_start', 'angle_extent', 'angle_step', 'scale_start', 'scale_end', 'scale_step')))
        else:
            parts.append("(无 info.json 参数记录)")
        if entry and entry.get('needs_retrain'):
            parts.append("参数已改，运行前将自动重训")
        self.template_info_label.setText("\n".join(parts))

    def reuse_selected_template_params(self):
        """按钮入口：切到训练面板并回填选中模板的参数。"""
        items = self.template_list_widget.selectedItems()
        if not items:
            self.update_status("请先选择一个模板类别", "fail"); return
        class_id = items[0].text()
        self._push_entry_params(class_id, switch_tab=True)
        self.update_status(f"已回填模板 '{class_id}' 的训练参数", "success")

    def add_template_class(self):
        # 同时接受 yaml (检测器模板) 与 json (模板信息文件), matcher 内部会自动补齐另一份
        file_paths, _ = QFileDialog.getOpenFileNames(self, "选择一个或多个模板文件", "",
                                                     "模板文件 (*.yaml *.json);;YAML Files (*.yaml);;JSON Files (*.json)")
        if not file_paths: return
        for file_path in file_paths:
            self.update_status(f"正在添加 {os.path.basename(file_path)}...", "running")
            try:
                class_id = self._add_template_path(file_path)
                self.update_status(f"模板类别 '{class_id}' 添加成功", "success")
            except Exception as e:
                self.update_status(f"添加失败: {e}", "fail"); traceback.print_exc()

    def load_template_dir(self):
        """对齐 C# 的「载入模板目录」: 目录里每个 yaml 作为一个类别加载。"""
        directory = QFileDialog.getExistingDirectory(self, "选择模板目录 (含 *.yaml 与同名 info.json)")
        if not directory: return
        added = []
        for name in sorted(os.listdir(directory)):
            if not name.lower().endswith(".yaml"): continue
            yaml_path = os.path.join(directory, name)
            info_path = os.path.splitext(yaml_path)[0] + ".info.json"
            if not os.path.exists(info_path):
                self.update_status(f"跳过 {name}: 缺少同名 info.json", "fail"); continue
            try:
                added.append(self._add_template_path(yaml_path))
            except Exception as e:
                self.update_status(f"载入 {name} 失败: {e}", "fail"); traceback.print_exc()
        if added:
            self.update_status(f"已从目录载入 {len(added)} 个模板类别", "success")

    def delete_selected_templates(self):
        """删除单个类别: 内核只有整表清空, 所以 clear 后按剩余 yaml 重新加载。"""
        ids = [item.text() for item in self.template_list_widget.selectedItems()]
        if not ids:
            self.update_status("请先在模板列表中选择要删除的类别", "fail"); return
        remain = [e for e in self.template_entries if e['class_id'] not in ids]
        self.matcher.clear()
        self.class_color_map.clear()
        self.template_gradients.clear()
        # 保留其余条目的逐模板参数/训练图，只重建句柄与列表
        self.template_entries = remain
        self.template_paths = {e['class_id']: e['path'] for e in remain}
        self.template_list_widget.clear()
        for entry in remain:
            try:
                self.matcher.add_template_class(entry['path'])
                self.template_list_widget.addItem(entry['class_id'])
            except Exception as e:
                self.update_status(f"重新加载 {entry['class_id']} 失败: {e}", "fail"); traceback.print_exc()
        self.clear_results_table()
        self.update_status(f"已删除 {len(ids)} 个模板类别", "success")

    def move_template(self, delta):
        """只调整列表顺序 (展示与类别过滤次序), 不动磁盘与句柄。"""
        row = self.template_list_widget.currentRow()
        target = row + delta
        if row < 0 or target < 0 or target >= self.template_list_widget.count(): return
        item = self.template_list_widget.takeItem(row)
        self.template_list_widget.insertItem(target, item)
        entry = self.template_entries.pop(row)
        self.template_entries.insert(target, entry)
        self.template_list_widget.setCurrentRow(target)

    def clear_all_templates(self):
        self.matcher.clear()
        self.template_list_widget.clear()
        self.template_entries = []
        self.template_paths = {}
        self.class_color_map.clear()
        self.template_gradients.clear()
        self.template_info_label.setText("未选择模板 (匹配全部类别)")
        self.clear_results_table()
        self.update_status("所有模板已清空", "success")

    # ==================================================================
    # 匹配极性（命中后校验，口径同 C# PolarityCheck）— 逻辑与旧版一致
    # ==================================================================

    def template_gradient(self, class_id):
        """按类别的 <name>.jpg 取模板 ROI 梯度场；取不到返回 None（该类别降级为不校验）。"""
        if class_id in self.template_gradients:
            return self.template_gradients[class_id]
        path = self.template_paths.get(class_id)
        if not path: return None
        jpg = os.path.splitext(path)[0] + ".jpg"
        if not os.path.exists(jpg): return None
        img = cv2.imdecode(np.fromfile(jpg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        field = None if img is None else build_gradient_field(img)
        self.template_gradients[class_id] = field
        return field

    def polarity_agreement(self, scene, class_id, match):
        """模板梯度按命中框搬到场景，逐特征点比方向；钝角占多数返回 <0.5。"""
        tpl = self.template_gradient(class_id)
        boxes = match.get('refined_box_points') or []
        features = match.get('matched_features') or []
        if tpl is None or len(boxes) < 4 or not features:
            return 1.0
        tgx, tgy = tpl
        th, tw = tgx.shape
        pts = np.asarray(boxes[:4], dtype=np.float32)
        src = np.array([[0, 0], [tw, 0], [0, th]], dtype=np.float32)
        forward = cv2.getAffineTransform(src, pts[[0, 1, 3]])
        inverse = cv2.invertAffineTransform(forward)
        a00, a01, _ = forward[0]
        a10, a11, _ = forward[1]
        scale = float(np.hypot(a00, a01))
        if abs(a00 * a11 - a01 * a10) < 1e-9 or scale < 1e-9:
            return 1.0
        x0 = max(0, int(np.floor(pts[:, 0].min())) - POLARITY_BBOX_MARGIN)
        y0 = max(0, int(np.floor(pts[:, 1].min())) - POLARITY_BBOX_MARGIN)
        x1 = min(scene.shape[1], int(np.ceil(pts[:, 0].max())) + POLARITY_BBOX_MARGIN)
        y1 = min(scene.shape[0], int(np.ceil(pts[:, 1].max())) + POLARITY_BBOX_MARGIN)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return 1.0
        sgx, sgy = build_gradient_field(scene[y0:y1, x0:x1])
        votes = agree = 0
        for p in features:
            px, py = float(p[0]), float(p[1])
            tx = inverse[0, 0] * px + inverse[0, 1] * py + inverse[0, 2]
            ty = inverse[1, 0] * px + inverse[1, 1] * py + inverse[1, 2]
            t = sample_gradient(tgx, tgy, tx, ty)
            s = sample_gradient(sgx, sgy, px - x0, py - y0)
            if t is None or s is None: continue
            if np.hypot(*t) < POLARITY_MIN_GRADIENT or np.hypot(*s) < POLARITY_MIN_GRADIENT:
                continue
            ex = (a00 * t[0] + a01 * t[1]) / scale
            ey = (a10 * t[0] + a11 * t[1]) / scale
            votes += 1
            if ex * s[0] + ey * s[1] > 0: agree += 1
        return (agree / votes) if votes >= POLARITY_MIN_VOTES else 1.0

    def filter_by_polarity(self, results, scene):
        kept = []
        for m in results:
            agreement = self.polarity_agreement(scene, m.get('class_id', ''), m)
            m['polarity_agreement'] = agreement
            if agreement >= POLARITY_MIN_AGREEMENT: kept.append(m)
        return kept

    # ==================================================================
    # 匹配结果表格 (新增: 右键复制/导出 CSV)
    # ==================================================================

    def clear_results_table(self):
        """清空结果表格, 并撤销预览图上的结果叠加。"""
        self.results_table.blockSignals(True)
        self.results_table.setRowCount(0)
        self.results_table.clearSelection()
        self.results_table.blockSignals(False)
        self.match_results = []
        self.match_base_image = None
        self.highlight_index = -1
        self._set_results_group_title(0)
        if self.original_image_for_display is not None:
            self.current_cv_image = self.original_image_for_display.copy()
            self.display_image(self.current_cv_image)

    def _set_results_group_title(self, count: int):
        if hasattr(self, 'results_group'): self.results_group.setTitle(f"匹配结果表 ({count})")

    def populate_results_table(self, results: List[Dict]):
        """把匹配结果填入表格 (顺序与预览图中绘制顺序一致)。"""
        table = self.results_table
        self.match_results = list(results)
        self.match_base_image = self.test_image.copy() if self.test_image is not None else None
        table.blockSignals(True)
        table.setRowCount(0)
        for idx, m in enumerate(self.match_results):
            row = table.rowCount(); table.insertRow(row)
            fitness = m.get('fitness', -1.0)
            icp_refined = m.get('icp_refined', False)
            fit_text = f"{fitness:.3f}" if (icp_refined and fitness >= 0) else "--"
            cells = [
                str(idx + 1),
                str(m.get('class_id', '')),
                f"{float(m.get('score', 0.0)):.1f}",
                f"{float(m.get('refined_x', 0.0)):.1f}",
                f"{float(m.get('refined_y', 0.0)):.1f}",
                f"{float(m.get('refined_angle', 0.0)):.1f}",
                f"{float(m.get('scale', 1.0)) * float(m.get('refined_scale', 1.0)):.3f}",
                str(m.get('template_id', '')),
                str(len(m.get('matched_features', []))),
                fit_text,
                f"{float(m.get('overlap', 0.0)):.3f}",
            ]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setToolTip(f"{self.RESULTS_TABLE_HEADERS[col]}: {text}")
                if col == 2:  # 得分: 高分标绿
                    try:
                        if float(text) >= 90.0: item.setForeground(QColor(0, 130, 0))
                        elif float(text) >= 50.0: item.setForeground(QColor(190, 120, 0))
                        else: item.setForeground(QColor(200, 0, 0))
                    except ValueError: pass
                if col == 9 and fit_text != "--":  # ICP 内点率偏低标红
                    try:
                        if float(fit_text) < 0.5: item.setForeground(QColor(200, 0, 0))
                    except ValueError: pass
                table.setItem(row, col, item)
            table.setRowHeight(row, 22)
        table.blockSignals(False)
        self.highlight_index = -1
        self._set_results_group_title(len(self.match_results))
        # 按类别分组再按得分排序不方便阅读, 这里保持 C++/置信度降序, 与图上标注顺序一致

    def on_result_row_selected(self):
        """选中表格行时, 在预览图上高亮对应的那个目标。"""
        row = self.results_table.currentRow()
        if row < 0 or row >= len(self.match_results):
            if self.highlight_index != -1:
                self.highlight_index = -1
                self.redraw_results_overlay()
            return
        if row == self.highlight_index: return
        self.highlight_index = row
        self.redraw_results_overlay()

    def redraw_results_overlay(self):
        """以原始测试图为底重绘匹配叠加, 可选高亮某一行。"""
        if self.match_base_image is None or not self.match_results: return
        overlay = self.draw_multiclass_results(
            self.match_base_image, self.match_results,
            self.search_num_matches.value(), highlight_index=self.highlight_index,
            font_scale=self.result_font_size.value()
        )
        self.current_cv_image = overlay
        self.display_image(overlay)

    def copy_row_to_clipboard(self, index=None):
        """双击表格 = 把该行所有字段复制成制表符分隔的文本, 可直接粘进 Excel。"""
        table = self.results_table
        if index is None:
            index = table.currentIndex()
        if not index.isValid(): return
        row = index.row()
        text = "\t".join(
            (table.item(row, col).text() if table.item(row, col) else "")
            for col in range(table.columnCount())
        )
        QApplication.clipboard().setText(text)
        self.update_status(f"已复制第 {row + 1} 行结果到剪贴板", "success")

    def copy_all_results(self):
        """把表头+全部行复制成制表符分隔文本, 可直接粘进 Excel。"""
        table = self.results_table
        if table.rowCount() == 0:
            self.update_status("没有可复制的结果", "fail"); return
        lines = ["\t".join(self.RESULTS_TABLE_HEADERS)]
        for row in range(table.rowCount()):
            lines.append("\t".join((table.item(row, col).text() if table.item(row, col) else "")
                                    for col in range(table.columnCount())))
        QApplication.clipboard().setText("\n".join(lines))
        self.update_status(f"已复制全部 {table.rowCount()} 行结果到剪贴板", "success")

    def export_results_csv(self):
        """结果表导出为 CSV (带 BOM, Excel 直接打开不乱码)。"""
        table = self.results_table
        if table.rowCount() == 0:
            self.update_status("没有可导出的结果", "fail"); return
        path, _ = QFileDialog.getSaveFileName(self, "导出匹配结果", "match_results.csv", "CSV Files (*.csv)")
        if not path: return
        try:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(self.RESULTS_TABLE_HEADERS)
                for row in range(table.rowCount()):
                    writer.writerow([(table.item(row, col).text() if table.item(row, col) else "")
                                     for col in range(table.columnCount())])
            self.update_status(f"已导出 {table.rowCount()} 行结果到 {os.path.basename(path)}", "success")
        except OSError as e:
            self.update_status(f"导出失败: {e}", "fail")

    def _show_results_context_menu(self, pos):
        """结果表右键菜单: 复制该行 / 复制全部 / 导出 CSV / 清除结果。"""
        table = self.results_table
        if table.rowCount() == 0:
            return
        menu = QMenu(self)
        act_row = menu.addAction("复制该行 (双击同样生效)")
        act_row.setEnabled(table.currentRow() >= 0)
        act_row.triggered.connect(lambda: self.copy_row_to_clipboard())
        act_all = menu.addAction("复制全部结果")
        act_all.triggered.connect(self.copy_all_results)
        menu.addSeparator()
        act_csv = menu.addAction("导出 CSV…")
        act_csv.triggered.connect(self.export_results_csv)
        act_clear = menu.addAction("清除结果")
        act_clear.triggered.connect(self.clear_results_table)
        menu.exec(table.viewport().mapToGlobal(pos))

    def _show_template_context_menu(self, pos):
        """模板列表右键菜单: 添加 / 回填参数 / 应用参数 / 移动 / 删除 / 清空。"""
        menu = QMenu(self)
        has_sel = bool(self.template_list_widget.selectedItems())
        count = self.template_list_widget.count()
        row = self.template_list_widget.currentRow()
        act_add = menu.addAction("添加模板文件…")
        act_add.triggered.connect(self.add_template_class)
        act_dir = menu.addAction("载入模板目录…")
        act_dir.triggered.connect(self.load_template_dir)
        menu.addSeparator()
        act_reuse = menu.addAction("参数回填到训练面板")
        act_reuse.setEnabled(has_sel)
        act_reuse.triggered.connect(self.reuse_selected_template_params)
        act_apply = menu.addAction("把当前参数应用到选中")
        act_apply.setEnabled(has_sel)
        act_apply.triggered.connect(self.apply_params_to_selected)
        menu.addSeparator()
        act_up = menu.addAction("上移")
        act_up.setEnabled(row > 0)
        act_up.triggered.connect(lambda: self.move_template(-1))
        act_down = menu.addAction("下移")
        act_down.setEnabled(0 <= row < count - 1)
        act_down.triggered.connect(lambda: self.move_template(1))
        menu.addSeparator()
        act_del = menu.addAction("删除选中")
        act_del.setEnabled(has_sel)
        act_del.triggered.connect(self.delete_selected_templates)
        act_clear = menu.addAction("清空所有")
        act_clear.setEnabled(count > 0)
        act_clear.triggered.connect(self.clear_all_templates)
        menu.exec(self.template_list_widget.viewport().mapToGlobal(pos))

    # ==================================================================
    # 匹配执行 (逻辑与旧版一致)
    # ==================================================================

    def match_template(self):
        if self.test_image is None: self.update_status("请先加载测试图", "fail"); return
        if not self.matcher.get_loaded_class_ids(): self.update_status("请先添加模板类别", "fail"); return
        self.ensure_templates_ready()
        self.update_status("开始匹配...", "running"); self.start_timer()
        try:
            # 类别过滤: 取模板列表中选中的项; 一个都不选 = 匹配全部已加载类别
            selected_classes = [item.text() for item in self.template_list_widget.selectedItems()]
            # 匹配ROI -> 场景 mask (MatchParams.masks): 非0区域才参与匹配
            match_mask = None
            if self.match_roi_rect and not self.match_roi_rect.isNull():
                match_mask = np.zeros(self.test_image.shape[:2], np.uint8)
                mx, my, mw, mh = self.match_roi_rect.getRect()
                match_mask[max(0, my):my+mh, max(0, mx):mx+mw] = 255
            # 极性校验在命中后做：先多要几倍候选，避免极性相反的命中挤掉正确目标，
            # 校验完再截断回"最大匹配数量"（与 C# 工具同一策略）。
            want = self.search_num_matches.value()
            request = min(500, max(want, want * 4 + 4)) if self.polarity_checkbox.isChecked() else want
            results = self.matcher.match(
                self.test_image, float(self.search_score.value()),
                selected_classes if selected_classes else None,
                self.enable_nms_checkbox.isChecked(), self.nms_threshold_spinbox.value(),
                max_matches=request,
                use_refine=self.enable_icp_checkbox.isChecked(),
                min_fitness=self.min_fitness_spinbox.value(),
                max_overlap=self.max_overlap_spinbox.value(),
                masks=match_mask
            )
            if self.polarity_checkbox.isChecked():
                results = self.filter_by_polarity(results, self.test_image)[:want]
            # 先记录原始测试图, 再把结果同时画到预览图并填进下方表格 (数据同源)
            display_img = self.draw_multiclass_results(self.test_image, results,
                                                       self.search_num_matches.value(),
                                                       font_scale=self.result_font_size.value())
            self.current_cv_image = display_img; self.display_image(self.current_cv_image)
            self.populate_results_table(results)
            if results: self.update_status(f"匹配完成, 找到 {len(results)} 个目标", "success")
            else: self.update_status("未找到匹配目标", "success")
        except Exception as e:
            traceback.print_exc(); self.update_status(f"匹配失败: {e}", "fail")
        finally: self.stop_timer()

    def get_class_color(self, class_id):
        if class_id not in self.class_color_map:
            self.class_color_map[class_id] = (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))
        return self.class_color_map[class_id]

    def draw_multiclass_results(self, image: np.ndarray, results: List[Dict], max_matches_to_draw: int,
                                highlight_index: int = -1, font_scale: float = 0.5) -> np.ndarray:
        display_img = image.copy()
        if len(display_img.shape) == 2:
            display_img = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)

        for i, match in enumerate(results):
            if i >= max_matches_to_draw:
                break

            highlighted = (i == highlight_index)
            class_id = match['class_id']
            color = self.get_class_color(class_id)
            if highlighted:
                color = (0, 255, 255)  # BGR 黄色: 表格选中行 -> 加粗框 + 黄色标签
            score = match.get('score', 0.0)
            angle = match.get('refined_angle', 0.0)
            center_x = match.get('refined_x', 0.0)
            center_y = match.get('refined_y', 0.0)
            # ICP 内点率 (当前匹配接口直接提供, 未精修时为 -1)
            fitness = match.get('fitness', -1.0)
            icp_refined = match.get('icp_refined', False)

            # 绘制外框（优先使用精修后的外框，若不存在则跳过）
            if 'refined_box_points' in match:
                points = np.array(match['refined_box_points'], dtype=np.int32)
                cv2.polylines(display_img, [points], isClosed=True, color=color, thickness=3 if highlighted else 2)
                # 使用外框最上方的点作为文本绘制位置
                text_pos = tuple(points[np.argmin(points[:, 1])])
            else:
                continue  # 缺少外框信息，跳过当前匹配

            # 构建标签文本：显示类别、得分、角度、ICP内点率和中心坐标 (未精修时内点率显示 --)
            fit_text = f"F:{fitness:.2f}" if icp_refined and fitness >= 0 else "F:--"
            label_text = f"{class_id} | {score:.1f} | A:{angle:.1f} | {fit_text} | ({int(center_x)},{int(center_y)})"
            cv2.putText(display_img, label_text, (text_pos[0], text_pos[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2)
            # 中心十字 (与 C# 工具一致: 框指出姿态, 十字指出定位中心)
            cv2.drawMarker(display_img, (int(center_x), int(center_y)), color,
                           cv2.MARKER_CROSS, max(6, int(12 * font_scale * 2)), 2)

            # 绘制特征点（红色圆点）
            if 'matched_features' in match:
                for point in match['matched_features']:
                    cv2.circle(display_img, (int(point[0]), int(point[1])), 2, (0, 0, 255), -1)

        return display_img

    # ==================================================================
    # 训练执行 (逻辑与旧版一致)
    # ==================================================================

    def _parse_pyramid_levels(self, line_edit_widget):
        """解析金字塔容差输入。当前接口中该参数是每层的位移容差 T (像素), 每层至少为 4。"""
        text = line_edit_widget.text()
        if not text: raise ValueError("金字塔容差不能为空。")
        try:
            levels = [int(part.strip()) for part in text.replace('，', ',').replace(' ', ',').split(',') if part.strip()]
        except ValueError:
            raise ValueError("金字塔容差格式错误，应为逗号分隔的整数 (例如: 4,8)。")
        if not levels:
            raise ValueError("金字塔容差不能为空。")
        if any(l < 4 for l in levels):
            raise ValueError("金字塔每层的位移容差 T 不能小于 4 (例如: 4,8)。")
        return levels[:8]   # 与 C# 工具一致: 内核最多 8 层

    def collect_train_params(self):
        """训练面板当前值 -> 参数字典 (模板条目独立持有, 改动只影响选中条目)。"""
        return {
            'pyramid_levels': self._parse_pyramid_levels(self.pyramid_levels_input),
            'feature_num': self.create_feature_num.value(), 'weak_thresh': self.create_weak_thresh.value(),
            'strong_thresh': self.create_strong_thresh.value(), 'angle_start': self.create_angle_start.value(),
            'angle_extent': self.create_angle_extent.value(), 'angle_step': self.create_angle_step.value(),
            'scale_start': self.create_scale_start.value(), 'scale_end': self.create_scale_end.value(),
            'scale_step': self.create_scale_step.value(),
        }

    def apply_params_to_selected(self):
        """把训练面板参数提交给选中条目；指纹变了就在下次运行时自动重训。"""
        items = self.template_list_widget.selectedItems()
        if not items:
            self.update_status("请先选择一个模板类别", "fail"); return
        class_id = items[0].text()
        entry = next((e for e in self.template_entries if e['class_id'] == class_id), None)
        if entry is None:
            self.update_status("该类别是从文件载入的，没有会话内训练图，无法逐条改参重训", "fail"); return
        try:
            params = self.collect_train_params()
        except ValueError as e:
            self.update_status(f"参数不合法: {e}", "fail"); return
        roi = self.roi_rect.getRect() if self.roi_rect and not self.roi_rect.isNull() else entry['roi']
        fp = template_fingerprint(params, roi, entry['train_image'],
                                  self.positive_mask, self.negative_mask, self.exclusion_zones)
        entry.update({
            'train_params': params, 'roi': roi, 'fingerprint': fp,
            'positive_mask': None if self.positive_mask is None else self.positive_mask.copy(),
            'negative_mask': None if self.negative_mask is None else self.negative_mask.copy(),
            'exclusion_zones': list(self.exclusion_zones),
            'needs_retrain': fp != entry['loaded_fingerprint'],
        })
        self.on_template_selection_changed()
        self.update_status(
            f"已把参数应用到 '{class_id}'" + ("，下次运行将自动重训" if entry['needs_retrain'] else ""), "success")

    def ensure_templates_ready(self):
        """逐条比对指纹；参数变了的条目用自己保存的训练图重训并换入新模板。"""
        for entry in self.template_entries:
            if not entry.get('needs_retrain'): continue
            class_id = entry['class_id']
            if entry['train_image'] is None:
                self.update_status(f"'{class_id}' 参数已改但本次会话没有训练图，沿用磁盘模板", "fail")
                entry['needs_retrain'] = False
                continue
            self.update_status(f"'{class_id}' 参数已变，正在自动重训...", "running")
            try:
                result = self.matcher.train(
                    entry['train_image'], entry['roi'], class_id, entry['train_params'],
                    os.path.dirname(entry['path']), exclusion_zones=entry['exclusion_zones'],
                    positive_mask=entry['positive_mask'], negative_mask=entry['negative_mask'])
                entry['path'] = result['yaml_path']
                self.template_paths[class_id] = result['yaml_path']
                self.matcher.add_template_class(result['yaml_path'])
                self.template_gradients.pop(class_id, None)
                entry['loaded_fingerprint'] = entry['fingerprint']
                entry['needs_retrain'] = False
                self.update_status(f"'{class_id}' 自动重训完成", "success")
            except Exception as e:
                traceback.print_exc()
                self.update_status(f"'{class_id}' 自动重训失败: {e}", "fail")
                entry['needs_retrain'] = False

    def train_template(self):
        if self.train_image is None: self.update_status("请先加载训练图", "fail"); return
        if self.roi_rect is None or self.roi_rect.isNull(): self.update_status("请先绘制ROI", "fail"); return
        class_id = repair_mojibake(self.class_id_input.text().strip())
        if not class_id: self.update_status("请输入类别名称 (Class ID)", "fail"); return
        base_name = safe_file_name(class_id)
        if base_name != class_id:
            self.update_status(f"类别名含非法字符, 将以 '{base_name}' 命名模板文件", "running")
        self.update_status("开始训练...", "running"); self.start_timer()
        try:
            train_params = self.collect_train_params()
            # 只选"目录": 文件名统一由类别名称决定, 避免文件名/目录语义混淆
            save_dir = QFileDialog.getExistingDirectory(self, "选择模板保存目录", "")
            if not save_dir: self.update_status("训练已取消", "success"); self.stop_timer(); return
            save_dir = repair_mojibake(save_dir)  # 修复中文目录名可能被 ANSI 层转码成乱码的问题

            # 笔刷掩码: 识别区(正向) / 排除区(负向)。
            # 正向掩码全被擦光 = 没有任何区域参与训练, 直接拒绝
            positive_mask = self.positive_mask
            negative_mask = self.negative_mask if (self.negative_mask is not None and np.any(self.negative_mask)) else None
            if positive_mask is not None and not np.any(positive_mask):
                self.update_status("涂抹的识别区域为空 (全部被擦除), 无法训练", "fail"); self.stop_timer(); return

            result = self.matcher.train(
                self.train_image, self.roi_rect.getRect(), class_id, train_params,
                save_dir, exclusion_zones=self.exclusion_zones,
                positive_mask=positive_mask, negative_mask=negative_mask
            )
            if result:
                x, y, w, h = self.roi_rect.getRect()
                # 训练完直接进模板管理器, 不必再去文件对话框手动添加 (对齐 C# 工具)
                try:
                    self._add_template_path(result['yaml_path'], train_params=train_params,
                                            roi=(x, y, w, h), train_image=self.train_image,
                                            positive_mask=positive_mask, negative_mask=negative_mask,
                                            exclusion_zones=self.exclusion_zones)
                except Exception as e:
                    self.update_status(f"模板已保存, 但加载进句柄失败: {e}", "fail"); traceback.print_exc()
                # 先清结果表(会把预览图还原成原始训练图), 再叠加特征点预览,
                # 否则 clear_results_table 会把刚贴上去的特征点抹掉
                self.clear_results_table()
                self.current_cv_image = self.original_image_for_display.copy()
                self.current_cv_image[y:y+h, x:x+w] = result['features_image']
                self.display_image(self.current_cv_image)
                files = [os.path.basename(result['yaml_path']), os.path.basename(result['info_path'])]
                if result.get('preview_path'): files.append(os.path.basename(result['preview_path']))
                files.append(os.path.basename(result['yaml_path']).replace('.yaml', '.jpg'))
                self.update_status(f"训练成功, 保存目录: {result['save_dir']} | {', '.join(files)}", "success")
                logging.getLogger('ui').info(f"模板产物: {result}")
        except (ValueError, RuntimeError) as e: self.update_status(f"训练失败: {e}", "fail")
        except Exception as e: traceback.print_exc(); self.update_status(f"发生未知错误: {e}", "fail")
        finally: self.stop_timer()

    def run_process(self):
        if self.tabs.currentWidget() == self.train_tab: self.train_template()
        else: self.match_template()

    # ==================================================================
    # 阈值自动探测 (逻辑与旧版一致)
    # ==================================================================

    def estimate_thresholds(self):
        """按当前训练图 + ROI + 涂抹掩码自动探测弱/强阈值, 探测成功则回填到输入框。"""
        if self.train_image is None: self.update_status("请先加载训练图", "fail"); return
        if self.roi_rect is None or self.roi_rect.isNull():
            self.update_status("请先绘制主ROI区域", "fail"); return
        positive_mask = self.positive_mask
        negative_mask = self.negative_mask if (self.negative_mask is not None and np.any(self.negative_mask)) else None
        if positive_mask is not None and not np.any(positive_mask):
            self.update_status("涂抹的识别区域为空 (全部被擦除), 无法探测阈值", "fail"); return

        self.update_status("正在探测阈值 (每个候选都要真实跑一遍训练 + 退化场景自匹配, 稍等)...", "running")
        self.start_timer()
        try:
            r = self.matcher.estimate_thresholds(
                self.train_image, self.roi_rect.getRect(),
                feature_num=self.create_feature_num.value(),
                positive_mask=positive_mask, negative_mask=negative_mask,
                exclusion_zones=self.exclusion_zones,
                scale_end=self.create_scale_end.value(),
                weak_ratio=self.create_weak_ratio.value())
        except (ValueError, RuntimeError) as e:
            self.update_status(f"阈值探测失败: {e}", "fail"); return
        except Exception as e:
            traceback.print_exc(); self.update_status(f"发生未知错误: {e}", "fail"); return
        finally:
            self.stop_timer()

        applied = bool(r.get('ok')) and int(r.get('features') or 0) > 0
        if applied:
            self.create_weak_thresh.setValue(round(float(r['weak_thresh']), 1))
            self.create_strong_thresh.setValue(round(float(r['strong_thresh']), 1))
            self.update_status(
                f"探测完成, 已回填阈值: 弱 {r['weak_thresh']:.1f} / 强 {r['strong_thresh']:.1f}", "success")
        else:
            self.update_status("未探测到可用的阈值组合, 请检查 ROI / 涂抹掩码", "fail")
        self._show_thresholds_dialog(r, applied)

    def _show_thresholds_dialog(self, r, applied: bool):
        """展示探测结果: 诊断文本 + 带特征点红点的 ROI 预览。"""
        dlg = QDialog(self); dlg.setWindowTitle("阈值自动探测结果")
        v = QVBoxLayout(dlg)
        title = "阈值已回填到上方输入框。" if applied else "未找到可用的阈值组合。"
        text = QLabel(title + "\n" + str(r.get('note') or ""))
        text.setWordWrap(True)
        v.addWidget(text)

        img = r.get('features_image')
        if img is not None and getattr(img, 'size', 0) > 0 and img.ndim == 3:
            preview = img
            if preview.shape[2] == 4: preview = cv2.cvtColor(preview, cv2.COLOR_BGRA2BGR)
            h, w = preview.shape[:2]
            scale = min(1.0, 520.0 / max(w, 1))
            if scale < 1.0:
                preview = cv2.resize(preview, (max(1, int(w * scale)), max(1, int(h * scale))),
                                     interpolation=cv2.INTER_AREA)
            qimg = QImage(preview.data, preview.shape[1], preview.shape[0],
                          preview.shape[2] * preview.shape[1], QImage.Format.Format_BGR888)
            lbl = QLabel(); lbl.setPixmap(QPixmap.fromImage(qimg))
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            v.addWidget(lbl)

        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        box.button(QDialogButtonBox.StandardButton.Ok).setText("关闭")
        box.accepted.connect(dlg.accept)
        v.addWidget(box)
        dlg.exec()

    # ==================================================================
    # 图像加载 / 显示 (新增: 拖放打开 + 中文路径 + 自动适配)
    # ==================================================================

    def load_image(self, mode):
        """文件对话框加载图像 (拖放打开走 open_dropped_image -> _load_image_path)。"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图像文件", "", IMAGE_FILE_FILTER)
        if not file_path: return
        self._load_image_path(file_path, mode)

    def open_dropped_image(self, file_path):
        """画布拖放落地: 按当前 Tab 决定作为训练图还是测试图。"""
        mode = 'train' if self.tabs.currentWidget() == self.train_tab else 'test'
        self._load_image_path(file_path, mode)

    def _load_image_path(self, file_path, mode):
        """加载图像并复位 ROI / 匹配ROI / 结果表, 加载后自动适配窗口。

        用 np.fromfile + imdecode 读图, 中文/带空格路径在 Windows 下同样可靠。
        """
        try:
            image = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, ValueError) as e:
            image = None
            logging.getLogger('ui').warning(f"读取图像失败 {file_path}: {e}")
        if image is None:
            self.update_status(f"无法加载图像: {os.path.basename(file_path)}", "fail"); return
        self.clear_roi()
        self.match_roi_rect = None  # 新图加载后旧匹配ROI失效
        if mode == 'train':
            self.train_image = image
            self.tabs.setCurrentWidget(self.train_tab)
            self.update_status("训练图加载成功", "success")
        else:
            self.test_image = image
            self.tabs.setCurrentWidget(self.match_tab)
            self.update_status("测试图加载成功", "success")
        h, w = image.shape[:2]
        info = f"{os.path.basename(file_path)}  |  {w} × {h} px"
        (self.img_info_train if mode == 'train' else self.img_info_test).setText(info)
        self.clear_results_table()   # 换了图, 旧的匹配结果一并作废
        self.current_cv_image = image.copy(); self.original_image_for_display = image.copy()
        self.display_image(self.current_cv_image)
        QTimer.singleShot(0, self.image_label.fit_to_window)  # 布局稳定后适配窗口

    def display_image(self, cv_img):
        if cv_img is None: self.image_label.setPixmap(QPixmap()); return
        h, w, ch = cv_img.shape; q_img = QImage(cv_img.data, w, h, 3 * w, QImage.Format.Format_BGR888)
        self.image_label.setPixmap(QPixmap.fromImage(q_img)); self.image_label.update()

    # ==================================================================
    # ROI / 排除区 / 涂抹 (逻辑与旧版一致, 入口统一到 set_drawing_mode)
    # ==================================================================

    def set_main_roi(self, rect: QRect):
        self.roi_rect = rect
        self.clear_exclusion_zones()  # 清除旧的排除区，因为它们是相对于旧ROI的
        self.positive_mask = None     # 主ROI变了, 涂抹掩码尺寸失效
        self.negative_mask = None
        x, y, w, h = rect.getRect()
        self.update_status(f"主ROI已设置: ({x},{y}) {w}×{h}", "success")
        self.image_label.update()

    def set_match_roi(self, rect: QRect):
        self.match_roi_rect = rect
        self.update_status("匹配ROI已选择, 匹配时只在该区域内找目标", "success")
        self.image_label.update()

    def start_match_roi_drawing(self):
        if self.test_image is None: self.update_status("请先加载测试图", "fail"); return
        self.set_drawing_mode('match_roi')

    def clear_match_roi(self):
        self.match_roi_rect = None
        self.update_status("匹配ROI已清除", "success")
        self.image_label.update()

    def add_exclusion_zone(self, zone_type: str, rect_tuple: Tuple[int, int, int, int]):
        self.exclusion_zones.append({'type': zone_type, 'rect': list(rect_tuple)})
        self.update_status(f"已添加一个排除区域. 总数: {len(self.exclusion_zones)}", "success")
        self.image_label.update()

    def start_roi_drawing(self):
        if self.train_image is None: self.update_status("请先加载训练图像", "fail"); return
        self.set_drawing_mode('roi')

    def start_exclusion_drawing(self, mode: str):
        if self.train_image is None: self.update_status("请先加载训练图像", "fail"); return
        if self.roi_rect is None: self.update_status("请先创建主ROI区域", "fail"); return
        self.set_drawing_mode(mode)

    def clear_roi(self):
        self.roi_rect = None
        self.exclusion_zones.clear()
        self.positive_mask = None    # ROI没了, 涂抹掩码一并作废
        self.negative_mask = None
        if self.original_image_for_display is not None:
            self.current_cv_image = self.original_image_for_display.copy()
            self.display_image(self.current_cv_image)
        self.update_status("主ROI已清除", "success")
        self.image_label.update()

    def clear_exclusion_zones(self):
        self.exclusion_zones.clear()
        self.update_status("所有排除区域已清除", "success")
        self.image_label.update()

    # ---------------- 笔刷涂抹 (识别区/排除区) ----------------

    def toggle_brush(self, mode: str):
        """兼容入口: 切换涂抹模式 (两种模式互斥), 实际逻辑统一在 set_drawing_mode。"""
        self.set_drawing_mode(mode)

    def paint_brush_stroke(self, p0, p1, erase: bool):
        """在当前涂抹模式的掩码上落笔 (图像坐标, 线段插值涂圆)。"""
        if self.roi_rect is None or self.train_image is None: return
        rx, ry, rw, rh = self.roi_rect.getRect()
        attr = 'negative_mask' if self.image_label.drawing_mode == 'brush_negative' else 'positive_mask'
        mask = getattr(self, attr)
        if mask is None:
            mask = np.zeros((rh, rw), np.uint8)
            setattr(self, attr, mask)
        radius = max(1, self.brush_size_spin.value() // 2)
        n = max(1, int(np.hypot(p1.x() - p0.x(), p1.y() - p0.y())))
        value = 0 if erase else 255
        for i in range(n + 1):
            t = i / n
            mx = int(round(p0.x() + (p1.x() - p0.x()) * t)) - rx
            my = int(round(p0.y() + (p1.y() - p0.y()) * t)) - ry
            cv2.circle(mask, (mx, my), radius, value, -1)

    def build_mask_overlay(self):
        """生成全图尺寸的 RGBA 叠加层 (绿=识别区, 红=排除区); 无涂抹时返回 None。"""
        if self.train_image is None or self.roi_rect is None: return None
        if self.positive_mask is None and self.negative_mask is None: return None
        H, W = self.train_image.shape[:2]
        ov = np.zeros((H, W, 4), np.uint8)
        x, y, w, h = self.roi_rect.getRect()
        x, y = max(0, x), max(0, y)
        w, h = min(w, W - x), min(h, H - y)
        if self.positive_mask is not None:
            m = self.positive_mask[:h, :w] > 0
            ov[y:y+h, x:x+w][m] = (0, 255, 0, 90)
        if self.negative_mask is not None:
            m = self.negative_mask[:h, :w] > 0
            ov[y:y+h, x:x+w][m] = (255, 0, 0, 110)
        return ov

    def clear_brush_masks(self):
        self.positive_mask = None
        self.negative_mask = None
        if self.image_label.drawing_mode in BRUSH_MODES:
            self.set_drawing_mode('none')
        self.update_status("涂抹掩码已清除", "success")
        self.image_label.update()

    # ==================================================================
    # 计时 / 状态栏
    # ==================================================================

    def start_timer(self): self.start_time = time.time(); self.timer.start(10)

    def stop_timer(self):
        if self.timer.isActive(): self.timer.stop()
        if self.start_time: self.time_label.setText(f"耗时 {(time.time() - self.start_time):.2f}s"); self.start_time = None

    def update_runtime(self):
        if self.start_time: self.time_label.setText(f"耗时 {(time.time() - self.start_time):.2f}s")

    def update_status(self, message, status_type):
        """状态栏: 消息常驻显示 (不再 5 秒消失), 状态灯 PASS/FAIL/RUN/READY。"""
        self.status_msg.setText(message)
        style = "color: white; padding: 2px 12px; border-radius: 9px; font-weight: 700;"
        if status_type == "success":
            self.status_pill.setText("PASS"); self.status_pill.setStyleSheet(f"background-color: #2E9E5B; {style}")
        elif status_type == "fail":
            self.status_pill.setText("FAIL"); self.status_pill.setStyleSheet(f"background-color: #D64545; {style}")
        elif status_type == "running":
            self.status_pill.setText("RUN"); self.status_pill.setStyleSheet(f"background-color: #1F6FD0; {style}")
        else:
            self.status_pill.setText("READY"); self.status_pill.setStyleSheet(f"background-color: #7A8794; {style}")

    def update_status_bar_pos(self, x, y):
        if x is not None and self.current_cv_image is not None and 0 <= y < self.current_cv_image.shape[0] and 0 <= x < self.current_cv_image.shape[1]:
            val = self.current_cv_image[y, x]
            val_str = f"({val[0]:3d},{val[1]:3d},{val[2]:3d})" if len(self.current_cv_image.shape) > 2 else f"{val:3d}"
            self.pos_label.setText(f"X:{x:04d} Y:{y:04d} | VAL:{val_str}")
        else: self.pos_label.setText("X:---- Y:---- | VAL:---")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    app = QApplication(sys.argv)
    window = TemplateMatchingApp()
    window.show()
    sys.exit(app.exec())
