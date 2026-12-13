# -*- coding: utf-8 -*-
"""连续梯度形状匹配 (StegerMatching) 的模板训练 / 匹配调试界面。

界面参数与内核语义一一对应, 经 python/StegerMatcher.py 的 ShapeMatcher 原生门面 (smc_*) 下发:
  模板训练页 —— 模板参数: 决定"模板长什么样、能匹配哪些位姿", 改动后需重新训练。
      位姿搜索范围 (角度范围 / 角度步长 / 缩放范围 / 缩放步长) 与极性 (相同 / 任意 / 相反);
      匹配模式 (高精度 / 快速)、金字塔层数、最小对比度、最短边缘段、特征点数上限、
      鲁棒性自检。数值项勾选"自动"= 0, 由内核按模板图推导; 推导出的实际值以只读
      形式显示在控件旁 (训练成功 / 参数回填 / 选中模板 / 加载模板后刷新)。
  模板匹配页 —— 匹配参数: 只影响本次搜索, 不改模板。
      最小分数 / 搜索侧最小对比度 (0 = 自动按当前测试图梯度分位数推导, ADR-0003) /
      最大匹配数 / 最大重叠率 / ICP 位姿精化 / NCC 回投验证。
      角度与缩放范围属于模板参数, 匹配期不再重复指定。
"""


import csv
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
                               QDoubleSpinBox,
                               QFileDialog, QFormLayout, QFrame,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QComboBox, QLineEdit, QListWidget, QMainWindow, QMenu,
                               QPushButton, QScrollArea, QSizePolicy, QSpinBox,
                               QSplitter, QStatusBar, QStyle, QTabWidget,
                               QTableWidget, QTableWidgetItem, QToolBar,
                               QToolButton, QVBoxLayout, QWidget)

try:
    from StegerMatcher import POLARITY_NAMES, ShapeMatcher, repair_mojibake, safe_file_name
except ImportError:
    print("错误: 找不到 'StegerMatcher.py' 文件。请确保它与 StegerUI.py 在同一目录下。")
    sys.exit(1)


def excepthook(exc_type, exc_value, exc_tb):
    print(f"未捕获的主线程异常: {exc_type.__name__}: {exc_value}")
    traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.exit(1)

sys.excepthook = excepthook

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

        # 训练区域 (主ROI / 排除区 / 涂抹) 是训练图坐标上的区域, 只在画布显示训练图时叠加;
        # 匹配 ROI 同理只在显示测试图时叠加 (画布同一时刻只显示其中一张图)
        show_train = (self.main_window.canvas_kind == 'train')
        show_test = (self.main_window.canvas_kind == 'test')

        # 1. 绘制主ROI (绿色)
        if show_train and self.main_window.roi_rect and not self.main_window.roi_rect.isNull():
            pen = QPen(QColor('#2FA36B'), 2, Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            start_point_scaled = self.map_image_point_to_label(self.main_window.roi_rect.topLeft())
            end_point_scaled = self.map_image_point_to_label(self.main_window.roi_rect.bottomRight())
            if start_point_scaled is not None and end_point_scaled is not None:
                painter.drawRect(QRect(start_point_scaled, end_point_scaled).normalized())

        # 2. 绘制匹配ROI (橙色实线, 匹配时只在该区域内找目标)
        if show_test and self.main_window.match_roi_rect and not self.main_window.match_roi_rect.isNull():
            pen = QPen(QColor('#E8853A'), 2, Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            start_scaled = self.map_image_point_to_label(self.main_window.match_roi_rect.topLeft())
            end_scaled = self.map_image_point_to_label(self.main_window.match_roi_rect.bottomRight())
            if start_scaled is not None and end_scaled is not None:
                painter.drawRect(QRect(start_scaled, end_scaled).normalized())

        # 3. 绘制排除区域 (半透明红色)
        if show_train and self.main_window.roi_rect and self.main_window.exclusion_zones:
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
        overlay = self.main_window.build_mask_overlay() if show_train else None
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


class AutoParamEdit(QWidget):
    """「自动」勾选框 + 数值框 + 只读推导值显示位:
    勾选 = 0 (交内核按模板自动推导), 取消勾选 = 用数值框的值;
    set_derived() 显示内核实际推导出的数值 (只读, 不改变勾选框 / 数值框语义)。"""

    def __init__(self, lo, hi, manual_default, decimals=0, step=1.0, suffix='', tip='', parent=None):
        super().__init__(parent)
        self.auto_check = QCheckBox("自动")
        self.spin = QDoubleSpinBox() if decimals > 0 else QSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setValue(manual_default)
        self.spin.setSingleStep(step if decimals > 0 else int(step))
        if suffix:
            self.spin.setSuffix(suffix)
        if decimals > 0:
            self.spin.setDecimals(decimals)
        if tip:
            self.setToolTip(tip)
            self.auto_check.setToolTip(tip)
            self.spin.setToolTip(tip)
        self.auto_check.toggled.connect(lambda on: self.spin.setEnabled(not on))
        self.auto_check.setChecked(True)
        self.derived_label = QLabel("")
        self.derived_label.setStyleSheet("color: #2a8a6b;")
        self.derived_label.setToolTip("内核实际推导出的数值 (只读); 重新训练 / 参数回填 / 选中模板后刷新")
        self.derived_label.hide()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(self.auto_check)
        lay.addWidget(self.spin, 1)
        lay.addWidget(self.derived_label)

    def value(self):
        """0 = 自动; 否则为数值框的值 (整数框返回 int, 小数框返回 float)。"""
        return 0 if self.auto_check.isChecked() else self.spin.value()

    def set_value(self, v):
        self.auto_check.setChecked(v == 0)
        if v != 0:
            self.spin.setValue(v)

    def set_derived(self, text):
        """只读'推导值'显示位: text 为空/None 时隐藏。只改显示, 不改勾选 / 数值语义。"""
        if text is None or text == "":
            self.derived_label.clear()
            self.derived_label.hide()
        else:
            self.derived_label.setText(f"→ {text}")
            self.derived_label.show()

    def derived_text(self):
        """当前推导值显示文本 (未设置时返回空串), 供契约测试断言。
        不依赖 isVisible: 控件所在页可能处于隐藏 Tab。"""
        t = self.derived_label.text()
        return t[2:] if t else ""


class TemplateMatchingApp(QMainWindow):
    """主窗口: 左栏为「模板训练 / 模板匹配」两个参数页, 右栏为画布与结果表。

    布局:
      [主工具栏] 打开训练图 | 打开测试图 | 运行(训练/匹配) | 适配 | 1:1 | + - | 缩放% ... 关闭
      [左栏 Tab: 模板训练 / 模板匹配 (步骤化卡片, 可滚动)]  |  [模式条 + 画布 / 结果表 (垂直分隔)]
      [状态栏] 状态灯 | 最近消息 ... 耗时 | X/Y/VAL
    """

    RESULTS_TABLE_HEADERS = ["#", "类别", "得分(%)", "中心X", "中心Y", "角度(°)", "尺度",
                             "极性", "极性一致率", "ICP内点率", "NCC"]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("形状匹配 (StegerMatching) 模板训练与匹配")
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
        self.match_roi_rect = None  # 匹配阶段的有效区域 (该区域之外不搜索)
        self.panel_class_id = None   # 训练面板当前显示的是哪个模板的训练图 (None = 新加载的图)
        self.canvas_kind = None      # 画布当前显示的图: 'train' / 'test' (决定能否画训练 ROI / 匹配 ROI)
        self.matcher = ShapeMatcher()
        self.match_results = []      # 最近一次匹配的全部结果 (结果表格数据源)
        self.match_base_image = None # 叠加前的原始测试图, 用于表格选中时重绘高亮
        self.highlight_index = -1    # 表格中被选中、需要在图上高亮的结果下标
        self.class_color_map = {}
        # 模板管理器条目, 与 matcher 里已登记的类别一一对应:
        #   {'class_id', 'path' (落盘清单路径), 'train_params' (完整训练参数), 'roi', 'train_image',
        #    'positive_mask', 'negative_mask', 'exclusion_zones'}
        # 从文件载入的模板: train_image = 模板 ROI 图, roi = 整图, 模板掩膜 (若有) 作为 positive_mask,
        # 这样「参数应用到选中」可以直接在模板图上按新参数重训。
        self.template_entries = []
        self.template_paths = {}
        self.timer = QTimer(self); self.timer.timeout.connect(self.update_runtime); self.start_time = None

        self.init_ui()

    @staticmethod
    def _scroll_page(inner: QWidget) -> QWidget:
        """把参数页包进竖向滚动容器: 卡片较多, 小窗口下也能滚动看到全部参数。"""
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(inner)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(area)
        return page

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
        self.train_page = self._scroll_page(self.train_tab)
        self.match_page = self._scroll_page(self.match_tab)
        self.tabs.addTab(self.train_page, "模板训练")
        self.tabs.addTab(self.match_page, "模板匹配")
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
        self.status_msg = QLabel("就绪 - 加载训练图后按 ①→⑤ 步骤训练模板, 再到「模板匹配」页运行匹配")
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
        main_roi_layout.addWidget(self.btn_create_roi, 1)
        main_roi_layout.addWidget(self.btn_clear_roi, 1)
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
        exclusion_layout.addWidget(self.btn_add_exclude_rect, 1)
        exclusion_layout.addWidget(self.btn_add_exclude_ellipse, 1)
        exclusion_layout.addWidget(self.btn_clear_exclusions, 1)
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
        brush_layout.addWidget(self.btn_brush_positive, 1)
        brush_layout.addWidget(self.btn_brush_negative, 1)
        brush_layout.addWidget(self.btn_clear_brush, 1)
        roi_layout.addLayout(brush_layout)

        roi_tip = QLabel("排除区相对主ROI定位; 涂抹模式: 左键涂 / 右键擦 / Esc 退出")
        roi_tip.setObjectName("imgInfo")
        roi_tip.setWordWrap(True)
        roi_layout.addWidget(roi_tip)
        layout.addWidget(roi_group)

        # ③ 位姿搜索范围 (模板参数: 决定模板能匹配哪些角度 / 缩放; 改动后需重新训练)
        pose_group = QGroupBox("③ 位姿搜索范围")
        pose_layout = QFormLayout(pose_group)
        pose_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        pose_layout.setVerticalSpacing(6)
        pose_layout.setHorizontalSpacing(10)

        self.train_angle_mode = QComboBox()
        self.train_angle_mode.addItem("全角度 (自动)", 'full')
        self.train_angle_mode.addItem("不搜索旋转", 'none')
        self.train_angle_mode.addItem("自定义范围", 'custom')
        self.train_angle_mode.setToolTip(
            "全角度: 模板按 360° 旋转搜索 (自动);\n"
            "不搜索旋转: 只按「起始角」这一个角度匹配, 最快;\n"
            "自定义范围: 在 [起始角, 起始角 + 角度范围) 内搜索")
        self.train_angle_start = QDoubleSpinBox()
        self.train_angle_start.setRange(-180.0, 180.0)
        self.train_angle_start.setDecimals(1)
        self.train_angle_start.setToolTip("角度范围的起点 (度); 不搜索旋转时即模板在场景中的旋转角, 顺时针为正")
        self.train_angle_extent = QDoubleSpinBox()
        self.train_angle_extent.setRange(0.01, 360.0)
        self.train_angle_extent.setDecimals(1)
        self.train_angle_extent.setValue(20.0)
        self.train_angle_extent.setSuffix(" °")
        self.train_angle_extent.setToolTip("从起始角起搜索的角度范围 (度), 仅「自定义范围」时生效")
        self.train_angle_step = AutoParamEdit(0.01, 30.0, 1.0, decimals=2, step=0.1, suffix=" °", tip=
            "第 0 层 (原图分辨率) 的角度搜索步长 (度); 自动 = 内核按模型半径推导, 粗层按比例放大。\n"
            "调粗更快, 但目标位姿落在两个步长之间时可能漏匹配")
        self.train_scale_enable = QCheckBox("启用缩放搜索")
        self.train_scale_enable.setChecked(True)
        self.train_scale_enable.setToolTip("勾选: 在下方 [下限, 上限] 内搜索缩放; 不勾选: 只按原尺寸 (1.0) 匹配")
        scale_tip = "缩放系数 = 目标在场景中的尺寸 / 模板尺寸; 下限须不大于上限"
        self.train_scale_min = QDoubleSpinBox()
        self.train_scale_min.setRange(0.05, 20.0)
        self.train_scale_min.setDecimals(3)
        self.train_scale_min.setValue(0.9)
        self.train_scale_min.setSingleStep(0.05)
        self.train_scale_min.setToolTip(scale_tip + " (下限)")
        self.train_scale_max = QDoubleSpinBox()
        self.train_scale_max.setRange(0.05, 20.0)
        self.train_scale_max.setDecimals(3)
        self.train_scale_max.setValue(1.1)
        self.train_scale_max.setSingleStep(0.05)
        self.train_scale_max.setToolTip(scale_tip + " (上限)")
        scale_row = QWidget()
        scale_layout = QHBoxLayout(scale_row)
        scale_layout.setContentsMargins(0, 0, 0, 0)
        scale_layout.setSpacing(4)
        scale_layout.addWidget(self.train_scale_min)
        scale_layout.addWidget(QLabel("~"))
        scale_layout.addWidget(self.train_scale_max)
        self.train_scale_step = AutoParamEdit(0.001, 0.5, 0.01, decimals=3, step=0.005, tip=
            "第 0 层缩放搜索步长; 自动 = 内核按模型半径推导")
        self.train_angle_mode.currentIndexChanged.connect(self._update_pose_enabled)
        self.train_scale_enable.toggled.connect(self._update_pose_enabled)

        pose_layout.addRow("角度搜索:", self.train_angle_mode)
        pose_layout.addRow("起始角 (°):", self.train_angle_start)
        pose_layout.addRow("角度范围 (°):", self.train_angle_extent)
        pose_layout.addRow("角度步长:", self.train_angle_step)
        pose_layout.addRow("缩放搜索:", self.train_scale_enable)
        pose_layout.addRow("缩放范围:", scale_row)
        pose_layout.addRow("缩放步长:", self.train_scale_step)
        self._update_pose_enabled()
        layout.addWidget(pose_group)

        # ④ 特征与极性 (模板参数: 决定模板取哪些边缘、是否区分亮暗极性)
        feat_group = QGroupBox("④ 特征与极性")
        feat_layout = QFormLayout(feat_group)
        feat_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        feat_layout.setVerticalSpacing(6)
        feat_layout.setHorizontalSpacing(10)

        self.train_precise = QComboBox()
        self.train_precise.addItem("高精度匹配", True)
        self.train_precise.addItem("快速匹配", False)
        self.train_precise.setToolTip(
            "高精度: 特征点上限 2200, 定位更准 (默认);\n"
            "快速: 特征点上限 1200, 速度更快")
        self.train_polarity = QComboBox()
        for code, polarity_name in POLARITY_NAMES.items():
            self.train_polarity.addItem(polarity_name, code)
        self.train_polarity.setToolTip(
            "边缘极性 = 梯度方向 (由暗指向亮)。\n"
            "相同: 场景边缘极性须与模板一致, 亮暗反转的目标不匹配 (默认);\n"
            "任意: 不区分极性, 亮暗正常与反转的目标都能匹配;\n"
            "相反: 只找亮暗与模板相反的目标。")
        self.train_levels = AutoParamEdit(1, 7, 5, tip=
            "图像金字塔层数; 自动 = 按 ROI 尺寸推导 (最小边逐层减半, 直到不足 12 px, 2~7 层)。\n"
            "层数多则由粗到细搜索更快; 小模板宜少")
        self.train_min_contrast = AutoParamEdit(1.0, 255.0, 15.0, decimals=1, tip=
            "模板侧特征筛选阈值: 梯度幅值低于该值的边缘不进入模板;\n"
            "自动 = 模板梯度幅值 P90 的 40% (夹在 5~60)。调高只留强边缘, 抗噪但特征变少")
        self.train_min_edge_len = AutoParamEdit(1, 200, 10, suffix=" px", tip=
            "短于该长度的边缘段 (噪点 / 细碎纹理) 不进入模板;\n"
            "自动 = ROI 最小边 / 25, 夹在 4~16 px")
        self.train_max_points = AutoParamEdit(50, 20000, 2200, step=100, tip=
            "第 0 层最多保留的特征点数 (按梯度幅值取强者);\n"
            "自动 = 高精度匹配 2200 / 快速匹配 1200")
        self.train_robust_check = QCheckBox("启用")
        self.train_robust_check.setChecked(True)
        self.train_robust_check.setToolTip(
            "建模时把模板退化 (离焦模糊 + 降对比) 后自匹配, 检验特征是否过度依赖高对比度边缘,\n"
            "结果见「⑥ 模板信息」的鲁棒分")

        feat_layout.addRow("匹配模式:", self.train_precise)
        feat_layout.addRow("极性:", self.train_polarity)
        feat_layout.addRow("金字塔层数:", self.train_levels)
        feat_layout.addRow("最小对比度:", self.train_min_contrast)
        feat_layout.addRow("最短边缘段:", self.train_min_edge_len)
        feat_layout.addRow("特征点数上限:", self.train_max_points)
        feat_layout.addRow("鲁棒性自检:", self.train_robust_check)
        layout.addWidget(feat_group)

        # ⑤ 类别命名与保存
        class_group = QGroupBox("⑤ 类别命名与保存")
        class_layout = QFormLayout(class_group)
        class_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        class_layout.setVerticalSpacing(6)
        class_layout.setHorizontalSpacing(10)
        self.class_id_input = QLineEdit("template_model")
        self.class_id_input.setPlaceholderText("为模板指定一个类别名称")
        self.class_id_input.setToolTip("模板文件以该名称命名; 同名重训 = 替换原模板")
        self.save_dir_input = QLineEdit()
        self.save_dir_input.setPlaceholderText("模板保存目录 (留空则每次训练时选择)")
        self.btn_browse_save_dir = QPushButton("浏览…")
        self.btn_browse_save_dir.clicked.connect(self.choose_save_dir)
        save_dir_row = QWidget()
        save_dir_layout = QHBoxLayout(save_dir_row)
        save_dir_layout.setContentsMargins(0, 0, 0, 0)
        save_dir_layout.setSpacing(6)
        save_dir_layout.addWidget(self.save_dir_input, 1)
        save_dir_layout.addWidget(self.btn_browse_save_dir)
        class_layout.addRow("类别名称:", self.class_id_input)
        class_layout.addRow("保存目录:", save_dir_row)
        class_tip = QLabel("模板以「类别名.tpl.json + 类别名.tpl.png」落盘; 训练成功后自动加入「模板匹配」页的模板管理")
        class_tip.setObjectName("imgInfo")
        class_tip.setWordWrap(True)
        class_layout.addRow(class_tip)
        layout.addWidget(class_group)

        # ⑥ 模板信息 (训练 / 回填后显示内核实际采用的参数)
        report_group = QGroupBox("⑥ 模板信息")
        report_layout = QVBoxLayout(report_group)
        self.train_report = QLabel("尚未训练。训练后这里显示内核实际采用的参数 (层数 / 步长 / 对比度 / 特征点数 / 建议最小分数 / 鲁棒分)")
        self.train_report.setObjectName("imgInfo")
        self.train_report.setWordWrap(True)
        self.train_report.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        report_layout.addWidget(self.train_report)
        layout.addWidget(report_group)

        layout.addStretch()
        return tab

    def _update_pose_enabled(self):
        """按角度搜索模式 / 缩放开关启停对应输入框。"""
        mode = self.train_angle_mode.currentData()
        self.train_angle_start.setEnabled(mode != 'full')
        self.train_angle_extent.setEnabled(mode == 'custom')
        scale_on = self.train_scale_enable.isChecked()
        self.train_scale_min.setEnabled(scale_on)
        self.train_scale_max.setEnabled(scale_on)

    def choose_save_dir(self):
        directory = QFileDialog.getExistingDirectory(self, "选择模板保存目录", self.save_dir_input.text() or "")
        if directory:
            self.save_dir_input.setText(repair_mojibake(directory))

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
        btn_layout.addWidget(self.btn_add_template, 1)
        btn_layout.addWidget(self.btn_load_template_dir, 1)
        btn_layout.addWidget(self.btn_clear_templates, 1)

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
        btn_layout2.addWidget(self.btn_delete_template, 1)
        btn_layout2.addWidget(self.btn_move_up, 1)
        btn_layout2.addWidget(self.btn_move_down, 1)
        btn_layout3 = QHBoxLayout()
        btn_layout3.setSpacing(6)
        btn_layout3.addWidget(self.btn_reuse_params, 1)
        btn_layout3.addWidget(self.btn_apply_params, 1)
        template_layout.addLayout(btn_layout)
        template_layout.addLayout(btn_layout2)
        template_layout.addLayout(btn_layout3)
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
        self.btn_create_match_roi.setToolTip(
            "在测试图上拖动画框: 只保留中心落在该区域内的目标 (目标本体可以跨出区域)。\n"
            "对应匹配接口的搜索区域掩码 masks")
        self.btn_clear_match_roi = QPushButton("清除匹配ROI")
        self.btn_clear_match_roi.clicked.connect(self.clear_match_roi)
        match_roi_layout.addWidget(self.btn_create_match_roi)
        match_roi_layout.addWidget(self.btn_clear_match_roi)
        match_roi_layout.addStretch()
        img_source_layout.addWidget(self.btn_load_test_img)
        img_source_layout.addWidget(self.img_info_test)
        img_source_layout.addLayout(match_roi_layout)
        layout.addWidget(img_source_group)

        # ③ 匹配参数 (只影响本次搜索; 角度 / 缩放范围与极性由各模板的训练参数决定)
        search_group = QGroupBox("③ 匹配参数")
        search_layout = QFormLayout(search_group)
        search_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        search_layout.setVerticalSpacing(6)
        search_layout.setHorizontalSpacing(10)
        self.search_score = AutoParamEdit(1, 100, 50, suffix=" %", tip=
            "相似度得分低于该值的候选丢弃 (%);\n"
            "自动 = 各模板建模时由区分度分析给出的建议最小分数 (见模板信息)")
        self.search_min_contrast = AutoParamEdit(0.1, 255.0, 1.5, decimals=1, tip=
            "搜索图侧阈值: 梯度幅值低于该值的像素不参与评分;\n"
            "自动 = 按当前测试图第 0 层梯度分位数推导 (夹在 1.0~4.0, 噪声大的图自动抬高,\n"
            "弱光图自动降低, 同帧所有模板共享); 手动值优先。\n"
            "属匹配参数: 每次搜索可独立调整, 无需重训模板")
        self.search_num_matches = QSpinBox()
        self.search_num_matches.setRange(1, 1000)
        self.search_num_matches.setValue(1)
        self.search_num_matches.setToolTip("每个模板类别最多输出的匹配个数 (场景里有多个相同目标时调大)")
        self.max_overlap_spinbox = QDoubleSpinBox()
        self.max_overlap_spinbox.setRange(0.0, 1.0)
        self.max_overlap_spinbox.setDecimals(2)
        self.max_overlap_spinbox.setValue(0.25)
        self.max_overlap_spinbox.setSingleStep(0.05)
        self.max_overlap_spinbox.setToolTip(
            "重叠抑制: 两个候选的中心距小于「模型直径 × 该值」且角度差小于 15° 时, 只保留得分高者。\n"
            "调大抑制更弱 (1.0 = 基本不抑制), 0 = 默认 0.25")
        self.enable_icp_checkbox = QCheckBox("启用 (输出内点率 / RMSE)")
        self.enable_icp_checkbox.setToolTip(
            "对形状匹配得到的位姿再做 ICP 点到点精化 (模板边缘点 <-> 场景边缘点), 提高定位精度;\n"
            "关闭时返回形状匹配位姿, 结果里内点率显示 --")
        self.icp_max_iter = AutoParamEdit(1, 200, 20, tip="ICP 最大迭代次数; 自动 = 20")
        self.icp_max_corr_dist = AutoParamEdit(1.0, 100.0, 8.0, decimals=1, suffix=" px", tip=
            "ICP 建立对应点时允许的最大距离;\n"
            "自动 = 模型直径 / 16, 夹在 4~15 px")
        self.icp_min_fitness = AutoParamEdit(0.05, 1.0, 0.70, decimals=2, step=0.05, tip=
            "ICP 结果内点率 (找到场景对应点的模板边缘点占比) 低于该值时不采纳精化位姿,\n"
            "结果保留形状匹配位姿; 自动 = 0.70")
        self.enable_icp_checkbox.toggled.connect(self._update_icp_enabled)
        self.enable_ncc_checkbox = QCheckBox("启用 (输出 NCC 值)")
        self.enable_ncc_checkbox.setToolTip(
            "把模板 ROI 按命中位姿回投到场景, 计算灰度归一化互相关 (NCC), 作为形状得分的补充校验;\n"
            "只计算并输出, 不剔除结果")
        self.show_features_checkbox = QCheckBox("在结果图上叠加特征点 (仅影响显示)")
        self.result_font_size = QDoubleSpinBox()
        self.result_font_size.setRange(0.3, 2.0)
        self.result_font_size.setValue(0.5)
        self.result_font_size.setSingleStep(0.1)
        self.result_font_size.setToolTip("结果图上类别/得分标注的字号 (类似 C# 工具的「显示字号」)")

        search_layout.addRow("最小分数:", self.search_score)
        search_layout.addRow("搜索侧最小对比度:", self.search_min_contrast)
        search_layout.addRow("最大匹配数:", self.search_num_matches)
        search_layout.addRow("最大重叠率:", self.max_overlap_spinbox)
        search_layout.addRow("ICP 位姿精化:", self.enable_icp_checkbox)
        search_layout.addRow("  最大迭代次数:", self.icp_max_iter)
        search_layout.addRow("  对应点最大距离:", self.icp_max_corr_dist)
        search_layout.addRow("  最小内点率:", self.icp_min_fitness)
        search_layout.addRow("NCC 回投验证:", self.enable_ncc_checkbox)
        search_layout.addRow("结果标注字号:", self.result_font_size)
        search_layout.addRow("特征点叠加:", self.show_features_checkbox)
        self._update_icp_enabled(False)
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
        # 训练 ROI / 排除区 / 涂抹是训练图坐标上的区域, 画布正显示测试图时不允许画
        if mode in need_train and self.canvas_kind != 'train':
            self.update_status("画布当前显示的不是训练图, 请先切到「模板训练」页加载训练图或回填模板", "fail")
            self._sync_mode_actions()
            return
        if mode in need_roi and self.roi_rect is None:
            self.update_status("请先创建主ROI区域, 该操作只在主ROI内有效", "fail")
            self._sync_mode_actions()
            return
        if mode == 'match_roi' and (self.test_image is None or self.canvas_kind != 'test'):
            self.update_status("画布当前显示的不是测试图, 请先在「模板匹配」页加载测试图", "fail")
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
        is_train = self.tabs.currentWidget() is self.train_page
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

    def _update_icp_enabled(self, on):
        """ICP 精化关闭时, 三个 ICP 子参数一并置灰。"""
        for widget in (self.icp_max_iter, self.icp_max_corr_dist, self.icp_min_fitness):
            widget.setEnabled(on)

    def _get_entry(self, class_id):
        return next((e for e in self.template_entries if e['class_id'] == class_id), None)

    def _register_entry(self, class_id, path, train_params, roi=None, train_image=None,
                        positive_mask=None, negative_mask=None, exclusion_zones=None):
        """把已在句柄中的模板登记进模板管理器; 同名条目用新信息覆盖 (同名重训 = 替换)。"""
        entry = {
            'class_id': class_id, 'path': path,
            'train_params': dict(train_params) if train_params else None,
            'roi': tuple(roi) if roi else None,
            'train_image': None if train_image is None else train_image.copy(),
            'positive_mask': None if positive_mask is None else positive_mask.copy(),
            'negative_mask': None if negative_mask is None else negative_mask.copy(),
            'exclusion_zones': list(exclusion_zones or []),
        }
        index = next((i for i, e in enumerate(self.template_entries) if e['class_id'] == class_id), None)
        if index is None:
            self.template_entries.append(entry)
            self.template_list_widget.addItem(class_id)
        else:
            self.template_entries[index] = entry
        self.template_paths[class_id] = path
        return entry

    def _load_template_file(self, path):
        """加载模板文件并登记, 返回 class_id。

        接受本门面的 *.tpl.json, 以及旧版门面 (sbm_* 兼容层) 训练出的 *.yaml / *.info.json。
        从文件载入的模板: 训练图 = 模板 ROI 图, ROI = 整图, 模板掩膜 (若有) 作为正向涂抹掩码,
        这样「参数应用到选中」可以直接在模板图上按新参数重训。
        """
        class_id = self.matcher.load(path)
        crop, mask = self.matcher.get_template_image(class_id)
        h, w = crop.shape[:2]
        self._register_entry(class_id, path, self.matcher.get_train_params(class_id),
                             roi=(0, 0, w, h), train_image=cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR),
                             positive_mask=None if mask is None else mask.copy())
        self._show_train_report(class_id)   # 加载模板后同样刷新推导值显示 (ADR-0003)
        return class_id

    def _format_train_params(self, p):
        """训练参数字典 -> 一行可读文本 (自动项只列出显式指定的)。"""
        if not p:
            return "(未记录训练参数)"
        extent = float(p['angle_extent'])
        if extent < 0:
            angle = "全角度"
        elif extent == 0:
            angle = f"不搜索旋转 (起始角 {float(p['angle_start']):g}°)"
        else:
            angle = f"角度 [{float(p['angle_start']):g}, {float(p['angle_start']) + extent:g})°"
        scale = ("缩放 %.3g~%.3g" % (float(p['scale_min']), float(p['scale_max']))
                 if p['use_scale'] else "不搜索缩放")
        parts = [angle, scale, "极性 " + POLARITY_NAMES.get(int(p['polarity']), "?"),
                 "高精度" if p['precise'] else "快速"]
        named = (('angle_step', "角度步长 %.3g°"), ('scale_step', "缩放步长 %.4g"),
                 ('num_levels', "层数 %d"), ('min_contrast', "对比度 %.3g"),
                 ('min_edge_len', "边缘段 %dpx"), ('max_points', "特征点 %d"))
        parts += [fmt % p[key] for key, fmt in named if p.get(key)]
        return " | ".join(parts)

    # 推导值显示位: 控件 -> (取值函数, 格式)。角度 / 缩放范围是"区间"而非单点数值,
    # 不在推导值里 (走模板信息/范围查询); 0 仍表示自动, 勾选状态不会被回填改变。
    _DERIVED_SPECS = None      # __init__ 后填充 (需要控件已创建)

    def _derived_specs(self):
        if self._DERIVED_SPECS is None:
            self._DERIVED_SPECS = (
                (self.train_levels,      lambda i: f"{i['levels']} 层"),
                (self.train_angle_step,  lambda i: f"{i['angle_step0']:.3g}°"),
                (self.train_scale_step,  lambda i: f"{i['scale_step0']:.4g}"),
                (self.train_min_contrast, lambda i: f"{i['min_contrast']:.1f}"
                                                 + (" (自动)" if i['min_contrast_auto'] else "")),
                (self.train_min_edge_len, lambda i: f"{i['min_edge_len']} px"
                                                 + (" (自动)" if i['min_edge_len_auto'] else "")),
                (self.train_max_points,  lambda i: f"{i['max_points_l0']}"),
                (self.search_score,      lambda i: f"{i['suggest_min_score'] * 100.0:.0f}%"
                                                 + (f" (鲁棒 {i['robust_score']:.2f})" if i['robust_score'] >= 0 else "")),
                (self.search_min_contrast, lambda i: f"{i['search_min_contrast']:.2f}"),
            )
        return self._DERIVED_SPECS

    def _update_derived(self, class_id):
        """把内核实际推导出的数值回填到各「自动」控件的只读显示位。

        刷新点: 训练成功 / 「参数回填」 / 模板列表选中变化 / 加载模板 / 匹配后
        (搜索侧阈值随每次搜索刷新为实际采用值)。只改显示, 不改勾选 / 数值语义。"""
        try:
            info = self.matcher.get_template_info(class_id)
        except (KeyError, RuntimeError):
            for w, _fmt in self._derived_specs():
                w.set_derived(None)
            return
        for w, fmt in self._derived_specs():
            w.set_derived(fmt(info))

    def _show_train_report(self, class_id):
        """「⑥ 模板信息」: 内核建模后实际采用的参数 (自动项的推导结果)。"""
        try:
            info = self.matcher.get_template_info(class_id)
        except KeyError:
            self.train_report.setText("尚未训练。训练后这里显示内核实际采用的参数 (层数 / 步长 / 对比度 / 特征点数 / 建议最小分数 / 鲁棒分)")
            return
        self.train_report.setText(
            f"模板 '{class_id}'\n"
            f"训练参数: {self._format_train_params(self.matcher.get_train_params(class_id))}\n"
            f"金字塔 {info['levels']} 层 | 角度步长 {info['angle_step0']:.3g}° (顶层 {info['angle_step_top']:.3g}°)"
            f" | 缩放步长 {info['scale_step0']:.4g}\n"
            f"最小对比度 {info['min_contrast']:.1f} | 最短边缘段 {info['min_edge_len']} px"
            f" | 第 0 层特征点 {info['points_l0']} / 上限 {info['max_points_l0']}\n"
            f"模型直径 {info['diameter']:.0f} px | 极性 {POLARITY_NAMES.get(info['polarity'], '?')}\n"
            f"搜索侧阈值 {info['search_min_contrast']:.2f} (最近一次搜索实际采用; 训练后未匹配时 = 内部回退 1.5)\n"
            f"建议最小分数 {info['suggest_min_score'] * 100.0:.0f}% | 鲁棒分 {info['robust_score']:.3f}"
            + ("" if info['robust_score'] >= 0 else " (未计算)"))
        self._update_derived(class_id)   # 同步刷新各「自动」控件的推导值显示位

    def _push_entry_params(self, class_id, switch_tab=False):
        """把某条模板的训练参数 / 训练图 / ROI / 涂抹铺回训练面板 (「参数回填」按钮入口)。"""
        entry = self._get_entry(class_id)
        params = (entry or {}).get('train_params') or self.matcher.get_train_params(class_id)
        self.set_train_params(params)
        self.class_id_input.setText(class_id)
        if entry is not None and entry['train_image'] is not None:
            self.train_image = entry['train_image'].copy()
            self.panel_class_id = class_id
            self.original_image_for_display = self.train_image.copy()
            self.current_cv_image = self.train_image.copy()
            self.roi_rect = QRect(*entry['roi']) if entry['roi'] else None
            self.exclusion_zones = list(entry['exclusion_zones'])
            self.positive_mask = None if entry['positive_mask'] is None else entry['positive_mask'].copy()
            self.negative_mask = None if entry['negative_mask'] is None else entry['negative_mask'].copy()
            h, w = self.train_image.shape[:2]
            self.img_info_train.setText(f"已回填模板 '{class_id}' 的训练图 | {w} × {h} px")
            self.canvas_kind = 'train'
            self.clear_results_table()   # 画布换成训练图, 旧的匹配结果不再对应
            self.display_image(self.current_cv_image)
            QTimer.singleShot(0, self.image_label.fit_to_window)
        self._show_train_report(class_id)
        if switch_tab:
            self.tabs.setCurrentWidget(self.train_page)

    def on_template_selection_changed(self):
        """模板列表选中项 = 匹配时的类别过滤 (全不选 = 全部); 这里只回显该模板的信息。"""
        items = self.template_list_widget.selectedItems()
        if not items:
            self.template_info_label.setText("未选择模板 (匹配全部类别)")
            for w, _fmt in self._derived_specs():
                w.set_derived(None)   # 无选中模板: 推导值显示一并清空
            return
        class_id = items[0].text()
        parts = [f"类别: {class_id}"]
        entry = self._get_entry(class_id)
        if entry is not None:
            parts.append("训练参数: " + self._format_train_params(entry['train_params']))
        try:
            info = self.matcher.get_template_info(class_id)
            parts.append(f"金字塔 {info['levels']} 层 | 角度步长 {info['angle_step0']:.3g}°"
                         f" | 特征点 {info['points_l0']} | 建议最小分数 {info['suggest_min_score'] * 100.0:.0f}%")
        except KeyError:
            pass
        self.template_info_label.setText("\n".join(parts))
        self._update_derived(class_id)   # 模板选中变化: 刷新推导值显示 (ADR-0003)

    def reuse_selected_template_params(self):
        """按钮入口：切到训练面板并回填选中模板的参数。"""
        items = self.template_list_widget.selectedItems()
        if not items:
            self.update_status("请先选择一个模板类别", "fail"); return
        class_id = items[0].text()
        self._push_entry_params(class_id, switch_tab=True)
        self.update_status(f"已回填模板 '{class_id}' 的训练参数", "success")

    def add_template_class(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "选择一个或多个模板文件", "",
            "模板文件 (*.tpl.json *.yaml *.info.json);;形状匹配模板 (*.tpl.json);;"
            "旧版模板 (*.yaml *.info.json);;所有文件 (*)")
        if not file_paths: return
        added, failed = [], []
        for file_path in file_paths:
            try:
                added.append(self._load_template_file(file_path))
            except Exception as e:
                failed.append(f"{os.path.basename(file_path)}: {e}"); traceback.print_exc()
        if added:
            self.update_status(f"已加载 {len(added)} 个模板类别: {', '.join(added)}"
                               + (f" | 失败: {'; '.join(failed)}" if failed else ""),
                               "fail" if failed else "success")
        elif failed:
            self.update_status(f"添加失败: {'; '.join(failed)}", "fail")

    def load_template_dir(self):
        """「载入模板目录」: 目录里每个 *.tpl.json 作为一个类别加载; 旧版模板需 *.yaml 与同名 info.json 齐备。"""
        directory = QFileDialog.getExistingDirectory(self, "选择模板目录 (含 *.tpl.json, 或旧版 *.yaml + info.json)")
        if not directory: return
        added, skipped = [], []
        for name in sorted(os.listdir(directory)):
            path = os.path.join(directory, name)
            low = name.lower()
            if low.endswith(".tpl.json"):
                pass
            elif low.endswith(".yaml"):
                if not os.path.exists(os.path.splitext(path)[0] + ".info.json"):
                    skipped.append(f"{name} (缺少同名 info.json)"); continue
            else:
                continue
            try:
                added.append(self._load_template_file(path))
            except Exception as e:
                skipped.append(f"{name} ({e})"); traceback.print_exc()
        msg = f"已从目录载入 {len(added)} 个模板类别" if added else "目录中没有可加载的模板"
        if skipped: msg += f" | 跳过: {', '.join(skipped)}"
        self.update_status(msg, "success" if added else "fail")

    def delete_selected_templates(self):
        """删除选中的类别: 内核支持按模板 id 移除, 其余模板不受影响。"""
        ids = [item.text() for item in self.template_list_widget.selectedItems()]
        if not ids:
            self.update_status("请先在模板列表中选择要删除的类别", "fail"); return
        for class_id in ids:
            self.matcher.remove(class_id)
            self.class_color_map.pop(class_id, None)
        self.template_entries = [e for e in self.template_entries if e['class_id'] not in ids]
        self.template_paths = {e['class_id']: e['path'] for e in self.template_entries}
        self.template_list_widget.clear()
        for entry in self.template_entries:
            self.template_list_widget.addItem(entry['class_id'])
        self.template_info_label.setText("未选择模板 (匹配全部类别)")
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
        self.template_info_label.setText("未选择模板 (匹配全部类别)")
        self.clear_results_table()
        self.update_status("所有模板已清空", "success")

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
        """把匹配结果填入表格 (顺序与预览图中绘制顺序一致, 按得分降序)。"""
        table = self.results_table
        self.match_results = list(results)
        self.match_base_image = self.test_image.copy() if self.test_image is not None else None
        table.blockSignals(True)
        table.setRowCount(0)
        polarity_text = {1: "+1 相同", -1: "-1 相反", 0: "0 无法判断"}
        for idx, m in enumerate(self.match_results):
            row = table.rowCount(); table.insertRow(row)
            fitness = float(m.get('icp_fitness', -1.0))
            icp_applied = bool(m.get('icp_applied'))
            fit_text = "--" if fitness < 0 else f"{fitness:.3f}" + ("" if icp_applied else " (未采纳)")
            ncc = float(m.get('ncc', -2.0))
            agreement = float(m.get('polarity_agreement', -1.0))
            polarity = int(m.get('polarity', 0))
            cells = [
                str(idx + 1),
                str(m.get('class_id', '')),
                f"{float(m.get('score', 0.0)) * 100.0:.1f}",
                f"{float(m.get('x', 0.0)):.1f}",
                f"{float(m.get('y', 0.0)):.1f}",
                f"{float(m.get('angle', 0.0)):.2f}",
                f"{float(m.get('scale', 1.0)):.3f}",
                polarity_text.get(polarity, str(polarity)),
                f"{agreement:.2f}" if agreement >= 0 else "--",
                fit_text,
                f"{ncc:.3f}" if ncc > -1.5 else "--",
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
                if col == 7:  # 极性: 相同绿 / 相反橙 / 无法判断灰
                    item.setForeground(QColor(0, 130, 0) if polarity > 0 else
                                      (QColor(190, 120, 0) if polarity < 0 else QColor(120, 120, 120)))
                if col == 9 and fitness >= 0 and (fitness < 0.5 or not icp_applied):
                    item.setForeground(QColor(200, 0, 0))   # ICP 内点率偏低 / 未采纳标红
                table.setItem(row, col, item)
            table.setRowHeight(row, 22)
        table.blockSignals(False)
        self.highlight_index = -1
        self._set_results_group_title(len(self.match_results))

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
        self.update_status("开始匹配...", "running"); self.start_timer()
        try:
            # 类别过滤: 取模板列表中选中的项; 一个都不选 = 匹配全部已加载类别
            selected_classes = [item.text() for item in self.template_list_widget.selectedItems()]
            # 匹配ROI -> 搜索区域掩码 (非 0 = 可搜索): 只保留中心落在区域内的目标, 不屏蔽梯度
            match_mask = None
            if self.match_roi_rect and not self.match_roi_rect.isNull():
                match_mask = np.zeros(self.test_image.shape[:2], np.uint8)
                mx, my, mw, mh = self.match_roi_rect.getRect()
                match_mask[max(0, my):my+mh, max(0, mx):mx+mw] = 255
            # 匹配参数只描述搜索行为; 角度 / 缩放范围与极性随各模板的训练参数
            results = self.matcher.match(
                self.test_image, selected_classes or None, masks=match_mask,
                min_score=self.search_score.value() / 100.0,
                search_min_contrast=self.search_min_contrast.value(),
                max_matches=self.search_num_matches.value(),
                max_overlap=self.max_overlap_spinbox.value(),
                use_icp=self.enable_icp_checkbox.isChecked(),
                icp_max_iter=self.icp_max_iter.value(),
                icp_max_corr_dist=self.icp_max_corr_dist.value(),
                icp_min_fitness=self.icp_min_fitness.value(),
                verify_ncc=self.enable_ncc_checkbox.isChecked(),
            )
            # 先记录原始测试图, 再把结果同时画到预览图并填进下方表格 (数据同源)
            display_img = self.draw_multiclass_results(self.test_image, results,
                                                       self.search_num_matches.value(),
                                                       font_scale=self.result_font_size.value())
            self.current_cv_image = display_img; self.display_image(self.current_cv_image)
            self.canvas_kind = 'test'
            self.populate_results_table(results)
            if results:
                # 匹配完成后, 把本次搜索实际采用的搜索侧阈值刷到推导值显示位 (ADR-0003)
                self._update_derived(results[0]['class_id'])
                self.update_status(f"匹配完成, 找到 {len(results)} 个目标", "success")
            else:
                self.update_status("未找到匹配目标", "success")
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

        show_features = self.show_features_checkbox.isChecked()
        for i, match in enumerate(results):
            if i >= max_matches_to_draw:
                break

            highlighted = (i == highlight_index)
            class_id = match['class_id']
            color = self.get_class_color(class_id)
            if highlighted:
                color = (0, 255, 255)  # BGR 黄色: 表格选中行 -> 加粗框 + 黄色标签
            score = match.get('score', 0.0) * 100.0
            angle = match.get('angle', 0.0)
            center_x = match.get('x', 0.0)
            center_y = match.get('y', 0.0)
            fitness = float(match.get('icp_fitness', -1.0))
            polarity = int(match.get('polarity', 0))

            # 外框 = 模板 ROI 四角按命中位姿 (旋转 / 缩放) 投到场景; 没有外框信息则跳过
            box = match.get('box_points')
            if not box or len(box) < 4:
                continue
            points = np.array(box, dtype=np.int32)
            cv2.polylines(display_img, [points], isClosed=True, color=color, thickness=3 if highlighted else 2)
            # 使用外框最上方的点作为文本绘制位置
            text_pos = tuple(points[np.argmin(points[:, 1])])

            # 标签：#序号 | 类别 | 得分 | 角度 | 尺度 | 极性 (+1 同模板 / -1 相反) | ICP内点率 | 中心坐标
            # 序号与结果表的「#」列一致; cv2.putText 只支持 ASCII, 中文类别名按字符替换成 '?'
            fit_text = f"F:{fitness:.2f}" if fitness >= 0 else "F:--"
            label_text = (f"#{i + 1} {class_id.encode('ascii', 'replace').decode('ascii')} | {score:.1f}%"
                          f" | A:{angle:.2f} | S:{match.get('scale', 1.0):.3f} | P:{polarity:+d} | {fit_text}"
                          f" | ({center_x:.1f},{center_y:.1f})")
            cv2.putText(display_img, label_text, (text_pos[0], text_pos[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2)
            # 中心十字 (与 C# 工具一致: 框指出姿态, 十字指出定位中心)
            cv2.drawMarker(display_img, (int(center_x), int(center_y)), color,
                           cv2.MARKER_CROSS, max(6, int(12 * font_scale * 2)), 2)

            # 特征点（红色小点）: 模板第 0 层特征点按命中位姿投到场景
            if show_features and match.get('matched_features'):
                for point in match['matched_features']:
                    cv2.circle(display_img, (int(point[0]), int(point[1])), 1, (0, 0, 255), -1)

        return display_img

    # ==================================================================
    # 训练执行 / 参数应用
    # ==================================================================

    def collect_train_params(self):
        """训练面板当前值 -> ShapeMatcher.train 的训练参数字典 (勾选「自动」的项为 0)。

        搜索侧最小对比度不在此处: 自 ADR-0003 起属匹配参数 (见 collect_match_params
        与匹配页的 search_min_contrast 控件)。"""
        mode = self.train_angle_mode.currentData()
        return {
            'num_levels': self.train_levels.value(),
            'angle_start': self.train_angle_start.value(),
            'angle_extent': {'full': -1.0, 'none': 0.0, 'custom': self.train_angle_extent.value()}[mode],
            'angle_step': self.train_angle_step.value(),
            'use_scale': self.train_scale_enable.isChecked(),
            'scale_min': self.train_scale_min.value(),
            'scale_max': self.train_scale_max.value(),
            'scale_step': self.train_scale_step.value(),
            'polarity': self.train_polarity.currentData(),
            'min_contrast': self.train_min_contrast.value(),
            'min_edge_len': self.train_min_edge_len.value(),
            'max_points': self.train_max_points.value(),
            'precise': self.train_precise.currentData(),
            'robust_check': self.train_robust_check.isChecked(),
        }

    def collect_match_params(self):
        """匹配页当前值 -> ShapeMatcher.match 的匹配参数字典 (勾选「自动」的项为 0)。"""
        return {
            'search_min_contrast': self.search_min_contrast.value(),
        }

    def set_train_params(self, p):
        """训练参数字典 -> 训练面板控件。"""
        extent = float(p['angle_extent'])
        mode = 'full' if extent < 0 else ('none' if extent == 0 else 'custom')
        self.train_angle_mode.setCurrentIndex(self.train_angle_mode.findData(mode))
        self.train_angle_start.setValue(float(p['angle_start']))
        self.train_angle_extent.setValue(extent if mode == 'custom' else 20.0)
        self.train_angle_step.set_value(p['angle_step'])
        self.train_scale_enable.setChecked(bool(p['use_scale']))
        self.train_scale_min.setValue(float(p['scale_min']) or 0.9)
        self.train_scale_max.setValue(float(p['scale_max']) or 1.1)
        self.train_scale_step.set_value(p['scale_step'])
        self.train_polarity.setCurrentIndex(self.train_polarity.findData(int(p['polarity'])))
        self.train_levels.set_value(p['num_levels'])
        self.train_min_contrast.set_value(p['min_contrast'])
        self.train_min_edge_len.set_value(p['min_edge_len'])
        self.train_max_points.set_value(p['max_points'])
        self.train_precise.setCurrentIndex(self.train_precise.findData(bool(p['precise'])))
        self.train_robust_check.setChecked(bool(p['robust_check']))
        self._update_pose_enabled()

    def _train_panel_masks(self):
        """画布上当前的涂抹掩码 (负向掩码全 0 视为未使用)。"""
        positive = self.positive_mask
        negative = self.negative_mask if (self.negative_mask is not None and np.any(self.negative_mask)) else None
        return positive, negative

    def apply_params_to_selected(self):
        """把训练面板当前参数 (含 ROI / 涂抹 / 排除区) 应用到选中模板: 立即重训替换, 已落盘的同步重写文件。"""
        items = self.template_list_widget.selectedItems()
        if not items:
            self.update_status("请先选择一个模板类别", "fail"); return
        class_id = items[0].text()
        entry = self._get_entry(class_id)
        if entry is None or entry['train_image'] is None:
            self.update_status("该类别没有可用的训练图, 无法改参重训", "fail"); return
        params = self.collect_train_params()
        # 训练面板正显示该模板的训练图: ROI / 涂抹 / 排除区以面板为准; 否则只换参数, 区域信息沿用模板自己的
        same_image = (self.panel_class_id == class_id)
        if same_image:
            roi = self.roi_rect.getRect() if (self.roi_rect and not self.roi_rect.isNull()) else entry['roi']
            positive_mask, negative_mask = self._train_panel_masks()
            exclusion_zones = self.exclusion_zones
        else:
            roi, positive_mask, negative_mask = entry['roi'], entry['positive_mask'], entry['negative_mask']
            exclusion_zones = entry['exclusion_zones']
        if positive_mask is not None and not np.any(positive_mask):
            self.update_status("涂抹的识别区域为空 (全部被擦除), 无法训练", "fail"); return
        self.update_status(f"正在按新参数重训 '{class_id}'...", "running"); self.start_timer()
        try:
            # 同名重训 = 替换: 新模板创建失败时旧模板仍保留在句柄里
            self.matcher.train(entry['train_image'], roi, class_id, params,
                               exclusion_zones=exclusion_zones,
                               positive_mask=positive_mask, negative_mask=negative_mask)
            path = None
            if entry.get('path'):
                path = self.matcher.save(class_id, os.path.dirname(entry['path']))
            self._register_entry(class_id, path, params, roi, entry['train_image'],
                                 positive_mask, negative_mask, exclusion_zones)
            if not same_image:
                self._push_entry_params(class_id)   # 把重训的模板铺到训练面板
            self._show_train_report(class_id)
            self.on_template_selection_changed()
            self.update_status(f"已按新参数重训 '{class_id}'"
                               + (f", 已更新 {os.path.basename(path)}" if path else ""), "success")
        except (ValueError, RuntimeError) as e:
            self.update_status(f"重训失败, 仍沿用原模板: {e}", "fail")
        except Exception as e:
            traceback.print_exc(); self.update_status(f"发生未知错误: {e}", "fail")
        finally: self.stop_timer()

    def train_template(self):
        if self.train_image is None: self.update_status("请先加载训练图", "fail"); return
        if self.roi_rect is None or self.roi_rect.isNull(): self.update_status("请先绘制ROI", "fail"); return
        class_id = repair_mojibake(self.class_id_input.text().strip())
        if not class_id: self.update_status("请输入类别名称 (Class ID)", "fail"); return
        base_name = safe_file_name(class_id)
        if base_name != class_id:
            self.update_status(f"类别名含非法字符, 将以 '{base_name}' 命名模板文件", "running")
        save_dir = repair_mojibake(self.save_dir_input.text().strip())
        if not save_dir:
            # 未指定保存目录: 每次训练时选择 (取消 = 放弃训练)
            save_dir = QFileDialog.getExistingDirectory(self, "选择模板保存目录", "")
            if not save_dir: self.update_status("训练已取消", "success"); return
            save_dir = repair_mojibake(save_dir)  # 修复中文目录名可能被 ANSI 层转码成乱码的问题
        x, y, w, h = self.roi_rect.getRect()
        positive_mask, negative_mask = self._train_panel_masks()
        # 正向掩码全被擦光 = 没有任何区域参与训练, 直接拒绝
        if positive_mask is not None and not np.any(positive_mask):
            self.update_status("涂抹的识别区域为空 (全部被擦除), 无法训练", "fail"); return

        self.update_status("开始训练...", "running"); self.start_timer()
        try:
            train_params = self.collect_train_params()
            result = self.matcher.train(
                self.train_image, self.roi_rect.getRect(), class_id, train_params, save_dir=save_dir,
                exclusion_zones=self.exclusion_zones,
                positive_mask=positive_mask, negative_mask=negative_mask)
            # 训练即登记: 模板已经在句柄里, 这里只需登记进模板管理器 (不必再从文件重新加载)
            self._register_entry(class_id, result.get('path'), train_params, (x, y, w, h),
                                 self.train_image, positive_mask, negative_mask, self.exclusion_zones)
            self.panel_class_id = class_id
            self._show_train_report(class_id)
            # 先清结果表(会把预览图还原成原始训练图), 再叠加特征点预览,
            # 否则 clear_results_table 会把刚贴上去的特征点抹掉
            self.clear_results_table()
            self.current_cv_image = self.original_image_for_display.copy()
            self.current_cv_image[y:y+h, x:x+w] = result['features_image']
            self.display_image(self.current_cv_image)
            files = os.path.basename(result['path']) if result.get('path') else "未落盘"
            self.update_status(f"训练成功: {self._format_train_params(train_params)} | {files}", "success")
        except (ValueError, RuntimeError) as e: self.update_status(f"训练失败: {e}", "fail")
        except Exception as e: traceback.print_exc(); self.update_status(f"发生未知错误: {e}", "fail")
        finally: self.stop_timer()

    def run_process(self):
        if self.tabs.currentWidget() is self.train_page: self.train_template()
        else: self.match_template()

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
        mode = 'train' if self.tabs.currentWidget() is self.train_page else 'test'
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
        self.match_roi_rect = None  # 新图加载后旧匹配ROI失效
        self.canvas_kind = mode
        if mode == 'train':
            self.clear_roi()         # 换了训练图: 旧 ROI / 排除区 / 涂抹随之失效 (加载测试图不动训练面板的区域)
            self.train_image = image
            self.panel_class_id = None
            self.tabs.setCurrentWidget(self.train_page)
            self.update_status("训练图加载成功", "success")
        else:
            self.test_image = image
            self.tabs.setCurrentWidget(self.match_page)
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
