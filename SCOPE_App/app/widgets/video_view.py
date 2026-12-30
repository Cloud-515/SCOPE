"""视频画布：显示带叠加层的画面，等比缩放居中。"""
from __future__ import annotations

import time

import cv2
import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .. import theme
from .common import bgr_to_qimage


class VideoView(QWidget):
    """把 BGR 帧画到窗口里（等比缩放、居中、留黑边）。

    刻意不做插值放大之外的处理：检测与绘制都已在后台线程完成，
    这里只负责把最近的画面显示出来，保证界面不拖慢检测。
    """

    def __init__(self, placeholder: str = "未开始检测", parent=None) -> None:
        super().__init__(parent)
        self._img: QImage | None = None
        self._bgr_ref = None              # 保持 QImage 引用的像素缓冲存活
        self._src_size: tuple[int, int] | None = None
        self._scale = 1.0
        self.last_set_ms = 0.0            # 最近一次 set_frame 耗时（诊断用）
        self.last_paint_ms = 0.0          # 最近一次 paintEvent 耗时（诊断用）
        self._placeholder = placeholder
        self._state_text = ""
        self._state_color = theme.DIM
        self._state_age: int | None = None
        self._state_key: tuple | None = None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(240, 135)
        self.setAutoFillBackground(False)

    # ------------------------------------------------------------ 接口
    def set_frame(self, bgr) -> None:
        if bgr is None:
            return
        t_set0 = time.perf_counter()
        if getattr(bgr, "ndim", 2) == 2:
            self._src_size = (int(bgr.shape[1]), int(bgr.shape[0]))
            self._img = bgr_to_qimage(bgr)
            self._bgr_ref = None
        else:
            # 画布是全分辨率（如 2448x2048），直接 QImage 深拷贝 + 每帧
            # Smooth 缩放会把 UI 线程拖到 >33ms，引擎只能背压丢帧。这里先按
            # 控件尺寸预缩小（只缩不放），再零拷贝包成 QImage。
            h, w = int(bgr.shape[0]), int(bgr.shape[1])
            self._src_size = (w, h)
            aw, ah = max(1, self.width()), max(1, self.height())
            scale = min(aw / max(1, w), ah / max(1, h))
            if scale < 0.999:
                tw = max(2, int(round(w * scale)))
                th = max(2, int(round(h * scale)))
                arr = cv2.resize(bgr, (tw, th),
                                 interpolation=cv2.INTER_AREA)
            else:
                arr = np.ascontiguousarray(bgr)
            self._bgr_ref = arr
            hh, ww = int(arr.shape[0]), int(arr.shape[1])
            self._img = QImage(arr.data, ww, hh, int(arr.strides[0]),
                               QImage.Format_BGR888)
        self.last_set_ms = (time.perf_counter() - t_set0) * 1000.0
        # 有新帧就说明画面是实时的，清掉“已停止/断流”角标
        self._state_text = ""
        self._state_age = None
        self._state_key = None
        self.update()

    def set_state_note(self, text: str, color: str = theme.DIM,
                       age_s: float | None = None) -> None:
        """在画面上叠加状态角标（已停止 / 已暂停 / 信号中断）。

        ``age_s`` 是最后一帧距今的秒数；只在整秒变化时重绘，避免 30Hz 空转。
        """
        age = None if age_s is None else int(max(0.0, float(age_s)))
        key = (str(text), str(color), age)
        if key == self._state_key:
            return
        self._state_key = key
        self._state_text = str(text)
        self._state_color = str(color)
        self._state_age = age
        self.update()

    def clear(self, placeholder: str | None = None) -> None:
        if placeholder is not None:
            self._placeholder = placeholder
        self._img = None
        self._bgr_ref = None
        self._src_size = None
        self._state_text = ""
        self._state_age = None
        self._state_key = None
        self.update()

    def image_size(self) -> tuple[int, int]:
        if self._src_size is not None:
            return self._src_size
        if self._img is None:
            return (0, 0)
        return (self._img.width(), self._img.height())

    def zoom(self) -> float:
        return self._scale

    # ------------------------------------------------------------ 绘制
    def paintEvent(self, event) -> None:                       # noqa: N802
        t_paint0 = time.perf_counter()
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0A0E14"))
        if self._img is None or self._img.isNull():
            painter.setPen(QColor("#9AA5B1"))
            painter.drawText(self.rect(), Qt.AlignCenter, self._placeholder)
            self.last_paint_ms = (time.perf_counter() - t_paint0) * 1000.0
            return
        area = self.rect()
        iw, ih = self._img.width(), self._img.height()
        self._scale = min(area.width() / iw, area.height() / ih)
        w, h = max(1, int(iw * self._scale)), max(1, int(ih * self._scale))
        x, y = area.x() + (area.width() - w) // 2, area.y() + (area.height() - h) // 2
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.drawImage(QRect(x, y, w, h), self._img)
        painter.setPen(QPen(QColor("#334155"), 1))
        painter.drawRect(x, y, w - 1, h - 1)
        # 左上角标注当前视图与分辨率，方便值班时确认看到的画面来源
        painter.setPen(QColor("#C9D6E3"))
        sw, sh = self._src_size or (iw, ih)
        shown_scale = (w / sw) if sw > 0 else self._scale
        painter.drawText(x + 8, y + 16,
                         f"{sw}×{sh}  {shown_scale * 100:.0f}%")
        if self._state_text:
            self._draw_state_note(painter, QRect(x, y, w, h))
        self.last_paint_ms = (time.perf_counter() - t_paint0) * 1000.0

    def _draw_state_note(self, painter: QPainter, area: QRect) -> None:
        """画面顶部居中的状态角标，明确告诉值班员“这不是实时画面”。"""
        text = self._state_text
        if self._state_age is not None:
            text = f"{text} · 最后帧 {self._state_age}s 前"
        font = QFont(self.font())
        font.setPointSize(10)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()
        text = fm.elidedText(text, Qt.ElideRight, max(40, area.width() - 40))
        tw, th = fm.horizontalAdvance(text), fm.height()
        pad_x, pad_y = 12, 7
        box_w, box_h = tw + pad_x * 2, th + pad_y * 2
        x = max(area.left() + 6, area.center().x() - box_w // 2)
        y = area.top() + 12
        box = QRect(x, y, min(box_w, area.width() - 12), box_h)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(QPen(QColor(self._state_color), 1))
        painter.setBrush(QColor(10, 14, 20, 220))
        painter.drawRoundedRect(box, 6, 6)
        painter.setPen(QColor(self._state_color))
        painter.drawText(box, Qt.AlignCenter, text)
