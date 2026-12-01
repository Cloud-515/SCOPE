"""主程序配置页里的区域画布（Qt 原生，不依赖 tkinter）。

职责
----
* 显示参考帧或试跑画面，并叠加配置台里的区域框；
* 左键拖框体=移动、拖手柄=缩放、点空白=新建、Ctrl/Alt+拖=作业区/排除区；
* 滚轮以光标为中心缩放、中键平移、双击放大/复位；
* 与 ``scope.region_edit`` 共用同一套几何算法，保证和独立配置台行为一致。

坐标：区域点始终是**参考帧原始像素**；试跑画面通过快照里冻结的
``tracker_M`` / ``H_board`` 做逆映射，暂停时画面不动、映射也不变。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QImage, QPainter, QPen,
                           QPolygonF)
from PySide6.QtWidgets import QWidget

from scope.region_edit import (apply_handle_drag, as_points, bbox,
                               frame_points_to_ref, handle_points,
                               point_in_polygon, polygon_area,
                               rect_points_to_ref, ref_points_to_frame,
                               ref_points_to_rect, sanitize_points,
                               translate_points)
from scope.studio_core import Region, StudioConfig

from .. import theme

HANDLE_HIT = 10.0
EDGE_HIT = 7.0
SMALL_BOX_PX = 40.0
MAX_VIEW_SCALE = 2.5


def _rgb(bgr) -> QColor:
    return QColor(int(bgr[2]), int(bgr[1]), int(bgr[0]))


def _bgr_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class RegionCanvas(QWidget):
    """可拖拽的区域画布。"""

    selectionChanged = Signal(object)          # Region | None
    objectSelected = Signal(str)               # "region" / "work" / ""
    editCommitted = Signal(object, list, list)  # region, old_points, new_points
    regionCreated = Signal(object)             # Region
    workAreaEdited = Signal(list, list)        # old_points, new_points
    workAreaChanged = Signal()
    statusMessage = Signal(str)
    pauseRequested = Signal()
    refreshRequested = Signal()
    undoRequested = Signal()
    redoRequested = Signal()
    deleteRequested = Signal(object)
    planePointAdded = Signal(list)             # [x, y]
    viewChanged = Signal(float)                # 当前缩放比例

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(520, 320)
        self.setAutoFillBackground(False)

        self.cfg: Optional[StudioConfig] = None
        self.selected: Optional[Region] = None
        self.selected_kind: Optional[str] = None   # "region" | "work"
        self.image: Optional[QImage] = None
        self.image_size = (0, 0)
        self.ref_size = (0, 0)
        self.mode = "ref"
        self.scale = 1.0
        self.offset = QPointF(0.0, 0.0)
        self.auto_fit = True
        self.states: dict = {}
        self.only: Optional[set] = None
        self.tryrun = False
        self.paused = False
        self.edit_locked = False
        self.plane_mode = False
        self.plane_pts: list = []
        self.show_legend = True

        # 试跑快照的冻结映射
        self.tracker_M = None
        self.tracker_scale = 0.5
        self.H_board = None

        self._drag = None
        self._rubber = None
        self._pan = None
        self._hover_handle = None
        self._selecting = False
        self._current_gid = None
        self._frozen = None       # 按下瞬间冻结的 (mode, M, scale, H)，防止拖拽中换帧导致坐标漂移
        self._has_snapshot = False

    # ------------------------------------------------------------ 数据接口
    def set_config(self, cfg: StudioConfig) -> None:
        self.cfg = cfg
        self.selected = None
        self.selected_kind = None
        self.plane_pts = []
        self.update()

    def set_reference_frame(self, bgr: np.ndarray) -> None:
        if bgr is None:
            self.image = None
            self.image_size = (0, 0)
            self.update()
            return
        self.image = _bgr_to_qimage(bgr)
        self.image_size = (bgr.shape[1], bgr.shape[0])
        self.ref_size = self.image_size
        self.mode = "ref"
        self.tracker_M = None
        self.H_board = None
        self.tryrun = False
        self.paused = False
        self._frozen = None
        self._has_snapshot = False
        self.auto_fit = True
        self.fit_view()

    def set_tryrun_snapshot(self, bgr: np.ndarray, mode: str, tracker_M,
                            tracker_scale: float, H_board, states: dict,
                            only, t: float = 0.0) -> None:
        if bgr is None:
            return
        if self._drag is not None and self._frozen is not None:
            return                       # 拖动过程中不接受新画面，避免坐标映射跳变
        old_size = self.image_size
        self.image = _bgr_to_qimage(bgr)
        self.image_size = (bgr.shape[1], bgr.shape[0])
        self.mode = mode
        self.tracker_M = None if tracker_M is None else np.asarray(tracker_M).copy()
        self.tracker_scale = float(tracker_scale or 0.5)
        self.H_board = None if H_board is None else np.asarray(H_board).copy()
        self.states = states or {}
        self.only = only
        self.tryrun = True
        self._has_snapshot = True
        self._frozen = None
        if self.auto_fit or old_size != self.image_size:
            self.fit_view()
        else:
            self.update()

    def begin_tryrun(self) -> None:
        self.tryrun = True
        self.paused = False
        self._has_snapshot = False
        self._frozen = None
        if self.selected_kind == "work":
            # 试跑底图由 worker 烧录作业区；试跑中不允许编辑它，先取消选中
            self.selected = None
            self.selected_kind = None
            self.selectionChanged.emit(None)
            self.objectSelected.emit("")

    def clear_tryrun(self) -> None:
        self.tryrun = False
        self.paused = False
        self._has_snapshot = False
        self.states = {}
        self.only = None
        self.tracker_M = None
        self.H_board = None
        self._frozen = None

    def set_selected(self, region: Optional[Region], emit: bool = True) -> None:
        self.selected = region
        self.selected_kind = "region" if region is not None else None
        self.update()
        if emit:
            self.selectionChanged.emit(region)
            self.objectSelected.emit("region" if region is not None else "")

    def select_work_area(self) -> bool:
        """选中黄色作业区；成功后显示和其他框一样的 8 个手柄。"""
        if self.tryrun:
            self.statusMessage.emit("请先点『停止』回到参考帧，再编辑作业区")
            return False
        work = self.cfg.vision.work_area if self.cfg is not None else None
        if not work or len(work) < 3:
            self.statusMessage.emit("当前没有作业区：按住 Ctrl+左键拖拽画一个")
            return False
        self.selected = None
        self.selected_kind = "work"
        self.update()
        self.selectionChanged.emit(None)
        self.objectSelected.emit("work")
        return True

    # ------------------------------------------------------------ 选中对象
    def _selected_points(self):
        if self.selected_kind == "work" and self.cfg is not None:
            work = self.cfg.vision.work_area
            return work if work and len(work) >= 3 else None
        if self.selected_kind == "region" and self.selected is not None:
            return self.selected.points
        return None

    def _set_selected_points(self, points) -> None:
        pts = [[float(x), float(y)] for x, y in points]
        if self.selected_kind == "work" and self.cfg is not None:
            self.cfg.vision.work_area = pts
        elif self.selected_kind == "region" and self.selected is not None:
            self.selected.points = pts

    def _work_points(self):
        if self.cfg is None:
            return None
        work = self.cfg.vision.work_area
        return work if work and len(work) >= 3 else None

    def _work_screen(self):
        work = self._work_points()
        if work is None:
            return None
        view = self._ref_to_view(work)
        return [self._to_screen(q) for q in view]

    def _near_work_border(self, pos: QPointF, tol: float = 9.0) -> bool:
        screen = self._work_screen()
        if screen is None:
            return False
        px, py = pos.x(), pos.y()
        n = len(screen)
        for i in range(n):
            a, b = screen[i], screen[(i + 1) % n]
            dx, dy = b.x() - a.x(), b.y() - a.y()
            seg2 = dx * dx + dy * dy
            if seg2 <= 1e-9:
                continue
            t = max(0.0, min(1.0, ((px - a.x()) * dx + (py - a.y()) * dy) / seg2))
            qx, qy = a.x() + t * dx, a.y() + t * dy
            if (px - qx) ** 2 + (py - qy) ** 2 <= tol * tol:
                return True
        return False

    def _point_in_work(self, ref_xy) -> bool:
        work = self._work_points()
        return bool(work and point_in_polygon(ref_xy, work))

    def set_paused(self, value: bool) -> None:
        self.paused = bool(value)

    def set_edit_locked(self, value: bool) -> None:
        self.edit_locked = bool(value)

    def set_plane_mode(self, value: bool) -> None:
        self.plane_mode = bool(value)
        self.plane_pts = []
        self.update()

    def set_plane_points(self, pts: list) -> None:
        self.plane_pts = [list(map(float, p)) for p in (pts or [])]
        self.update()

    def set_view_options(self, states=None, only=None) -> None:
        if states is not None:
            self.states = states
        if only is not None or only is None:
            self.only = only
        self.update()

    # ------------------------------------------------------------ 坐标换算
    def _to_screen(self, view_xy):
        return QPointF(float(view_xy[0]) * self.scale + self.offset.x(),
                       float(view_xy[1]) * self.scale + self.offset.y())

    def _screen_to_view(self, pos: QPointF):
        s = max(1e-6, self.scale)
        return ((pos.x() - self.offset.x()) / s, (pos.y() - self.offset.y()) / s)

    def _mapping(self):
        if self._frozen is not None:
            return self._frozen
        return self.mode, self.tracker_M, self.tracker_scale, self.H_board

    def _ref_to_view(self, points) -> np.ndarray:
        p = as_points(points)
        mode, M, scale, H = self._mapping()
        if mode == "raw" and M is not None:
            return ref_points_to_frame(p, M, scale)
        if mode == "rect" and H is not None:
            return ref_points_to_rect(p, H)
        return p

    def _view_to_ref(self, xy) -> tuple:
        vx, vy = float(xy[0]), float(xy[1])
        mode, M, scale, H = self._mapping()
        if mode == "raw" and M is not None:
            p = frame_points_to_ref([[vx, vy]], M, scale)
            return float(p[0, 0]), float(p[0, 1])
        if mode == "rect" and H is not None:
            p = rect_points_to_ref([[vx, vy]], H)
            return float(p[0, 0]), float(p[0, 1])
        return vx, vy

    def _screen_to_ref(self, pos: QPointF) -> tuple:
        return self._view_to_ref(self._screen_to_view(pos))

    # ------------------------------------------------------------ 视图
    def fit_view(self) -> None:
        w, h = self.image_size
        if w <= 0 or h <= 0:
            return
        cw, ch = max(1, self.width()), max(1, self.height())
        self.scale = min(cw / w, ch / h) * 0.98
        self.offset = QPointF((cw - w * self.scale) / 2.0,
                              (ch - h * self.scale) / 2.0)
        self.auto_fit = True
        self.update()
        self.viewChanged.emit(self.scale)

    def zoom_to_selected(self) -> None:
        pts = self._selected_points()
        if not pts or self.cfg is None:
            return
        view = self._ref_to_view(pts)
        x0, y0, x1, y1 = bbox(view)
        bw, bh = max(4.0, x1 - x0), max(4.0, y1 - y0)
        cw, ch = max(1, self.width()), max(1, self.height())
        self.scale = max(0.05, min(MAX_VIEW_SCALE,
                                   min(cw / (bw * 2.2), ch / (bh * 2.2))))
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        self.offset = QPointF(cw / 2.0 - cx * self.scale,
                              ch / 2.0 - cy * self.scale)
        self.auto_fit = False
        self.update()
        self.viewChanged.emit(self.scale)

    def resizeEvent(self, event) -> None:      # noqa: N802
        super().resizeEvent(event)
        if self.auto_fit:
            self.fit_view()

    # ------------------------------------------------------------ 命中
    def _visible_handles(self, view_pts):
        p = as_points(view_pts)
        hs = handle_points(p)
        x0, y0, x1, y1 = bbox(p)
        if min(x1 - x0, y1 - y0) * self.scale < SMALL_BOX_PX:
            hs = [h for h in hs if h[0].startswith("v")]
        return hs

    def _handle_screen_positions(self):
        pts = self._selected_points()
        if not pts:
            return []
        view = self._ref_to_view(pts)
        return [(key, hx * self.scale + self.offset.x(),
                 hy * self.scale + self.offset.y())
                for key, hx, hy in self._visible_handles(view)]

    def _hit_handle(self, pos: QPointF):
        best, best_d = None, HANDLE_HIT
        for key, hx, hy in self._handle_screen_positions():
            d = ((hx - pos.x()) ** 2 + (hy - pos.y()) ** 2) ** 0.5
            if key.startswith("v"):
                d -= 0.75
                limit = HANDLE_HIT
            else:
                limit = EDGE_HIT
            if d <= limit and d <= best_d:
                best, best_d = key, d
        return best

    def _hit_region(self, ref_xy):
        if self.cfg is None:
            return None
        best, best_area = None, None
        for r in self.cfg.regions:
            if point_in_polygon(ref_xy, r.points):
                a = polygon_area(r.points)
                if best_area is None or a < best_area:
                    best, best_area = r, a
        return best

    # ------------------------------------------------------------ 绘制
    def paintEvent(self, event) -> None:       # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(theme.BG))
        if self.image is not None and self.image_size[0] > 0:
            s = self.scale
            ox, oy = self.offset.x(), self.offset.y()
            img_rect = QRectF(ox, oy, self.image_size[0] * s, self.image_size[1] * s)
            target = img_rect.intersected(QRectF(self.rect()))
            if target.width() > 0 and target.height() > 0:
                src = QRectF((target.x() - ox) / s, (target.y() - oy) / s,
                             target.width() / s, target.height() / s)
                p.drawImage(target, self.image, src)
            if self.cfg is not None:
                if self.tryrun and self._has_snapshot:
                    # 试跑底图已经烧录了全部框/作业区/关卡，这里只补画被跳过的选中框
                    self._paint_board_quad(p)
                    self._paint_plane(p)
                    self._paint_selection(p)
                else:
                    self._paint_regions(p)
                    self._paint_work_area(p)
                    self._paint_board_quad(p)
                    self._paint_plane(p)
                    self._paint_selection(p)
            if self._rubber is not None:
                a, b, color = self._rubber
                p.setPen(QPen(QColor(color), 2))
                p.setBrush(Qt.NoBrush)
                p.drawRect(QRectF(a, b).normalized())
            self._paint_legend(p)
            p.setPen(QColor(theme.DIM))
            p.setFont(QFont("Microsoft YaHei UI", 8))
            p.drawText(10, self.height() - 10,
                       "拖体移动  拖柄缩放  空白新建  点黄虚线=选作业区  "
                       "Ctrl/Alt+拖=作业区/排除区  滚轮缩放  中键平移")
        else:
            p.setPen(QColor(theme.DIM))
            p.drawText(self.rect(), Qt.AlignCenter, "尚未加载参考帧")
        p.end()

    def _paint_regions(self, p: QPainter) -> None:
        focus_id = self.selected.id if self.selected is not None else None
        for g in self.cfg.groups.values():
            if not g.visible:
                continue
            if self.only is not None and g.id not in self.only:
                continue
            color = _rgb(g.color)
            for r in self.cfg.regions_of(g.id):
                if r is self.selected:
                    continue
                view = self._ref_to_view(r.points)
                poly = QPolygonF([self._to_screen(q) for q in view])
                reached = self.states.get(r.id, (False, ""))[0]
                pen_color = QColor(theme.DONE) if reached else color
                if focus_id is not None and r.id != focus_id:
                    pen_color.setAlpha(110)
                p.setPen(QPen(pen_color, 1))
                p.setBrush(Qt.NoBrush)
                p.drawPolygon(poly)

    def _paint_legend(self, p: QPainter) -> None:
        """画布左上角图例：作业区 / 工件顶面 / 区域组 / 选中。"""
        if not self.show_legend:
            return
        items = [("作业区", theme.WARN), ("工件顶面", theme.DONE),
                 ("区域组", theme.ACCENT), ("选中", "#00FFFF")]
        p.setFont(QFont("Microsoft YaHei UI", 8))
        fm = p.fontMetrics()
        pad, sw, gap, height = 8.0, 8.0, 5.0, 22.0
        widths = [fm.horizontalAdvance(label) + sw + gap for label, _ in items]
        total = pad * 2 + sum(widths) + gap * (len(items) - 1)
        rect = QRectF(12, 12, total, height)
        p.setPen(QPen(QColor(theme.LINE), 1))
        p.setBrush(QColor(255, 255, 255, 238))
        p.drawRoundedRect(rect, 6, 6)
        x = rect.x() + pad
        for (label, color), width in zip(items, widths):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(color))
            p.drawRect(QRectF(x, rect.y() + height / 2 - 3.5, sw, 7))
            p.setPen(QColor(theme.DIM))
            p.setBrush(Qt.NoBrush)
            p.drawText(QRectF(x + sw + gap, rect.y(), width - sw - gap, height),
                       Qt.AlignVCenter | Qt.AlignLeft, label)
            x += width + gap

    def _paint_work_area(self, p: QPainter) -> None:
        # 选中作业区时由 _paint_selection 画成实线 + 手柄，这里不再重复画虚线
        if (self.cfg.vision.show_work_area and self.cfg.vision.work_area
                and self.selected_kind != "work"):
            view = self._ref_to_view(self.cfg.vision.work_area)
            poly = QPolygonF([self._to_screen(q) for q in view])
            p.setPen(QPen(QColor(theme.WARN), 2, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(poly)
        for ex in self.cfg.vision.exclude:
            if not ex:
                continue
            view = self._ref_to_view(ex)
            poly = QPolygonF([self._to_screen(q) for q in view])
            p.setPen(QPen(QColor(theme.DIM), 1, Qt.DotLine))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(poly)

    def _paint_board_quad(self, p: QPainter) -> None:
        bq = self.cfg.vision.board_quad
        if bq and len(bq) == 4:
            view = self._ref_to_view(bq)
            poly = QPolygonF([self._to_screen(q) for q in view])
            p.setPen(QPen(QColor(theme.DONE), 2))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(poly)
            p.setPen(QColor(theme.DONE))
            p.drawText(self._to_screen(view[0]) + QPointF(6, -8), "工件顶面(透视基准)")

    def _paint_plane(self, p: QPainter) -> None:
        if not self.plane_pts:
            return
        p.setPen(QPen(QColor(theme.ACTIVE), 1))
        p.setBrush(QBrush(QColor(theme.ACTIVE)))
        for i, pt in enumerate(self.plane_pts):
            sp = self._to_screen(self._ref_to_view([pt])[0])
            p.drawEllipse(sp, 5, 5)
            p.drawText(sp + QPointF(8, -8), str(i + 1))

    def _paint_selection(self, p: QPainter) -> None:
        pts = self._selected_points()
        if not pts:
            return
        is_work = self.selected_kind == "work"
        color = QColor("#FFD24A") if is_work else QColor("#00FFFF")
        name = "作业区" if is_work else (self.selected.name if self.selected else "")
        view = self._ref_to_view(pts)
        screen = [self._to_screen(q) for q in view]
        if len(screen) < 3:
            return
        p.setPen(QPen(color, 2))
        p.setBrush(Qt.NoBrush)
        p.drawPolygon(QPolygonF(screen))
        for key, hx, hy in self._visible_handles(view):
            x = hx * self.scale + self.offset.x()
            y = hy * self.scale + self.offset.y()
            fill = color if key == self._hover_handle else QColor("#FFFFFF")
            p.setPen(QPen(QColor("#000000"), 1))
            p.setBrush(QBrush(fill))
            p.drawRect(QRectF(x - 4, y - 4, 8, 8))
        x0, y0, x1, y1 = bbox(view)
        sp = self._to_screen((x0, y0)) + QPointF(10, -10)
        p.setPen(color)
        p.setFont(QFont("Consolas", 10, QFont.Bold))
        p.drawText(sp, f"{x1 - x0:.0f} x {y1 - y0:.0f}")
        p.setPen(QColor(theme.DIM))
        p.setFont(QFont("Microsoft YaHei UI", 8))
        p.drawText(self._to_screen((x0, y1)) + QPointF(4, 14), name)

    # ------------------------------------------------------------ 鼠标
    def _begin_drag(self, kind: str, target_kind: str, region: Region, handle,
                    pos: QPointF) -> None:
        if target_kind == "work":
            work = self._work_points()
            if not work:
                return
            if self.selected_kind != "work":
                self.selected = None
                self.selected_kind = "work"
                self.selectionChanged.emit(None)
                self.objectSelected.emit("work")
            orig = [[float(x), float(y)] for x, y in work]
        else:
            if region is None:
                return
            orig = [[float(x), float(y)] for x, y in region.points]
            self.set_selected(region)
        self._drag = {
            "kind": kind,
            "target": target_kind,
            "region": region,
            "handle": handle,
            "orig": orig,
            "start_ref": self._screen_to_ref(pos),
            "changed": False,
        }
        self.setCursor(Qt.SizeAllCursor if kind == "move" else Qt.SizeFDiagCursor)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if event.button() == Qt.MiddleButton:
            self._pan = (pos, QPointF(self.offset))
            self.setCursor(Qt.ClosedHandCursor)
            return
        if self.image is None or self.cfg is None:
            return
        if event.button() == Qt.RightButton:
            ref = self._screen_to_ref(pos)
            hit = self._hit_region(ref)
            self.set_selected(hit)
            self.statusMessage.emit(f"选中 {hit.name}" if hit else "未选中")
            return
        if event.button() != Qt.LeftButton:
            return
        self.setFocus()
        if self.tryrun and not self.paused:
            # 冻结当前帧的映射，后续拖拽即使有 in-flight 帧也不会漂
            self._frozen = (self.mode,
                            None if self.tracker_M is None else self.tracker_M.copy(),
                            self.tracker_scale,
                            None if self.H_board is None else self.H_board.copy())
            self.paused = True
            self.pauseRequested.emit()
        if self.plane_mode:
            ref = self._screen_to_ref(pos)
            self.plane_pts.append([float(ref[0]), float(ref[1])])
            self.update()
            self.planePointAdded.emit([float(ref[0]), float(ref[1])])
            return
        if self.edit_locked:
            self.statusMessage.emit("边角贴合已启用：请先在显示设置里关闭，或用右侧列表选中区域")
            return
        # 1) 当前选中对象（检测框或作业区）的手柄优先
        if self.selected_kind is not None:
            key = self._hit_handle(pos)
            if key:
                self._begin_drag("handle", self.selected_kind, self.selected, key, pos)
                return
        # 2) Ctrl/Alt -> 重新画作业区/排除区
        mods = event.modifiers()
        if mods & (Qt.ControlModifier | Qt.AltModifier):
            mode = "work" if (mods & Qt.ControlModifier) else "exclude"
            self._rubber = (pos, pos, theme.WARN if mode == "work" else theme.DIM)
            self._drag = {"kind": mode, "start_screen": pos, "last": pos}
            return
        ref = self._screen_to_ref(pos)
        work_exists = bool(self._work_points())
        if not self.tryrun:
            # 3) 作业区已选中：内部/边框优先，保证能拖得动（它和吸尘区 g006 重叠）
            if self.selected_kind == "work" and (
                    self._point_in_work(ref) or self._near_work_border(pos)):
                self._begin_drag("move", "work", None, None, pos)
                return
            # 4) 作业区未选中：点黄色虚线边框即可选中并拖动
            if work_exists and self.selected_kind != "work" and self._near_work_border(pos):
                self._begin_drag("move", "work", None, None, pos)
                return
        # 5) 检测框
        hit = self._hit_region(ref)
        if hit is not None:
            self._begin_drag("move", "region", hit, None, pos)
            return
        # 6) 试跑中靠近作业区边框：提示先停止（避免误改）
        if self.tryrun and work_exists and self._near_work_border(pos):
            self.statusMessage.emit("请先点『停止』回到参考帧，再编辑作业区")
            return
        # 7) 空白拖 = 新建区域
        self._rubber = (pos, pos, theme.DONE)
        self._drag = {"kind": "region", "start_screen": pos, "last": pos}

    def mouseMoveEvent(self, event) -> None:   # noqa: N802
        pos = event.position()
        if self._pan is not None:
            start, off = self._pan
            self.offset = QPointF(off.x() + pos.x() - start.x(),
                                  off.y() + pos.y() - start.y())
            self.auto_fit = False
            self.setCursor(Qt.ClosedHandCursor)
            self.update()
            return
        if self._drag is not None:
            d = self._drag
            if d["kind"] in ("move", "handle"):
                cur = self._screen_to_ref(pos)
                if d["kind"] == "move":
                    new = translate_points(d["orig"], cur[0] - d["start_ref"][0],
                                           cur[1] - d["start_ref"][1])
                else:
                    mods = event.modifiers()
                    new = apply_handle_drag(
                        d["orig"], d["handle"], d["start_ref"], cur,
                        keep_aspect=bool(mods & Qt.ShiftModifier),
                        from_center=bool(mods & Qt.AltModifier))
                clean = sanitize_points(new, *self.ref_size)
                if clean is not None:
                    is_work = d.get("target") == "work"
                    if is_work:
                        self.cfg.vision.work_area = [[float(x), float(y)] for x, y in clean]
                        label = "作业区"
                    else:
                        d["region"].points = [[float(x), float(y)] for x, y in clean]
                        label = d["region"].name
                    d["changed"] = True
                    x0, y0, x1, y1 = bbox(clean)
                    self.statusMessage.emit(
                        f"{label}  {x1 - x0:.0f} x {y1 - y0:.0f} @ ({x0:.0f},{y0:.0f})")
                    self.update()
                else:
                    self.statusMessage.emit("位置无效（区域会自交或过小），已保留上一个有效位置")
                return
            d["last"] = pos
            color = theme.WARN if d["kind"] == "work" else (
                theme.DIM if d["kind"] == "exclude" else theme.DONE)
            self._rubber = (d["start_screen"], pos, color)
            self.update()
            return
        # hover 光标
        if self.selected is not None and self._hit_handle(pos):
            self.setCursor(Qt.SizeFDiagCursor)
        else:
            ref = self._screen_to_ref(pos)
            self.setCursor(Qt.SizeAllCursor if self._hit_region(ref) is not None
                           else Qt.CrossCursor)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MiddleButton:
            self._pan = None
            self.setCursor(Qt.ArrowCursor)
            return
        if self._drag is None:
            return
        d = self._drag
        self._drag = None
        self._rubber = None
        self.setCursor(Qt.ArrowCursor)
        kind = d["kind"]
        if kind in ("move", "handle"):
            if d["changed"]:
                if d.get("target") == "work":
                    self.workAreaEdited.emit(
                        d["orig"],
                        [[float(x), float(y)] for x, y in self.cfg.vision.work_area])
                else:
                    self.editCommitted.emit(
                        d["region"], d["orig"],
                        [[float(x), float(y)] for x, y in d["region"].points])
            self._frozen = None
            self.update()
            return
        start = d.get("start_screen")
        end = d.get("last")
        if start is None or end is None:
            self.update()
            return
        a = self._screen_to_ref(start)
        b = self._screen_to_ref(end)
        x0, y0, x1, y1 = min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])
        if kind == "region":
            if x1 - x0 > 4 and y1 - y0 > 4:
                pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                clean = sanitize_points(pts, *self.ref_size) or pts
                gid = self.current_group()
                if gid is None:
                    self.statusMessage.emit("请先在右侧新增一个区域组")
                else:
                    r = self.cfg.add_region(gid, clean)
                    self.set_selected(r)
                    self.regionCreated.emit(r)
        else:
            if x1 - x0 > 4 and y1 - y0 > 4:
                quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                clean = sanitize_points(quad, *self.ref_size) or quad
                if kind == "work":
                    old = [[float(x), float(y)] for x, y in (self.cfg.vision.work_area or [])]
                    self.cfg.vision.work_area = clean
                    self.statusMessage.emit("已设置整体视觉识别范围")
                    self.workAreaEdited.emit(old, clean)
                else:
                    self.cfg.vision.exclude.append(clean)
                    self.statusMessage.emit("已添加排除区")
                    self.workAreaChanged.emit()
            else:
                self.statusMessage.emit("范围太小，已忽略")
        self._frozen = None
        self.update()

    def current_group(self):
        return self._current_gid

    def set_current_group(self, gid) -> None:
        self._current_gid = gid

    def wheelEvent(self, event) -> None:       # noqa: N802
        if self.image is None:
            return
        pos = event.position()
        vx, vy = self._screen_to_view(pos)
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale = max(0.05, min(MAX_VIEW_SCALE, self.scale * factor))
        self.offset = QPointF(pos.x() - vx * self.scale, pos.y() - vy * self.scale)
        self.auto_fit = False
        self.update()
        self.viewChanged.emit(self.scale)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.LeftButton or self.image is None:
            return
        pos = event.position()
        ref = self._screen_to_ref(pos)
        if self.selected_kind == "work":
            self.zoom_to_selected()
            return
        hit = self._hit_region(ref)
        if hit is not None:
            self.set_selected(hit)
            self.zoom_to_selected()
        elif self._work_points() and (self._near_work_border(pos) or self._point_in_work(ref)):
            if self.tryrun:
                self.statusMessage.emit("请先点『停止』回到参考帧，再编辑作业区")
                return
            if self.select_work_area():
                self.zoom_to_selected()
        else:
            self.fit_view()

    def keyPressEvent(self, event) -> None:    # noqa: N802
        key = event.key()
        mods = event.modifiers()
        if key == Qt.Key_Delete:
            if self.selected_kind == "region" and self.selected is not None:
                self.deleteRequested.emit(self.selected)
            elif self.selected_kind == "work":
                self.statusMessage.emit("作业区不能删除；按住 Ctrl+左键拖拽可重画")
            return
        if key == Qt.Key_Escape:
            if self._drag is not None and self._drag.get("kind") in ("move", "handle"):
                d = self._drag
                if d.get("target") == "work":
                    self.cfg.vision.work_area = d["orig"]
                elif d.get("region") is not None:
                    d["region"].points = d["orig"]
                self._drag = None
                self._rubber = None
                self._frozen = None
                self.update()
                self.statusMessage.emit("已取消本次拖动")
            return
        if key in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
            step = 10 if mods & Qt.ShiftModifier else 1
            dx = -step if key == Qt.Key_Left else (step if key == Qt.Key_Right else 0)
            dy = -step if key == Qt.Key_Up else (step if key == Qt.Key_Down else 0)
            if self.selected_kind == "region" and self.selected is not None:
                old = [[float(x), float(y)] for x, y in self.selected.points]
                clean = sanitize_points(translate_points(old, dx, dy), *self.ref_size)
                if clean is not None:
                    self.selected.points = [[float(x), float(y)] for x, y in clean]
                    self.editCommitted.emit(self.selected, old, self.selected.points)
                    self.update()
            elif self.selected_kind == "work":
                old = [[float(x), float(y)] for x, y in (self.cfg.vision.work_area or [])]
                clean = sanitize_points(translate_points(old, dx, dy), *self.ref_size)
                if clean is not None:
                    self.cfg.vision.work_area = clean
                    self.workAreaEdited.emit(old, clean)
                    self.update()
            return
        if key == Qt.Key_Z and mods & Qt.ControlModifier:
            self.undoRequested.emit()
            return
        if key == Qt.Key_Y and mods & Qt.ControlModifier:
            self.redoRequested.emit()
            return
        super().keyPressEvent(event)
