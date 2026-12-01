"""HUD：把检测结果画到画面上（贴合实物平面的斜四边形 + 状态面板 + 热力图特效）。

绘制全部基于“参考帧坐标 -> 当前帧坐标”的变换，因此镜头漂移时 ROI 依然紧贴工件。
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .cjktext import TextRenderer
from .fsm import STEP_NAMES, ProcessState, Step
from .roi import RoiConfig

# 配色（BGR）
C_PENDING = (80, 80, 235)     # 未完成：红
C_DONE = (90, 220, 90)        # 已完成：绿
C_ACTIVE = (0, 200, 255)      # 进行中：橙黄
C_LATE = (0, 140, 255)        # 容差补做：橙
C_PANEL_BG = (32, 32, 32)
C_TEXT = (240, 240, 240)

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_TEXT = TextRenderer()


def _put(img, text, org, scale=0.62, color=C_TEXT, thick=1):
    """绘制带描边的文字（支持中文）。

    ``org`` 沿用 OpenCV 的“基线左端”约定，内部换算成文字左上角，便于复用原有坐标。
    """
    size = max(12, int(round(scale * 34)))
    y_top = int(org[1] - size * 0.78)
    _TEXT.draw(img, text, (int(org[0]), y_top), color=color, size=size)


def draw_poly(img: np.ndarray, quad_pts: np.ndarray, color, thickness=2,
              fill_alpha: float = 0.0, overlay: np.ndarray | None = None) -> None:
    """画四边形。``overlay`` 传入时只把填充画进该缓冲（由调用方统一做一次混合），
    避免为每个多边形复制整幅画面。"""
    pts = np.int32(np.round(quad_pts))
    if fill_alpha > 0 and overlay is not None:
        cv2.fillPoly(overlay, [pts], color)
    elif fill_alpha > 0:
        cv2.fillPoly(img, [pts], color)
        img[:] = img  # 交由外部混合时不需要
    cv2.polylines(img, [pts], True, color, thickness, cv2.LINE_AA)


def _transform_quads(quads, M: np.ndarray) -> list[np.ndarray]:
    """一次 perspectiveTransform 批量变换多个四边形（逐个数调用开销明显）。"""
    if not quads:
        return []
    counts = [int(np.asarray(q).reshape(-1, 2).shape[0]) for q in quads]
    pts = np.concatenate([np.asarray(q, np.float32).reshape(-1, 2) for q in quads])
    moved = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), M).reshape(-1, 2)
    out, start = [], 0
    for n in counts:
        out.append(moved[start:start + n])
        start += n
    return out


def warp_heat_overlay(heat_rgba: np.ndarray, H_rect_to_frame: np.ndarray,
                      size: tuple[int, int]) -> np.ndarray:
    """把矫正图空间的热力图 warp 到当前帧坐标（供缓存复用）。"""
    return cv2.warpPerspective(heat_rgba, H_rect_to_frame, size,
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT)


def blend_heat_overlay(frame: np.ndarray, warped: np.ndarray,
                       alpha_scale: float = 0.5) -> None:
    """把已 warp 的热力图半透明混合到帧上（只处理 alpha 包围盒）。"""
    a = warped[:, :, 3]
    x, y, bw, bh = cv2.boundingRect(a)
    if bw <= 0 or bh <= 0:
        return
    frame_roi = frame[y:y + bh, x:x + bw]
    color_roi = warped[y:y + bh, x:x + bw, :3]
    a_roi = cv2.convertScaleAbs(a[y:y + bh, x:x + bw], alpha=alpha_scale)
    a3 = cv2.cvtColor(a_roi, cv2.COLOR_GRAY2BGR)
    inv3 = cv2.bitwise_not(a3)
    frame[y:y + bh, x:x + bw] = cv2.add(
        cv2.multiply(frame_roi, inv3, scale=1 / 255.0),
        cv2.multiply(color_roi, a3, scale=1 / 255.0))


def draw_heat_overlay(frame: np.ndarray, heat_rgba: np.ndarray,
                      rect_bgr: np.ndarray, H_rect_to_frame: np.ndarray,
                      alpha_scale: float = 0.5) -> None:
    """兼容旧调用：warp + 混合。"""
    oh, ow = frame.shape[:2]
    warped = warp_heat_overlay(heat_rgba, H_rect_to_frame, (ow, oh))
    blend_heat_overlay(frame, warped, alpha_scale)


class Hud:
    """信息面板与叠加层。"""

    def __init__(self, roi: RoiConfig, panel: bool = True, show_rings: bool = True,
                 show_zones: bool = True, show_labels: bool = True) -> None:
        self.roi = roi
        self.panel = panel
        self.show_rings = show_rings
        self.show_zones = show_zones
        self.show_labels = show_labels
        # 热力图 warp 很贵：相机基本固定，缓存 0.25s 复用，热力显示允许轻微滞后
        self.heat_period_s = 0.25
        self._heat_warp = None
        self._heat_t = -1e9
        # 填充层缓冲：只拷贝/混合所有填充的包围盒，不再整帧复制
        self._fill_layer = None
        # 工步名可被配方覆盖（界面里改工步名后画面上同步显示）
        self.step_names: dict = dict(STEP_NAMES)

    # -------------------------------------------------------------- 叠加层
    def draw_overlay(self, frame: np.ndarray, tracker, ring_states, edge_states,
                     corner_states, state: ProcessState, heat_rgba: np.ndarray | None = None,
                     rect_bgr: np.ndarray | None = None,
                     sticker_states: list | None = None) -> None:
        ref_to_frame = tracker.ref_to_frame_matrix()

        # 吸尘热力图（叠在底层）
        if heat_rgba is not None and rect_bgr is not None:
            H_rect_to_frame = ref_to_frame @ self.roi.H_board_inv
            now = time.perf_counter()
            if (self._heat_warp is None
                    or self._heat_warp.shape[:2] != frame.shape[:2]
                    or now - self._heat_t > self.heat_period_s):
                self._heat_warp = warp_heat_overlay(
                    heat_rgba, H_rect_to_frame,
                    (frame.shape[1], frame.shape[0]))
                self._heat_t = now
            blend_heat_overlay(frame, self._heat_warp)

        # 所有四边形一次性变换到当前帧；逐个 cv2.perspectiveTransform 太碎
        quads = []
        if self.show_zones:
            quads.append(self.roi.board_quad)
            quads.extend(e.quad for e in self.roi.long_edges)
            if sticker_states:
                quads.extend(s.quad for s in self.roi.long_sticker)
            quads.extend(c.quad for c in self.roi.corners)
        if self.show_rings:
            quads.extend(r.quad for r in self.roi.rings)
        moved = _transform_quads(quads, ref_to_frame)
        k = 0
        board = None
        edge_pts: list[np.ndarray] = []
        sticker_pts: list[np.ndarray] = []
        sticker_f: list[np.ndarray] = []
        corner_pts: list[np.ndarray] = []
        corner_f: list[np.ndarray] = []
        ring_pts: list[np.ndarray] = []
        if self.show_zones:
            board = np.int32(np.round(moved[k]))
            k += 1
            for _ in self.roi.long_edges:
                edge_pts.append(np.int32(np.round(moved[k])))
                k += 1
            if sticker_states:
                for _ in self.roi.long_sticker:
                    sticker_f.append(moved[k])
                    sticker_pts.append(np.int32(np.round(moved[k])))
                    k += 1
            for _ in self.roi.corners:
                corner_f.append(moved[k])
                corner_pts.append(np.int32(np.round(moved[k])))
                k += 1
        if self.show_rings:
            for _ in self.roi.rings:
                ring_pts.append(np.int32(np.round(moved[k])))
                k += 1

        # 填充：先画进一张复用缓冲的包围盒，再只混合这块（原来整帧 copy + 整帧混合）
        fills: list[tuple[np.ndarray, tuple]] = []
        if self.show_zones:
            for q, es in zip(edge_pts, edge_states):
                fills.append((q, C_DONE if es.done else C_ACTIVE))
            for q, ss in zip(sticker_pts, sticker_states or []):
                # 有贴纸=红（要撕），已撕好=绿，其余=进行中
                col = C_DONE if ss.done else (C_PENDING if getattr(ss, "count", 0) else C_ACTIVE)
                fills.append((q, col))
            for q, cs in zip(corner_pts, corner_states):
                fills.append((q, C_DONE if getattr(cs, "done", cs.changed) else C_PENDING))
        ring_draw: list[tuple[np.ndarray, tuple, int]] = []
        if self.show_rings:
            for q, st in zip(ring_pts, ring_states):
                marked = bool(getattr(st, "marked", False))
                back = bool(getattr(st, "backfill", False))
                pre = bool(getattr(st, "preink", False)) and not marked
                ring_draw.append((q, C_DONE if marked else
                                  (C_ACTIVE if (back or pre) else C_PENDING),
                                  2 if (marked or back or pre) else 1))
                if marked:
                    fills.append((q, C_DONE))
                elif back or pre:
                    fills.append((q, C_ACTIVE))
        if fills:
            all_pts = np.concatenate([q.reshape(-1, 2) for q, _ in fills])
            h, w = frame.shape[:2]
            x0 = max(0, int(np.floor(all_pts[:, 0].min())) - 1)
            y0 = max(0, int(np.floor(all_pts[:, 1].min())) - 1)
            x1 = min(w, int(np.ceil(all_pts[:, 0].max())) + 2)
            y1 = min(h, int(np.ceil(all_pts[:, 1].max())) + 2)
            if x1 > x0 and y1 > y0:
                layer = self._fill_layer
                if layer is None or layer.shape[:2] != frame.shape[:2]:
                    layer = np.empty_like(frame)
                    self._fill_layer = layer
                box = layer[y0:y1, x0:x1]
                box[:] = frame[y0:y1, x0:x1]
                shift = np.array([x0, y0], np.int32)
                for q, col in fills:
                    cv2.fillPoly(box, [q - shift], col)
                dst = frame[y0:y1, x0:x1]
                cv2.addWeighted(box, 0.18, dst, 0.82, 0, dst)

        # 描边层：按颜色/线宽分组，58 个环从 58 次调用降到几次
        if self.show_zones:
            cv2.polylines(frame, [board], True, (255, 160, 60), 2, cv2.LINE_AA)
            groups: dict[tuple, list[np.ndarray]] = {}
            for q, es in zip(edge_pts, edge_states):
                groups.setdefault((C_DONE if es.done else C_ACTIVE, 2), []).append(q)
            for (col, thick), polys in groups.items():
                cv2.polylines(frame, polys, True, col, thick, cv2.LINE_AA)
            # 贴纸带：按状态描边 + 每块贴纸画框标序号（现场一眼看出漏撕）
            st_pts = sticker_pts if sticker_states else []
            H_rect_to_frame = ref_to_frame @ self.roi.H_board_inv
            for q, ss in zip(st_pts, sticker_states or []):
                col = C_DONE if ss.done else (C_PENDING if getattr(ss, "count", 0) else C_ACTIVE)
                cv2.polylines(frame, [q], True, col, 2, cv2.LINE_AA)
                if getattr(ss, "boxes", None):
                    pts = []
                    for (bx, by, bw, bh, _a) in ss.boxes:
                        pts.append([[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]])
                    moved_boxes = cv2.perspectiveTransform(
                        np.asarray(pts, np.float32), H_rect_to_frame)
                    for i, bq in enumerate(moved_boxes):
                        qq = np.int32(np.round(bq))
                        cv2.polylines(frame, [qq], True, C_PENDING, 2, cv2.LINE_AA)
                        if self.show_labels:
                            _put(frame, f"贴纸{i + 1}", (int(qq[:, 0].min()),
                                                        int(qq[:, 1].min()) - 4),
                                 0.45, C_PENDING)
                if self.show_labels:
                    cx, cy = q.mean(axis=0)
                    txt = ss.name + (" 已撕好" if ss.done else
                                     (f" {ss.count} 处" if getattr(ss, "count", 0) else
                                      (" 遮挡" if getattr(ss, "occluded", False) else "")))
                    _put(frame, txt, (int(cx) - 60, int(cy) + 5), 0.5, col)
            for c, cf, q, cs in zip(self.roi.corners, corner_f, corner_pts,
                                    corner_states):
                col = C_DONE if getattr(cs, "done", cs.changed) else C_PENDING
                cv2.polylines(frame, [q], True, col, 2, cv2.LINE_AA)
                if self.show_labels:
                    cx, cy = cf.mean(axis=0)
                    _put(frame, c.name, (int(cx) - 34, int(cy) + 5), 0.45, col)

        groups = {}
        for q, col, thick in ring_draw:
            groups.setdefault((col, thick), []).append(q)
        for (col, thick), polys in groups.items():
            cv2.polylines(frame, polys, True, col, thick, cv2.LINE_AA)

    # -------------------------------------------------------------- 面板
    def draw_panel(self, frame: np.ndarray, state, tracker,
                   ring_states, fps: float = 0.0, extra: str = "") -> None:
        if not self.panel:
            return
        rows = getattr(state, "rows", None)
        h, w = frame.shape[:2]
        ph = max(236, 120 + 34 * len(rows)) if rows else 236
        ph = min(ph, max(120, h - 32))
        pw = 660
        x0, y0 = 16, 16
        roi_panel = frame[y0:y0 + ph, x0:x0 + pw]
        overlay = roi_panel.copy()
        cv2.rectangle(overlay, (0, 0), (pw, ph), C_PANEL_BG, -1)
        cv2.addWeighted(overlay, 0.72, roi_panel, 0.28, 0, roi_panel)
        cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), (120, 120, 120), 1)

        _put(frame, "SCOPE 电池包装配工序实时识别", (x0 + 14, y0 + 30), 0.72, (0, 220, 255), 2)
        _put(frame, f"t={state.time:6.1f}s   FPS {fps:5.1f}   {extra}",
             (x0 + 14, y0 + 54), 0.5, (200, 200, 200))

        y = y0 + 84
        if rows:
            for row in rows:
                status = str(row.get("status") or "wait")
                late = bool(row.get("late"))
                if status == "ok":
                    tag, col = "[OK]  ", C_DONE
                elif status == "ng":
                    tag, col = "[NG]  ", C_PENDING
                elif status == "skip":
                    tag, col = "[SKIP]", (130, 130, 130)
                elif status == "ing" and late:
                    tag, col = "[LATE]", C_LATE
                elif status == "ing":
                    tag, col = "[ING] ", C_ACTIVE
                else:
                    tag, col = "[WAIT]", (170, 170, 170)
                bar_w = int(150 * max(0.0, min(1.0, float(row.get("progress", 0.0)))))
                cv2.rectangle(frame, (x0 + 250, y - 12), (x0 + 400, y + 2), (70, 70, 70), -1)
                cv2.rectangle(frame, (x0 + 250, y - 12), (x0 + 250 + bar_w, y + 2), col, -1)
                _put(frame, f"{tag}{row.get('name', '')}", (x0 + 14, y), 0.56, col)
                _put(frame, str(row.get("detail") or ""), (x0 + 410, y), 0.46, (215, 215, 215))
                y += 34
            current_name = getattr(state, "current_name", "") or "全部完成"
            ng_count = int(getattr(state, "ng_count", 0) or 0)
            if state.finished:
                status_text = ("工序全部完成 ✔" if ng_count == 0
                               else f"工序完成（容差放行 {ng_count} 项 NG）")
                status_col = C_DONE if ng_count == 0 else C_LATE
            else:
                status_text = f"当前：{current_name}"
                status_col = C_ACTIVE
            _put(frame, status_text, (x0 + 14, y0 + ph - 14), 0.56, status_col)
            return

        # 旧 ProcessState 兼容路径（命令行/独立配置台）
        for step in (Step.CORNERS, Step.EDGES, Step.WELD, Step.VACUUM):
            s = state.steps[step]
            if s.done:
                tag, col = "[OK]  ", C_DONE
            elif step == state.current:
                tag, col = "[ING] ", C_ACTIVE
            else:
                tag, col = "[WAIT]", (170, 170, 170)
            bar_w = int(150 * max(0.0, min(1.0, s.progress)))
            cv2.rectangle(frame, (x0 + 250, y - 12), (x0 + 400, y + 2), (70, 70, 70), -1)
            cv2.rectangle(frame, (x0 + 250, y - 12), (x0 + 250 + bar_w, y + 2), col, -1)
            _put(frame, f"{tag}{self.step_names.get(step, STEP_NAMES[step])}",
                 (x0 + 14, y), 0.56, col)
            _put(frame, s.detail, (x0 + 410, y), 0.46, (215, 215, 215))
            y += 34

        status = ("工序全部完成 ✔" if state.finished
                  else f"当前：{self.step_names.get(state.current, STEP_NAMES[state.current])}")
        _put(frame, status, (x0 + 14, y0 + ph - 14), 0.56,
             C_DONE if state.finished else C_ACTIVE)

    def draw_legend(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        y = h - 22
        for i, (txt, col) in enumerate([("未完成", C_PENDING), ("进行中", C_ACTIVE),
                                        ("已完成", C_DONE)]):
            cv2.rectangle(frame, (16 + i * 130, y - 12), (44 + i * 130, y + 2), col, -1)
            _put(frame, txt, (50 + i * 130, y), 0.5)
