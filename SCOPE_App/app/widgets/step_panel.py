"""右侧工步清单：显示配方里每个工步的实时状态、进度与关键数值。"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QProgressBar,
                               QPushButton, QScrollArea, QSizePolicy,
                               QVBoxLayout, QWidget)

from .. import theme
from ..services.engine import StepView
from .common import Card, ElidedLabel, StepConfirmButton, hline

STATUS_TEXT = {"wait": "WAIT", "ing": "ING", "ok": "OK", "ng": "NG", "skip": "停用"}
STATUS_ROLE = {"wait": "wait", "ing": "ing", "ok": "ok", "ng": "ng", "skip": "skip"}

class StepRow(QFrame):
    """单个工步一行。"""

    clicked = Signal(str)

    def __init__(self, index: int, view: StepView, tags: str = "",
                 parent=None) -> None:
        super().__init__(parent)
        self.step_id = view.id
        self.seq = 0
        self.enabled = bool(view.enabled)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(
            f"QFrame{{border-bottom:1px solid {theme.LINE}; background:transparent;}}")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(9, 6, 9, 6)
        outer.setSpacing(5)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(7)
        self.no = QLabel(str(index))
        self.no.setProperty("role", "monoSm")
        self.no.setStyleSheet(f"color:{theme.DIM};")
        self.no.setFixedWidth(14)
        # 停用步在检测开始前也要直接显示“停用”，不能等运行时快照才翻转
        status = view.status if view.enabled else "skip"
        self.badge = QLabel(STATUS_TEXT.get(status, "WAIT"))
        self.badge.setAlignment(Qt.AlignCenter)
        self.badge.setMinimumWidth(42)
        self.badge.setStyleSheet(theme.badge_qss(STATUS_ROLE.get(status, "wait")))
        self.name = ElidedLabel(view.name)
        self.name.setStyleSheet(
            f"background:transparent;color:{theme.TEXT if view.enabled else theme.DIM};")
        self.name.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.value = QLabel("—")
        self.value.setProperty("role", "mono")
        self.value.setStyleSheet(f"color:{theme.DIM};background:transparent;")
        top.addWidget(self.no)
        top.addWidget(self.badge)
        top.addWidget(self.name, 1)
        top.addWidget(self.value)
        outer.addLayout(top)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(5)
        outer.addWidget(self.bar)

        self._tags = tags
        self.detail = QLabel(tags)
        self.detail.setWordWrap(True)
        self.detail.setProperty("role", "caption")
        self.detail.setStyleSheet(f"color:{theme.DIM};background:transparent;")
        outer.addWidget(self.detail)
        self._last_badge: tuple | None = None
        self._last_bar_value: int | None = None
        self._last_bar_color: str | None = None
        self._last_value: tuple | None = None
        self._last_enabled: bool | None = None

    # ------------------------------------------------------------ 更新
    def update_view(self, view: StepView) -> None:
        if not view.enabled:
            text, role, color = "停用", "skip", theme.IDLE
        elif view.tolerated:
            text, role, color = "延后完成", "warn", theme.WARN
        elif view.late:
            text, role, color = "补做", "late", theme.WARN
        else:
            text = STATUS_TEXT.get(view.status, "WAIT")
            role = STATUS_ROLE.get(view.status, "wait")
            color = theme.STATUS_COLORS.get(view.status, theme.IDLE)
        badge_key = (text, role)
        if badge_key != self._last_badge:
            self._last_badge = badge_key
            self.badge.setText(text)
            self.badge.setStyleSheet(theme.badge_qss(role))
        bar_value = int(max(0.0, min(1.0, view.progress)) * 100)
        if bar_value != self._last_bar_value:
            self._last_bar_value = bar_value
            self.bar.setValue(bar_value)
        if color != self._last_bar_color:
            self._last_bar_color = color
            self.bar.setStyleSheet(
                f"QProgressBar::chunk{{background:{color};border-radius:2px;}}")
        value_text = ("—" if not view.enabled else
                      "NG" if view.tolerated else f"{view.progress * 100:.0f}%")
        value_key = (value_text, view.enabled)
        if value_key != self._last_value:
            self._last_value = value_key
            self.value.setText(value_text)
            self.value.setStyleSheet(
                f"color:{theme.TEXT if view.enabled else theme.DIM};"
                "background:transparent;")
        if self._last_enabled != view.enabled:
            self._last_enabled = bool(view.enabled)
            self.name.setStyleSheet(
                f"background:transparent;color:{theme.TEXT if view.enabled else theme.DIM};")
        parts = []
        if view.detail:
            parts.append(view.detail)
        if view.enabled and view.status in ("ing", "ng") and view.timeout_s > 0:
            parts.append(f"已用 {view.elapsed:.0f}s / 限 {view.timeout_s:.0f}s")
        elif view.enabled and view.status == "ok" and view.elapsed > 0:
            parts.append(f"用时 {view.elapsed:.1f}s")
        if view.late:
            parts.append("延后补做中")
        elif view.tolerated:
            parts.append("延后到期记 NG")
        if self._tags:
            parts.insert(0, self._tags)
        if (getattr(view, "source", "")
                and str(getattr(view, "fusion", "primary")) != "primary"):
            parts.insert(0, f"[{view.source}]")
        detail_text = "  ·  ".join(parts)
        if detail_text != getattr(self, "_last_detail", None):
            self._last_detail = detail_text
            self.detail.setText(detail_text)
        name_style = (f"background:transparent;"
                      f"color:{theme.TEXT if view.enabled else theme.DIM};")
        if name_style != getattr(self, "_last_name_style", None):
            self._last_name_style = name_style
            self.name.setStyleSheet(name_style)

    def set_selected(self, selected: bool) -> None:
        bg = "#EAF2FF" if selected else "transparent"
        self.setStyleSheet(
            f"QFrame{{border-bottom:1px solid {theme.LINE};background:{bg};}}")

    def mousePressEvent(self, event) -> None:                  # noqa: N802
        self.clicked.emit(self.step_id)
        super().mousePressEvent(event)


class StepPanel(QWidget):
    """工步清单面板。"""

    stepSelected = Signal(str)
    manualConfirmRequested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._rows: dict[str, StepRow] = {}
        self._selected = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.card = Card("工步清单")
        self.list_host = QWidget()
        self.list_layout = QVBoxLayout(self.list_host)
        self.list_layout.setContentsMargins(0, 0, 0, 0)
        self.list_layout.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(self.list_host)
        self.card.body.addWidget(scroll)
        layout.addWidget(self.card, 3)

        self.params_card = Card("工步参数")
        self.params_label = QLabel("选择一个工步查看它的参数")
        self.params_label.setWordWrap(True)
        self.params_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.params_label.setProperty("role", "caption")
        self.params_label.setStyleSheet("background:transparent;")
        self.params_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        # 参数全量显示（edge_checkpoint/weld_mark 有十几个），必须能滚动
        host = QWidget()
        host_layout = QVBoxLayout(host)
        host_layout.setContentsMargins(0, 0, 0, 0)
        host_layout.addWidget(self.params_label)
        host_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(host)
        self.params_card.body.addWidget(scroll)
        self.btn_manual = StepConfirmButton()
        self.btn_manual.setProperty("role", "primary")
        self.btn_manual.setToolTip(
            "人工复核该工步确实已完成；会记录操作员、原因和确认时刻，写入追溯。")
        self.btn_manual.setEnabled(False)
        self.btn_manual.clicked.connect(
            lambda: self.manualConfirmRequested.emit(self._selected or ""))
        self.params_card.body.addWidget(self.btn_manual)
        layout.addWidget(self.params_card, 2)

    # ------------------------------------------------------------ 接口
    def set_recipe(self, recipe) -> None:
        """按配方重建工步行（配方变了才调用，不是每帧）。"""
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._rows.clear()
        for i, step in enumerate(recipe.steps, start=1):
            view = StepView(id=step.id, key=step.step_key(),
                            name=step.display_name(i), enabled=step.enabled)
            tags = []
            if not step.required:
                tags.append("可选")
            if step.tolerance.enabled:
                tags.append("可延后")
            row = StepRow(i, view, "/".join(tags))
            row.seq = i
            row.clicked.connect(self._on_row_clicked)
            self.list_layout.addWidget(row)
            self._rows[step.id] = row
        if not recipe.steps:
            empty = QLabel("该配方没有工步；请到「配方」页添加工步")
            empty.setWordWrap(True)
            empty.setProperty("role", "caption")
            empty.setStyleSheet("background:transparent;padding:8px;")
            self.list_layout.addWidget(empty)
        self.list_layout.addStretch(1)
        self.card.set_sub(f"{recipe.name} v{recipe.version} · r{recipe.revision} · "
                          "顺序和延后完成在「配方」页编辑")
        self._recipe = recipe
        self._selected = ""
        self.btn_manual.set_step(0)
        self.btn_manual.setEnabled(False)
        self.params_label.setText("选择一个工步查看它的参数")

    def update_snapshot(self, snap) -> None:
        self._last_views = {view.id: view for view in snap.steps}
        for view in snap.steps:
            row = self._rows.get(view.id)
            if row is not None:
                row.update_view(view)
            if view.id == self._selected:
                self.btn_manual.setEnabled(
                    bool(view.enabled) and view.status not in ("ok", "skip")
                    and not view.tolerated)

    def _on_row_clicked(self, step_id: str) -> None:
        self._selected = step_id
        for sid, row in self._rows.items():
            row.set_selected(sid == step_id)
        row = self._rows.get(step_id)
        if row is not None:
            self.btn_manual.set_step(row.seq)
        else:
            self.btn_manual.set_step(0)
        view = getattr(self, "_last_views", {}).get(step_id)
        can_confirm = bool(row is not None and row.enabled and view is not None
                           and view.status not in ("ok", "skip")
                           and not view.tolerated)
        self.btn_manual.setEnabled(can_confirm)
        self._show_params(step_id)
        self.stepSelected.emit(step_id)

    def _show_params(self, step_id: str) -> None:
        recipe = getattr(self, "_recipe", None)
        if recipe is None:
            return
        step = next((s for s in recipe.steps if s.id == step_id), None)
        if step is None:
            return
        from scope.config import DETECTOR_SPECS
        label = DETECTOR_SPECS.get(step.detector, {}).get("label", step.detector)
        gate = step.gate
        tol = step.tolerance
        gate_text = {
            "at_start": "一开始就检查",
            "after_step": "等指定工步完成后",
            "after_progress": "等指定工步达到进度后",
            "after_any_prev": "前面任一步完成后",
            "after_all_prev": "前面所有步骤都完成后",
            "manual": "人工确认后开始",
        }.get(str(gate.mode), "未知设置")
        if gate.after:
            target = recipe.step_by_id(gate.after)
            wait_name = target.action_name() if target else gate.after
            gate_text += f"（等待：{wait_name}）"
        if gate.fallback_s:
            gate_text += f"，等待超过 {gate.fallback_s:.0f} 秒自动继续"
        complete_label = {
            "coverage": "覆盖比例",
            "ratio": "面积比例",
            "count_changed": "发生变化的目标数",
            "threshold": "达到数值阈值",
        }.get(str(step.complete.mode), "未知设置")
        need = float(step.complete.need)
        if step.complete.mode in ("coverage", "ratio"):
            complete_text = f"{complete_label}达到 {need * 100:.0f}%"
        else:
            complete_text = f"{complete_label}达到 {need:g}"
        tol_text = "关闭"
        if tol.enabled:
            keep_name = "本轮结束"
            if tol.keep_until:
                target = recipe.step_by_id(tol.keep_until)
                keep_name = target.action_name() if target else tol.keep_until
            expire = "允许后续继续，之后可补做" if tol.on_expire == "continue"                 else "继续等待，后续不开始"
            tol_text = (f"最多晚 {tol.grace_s:.0f} 秒；最晚补做到「{keep_name}」；"
                        f"到期后{expire}")
        views = [str(v) for v in (getattr(step, "views", None) or []) if str(v)]
        fusion = str(getattr(step, "fusion", "primary") or "primary")
        lines = [f"{step.display_name(recipe.steps.index(step) + 1)}",
                 f"状态：{'启用' if step.enabled else '停用'} · "
                 f"{'必须完成' if step.required else '可选'}",
                 f"检测方式：{label}",
                 f"检测区域：{', '.join(step.roi_refs) or '未指定'}",
                 f"使用相机：{', '.join(views) or '主相机'}",
                 f"开始条件：{gate_text}",
                 f"完成条件：{complete_text}",
                 f"允许延后完成：{tol_text}",
                 f"限时：{step.timeout_s:.0f} 秒", ""]
        if len(views) > 1 or fusion != "primary":
            fusion_label = {
                "primary": "只用主相机",
                "any": "任一相机完成即可",
                "all": "所有相机都要完成",
                "quorum": "至少指定数量的相机完成",
                "items_any": "按检测部位合并（任一相机看到即可）",
                "items_all": "按检测部位合并（所有相机都要看到）",
            }.get(fusion, fusion)
            lines.insert(5, f"多相机判定：{fusion_label}")
        specs = DETECTOR_SPECS.get(step.detector, {}).get("params", [])
        shown = set()
        for spec in specs:
            key = spec["key"]
            if key not in step.params:
                continue
            mark = "（进阶）" if spec.get("level") == "advanced" else ""
            lines.append(f"　{spec.get('label', key)}{mark} = {step.params[key]}")
            shown.add(key)
        for key, value in step.params.items():
            if key not in shown:                 # 旧配方里规格表没有的键也照实列出
                lines.append(f"　{key} = {value}")
        self.params_label.setText("\n".join(lines))
