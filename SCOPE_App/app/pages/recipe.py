"""配方管理页：配方台账 + 工步拖拽排序 + 容差/解锁/参数编辑。

这一页是“生产配方”的唯一编辑器；监控页右侧的工步清单保持只读。
改完点“保存并应用”会先停检测、写盘、再按新配方重建引擎。
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox,
                               QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QFrame, QHBoxLayout,
                               QInputDialog, QLabel, QLayout, QLineEdit,
                               QListWidget, QListWidgetItem, QMenu, QMessageBox,
                               QPlainTextEdit, QPushButton, QScrollArea,
                               QSpinBox, QSplitter, QVBoxLayout, QWidget)

from scope.config import (DETECTOR_SPECS, SCHEMA_VERSION, CompleteRule, GateRule,
                          Recipe, StepDef, ToleranceRule, default_params,
                          detector_label, validate_recipe)
from scope.config.schema import recipe_from_dict
from scope.config.store import RecipeConflict
from scope.runtime import log_exception

from .. import theme
from ..widgets.common import Card, hline

# 检测器 -> 默认 ROI 组 / 完成判据
DETECTOR_DEFAULTS = {
    "corner_shim": ("count_changed", 4.0, ["corners"]),
    "edge_sweep": ("coverage", 0.5, ["long_edges"]),
    "edge_sticker": ("ratio", 1.0, ["long_sticker"]),
    "weld_mark": ("ratio", 0.9, ["weld_rings"]),
    "dust_coverage": ("coverage", 0.85, ["main_board"]),
}
PHASE_DEFAULTS = {
    "corner_shim": "装配",
    "edge_sweep": "装配",
    "edge_sticker": "装配",
    "weld_mark": "检验",
    "dust_coverage": "清洁",
}

GATE_LABELS = [
    ("at_start", "开始时即评估"),
    ("after_step", "前序工步完成后"),
    ("after_progress", "前序达到进度后"),
    ("after_any_prev", "任一前序完成后"),
    ("after_all_prev", "全部前序完成后"),
    ("manual", "仅手动放行"),
]
TOL_LABELS = [("continue", "放行后续并保留补做"), ("block", "继续阻塞等待")]
STATUS_LABELS = [("draft", "草稿"), ("active", "生效"), ("archived", "归档")]


class RecipePage(QWidget):
    """配方编辑页。"""

    def __init__(self, store, main_window=None, parent=None) -> None:
        super().__init__(parent)
        self.store = store
        self.main = main_window
        self.recipe: Recipe | None = None
        self._loaded_revision = 0
        self._dirty = False
        self._loading = False
        self._selected_id = ""
        self._param_widgets: dict = {}
        self._order_undo: list = []
        self._order_redo: list = []
        self._build_ui()
        self._bind_shortcuts()
        self.reload()

    # ================================================================ 界面
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_toolbar())

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(self._build_step_list())
        split.addWidget(self._build_detail())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([360, 900])
        root.addWidget(split, 1)
        root.addWidget(self._build_validation())

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self._undo_order)
        QShortcut(QKeySequence("Ctrl+Y"), self, activated=self._redo_order)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self._save_only)

    def _build_toolbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("TopBar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(10, 6, 10, 6)
        h.setSpacing(6)
        h.addWidget(QLabel("配方"))
        self.cb_recipe = QComboBox()
        self.cb_recipe.setMinimumWidth(220)
        self.cb_recipe.setToolTip(
            "● = 当前生产配方；选中「生效」配方会切换生产，"
            "选中「草稿/归档」只进入编辑，不切生产。")
        self.cb_recipe.currentIndexChanged.connect(self._on_recipe_selected)
        h.addWidget(self.cb_recipe)
        self.lbl_dirty = QLabel("已保存")
        self.lbl_dirty.setProperty("role", "dim")
        h.addWidget(self.lbl_dirty)
        self.lbl_mode = QLabel("—")
        self.lbl_mode.setProperty("role", "dim")
        h.addWidget(self.lbl_mode)
        for text, slot, role in (
                ("新建", self._new_recipe, "tool"),
                ("复制", self._copy_recipe, "tool"),
                ("删除", self._delete_recipe, "tool"),
                ("保存", self._save_only, "tool"),
                ("保存并应用", self._save, "primary"),
                ("另存为", self._save_as, "tool")):
            btn = QPushButton(text)
            btn.setProperty("role", role)
            btn.clicked.connect(slot)
            h.addWidget(btn)
        more = QPushButton("更多")
        more.setProperty("role", "tool")
        menu = QMenu(more)
        for text, slot in (("历史快照", self._show_history),
                           ("重新载入", self._reload),
                           ("导出 JSON", self._export),
                           ("导入 JSON", self._import)):
            menu.addAction(text, slot)
        more.setMenu(menu)
        h.addWidget(more)
        h.addStretch(1)
        return bar

    def _build_step_list(self) -> QWidget:
        host = QWidget()
        v = QVBoxLayout(host)
        v.setContentsMargins(8, 8, 4, 8)
        v.setSpacing(6)
        head = QLabel("工步顺序（拖动行调整，数组顺序即执行顺序）。"
                      "拖动后 after_step/after_progress 依赖会按新顺序重连；"
                      "如还有并行依赖，点「重排为顺序链」。")
        head.setProperty("role", "dim")
        head.setWordWrap(True)
        v.addWidget(head)
        self.step_list = QListWidget()
        self.step_list.setDragDropMode(QAbstractItemView.InternalMove)
        self.step_list.setDefaultDropAction(Qt.MoveAction)
        self.step_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.step_list.setAlternatingRowColors(False)
        self.step_list.itemSelectionChanged.connect(self._on_step_selected)
        self.step_list.model().rowsMoved.connect(lambda *_: self._on_rows_moved())
        v.addWidget(self.step_list, 1)

        row = QHBoxLayout()
        for text, slot in (("新增", self._add_step),
                           ("复制", self._duplicate_step),
                           ("删除", self._delete_step),
                           ("上移", lambda: self._move_step(-1)),
                           ("下移", lambda: self._move_step(1))):
            btn = QPushButton(text)
            btn.setProperty("role", "tool")
            btn.clicked.connect(slot)
            row.addWidget(btn)
        v.addLayout(row)
        row2 = QHBoxLayout()
        btn_chain = QPushButton("重排为顺序链")
        btn_chain.setProperty("role", "tool")
        btn_chain.setToolTip("把每一步的解锁改为“前一步完成后”，第一步改为开始时即评估")
        btn_chain.clicked.connect(self._make_chain)
        row2.addWidget(btn_chain)
        row2.addStretch(1)
        v.addLayout(row2)
        return host

    def _build_detail(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        host = QWidget()
        v = QVBoxLayout(host)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(8)
        # 让滚动区按内容的最小高度撑开，否则 QFormLayout 会被压扁成几像素高
        v.setSizeConstraint(QLayout.SetMinimumSize)

        meta = Card("配方信息")
        mf = QFormLayout()
        mf.setContentsMargins(0, 0, 0, 0)
        self.ed_recipe_name = QLineEdit()
        self.ed_version = QLineEdit()
        self.cb_status = QComboBox()
        for key, label in STATUS_LABELS:
            self.cb_status.addItem(label, key)
        self.ed_tags = QLineEdit()
        self.ed_tags.setPlaceholderText("逗号分隔，例如：一线, 装配段, 电池包")
        self.ed_desc = QLineEdit()
        for widget in (self.ed_recipe_name, self.ed_version, self.ed_tags, self.ed_desc):
            widget.editingFinished.connect(self._on_meta_changed)
        self.cb_status.currentIndexChanged.connect(self._on_meta_changed)
        mf.addRow("名称", self.ed_recipe_name)
        mf.addRow("版本", self.ed_version)
        mf.addRow("状态", self.cb_status)
        mf.addRow("标签", self.ed_tags)
        mf.addRow("说明", self.ed_desc)
        meta.body.addLayout(mf)
        v.addWidget(meta)

        step = Card("工步配置")
        self.lbl_step_title = QLabel("未选择工步")
        self.lbl_step_title.setProperty("role", "h3")
        self.lbl_step_title.setStyleSheet("background:transparent;")
        step.body.addWidget(self.lbl_step_title)
        sf = QFormLayout()
        sf.setContentsMargins(0, 0, 0, 0)
        self.ed_action = QLineEdit()
        self.ed_phase = QLineEdit()
        self.ed_phase.setPlaceholderText("准备 / 装配 / 检验 / 清洁")
        self.cb_detector = QComboBox()
        for key in DETECTOR_SPECS:
            self.cb_detector.addItem(detector_label(key), key)
        self.cb_detector.currentIndexChanged.connect(self._on_detector_changed)
        self.ed_roi = QLineEdit()
        self.ed_roi.setPlaceholderText("逗号分隔，例如：weld_rings")
        self.chk_enabled = QCheckBox("启用")
        self.chk_required = QCheckBox("必需（可选步不阻塞后续）")
        self.sp_timeout = QDoubleSpinBox()
        self.sp_timeout.setRange(0.0, 3600.0)
        self.sp_timeout.setDecimals(1)
        self.sp_timeout.setSuffix(" s")
        for widget in (self.ed_action, self.ed_phase, self.ed_roi):
            widget.editingFinished.connect(self._on_form_changed)
        for widget in (self.chk_enabled, self.chk_required):
            widget.toggled.connect(self._on_form_changed)
        self.sp_timeout.valueChanged.connect(self._on_form_changed)
        sf.addRow("动作名称", self.ed_action)
        sf.addRow("阶段", self.ed_phase)
        sf.addRow("检测器", self.cb_detector)
        sf.addRow("ROI 组", self.ed_roi)
        self.ed_views = QLineEdit()
        self.ed_views.setPlaceholderText("相机 id，逗号分隔，例如 CAM1,CAM2；空=主相机")
        self.cb_fusion = QComboBox()
        self.cb_fusion.addItem("主相机（默认）", "primary")
        self.cb_fusion.addItem("任一视角（any）", "any")
        self.cb_fusion.addItem("全部视角（all）", "all")
        self.cb_fusion.addItem("法定人数（quorum）", "quorum")
        self.cb_fusion.addItem("item 并集（items_any）", "items_any")
        self.cb_fusion.addItem("item 全视角互证（items_all）", "items_all")
        self.sp_quorum = QSpinBox()
        self.sp_quorum.setRange(1, 8)
        self.sp_quorum.setEnabled(False)
        for widget in (self.ed_views,):
            widget.editingFinished.connect(self._on_form_changed)
        self.ed_views.textChanged.connect(self._update_view_hint)
        self.cb_fusion.currentIndexChanged.connect(self._on_fusion_changed)
        self.sp_quorum.valueChanged.connect(self._on_form_changed)
        sf.addRow("识别视角", self.ed_views)
        row_fusion = QWidget()
        hfus = QHBoxLayout(row_fusion)
        hfus.setContentsMargins(0, 0, 0, 0)
        hfus.addWidget(self.cb_fusion, 1)
        hfus.addWidget(QLabel("quorum"))
        hfus.addWidget(self.sp_quorum)
        sf.addRow("多视角融合", row_fusion)
        flags = QHBoxLayout()
        flags.addWidget(self.chk_enabled)
        flags.addWidget(self.chk_required)
        flags.addStretch(1)
        sf.addRow("标记", flags)
        sf.addRow("超时", self.sp_timeout)
        step.body.addLayout(sf)
        self.lbl_view_hint = QLabel("")
        self.lbl_view_hint.setWordWrap(True)
        self.lbl_view_hint.setProperty("role", "dim")
        step.body.addWidget(self.lbl_view_hint)
        step.body.addWidget(hline())

        gate = QLabel("解锁（何时开始评估本步）")
        gate.setStyleSheet(f"color:{theme.ACCENT};background:transparent;")
        step.body.addWidget(gate)
        gf = QFormLayout()
        gf.setContentsMargins(0, 0, 0, 0)
        self.cb_gate_mode = QComboBox()
        for key, label in GATE_LABELS:
            self.cb_gate_mode.addItem(label, key)
        self.cb_gate_mode.currentIndexChanged.connect(self._on_gate_mode_changed)
        self.cb_gate_after = QComboBox()
        self.sp_gate_need = QDoubleSpinBox()
        self.sp_gate_need.setRange(0.0, 1.0)
        self.sp_gate_need.setDecimals(2)
        self.sp_gate_need.setSingleStep(0.05)
        self.sp_fallback = QDoubleSpinBox()
        self.sp_fallback.setRange(0.0, 600.0)
        self.sp_fallback.setDecimals(1)
        self.sp_fallback.setSuffix(" s")
        self.cb_on_fallback = QComboBox()
        self.cb_on_fallback.addItem("超时兜底放行", "unlock")
        self.cb_on_fallback.addItem("超时继续阻塞", "block")
        for widget in (self.cb_gate_after, self.sp_gate_need, self.sp_fallback,
                       self.cb_on_fallback):
            widget.currentIndexChanged.connect(self._on_form_changed) \
                if isinstance(widget, QComboBox) else widget.valueChanged.connect(self._on_form_changed)
        gf.addRow("解锁方式", self.cb_gate_mode)
        gf.addRow("依赖工步", self.cb_gate_after)
        gf.addRow("进度阈值", self.sp_gate_need)
        gf.addRow("兜底", self.sp_fallback)
        gf.addRow("兜底动作", self.cb_on_fallback)
        step.body.addLayout(gf)
        step.body.addWidget(hline())

        comp = QLabel("完成判据")
        comp.setStyleSheet(f"color:{theme.ACCENT};background:transparent;")
        step.body.addWidget(comp)
        cf = QFormLayout()
        cf.setContentsMargins(0, 0, 0, 0)
        self.cb_complete_mode = QComboBox()
        for key, label in (("coverage", "覆盖率"), ("ratio", "比例"),
                           ("count_changed", "状态翻转个数"), ("threshold", "阈值")):
            self.cb_complete_mode.addItem(label, key)
        self.sp_complete_need = QDoubleSpinBox()
        self.sp_complete_need.setRange(0.0, 1000.0)
        self.sp_complete_need.setDecimals(3)
        self.sp_complete_need.setSingleStep(0.05)
        self.cb_complete_mode.currentIndexChanged.connect(self._on_form_changed)
        self.sp_complete_need.valueChanged.connect(self._on_form_changed)
        cf.addRow("判据", self.cb_complete_mode)
        cf.addRow("阈值", self.sp_complete_need)
        step.body.addLayout(cf)
        step.body.addWidget(hline())

        tol = QLabel("容差（未完成也允许后续继续）")
        tol.setStyleSheet(f"color:{theme.ACCENT};background:transparent;")
        step.body.addWidget(tol)
        tf = QFormLayout()
        tf.setContentsMargins(0, 0, 0, 0)
        self.chk_tol = QCheckBox("启用容差")
        self.sp_grace = QDoubleSpinBox()
        self.sp_grace.setRange(0.0, 600.0)
        self.sp_grace.setDecimals(1)
        self.sp_grace.setSuffix(" s")
        self.cb_keep_until = QComboBox()
        self.cb_on_expire = QComboBox()
        for key, label in TOL_LABELS:
            self.cb_on_expire.addItem(label, key)
        self.chk_tol.toggled.connect(self._on_tol_toggled)
        self.sp_grace.valueChanged.connect(self._on_form_changed)
        self.cb_keep_until.currentIndexChanged.connect(self._on_form_changed)
        self.cb_on_expire.currentIndexChanged.connect(self._on_form_changed)
        tf.addRow("", self.chk_tol)
        tf.addRow("宽限", self.sp_grace)
        tf.addRow("补做截止", self.cb_keep_until)
        tf.addRow("到期处理", self.cb_on_expire)
        step.body.addLayout(tf)
        self.lbl_tol_hint = QLabel("")
        self.lbl_tol_hint.setWordWrap(True)
        self.lbl_tol_hint.setProperty("role", "dim")
        step.body.addWidget(self.lbl_tol_hint)
        v.addWidget(step)

        params = Card("检测器参数")
        self.param_host = QWidget()
        self.param_form = QFormLayout(self.param_host)
        self.param_form.setContentsMargins(0, 0, 0, 0)
        params.body.addWidget(self.param_host)
        v.addWidget(params)
        v.addStretch(1)
        scroll.setWidget(host)
        return scroll

    def _build_validation(self) -> QWidget:
        box = Card("校验报告")
        self.validation = QPlainTextEdit()
        self.validation.setReadOnly(True)
        self.validation.setMaximumHeight(96)
        self.validation.setFont(theme.mono_font(11))
        self.validation.setStyleSheet(f"background:{theme.PANEL};")
        box.body.addWidget(self.validation)
        return box

    # ================================================================ 载入/刷新
    def reload(self) -> None:
        current = self.cb_recipe.currentData()
        ids: list[str] = []
        self._loading = True
        self.cb_recipe.blockSignals(True)
        self.cb_recipe.clear()
        for rid in self.store.list_ids("recipe"):
            try:
                r = self.store.load_recipe(rid)
            except Exception as exc:                   # noqa: BLE001
                log_exception("SCOPE_App", type(exc), exc, exc.__traceback__)
                continue
            if r is None:
                continue
            ids.append(rid)
            # 与顶栏同一格式（含 revision），方便一眼比对两边是不是同一版
            text = f"{r.id}  {r.name}  v{r.version} · r{r.revision}"
            self.cb_recipe.addItem(text, r.id)
            # 记下不带“生产中”标记的原始文案，切换后按配方 id 重新加标记
            self.cb_recipe.setItemData(self.cb_recipe.count() - 1, text,
                                       Qt.UserRole + 1)
        self.cb_recipe.blockSignals(False)
        self._loading = False
        target = current if current in ids else (ids[0] if ids else "")
        if target:
            idx = self.cb_recipe.findData(target)
            if idx >= 0:
                self.cb_recipe.blockSignals(True)
                self.cb_recipe.setCurrentIndex(idx)
                self.cb_recipe.blockSignals(False)
            self._load_recipe(target)
            self._refresh_production_mark()
        else:
            self.recipe = None
            self.step_list.clear()
            self._clear_step_form()
            self.validation.setPlainText("没有配方，请先点「新建」。")

    def set_recipe(self, recipe) -> None:
        if recipe is None:
            return
        if self.recipe is not None and self.recipe.id == recipe.id:
            # 同一个配方：保存后主程序会回调到这里，不覆盖编辑器里的未保存内容
            return
        if self._dirty:
            # 编辑中切工位/配方：保留编辑器，避免静默丢失未保存修改
            self._refresh_production_mark()
            self._set_status(f"生产配方已切换为 {recipe.id}；"
                             f"编辑器有未保存修改，仍停留在 {self.recipe.id}")
            return
        self._load_recipe(recipe.id)

    def _is_editing_draft(self) -> bool:
        """当前编辑对象是否是“未投产”的草稿/归档。"""
        if self.recipe is None or self.recipe.status == "active":
            return False
        main = self.main
        production = getattr(getattr(main, "recipe", None), "id", "") if main else ""
        return bool(production and self.recipe.id != production)

    def reload_external(self) -> None:
        """外部（热重载/其他编辑器）改了配置时调用；有未保存修改时不覆盖。"""
        if self._dirty:
            self._set_status("配方有未保存修改，未自动载入外部变更")
            return
        self.reload()

    def _on_recipe_selected(self, _index: int) -> None:
        if self._loading:
            return
        rid = self.cb_recipe.currentData()
        if not rid or (self.recipe is not None and rid == self.recipe.id):
            return
        if not self._confirm_discard():
            self._sync_combo()
            return
        try:
            target = self.store.load_recipe(str(rid))
        except Exception as exc:                       # noqa: BLE001
            log_exception("SCOPE_App", type(exc), exc, exc.__traceback__)
            self._set_status(f"读取配方 {rid} 失败：{exc}")
            self._sync_combo()
            return
        if target is None:
            self._set_status(f"配方 {rid} 不存在")
            self._sync_combo()
            return
        # 草稿/归档只作为编辑对象；选中它们不碰正在生产的那一份。
        if target.status != "active":
            self._load_recipe(rid)
            label = dict(STATUS_LABELS).get(target.status, target.status)
            self._set_status(f"已载入{label}配方 {rid} 编辑；"
                             "投产请先把状态改为「生效」再点「保存并应用」")
            return
        main = self.main
        station = getattr(main, "station", None) if main is not None else None
        if main is not None and station is not None:
            msg = f"把生产配方切换为 {rid}？"
            if getattr(main, "engine", None) is not None:
                msg += "\n\n当前检测会停止，确认后点「开始检测」按新配方运行。"
            if QMessageBox.question(self, "切换生产配方", msg + "\n\n继续？",
                                    QMessageBox.Yes | QMessageBox.No,
                                    QMessageBox.Yes) != QMessageBox.Yes:
                self._sync_combo()
                return
            # 先切编辑对象；apply_config 内部再 set_recipe 时会因 id 相同直接返回
            self._load_recipe(rid)
            try:
                main.apply_config(station.id, rid, start=False)
            except Exception as exc:                   # noqa: BLE001
                log_exception("SCOPE_App", type(exc), exc, exc.__traceback__)
                self._set_status(f"切换生产配方失败：{exc}")
            applied = getattr(main, "recipe", None)
            if applied is None or applied.id != rid:
                self.reload()                          # 没切成：按磁盘实际状态重来
                return
            self._set_status(f"生产配方已切换为 {rid}；检测已停止，"
                             "请点「开始检测」运行")
            return
        # 没有主程序上下文（独立使用本页）：只换编辑对象
        self._load_recipe(rid)

    def _load_recipe(self, rid: str) -> None:
        try:
            recipe = self.store.load_recipe(rid)
        except Exception as exc:                       # noqa: BLE001
            log_exception("SCOPE_App", type(exc), exc, exc.__traceback__)
            self._set_status(f"载入失败：{exc}")
            return
        if recipe is None:
            return
        self.recipe = recipe
        self._loaded_revision = int(recipe.revision)
        self._dirty = False
        self._order_undo.clear()
        self._order_redo.clear()
        self._set_dirty(False)
        self._refresh_all(recipe.steps[0].id if recipe.steps else "")
        self._sync_combo()

    def _sync_combo(self) -> None:
        if self.recipe is None:
            return
        idx = self.cb_recipe.findData(self.recipe.id)
        if idx >= 0:
            self.cb_recipe.blockSignals(True)
            self.cb_recipe.setCurrentIndex(idx)
            self.cb_recipe.blockSignals(False)
        self._refresh_production_mark()

    def refresh_binding_badge(self) -> None:
        """主程序换了生产配方后调用：刷新下拉里的“● 生产中”标记。"""
        self._refresh_production_mark()

    def _refresh_production_mark(self) -> None:
        """在下拉里标出正在生产的那一份，并说明当前是生产还是草稿编辑。"""
        main = self.main
        production = getattr(getattr(main, "recipe", None), "id", "") if main else ""
        for i in range(self.cb_recipe.count()):
            rid = str(self.cb_recipe.itemData(i) or "")
            base = str(self.cb_recipe.itemData(i, Qt.UserRole + 1)
                       or self.cb_recipe.itemText(i))
            if base.startswith("● "):
                base = base[2:]
            self.cb_recipe.setItemData(i, base, Qt.UserRole + 1)
            self.cb_recipe.setItemText(
                i, f"● {base}" if rid and rid == production else base)
        label = getattr(self, "lbl_mode", None)
        if label is None:
            return
        if main is None:
            text, color = "编辑中", theme.DIM
        elif self.recipe is None:
            text, color = "未选择", theme.DIM
        elif self.recipe.id == production:
            text, color = "● 生产中", theme.DONE
        elif self.recipe.status == "draft":
            text, color = "草稿 · 未投产", theme.WARN
        elif self.recipe.status == "archived":
            text, color = "已归档 · 未投产", theme.DIM
        else:
            text, color = "生效 · 未投产", theme.WARN
        label.setText(text)
        label.setProperty("role", "caption")
        label.setStyleSheet(f"color:{color};")

    def _refresh_all(self, select_id: str = "") -> None:
        if self.recipe is None:
            return
        self._loading = True
        self.ed_recipe_name.setText(self.recipe.name)
        self.ed_version.setText(self.recipe.version)
        self.ed_tags.setText(", ".join(self.recipe.tags or []))
        self.ed_desc.setText(self.recipe.description or "")
        idx = self.cb_status.findData(self.recipe.status)
        if idx >= 0:
            self.cb_status.setCurrentIndex(idx)
        self._loading = False
        self._refresh_step_list(select_id)
        self._refresh_validation()

    def _refresh_step_list(self, select_id: str = "") -> None:
        self._loading = True
        self.step_list.clear()
        if self.recipe is not None:
            for i, st in enumerate(self.recipe.steps, start=1):
                item = QListWidgetItem(self._step_text(i, st))
                item.setData(Qt.UserRole, st.id)
                item.setToolTip(self._step_tooltip(i, st))
                item.setFlags(item.flags() | Qt.ItemIsDragEnabled
                              | Qt.ItemIsSelectable | Qt.ItemIsEnabled)
                if not st.enabled:
                    item.setForeground(QBrush(QColor(theme.DIM)))
                self.step_list.addItem(item)
        self._loading = False
        ids = [st.id for st in (self.recipe.steps if self.recipe else [])]
        if not ids:
            self._selected_id = ""
            self._clear_step_form()
            return
        target = select_id if select_id in ids else ids[0]
        self._selected_id = target
        idx = ids.index(target)
        self.step_list.blockSignals(True)
        self.step_list.setCurrentRow(idx)
        self.step_list.blockSignals(False)
        self._load_step_form()

    def _step_text(self, i: int, st: StepDef) -> str:
        tags = []
        if not st.enabled:
            tags.append("停用")
        if not st.required:
            tags.append("可选")
        if st.tolerance.enabled:
            tags.append("容差")
        suffix = ("  " + "/".join(tags)) if tags else ""
        views = getattr(st, "views", None) or []
        if views:
            suffix += "  " + "+".join(views)
            if str(getattr(st, "fusion", "primary")) != "primary":
                suffix += f"/{st.fusion}"
        return (f"{i}. {st.action_name()}  [{detector_label(st.detector)}]  "
                f"{st.timeout_s:.0f}s{suffix}")

    def _step_tooltip(self, i: int, st: StepDef) -> str:
        gate = st.gate
        views = [str(v) for v in (getattr(st, "views", None) or []) if str(v)]
        if views:
            view_text = "、".join(views)
        else:
            default = self._default_view_id()
            view_text = f"主相机 {default}" if default else "主相机"
        lines = [f"id={st.id}",
                 f"解锁：{gate.mode}" + (f"（{gate.after}）" if gate.after else ""),
                 f"完成：{st.complete.mode} ≥ {st.complete.need}",
                 f"ROI：{', '.join(st.roi_refs) or '未指定'}",
                 f"视角：{view_text}"
                 f" · 融合 {getattr(st, 'fusion', 'primary')}"]
        if st.tolerance.enabled:
            lines.append(f"容差：+{st.tolerance.grace_s:.0f}s，"
                         f"截止 {st.tolerance.keep_until or '本轮结束'}，"
                         f"{st.tolerance.on_expire}")
        return "\n".join(lines)

    # ================================================================ 选中/表单
    def _on_step_selected(self) -> None:
        if self._loading:
            return
        item = self.step_list.currentItem()
        if item is None:
            return
        sid = item.data(Qt.UserRole)
        if sid and sid != self._selected_id:
            self._selected_id = sid
            self._load_step_form()

    def _current_step(self) -> StepDef | None:
        if self.recipe is None or not self._selected_id:
            return None
        return self.recipe.step_by_id(self._selected_id)

    def _load_step_form(self) -> None:
        st = self._current_step()
        if st is None:
            self._clear_step_form()
            return
        index = self.recipe.steps.index(st) + 1 if self.recipe else 1
        self._loading = True
        self.lbl_step_title.setText(f"步骤{index} · {st.action_name()}")
        self.ed_action.setText(st.action_name())
        self.ed_phase.setText(st.phase or "")
        di = self.cb_detector.findData(st.detector)
        if di >= 0:
            self.cb_detector.setCurrentIndex(di)
        self.ed_roi.setText(", ".join(st.roi_refs or []))
        self.ed_views.setText(", ".join(getattr(st, "views", None) or []))
        fi = self.cb_fusion.findData(str(getattr(st, "fusion", "primary") or "primary"))
        self.cb_fusion.setCurrentIndex(max(0, fi))
        self.sp_quorum.setValue(max(1, int(getattr(st, "quorum", 1) or 1)))
        self.sp_quorum.setEnabled(self.cb_fusion.currentData() == "quorum")
        self._update_view_hint()
        self.chk_enabled.setChecked(bool(st.enabled))
        self.chk_required.setChecked(bool(st.required))
        self.sp_timeout.setValue(float(st.timeout_s))
        # gate
        gi = self.cb_gate_mode.findData(st.gate.mode)
        if gi < 0:
            self.cb_gate_mode.addItem(f"未知：{st.gate.mode}", st.gate.mode)
            gi = self.cb_gate_mode.count() - 1
        self.cb_gate_mode.setCurrentIndex(gi)
        self._sync_gate_after(st)
        self.sp_gate_need.setValue(float(st.gate.need))
        self.sp_fallback.setValue(float(st.gate.fallback_s))
        fi = self.cb_on_fallback.findData(st.gate.on_fallback)
        self.cb_on_fallback.setCurrentIndex(max(0, fi))
        # complete
        ci = self.cb_complete_mode.findData(st.complete.mode)
        if ci < 0:
            self.cb_complete_mode.addItem(f"未知：{st.complete.mode}", st.complete.mode)
            ci = self.cb_complete_mode.count() - 1
        self.cb_complete_mode.setCurrentIndex(ci)
        self.sp_complete_need.setValue(float(st.complete.need))
        # tolerance
        self.chk_tol.setChecked(bool(st.tolerance.enabled))
        self.sp_grace.setValue(float(st.tolerance.grace_s))
        self._sync_keep_until(st)
        ei = self.cb_on_expire.findData(st.tolerance.on_expire)
        self.cb_on_expire.setCurrentIndex(max(0, ei))
        self._rebuild_param_form(st.detector)
        self._set_param_values(st.params)
        injected = self._INJECTED_PARAMS.get(st.detector)
        if injected and st.complete.mode in ("coverage", "ratio"):
            item = self._param_widgets.get(injected)
            if item is not None:
                item[0].setValue(float(st.complete.need))
        self._update_gate_enabled()
        self._update_tol_enabled()
        self._loading = False

    def _clear_step_form(self) -> None:
        self._loading = True
        self.lbl_step_title.setText("未选择工步")
        for widget in (self.ed_action, self.ed_phase, self.ed_roi, self.ed_views):
            widget.clear()
        self.cb_fusion.setCurrentIndex(0)
        self.sp_quorum.setValue(1)
        self.sp_quorum.setEnabled(False)
        self._update_view_hint()
        self._rebuild_param_form("")
        self.step_list.clearSelection()
        self._loading = False

    def _sync_gate_after(self, st: StepDef) -> None:
        self.cb_gate_after.blockSignals(True)
        self.cb_gate_after.clear()
        if self.recipe:
            current_index = self.recipe.steps.index(st)
            for i, other in enumerate(self.recipe.steps, start=1):
                if i - 1 >= current_index:
                    break
                self.cb_gate_after.addItem(
                    f"{i}. {other.action_name()}", other.id)
            idx = self.cb_gate_after.findData(st.gate.after)
            if idx < 0 and st.gate.after:
                self.cb_gate_after.addItem(f"⚠ {st.gate.after}", st.gate.after)
                idx = self.cb_gate_after.count() - 1
            if idx >= 0:
                self.cb_gate_after.setCurrentIndex(idx)
        self.cb_gate_after.blockSignals(False)

    def _sync_keep_until(self, st: StepDef) -> None:
        self.cb_keep_until.blockSignals(True)
        self.cb_keep_until.clear()
        self.cb_keep_until.addItem("本轮结束", "")
        if self.recipe:
            current_index = self.recipe.steps.index(st)
            for i, other in enumerate(self.recipe.steps, start=1):
                if i - 1 <= current_index:
                    continue
                self.cb_keep_until.addItem(f"{i}. {other.action_name()}", other.id)
            idx = self.cb_keep_until.findData(st.tolerance.keep_until)
            if idx < 0 and st.tolerance.keep_until:
                self.cb_keep_until.addItem(f"⚠ {st.tolerance.keep_until}",
                                           st.tolerance.keep_until)
                idx = self.cb_keep_until.count() - 1
            self.cb_keep_until.setCurrentIndex(max(0, idx))
        self.cb_keep_until.blockSignals(False)

    # ================================================================ 表单 -> 配方
    def _on_meta_changed(self, *_args) -> None:
        if self._loading or self.recipe is None:
            return
        self.recipe.name = self.ed_recipe_name.text().strip() or self.recipe.name
        self.recipe.version = self.ed_version.text().strip() or self.recipe.version
        self.recipe.status = self.cb_status.currentData() or self.recipe.status
        self.recipe.tags = [x.strip() for x in self.ed_tags.text().split(",")
                            if x.strip()]
        self.recipe.description = self.ed_desc.text().strip()
        self._mark_dirty()
        self._sync_combo_text()

    def _on_fusion_changed(self, *_args) -> None:
        if self._loading:
            return
        fusion = str(self.cb_fusion.currentData() or "primary")
        self.sp_quorum.setEnabled(fusion == "quorum")
        self._update_view_hint()
        self._on_form_changed()

    def _default_view_id(self) -> str:
        """本步未写 views 时实际使用的视角：工位主相机优先。"""
        station = getattr(self.main, "station", None)
        if station is not None:
            try:
                return str(station.primary_camera().id)
            except Exception:
                pass
        calib = getattr(self.main, "calib", None)
        if calib is not None:
            try:
                return str(calib.primary_view().camera_id)
            except Exception:
                pass
        return ""

    def _update_view_hint(self, *_args) -> None:
        if not hasattr(self, "lbl_view_hint"):
            return
        views = [v.strip() for v in self.ed_views.text().split(",")
                 if v.strip()]
        if views:
            prefix = f"识别视角：{'、'.join(views)}。"
        else:
            default = self._default_view_id()
            prefix = (f"未指定视角 → 按工位主相机 {default} 运行。"
                      if default else "未指定视角。")
        fusion = str(self.cb_fusion.currentData() or "primary")
        if fusion in ("items_any", "items_all"):
            text = ("item 级融合：各视角 ROI 可只包含自己看得见的部位，"
                    "按“组名:item 名/行列号”合并；四角/焊环建议用这种方式。")
        elif fusion == "all":
            text = ("所有 assigned 视角都必须完成；各视角 item 集合必须一致，"
                    "否则校验会报错。只看一部分请改用 items_any/items_all。")
        elif fusion in ("any", "quorum"):
            text = ("工步级融合：各视角应看全同一部位；只看一部分时进度不可比，"
                    "请改用 items_any/items_all。")
        elif fusion == "primary":
            text = "只用第一个视角判定；主视角失效不会自动换路。"
        else:
            text = ""
        self.lbl_view_hint.setText(prefix + text)

    def _on_form_changed(self, *_args) -> None:
        if self._loading:
            return
        st = self._current_step()
        if st is None or self.recipe is None:
            return
        st.action = self.ed_action.text().strip() or detector_label(st.detector)
        st.name = st.action
        st.phase = self.ed_phase.text().strip()
        st.detector = self.cb_detector.currentData() or st.detector
        st.roi_refs = [x.strip() for x in self.ed_roi.text().split(",") if x.strip()]
        st.views = [x.strip() for x in self.ed_views.text().split(",") if x.strip()]
        st.fusion = str(self.cb_fusion.currentData() or "primary")
        try:
            st.quorum = max(1, int(self.sp_quorum.value()))
        except (TypeError, ValueError):
            st.quorum = 1
        st.enabled = self.chk_enabled.isChecked()
        st.required = self.chk_required.isChecked()
        st.timeout_s = float(self.sp_timeout.value())
        gate_mode = self.cb_gate_mode.currentData() or "after_step"
        st.gate.mode = gate_mode
        st.gate.after = (self.cb_gate_after.currentData() or "") \
            if gate_mode in ("after_step", "after_progress") else ""
        st.gate.need = float(self.sp_gate_need.value()) \
            if gate_mode == "after_progress" else 0.0
        st.gate.fallback_s = float(self.sp_fallback.value())
        st.gate.on_fallback = self.cb_on_fallback.currentData() or "unlock"
        st.complete.mode = self.cb_complete_mode.currentData() or "coverage"
        st.complete.need = float(self.sp_complete_need.value())
        st.tolerance.enabled = self.chk_tol.isChecked()
        st.tolerance.grace_s = float(self.sp_grace.value())
        st.tolerance.keep_until = self.cb_keep_until.currentData() or ""
        st.tolerance.on_expire = self.cb_on_expire.currentData() or "continue"
        st.params = self._read_params()
        injected = self._INJECTED_PARAMS.get(st.detector)
        if injected and st.complete.mode in ("coverage", "ratio"):
            st.params[injected] = float(st.complete.need)
            item = self._param_widgets.get(injected)
            if item is not None:
                item[0].blockSignals(True)
                item[0].setValue(float(st.complete.need))
                item[0].blockSignals(False)
        self._refresh_current_item(st)
        self._update_gate_enabled()
        self._update_tol_enabled()
        self._mark_dirty()
        self._refresh_validation()

    def _on_detector_changed(self, _index: int) -> None:
        if self._loading:
            return
        st = self._current_step()
        if st is None:
            return
        detector = self.cb_detector.currentData()
        if not detector or detector == st.detector:
            return
        old_detector = st.detector
        old_default = DETECTOR_DEFAULTS.get(old_detector, ("", 0, []))[2]
        st.detector = detector
        st.params = default_params(detector)
        mode, need, rois = DETECTOR_DEFAULTS.get(
            detector, ("coverage", 0.85, []))
        st.complete = CompleteRule(mode=mode, need=float(need))
        if not st.phase or st.phase == PHASE_DEFAULTS.get(old_detector, ""):
            st.phase = PHASE_DEFAULTS.get(detector, "")
        if not st.roi_refs or st.roi_refs == old_default:
            st.roi_refs = list(rois)
        self._loading = True
        self.ed_roi.setText(", ".join(st.roi_refs))
        self.ed_phase.setText(st.phase)
        ci = self.cb_complete_mode.findData(st.complete.mode)
        if ci >= 0:
            self.cb_complete_mode.setCurrentIndex(ci)
        self.sp_complete_need.setValue(float(st.complete.need))
        self._rebuild_param_form(detector)
        self._set_param_values(st.params)
        self._loading = False
        self._refresh_current_item(st)
        self._mark_dirty()
        self._refresh_validation()

    def _on_gate_mode_changed(self, _index: int) -> None:
        if self._loading:
            return
        self._update_gate_enabled()
        self._on_form_changed()

    def _on_tol_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._update_tol_enabled()
        self._on_form_changed()

    def _update_gate_enabled(self) -> None:
        mode = self.cb_gate_mode.currentData()
        self.cb_gate_after.setEnabled(mode in ("after_step", "after_progress"))
        self.sp_gate_need.setEnabled(mode == "after_progress")

    def _update_tol_enabled(self) -> None:
        on = self.chk_tol.isChecked()
        for widget in (self.sp_grace, self.cb_keep_until, self.cb_on_expire):
            widget.setEnabled(on)
        if on:
            self.lbl_tol_hint.setText(
                "超时后仍放行后续工步；在“补做截止”工步完成前补做成功仍算 OK，"
                "否则记 NG 并继续整轮检测。超时设为 0 表示本步不阻塞（激活即放行）。")
        else:
            self.lbl_tol_hint.setText(
                "容差关闭：本步未完成时，后续工步保持等待。")

    def _refresh_current_item(self, st: StepDef) -> None:
        ids = [s.id for s in (self.recipe.steps if self.recipe else [])]
        if st.id not in ids:
            return
        idx = ids.index(st.id)
        item = self.step_list.item(idx)
        if item is not None:
            item.setText(self._step_text(idx + 1, st))
            item.setToolTip(self._step_tooltip(idx + 1, st))
            item.setForeground(QBrush(QColor(theme.DIM if not st.enabled else theme.TEXT)))
        if self.recipe:
            self.lbl_step_title.setText(f"步骤{idx + 1} · {st.action_name()}")

    # ================================================================ 参数表单
    _INJECTED_PARAMS = {
        "edge_sweep": "cover_need",
        "weld_mark": "min_marked_ratio",
        "dust_coverage": "cover_need",
    }

    def _rebuild_param_form(self, detector: str) -> None:
        while self.param_form.rowCount():
            self.param_form.removeRow(0)
        self._param_widgets.clear()
        specs = DETECTOR_SPECS.get(detector, {}).get("params", [])
        injected = self._INJECTED_PARAMS.get(detector, "")
        for spec in specs:
            key = spec["key"]
            kind = spec.get("kind", "float")
            label = spec.get("label", key)
            if spec.get("level") == "advanced":
                label += "（进阶）"
            if key == injected:
                label += "（由完成阈值注入）"
            widget = None
            if kind == "int":
                widget = QSpinBox()
                widget.setRange(int(spec.get("lo", 0)), int(spec.get("hi", 9999)))
                widget.valueChanged.connect(self._on_param_changed)
            elif kind == "pair":
                widget = QLineEdit()
                widget.setPlaceholderText("两个值，用逗号分隔")
                widget.editingFinished.connect(self._on_param_changed)
            elif kind == "choice":
                widget = QComboBox()
                for choice in spec.get("choices", []):
                    widget.addItem(str(choice), str(choice))
                widget.currentIndexChanged.connect(self._on_param_changed)
            elif kind == "str":
                widget = QLineEdit()
                widget.editingFinished.connect(self._on_param_changed)
            else:
                widget = QDoubleSpinBox()
                widget.setRange(float(spec.get("lo", -1e9)), float(spec.get("hi", 1e9)))
                widget.setDecimals(4)
                widget.setSingleStep(0.01)
                widget.valueChanged.connect(self._on_param_changed)
            tip = spec.get("desc") or spec.get("help") or label
            widget.setToolTip(tip)
            if key == injected:
                widget.setEnabled(False)
                widget.setToolTip("这个值由上方「完成判据 / 阈值」注入，改完成阈值即可")
            self._param_widgets[key] = (widget, kind, spec)
            self.param_form.addRow(label, widget)

    def _set_param_values(self, params: dict) -> None:
        for key, (widget, kind, spec) in self._param_widgets.items():
            value = params.get(key, spec.get("default"))
            try:
                if kind == "int":
                    widget.setValue(int(float(value)))
                elif kind == "pair":
                    seq = list(value) if isinstance(value, (list, tuple)) else [0, 0]
                    widget.setText(f"{seq[0]}, {seq[1]}")
                elif kind == "choice":
                    idx = widget.findData(str(value))
                    widget.setCurrentIndex(max(0, idx))
                elif kind == "str":
                    widget.setText("" if value is None else str(value))
                else:
                    widget.setValue(float(value))
            except (TypeError, ValueError):
                pass

    def _read_params(self) -> dict:
        st = self._current_step()
        out = dict(st.params or {}) if st is not None else {}
        for key, (widget, kind, spec) in self._param_widgets.items():
            try:
                if kind == "int":
                    out[key] = int(widget.value())
                elif kind == "pair":
                    text = widget.text().replace("，", ",")
                    parts = [float(x.strip()) for x in text.split(",") if x.strip()]
                    if len(parts) == 2:
                        out[key] = [parts[0], parts[1]]
                elif kind == "choice":
                    out[key] = widget.currentData()
                elif kind == "str":
                    out[key] = widget.text()
                else:
                    out[key] = float(widget.value())
            except (TypeError, ValueError):
                continue
        return out

    def _on_param_changed(self, *_args) -> None:
        if self._loading:
            return
        self._on_form_changed()

    # ================================================================ 排序/增删
    def _push_order(self) -> None:
        if self.recipe is None:
            return
        self._order_undo.append(copy.deepcopy(self.recipe.steps))
        if len(self._order_undo) > 50:
            self._order_undo.pop(0)
        self._order_redo.clear()

    def _restore_order(self, steps: list) -> None:
        if self.recipe is None:
            return
        self.recipe.steps = steps
        ids = [s.id for s in steps]
        if self._selected_id not in ids:
            self._selected_id = ids[0] if ids else ""
        self._refresh_step_list(self._selected_id)
        self._mark_dirty()
        self._refresh_validation()

    def _undo_order(self) -> None:
        if self.recipe is None or not self._order_undo:
            return
        self._order_redo.append(copy.deepcopy(self.recipe.steps))
        self._restore_order(self._order_undo.pop())
        self._set_status("已撤销上一步顺序/工步修改")

    def _redo_order(self) -> None:
        if self.recipe is None or not self._order_redo:
            return
        self._order_undo.append(copy.deepcopy(self.recipe.steps))
        self._restore_order(self._order_redo.pop())
        self._set_status("已重做顺序/工步修改")

    def _relink_after(self) -> None:
        """拖动/上下移后，把 after_step / after_progress 重连到新的前一步。

        只改“显式依赖某一步”的模式；after_any_prev / after_all_prev / manual
        以及非首步的 at_start 保持不变，留给用户显式表达并行分支。
        """
        if self.recipe is None:
            return
        for i, st in enumerate(self.recipe.steps):
            if i == 0:
                if st.gate.mode in ("after_step", "after_progress"):
                    st.gate.mode = "at_start"
                    st.gate.after = ""
                    st.gate.need = 0.0
            elif st.gate.mode in ("after_step", "after_progress"):
                st.gate.after = self.recipe.steps[i - 1].id

    def _on_rows_moved(self) -> None:
        if self._loading or self.recipe is None:
            return
        ids = [self.step_list.item(i).data(Qt.UserRole)
               for i in range(self.step_list.count())]
        by_id = {s.id: s for s in self.recipe.steps}
        new_steps = [by_id[sid] for sid in ids if sid in by_id]
        if len(new_steps) != len(self.recipe.steps):
            return
        self._push_order()
        self.recipe.steps = new_steps
        self._relink_after()
        self._repair_gates()
        self._refresh_step_list(self._selected_id)
        self._mark_dirty()
        self._refresh_validation()
        self._set_status("顺序已修改（未保存）；依赖已按新顺序重连，Ctrl+Z 可撤销")

    def _move_step(self, delta: int) -> None:
        if self.recipe is None:
            return
        ids = [s.id for s in self.recipe.steps]
        if self._selected_id not in ids:
            return
        i = ids.index(self._selected_id)
        j = max(0, min(len(ids) - 1, i + delta))
        if i == j:
            return
        self._push_order()
        self.recipe.steps[i], self.recipe.steps[j] = \
            self.recipe.steps[j], self.recipe.steps[i]
        self._relink_after()
        self._repair_gates()
        self._refresh_step_list(self._selected_id)
        self._mark_dirty()
        self._refresh_validation()

    def _make_chain(self) -> None:
        if self.recipe is None:
            return
        self._push_order()
        for i, st in enumerate(self.recipe.steps):
            st.gate.fallback_s = 0.0
            if i == 0:
                st.gate.mode = "at_start"
                st.gate.after = ""
            else:
                st.gate.mode = "after_step"
                st.gate.after = self.recipe.steps[i - 1].id
        self._refresh_step_list(self._selected_id)
        self._mark_dirty()
        self._refresh_validation()
        self._set_status("已重排为顺序链：每一步等待前一步完成")

    def _repair_gates(self) -> None:
        if self.recipe is None:
            return
        ids = [s.id for s in self.recipe.steps]
        for i, st in enumerate(self.recipe.steps):
            prev = ids[i - 1] if i > 0 else ""
            if st.gate.mode in ("after_step", "after_progress"):
                after = st.gate.after
                if (not after or after not in ids or after == st.id
                        or ids.index(after) >= i):
                    st.gate.after = prev
                if i == 0 and not st.gate.after:
                    st.gate.mode = "at_start"
                    st.gate.need = 0.0
            if st.tolerance.keep_until:
                if st.tolerance.keep_until not in ids:
                    st.tolerance.keep_until = ""
                elif ids.index(st.tolerance.keep_until) < i:
                    st.tolerance.keep_until = ""

    def _add_step(self) -> None:
        if self.recipe is None:
            return
        labels = [detector_label(k) for k in DETECTOR_SPECS]
        label, ok = QInputDialog.getItem(self, "新增工步", "检测器类型",
                                         labels, 0, False)
        if not ok:
            return
        detector = list(DETECTOR_SPECS)[labels.index(label)]
        ids = {s.id for s in self.recipe.steps}
        n = 1
        while f"s{n}" in ids:
            n += 1
        mode, need, rois = DETECTOR_DEFAULTS.get(detector, ("coverage", 0.85, []))
        st = StepDef(id=f"s{n}", name=label, action=label, detector=detector,
                     phase=PHASE_DEFAULTS.get(detector, ""),
                     roi_refs=list(rois), params=default_params(detector),
                     complete=CompleteRule(mode=mode, need=float(need)),
                     gate=GateRule(mode="at_start" if not self.recipe.steps
                                   else "after_step"),
                     tolerance=ToleranceRule(), timeout_s=120)
        pos = len(self.recipe.steps)
        if self._selected_id:
            ids_list = [s.id for s in self.recipe.steps]
            if self._selected_id in ids_list:
                pos = ids_list.index(self._selected_id) + 1
        prev_id = self.recipe.steps[pos - 1].id if pos > 0 else ""
        next_step = self.recipe.steps[pos] if pos < len(self.recipe.steps) else None
        if pos == 0:
            st.gate.mode = "at_start"
            st.gate.after = ""
        else:
            st.gate.mode = "after_step"
            st.gate.after = prev_id
        self._push_order()
        self.recipe.steps.insert(pos, st)
        # 插入点原来的下一步如果依赖插入点前一步，改为依赖新步，保持线性链
        if next_step is not None:
            if next_step.gate.mode == "at_start":
                next_step.gate.mode = "after_step"
                next_step.gate.after = st.id
            elif next_step.gate.after == prev_id:
                next_step.gate.after = st.id
        self._selected_id = st.id
        self._refresh_step_list(st.id)
        self._mark_dirty()
        self._refresh_validation()

    def _duplicate_step(self) -> None:
        st = self._current_step()
        if st is None or self.recipe is None:
            return
        new = copy.deepcopy(st)
        ids = {s.id for s in self.recipe.steps}
        base = st.id.rstrip("0123456789") or "s"
        n = 1
        while f"{base}{n}" in ids:
            n += 1
        new.id = f"{base}{n}"
        if new.gate.mode == "at_start":
            new.gate.mode = "after_step"
            new.gate.after = st.id
        elif new.gate.mode in ("after_step", "after_progress"):
            new.gate.after = st.id
        pos = self.recipe.steps.index(st) + 1
        self._push_order()
        self.recipe.steps.insert(pos, new)
        # 原来紧跟在原步后面的工步，改为依赖复制出来的新步
        for other in self.recipe.steps[pos + 1:]:
            if other.gate.after == st.id:
                other.gate.after = new.id
                break
        self._selected_id = new.id
        self._refresh_step_list(new.id)
        self._mark_dirty()
        self._refresh_validation()

    def _delete_step(self) -> None:
        st = self._current_step()
        if st is None or self.recipe is None:
            return
        if len(self.recipe.steps) <= 1:
            QMessageBox.information(self, "删除工步", "配方至少保留一个工步。")
            return
        ans = QMessageBox.question(self, "删除工步",
                                   f"删除「{st.action_name()}」？",
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        i = self.recipe.steps.index(st)
        prev = self.recipe.steps[i - 1].id if i > 0 else ""
        self._push_order()
        self.recipe.steps.pop(i)
        for other in self.recipe.steps:
            if other.gate.after == st.id:
                other.gate.after = prev
            if other.tolerance.keep_until == st.id:
                other.tolerance.keep_until = ""
        self._repair_gates()
        self._selected_id = self.recipe.steps[min(i, len(self.recipe.steps) - 1)].id
        self._refresh_step_list(self._selected_id)
        self._mark_dirty()
        self._refresh_validation()

    # ================================================================ 配方级操作
    def _new_recipe(self) -> None:
        if not self._confirm_discard():
            return
        template, ok = QInputDialog.getItem(
            self, "新建配方", "模板", ["标准四工步", "空配方"], 0, False)
        if not ok:
            return
        rid, ok = QInputDialog.getText(self, "新建配方", "配方编号", text="RP02")
        if not ok or not rid.strip():
            return
        rid = rid.strip()
        if self.store.load_recipe(rid) is not None:
            QMessageBox.warning(self, "新建配方", f"配方 {rid} 已存在。")
            return
        name, ok = QInputDialog.getText(self, "新建配方", "配方名称",
                                        text="电池包装配标准工序")
        if not ok:
            return
        if template == "标准四工步":
            from scope.config.store import bootstrap_recipe
            recipe = bootstrap_recipe()
            recipe.id = rid
            recipe.name = name.strip() or recipe.name
            recipe.revision = 1
            recipe.status = "draft"
        else:
            recipe = Recipe(id=rid, name=name.strip() or rid, version="1.0",
                            revision=1, status="draft", steps=[])
        try:
            self.store.save_recipe(recipe, expected_revision=None)
            self.store.mark_clean()
        except Exception as exc:                       # noqa: BLE001
            QMessageBox.critical(self, "新建配方", str(exc))
            return
        self.reload()
        self._load_recipe(rid)
        self._set_status(f"已新建草稿 {rid}；未投产，"
                         "投产请把状态改为「生效」后点「保存并应用」")

    def _copy_recipe(self) -> None:
        if self.recipe is None:
            return
        self._commit_editors()
        rid, ok = QInputDialog.getText(self, "复制配方", "新配方编号",
                                       text=f"{self.recipe.id}_copy")
        if not ok or not rid.strip():
            return
        rid = rid.strip()
        if self.store.load_recipe(rid) is not None:
            QMessageBox.warning(self, "复制配方", f"配方 {rid} 已存在。")
            return
        new = copy.deepcopy(self.recipe)
        new.id = rid
        new.name = f"{self.recipe.name} 副本"
        new.version = "1.0"
        new.revision = 1
        new.status = "draft"
        try:
            self.store.save_recipe(new, expected_revision=None)
            self.store.mark_clean()
        except Exception as exc:                       # noqa: BLE001
            QMessageBox.critical(self, "复制配方", str(exc))
            return
        self.reload()
        self._load_recipe(rid)
        self._set_status(f"已复制为草稿 {rid}；未投产，"
                         "投产请把状态改为「生效」后点「保存并应用」")

    def _delete_recipe(self) -> None:
        if self.recipe is None:
            return
        if not self._confirm_discard():
            return
        refs = [s for s in self.store.list_stations()
                if s.recipe_id == self.recipe.id]
        if refs:
            names = "、".join(f"{s.id} {s.name}" for s in refs[:4])
            QMessageBox.warning(self, "删除配方",
                                f"配方 {self.recipe.id} 仍被工位使用：{names}\n"
                                "请先把这些工位改绑到其他配方。")
            return
        ans = QMessageBox.question(self, "删除配方",
                                   f"删除配方「{self.recipe.name}」？\n"
                                   "历史快照会保留，但工作副本会被删除。",
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        rid = self.recipe.id
        if self.store.delete_recipe(rid):
            self.store.mark_clean()
            self.recipe = None
            self._dirty = False
            self._set_dirty(False)
            if (self.main is not None
                    and getattr(self.main, "recipe", None) is not None
                    and self.main.recipe.id == rid
                    and getattr(self.main, "station", None) is not None):
                try:
                    self.main.apply_config(self.main.station.id,
                                           self.main.station.recipe_id,
                                           start=False)
                except Exception:
                    pass
            self.reload()
            self._set_status(f"已删除配方 {rid}")

    def _commit_editors(self) -> None:
        """把仍在编辑框里、尚未失焦的内容提交到内存配方。"""
        self._on_meta_changed()
        if self._current_step() is not None:
            self._on_form_changed()

    def _persist(self) -> bool:
        """把编辑器内容写盘；不切换生产。返回是否成功。"""
        if self.recipe is None:
            return False
        # 名称/版本/状态等是 editingFinished 才提交；Ctrl+S/保存时焦点可能还在框里
        self._commit_editors()
        issues = self._validate()
        errors = [i for i in issues if i.level == "error"]
        if errors:
            QMessageBox.warning(
                self, "保存配方",
                "还有错误需要先修正：\n\n" + "\n".join(str(e) for e in errors[:8]))
            return False
        try:
            self.store.save_recipe(self.recipe,
                                   expected_revision=self._loaded_revision)
        except RecipeConflict as exc:
            ans = QMessageBox.question(
                self, "配方冲突",
                f"{exc}\n\n覆盖磁盘上的版本？（选“否”将重新载入磁盘版本）",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                self._load_recipe(self.recipe.id)
                return False
            try:
                self.store.save_recipe(self.recipe, expected_revision=None)
            except Exception as err:                   # noqa: BLE001
                QMessageBox.critical(self, "保存配方", str(err))
                return False
        except Exception as exc:                       # noqa: BLE001
            log_exception("SCOPE_App", type(exc), exc, exc.__traceback__)
            QMessageBox.critical(self, "保存配方", str(exc))
            return False
        self._loaded_revision = int(self.recipe.revision)
        self._dirty = False
        self._set_dirty(False)
        try:
            self.store.mark_clean()
        except Exception:
            pass
        rid = self.recipe.id
        self.reload()
        self._load_recipe(rid)
        return True

    def _save_only(self) -> None:
        """保存但不切换生产；Ctrl+S 也走这里。"""
        if not self._persist():
            return
        rid = self.recipe.id if self.recipe is not None else ""
        rev = self._loaded_revision
        if self._is_editing_draft():
            self._set_status(f"已保存草稿 {rid} r{rev}；未投产")
        elif (self.main is not None
              and getattr(self.main, "recipe", None) is not None
              and self.main.recipe.id == rid):
            self._set_status(f"已保存 {rid} r{rev}；当前检测仍按旧参数运行，"
                             "点「保存并应用」后生效")
        else:
            self._set_status(f"已保存 {rid} r{rev}；未切换生产")
        self._refresh_production_mark()

    def _save(self) -> None:
        """保存并设为生产配方（仅 status=active 允许）。"""
        if not self._persist():
            return
        if self.recipe is None:
            return
        if self.recipe.status != "active":
            label = dict(STATUS_LABELS).get(self.recipe.status, self.recipe.status)
            self._set_status(f"已保存 {self.recipe.id} r{self._loaded_revision}；"
                             f"状态为「{label}」，未投产")
            QMessageBox.warning(
                self, "保存并应用",
                f"配方 {self.recipe.id} 当前状态是「{label}」，已保存但不会投产。\n"
                "请先把状态改为「生效」，再点「保存并应用」。")
            return
        self._apply_to_main()

    def _save_as(self) -> None:
        if self.recipe is None:
            return
        self._commit_editors()
        rid, ok = QInputDialog.getText(self, "另存为", "新配方编号",
                                       text=f"{self.recipe.id}_v2")
        if not ok or not rid.strip():
            return
        rid = rid.strip()
        if self.store.load_recipe(rid) is not None:
            QMessageBox.warning(self, "另存为", f"配方 {rid} 已存在。")
            return
        new = copy.deepcopy(self.recipe)
        new.id = rid
        new.revision = 1
        new.status = "draft"
        try:
            self.store.save_recipe(new, expected_revision=None)
            self.store.mark_clean()
        except Exception as exc:                       # noqa: BLE001
            QMessageBox.critical(self, "另存为", str(exc))
            return
        self.reload()
        self._load_recipe(rid)
        self._set_status(f"已另存为草稿 {rid}；未投产，"
                         "投产请把状态改为「生效」后点「保存并应用」")

    def _reload(self) -> None:
        if not self._confirm_discard():
            return
        if self.recipe is not None:
            self._load_recipe(self.recipe.id)
        else:
            self.reload()

    def _show_history(self) -> None:
        if self.recipe is None:
            return
        files = self.store.recipe_history(self.recipe.id)
        if not files:
            QMessageBox.information(self, "配方历史",
                                    "还没有历史快照；保存一次后才会生成。")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(f"配方历史 · {self.recipe.id}")
        dlg.resize(560, 380)
        v = QVBoxLayout(dlg)
        note = QLabel("选择一份历史快照，恢复为当前工作副本（会生成新的 revision）。")
        note.setWordWrap(True)
        note.setProperty("role", "dim")
        v.addWidget(note)
        lst = QListWidget()
        for path in files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            ts = datetime.fromtimestamp(path.stat().st_mtime).strftime(
                "%Y-%m-%d %H:%M:%S")
            item = QListWidgetItem(
                f"{ts}   r{data.get('revision', '?')}   "
                f"{data.get('name', '')}   v{data.get('version', '')}")
            item.setData(Qt.UserRole, str(path))
            lst.addItem(item)
        if lst.count() == 0:
            QMessageBox.information(self, "配方历史", "历史快照都读不出来。")
            return
        v.addWidget(lst, 1)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText("恢复为工作副本")
        btns.button(QDialogButtonBox.Cancel).setText("取消")
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        v.addWidget(btns)
        if dlg.exec() != QDialog.Accepted or lst.currentItem() is None:
            return
        path = Path(lst.currentItem().data(Qt.UserRole))
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            restored = recipe_from_dict(data)
        except Exception as exc:                       # noqa: BLE001
            QMessageBox.critical(self, "恢复配方", f"读取快照失败：{exc}")
            return
        ans = QMessageBox.question(
            self, "恢复配方",
            f"用 {path.name} 覆盖当前工作副本？\n"
            "当前内容会先写入 .bak，历史快照不会丢失。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        restored.id = self.recipe.id
        restored.status = "draft"
        try:
            self.store.save_recipe(restored, expected_revision=None)
            self.store.mark_clean()
        except Exception as exc:                       # noqa: BLE001
            QMessageBox.critical(self, "恢复配方", str(exc))
            return
        self.reload()
        self._load_recipe(restored.id)
        self._set_status(f"已恢复历史快照 {path.name} 为草稿；"
                         "投产请把状态改为「生效」后点「保存并应用」")

    def _export(self) -> None:
        if self.recipe is None:
            return
        self._commit_editors()
        path, _ = QFileDialog.getSaveFileName(
            self, "导出配方", f"{self.recipe.id}.json", "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"schema": SCHEMA_VERSION, **asdict(self.recipe)}, f,
                          ensure_ascii=False, indent=2)
            self._set_status(f"已导出 {Path(path).name}")
        except OSError as exc:
            QMessageBox.critical(self, "导出配方", str(exc))

    def _import(self) -> None:
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, "导入配方", "",
                                              "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            recipe = recipe_from_dict(data)
        except Exception as exc:                       # noqa: BLE001
            QMessageBox.critical(self, "导入配方", f"读取失败：{exc}")
            return
        if self.store.load_recipe(recipe.id) is not None:
            rid, ok = QInputDialog.getText(
                self, "导入配方", f"配方 {recipe.id} 已存在，输入新编号",
                text=f"{recipe.id}_import")
            if not ok or not rid.strip():
                return
            recipe.id = rid.strip()
        recipe.revision = 1
        recipe.status = "draft"
        try:
            self.store.save_recipe(recipe, expected_revision=None)
            self.store.mark_clean()
        except Exception as exc:                       # noqa: BLE001
            QMessageBox.critical(self, "导入配方", str(exc))
            return
        self.reload()
        self._load_recipe(recipe.id)
        self._set_status(f"已导入草稿 {recipe.id}；未投产，"
                         "投产请把状态改为「生效」后点「保存并应用」")

    def _apply_to_main(self) -> None:
        if self.main is None or self.recipe is None:
            return
        if self.recipe.status != "active":
            label = dict(STATUS_LABELS).get(self.recipe.status, self.recipe.status)
            self._set_status(f"配方 {self.recipe.id} 状态为「{label}」，未投产")
            return
        station = getattr(self.main, "station", None)
        if station is None:
            return
        try:
            self.main.apply_config(station.id, self.recipe.id, start=False)
            self._refresh_production_mark()
            self._set_status(f"配方 {self.recipe.id} 已保存并设为生产配方；"
                             "检测已停止，请点「开始检测」按新配方运行")
        except Exception as exc:                       # noqa: BLE001
            log_exception("SCOPE_App", type(exc), exc, exc.__traceback__)
            self._set_status(f"已保存，但应用到主程序失败：{exc}")

    # ================================================================ 校验/状态
    def _validate(self) -> list:
        if self.recipe is None:
            return []
        calib = getattr(self.main, "calib", None)
        if calib is None:
            try:
                calibs = self.store.list_calibrations()
                calib = calibs[0] if calibs else None
            except Exception:
                calib = None
        primary = ""
        station = getattr(self.main, "station", None)
        if station is not None:
            try:
                primary = str(station.primary_camera().id)
            except Exception:
                primary = ""
        return validate_recipe(self.recipe, calib, primary_view_id=primary)

    def _refresh_validation(self) -> None:
        issues = self._validate()
        if not issues:
            self.validation.setPlainText("全部检查通过。")
            return
        lines = []
        for issue in issues:
            mark = "✕" if issue.level == "error" else "!"
            lines.append(f"{mark} {issue}")
        self.validation.setPlainText("\n".join(lines[:40]))

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._set_dirty(True)

    def _set_dirty(self, dirty: bool) -> None:
        if dirty:
            self.lbl_dirty.setText("● 有未保存修改")
            self.lbl_dirty.setStyleSheet(f"color:{theme.WARN};")
        else:
            self.lbl_dirty.setText(f"已保存 r{self._loaded_revision}")
            self.lbl_dirty.setStyleSheet(f"color:{theme.DIM};")

    def _confirm_discard(self) -> bool:
        if not self._dirty:
            return True
        ans = QMessageBox.question(
            self, "未保存修改",
            "当前配方有未保存修改，继续会丢弃它们。继续？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return False
        # 页内操作（切生产、新建、重新载入）在真正 _load_recipe 后才清脏标记，
        # 这样用户确认丢弃后又点“取消”，修改还在时下次仍会提示保存。
        return True

    # 供主窗口在切换工位/配方前调用
    def has_unsaved(self) -> bool:
        return bool(self._dirty)

    def save_pending(self) -> bool:
        """离开页面时保存当前配方；只落盘，不切换生产/不 apply。"""
        return bool(self._persist())

    def revert_pending(self) -> bool:
        """放弃未保存修改：从磁盘重新载入当前配方并重建表单。"""
        if self.recipe is None:
            self._dirty = False
            self._set_dirty(False)
            return True
        try:
            self._load_recipe(self.recipe.id)
        except Exception:
            return False
        return not self._dirty

    def confirm_discard(self) -> bool:
        # 主窗口切工位/配方/关窗：确认后要从磁盘还原，不能只清脏标记，
        # 否则编辑器里仍是未保存内容却显示“已保存”。
        if not self._dirty:
            return True
        if not self._confirm_discard():
            return False
        return self.revert_pending()

    def _sync_combo_text(self) -> None:
        if self.recipe is None:
            return
        idx = self.cb_recipe.findData(self.recipe.id)
        if idx >= 0:
            text = (f"{self.recipe.id}  {self.recipe.name}  "
                    f"v{self.recipe.version} · r{self.recipe.revision}")
            self.cb_recipe.setItemData(idx, text, Qt.UserRole + 1)
            self.cb_recipe.setItemText(idx, text)
        self._refresh_production_mark()

    def _set_status(self, text: str) -> None:
        if self.main is not None and hasattr(self.main, "_log"):
            self.main._log(text)

    def shutdown(self) -> None:
        pass

