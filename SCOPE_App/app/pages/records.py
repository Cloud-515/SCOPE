"""数据与追溯：从已落盘记录筛选、查看工步时序与信号、导出。"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QDate, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import (QColor, QDesktopServices, QFont, QIcon, QPainter,
                           QPixmap)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDateEdit,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QInputDialog, QLabel, QLineEdit, QListWidget,
                               QMenu, QMessageBox, QPlainTextEdit, QPushButton,
                               QScrollArea, QSizePolicy, QSlider, QSplitter,
                               QStackedWidget, QStyle, QStyledItemDelegate,
                               QStyleOptionViewItem, QTableWidget,
                               QTableWidgetItem, QTabWidget, QToolButton,
                               QVBoxLayout, QWidget)

from .. import theme
from ..services.jobs import JobRunner
from ..services.records import (RecordStore, effective_result, export_clip,
                                result_label)
from ..widgets.charts import HBarChart, LineChart, StepGantt
from ..widgets.common import Card, ElidedLabel
from .base import PageBase

try:                                                    # 内嵌播放器可选依赖
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
    from PySide6.QtMultimediaWidgets import QVideoWidget
    MULTIMEDIA_OK = True
except Exception:                                       # pragma: no cover
    QAudioOutput = QMediaPlayer = QVideoWidget = None
    MULTIMEDIA_OK = False

RESULT_OPTIONS = [("", "全部结果"), ("ok", "OK"), ("ng", "NG"),
                  ("partial", "中断"), ("incomplete", "未完成"),
                  ("idle", "试跑")]

SECTION_TITLES = {
    "gantt": "工步时序",
    "steps": "工步明细",
    "video": "本件录像",
    "signals": "信号曲线",
    "alarms": "报警",
    "snapshot": "配置快照",
    "raw": "原始数据",
}
DEFAULT_SECTION_ORDER = ["gantt", "steps", "video", "signals", "alarms",
                         "snapshot", "raw"]


class _SortItem(QTableWidgetItem):
    """按显式 sort key 排序，避免“12s”和“120s”按字符串比较。"""

    def __lt__(self, other) -> bool:                       # noqa: D105
        a = self.data(Qt.UserRole + 1)
        b = other.data(Qt.UserRole + 1)
        if a is not None and b is not None:
            try:
                return a < b
            except TypeError:
                pass
        return super().__lt__(other)


class _ResultDelegate(QStyledItemDelegate):
    """结果列画成彩色胶囊；不依赖 cell widget，排序后仍跟着行走。"""

    COLORS = {
        "OK": (theme.DONE, "#E7F6EC"),
        "NG": (theme.PENDING, "#FEF2F2"),
        "中断": (theme.WARN, "#FFF7E6"),
        "未完成": (theme.IDLE, "#F1F5F9"),
        "试跑": (theme.IDLE, "#F1F5F9"),
    }

    def paint(self, painter, option, index) -> None:       # noqa: N802
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        style = opt.widget.style() if opt.widget is not None else QApplication.style()
        style.drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)
        text = str(index.data(Qt.DisplayRole) or "")
        pair = self.COLORS.get(text)
        if pair is None:
            return
        color, background = pair
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = option.rect.adjusted(8, 4, -8, -4)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(background))
        painter.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
        font = QFont(option.font)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(color))
        painter.drawText(rect, Qt.AlignCenter, text)
        painter.restore()


class SeekSlider(QSlider):
    """播放进度条：点轨道任意位置直接跳转，按住轨道也能连续拖动。

    Qt 默认把“点轨道”当成 pageStep 步进；本页范围是毫秒（pageStep 默认
    只有 10ms），点上去几乎不动，而手柄又只有 12px 宽，于是看起来像
    “进度条拖不动”。这里统一按像素位置取目标值，点哪跳哪。
    """

    userSeek = Signal(int)

    def _value_at(self, x: float) -> int:
        if self.maximum() <= self.minimum():
            return self.minimum()
        return QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), int(x), max(1, self.width()))

    def mousePressEvent(self, event) -> None:                 # noqa: N802
        if event.button() == Qt.LeftButton and self.maximum() > self.minimum():
            self.setSliderDown(True)          # 触发 sliderPressed
            self.setSliderPosition(self._value_at(event.position().x()))
            self.userSeek.emit(self.value())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:                  # noqa: N802
        if self.isSliderDown() and event.buttons() & Qt.LeftButton:
            self.setSliderPosition(self._value_at(event.position().x()))
            self.userSeek.emit(self.value())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:               # noqa: N802
        if event.button() == Qt.LeftButton and self.isSliderDown():
            self.setSliderPosition(self._value_at(event.position().x()))
            self.setSliderDown(False)         # 触发 sliderReleased，做最终定位
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:                   # noqa: N802
        before = self.value()
        super().keyPressEvent(event)
        if self.value() != before:
            self.userSeek.emit(self.value())

    def wheelEvent(self, event) -> None:                      # noqa: N802
        event.ignore()                            # 滚轮留给外层滚动区域


class RecordsPage(PageBase):
    """左侧记录表，右侧详情；底部统计。"""

    def __init__(self, store, records: RecordStore, parent=None,
                 engine_busy_getter=None) -> None:
        super().__init__(parent)
        self.store = store
        self.records = records
        self._engine_busy = engine_busy_getter or (lambda: False)
        self._rows: list[dict] = []
        self._current: dict | None = None
        self._loading = False
        self._stats: dict = {}
        self._skip_detail_id = ""
        self._follow_today = True
        self.page_size = 200
        self.page = 0
        self.total = 0
        self.jobs = JobRunner(self)
        self._section_order = self._load_section_order()
        self._build_ui()
        self._wire_jobs()
        self.records.recordAdded.connect(self._on_record_added)
        self.refresh_choices()
        self.refresh()

    # ------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(8)
        root.addWidget(self._build_header())
        root.addWidget(self._build_filters())
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_table())
        splitter.addWidget(self._build_detail())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([860, 520])
        root.addWidget(splitter, 1)
        self.status = QLabel("每轮检测自动生成一条记录。")
        self.status.setProperty("role", "dim")
        self.status.setWordWrap(False)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        root.addWidget(self.status)

    def _build_header(self) -> QWidget:
        bar = QWidget()
        h = QHBoxLayout(bar)
        h.setContentsMargins(2, 0, 2, 0)
        h.setSpacing(22)

        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        title = QLabel("追溯")
        title.setProperty("role", "pageTitle")
        sub = QLabel("记录与统计")
        sub.setProperty("role", "pageSub")
        title_box.addWidget(title)
        title_box.addWidget(sub)
        h.addLayout(title_box)
        h.addSpacing(6)

        self.kpi_values: dict[str, QLabel] = {}
        items = (("records", "记录", theme.TEXT),
                 ("ok", "OK", theme.DONE),
                 ("ng", "NG", theme.PENDING),
                 ("partial", "中断 / 未完成", theme.WARN),
                 ("rate", "完成件良率", theme.ACCENT))
        for key, label, color in items:
            box = QVBoxLayout()
            box.setSpacing(0)
            value = QLabel("—")
            value.setProperty("role", "kpiValue")
            value.setStyleSheet(f"color:{color};")
            caption = QLabel(label)
            caption.setProperty("role", "kpiLabel")
            box.addWidget(value)
            box.addWidget(caption)
            h.addLayout(box)
            self.kpi_values[key] = value
        h.addStretch(1)
        return bar

    def _build_filters(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("FilterBar")
        outer = QVBoxLayout(bar)
        outer.setContentsMargins(10, 5, 10, 5)
        outer.setSpacing(6)

        def cap(text: str) -> QLabel:
            label = QLabel(text)
            label.setProperty("role", "dim")
            return label

        self.date_from = QDateEdit(QDate.currentDate().addDays(-7))
        self.date_from.setCalendarPopup(True)
        self.date_from.setDisplayFormat("yyyy-MM-dd")
        self.date_to = QDateEdit(QDate.currentDate())
        self.date_to.setCalendarPopup(True)
        self.date_to.setDisplayFormat("yyyy-MM-dd")
        for edit in (self.date_from, self.date_to):
            edit.setFixedWidth(108)
            edit.setFixedHeight(28)
        self.cb_station = QComboBox()
        self.cb_recipe = QComboBox()
        self.cb_result = QComboBox()
        for combo, width in ((self.cb_station, 104), (self.cb_recipe, 124),
                             (self.cb_result, 92)):
            combo.setSizeAdjustPolicy(
                QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(6)
            combo.setMinimumWidth(width)
            combo.setFixedHeight(28)
        for key, label in RESULT_OPTIONS:
            self.cb_result.addItem(label, key)
        self.ed_query = QLineEdit()
        self.ed_query.setPlaceholderText("记录 id / 源 / 操作员 / 确认人 / 原因")
        self.ed_query.setFixedHeight(28)
        self.ed_query.setMinimumWidth(160)
        btn_refresh = QPushButton("查询")
        btn_refresh.setProperty("role", "primary")
        btn_refresh.setFixedHeight(28)
        btn_refresh.clicked.connect(self.refresh)
        self.ck_auto = QCheckBox("自动刷新")
        self.ck_auto.setChecked(True)
        self.ck_auto.setToolTip("每完成一件自动刷新列表；不会打断正在看的录像")
        self.btn_data = QPushButton("导入 / 导出")
        self.btn_data.setFixedHeight(28)
        menu = QMenu(self.btn_data)
        act_csv = menu.addAction("导出筛选 CSV（摘要）")
        act_csv.triggered.connect(self._export_csv)
        act_xlsx = menu.addAction("导出筛选 Excel（摘要）")
        act_xlsx.triggered.connect(self._export_excel)
        menu.addSeparator()
        act_bundle = menu.addAction("导出完整数据包（含录像）")
        act_bundle.triggered.connect(lambda: self._export_bundle(True))
        act_bundle2 = menu.addAction("导出完整数据包（不含录像）")
        act_bundle2.triggered.connect(lambda: self._export_bundle(False))
        menu.addSeparator()
        act_import = menu.addAction("导入完整数据包…")
        act_import.triggered.connect(self._import_bundle)
        self.btn_data.setMenu(menu)
        self.btn_cancel_job = QPushButton("取消任务")
        self.btn_cancel_job.setFixedHeight(28)
        self.btn_cancel_job.setVisible(False)
        self.btn_cancel_job.clicked.connect(self.jobs.cancel)

        # 默认窗口宽度下放不进一行，拆成两行避免控件互相压字：
        # 第一行筛选条件，第二行搜索与操作。
        row1 = QHBoxLayout()
        row1.setSpacing(6)
        row1.addWidget(cap("从"))
        row1.addWidget(self.date_from)
        row1.addWidget(cap("到"))
        row1.addWidget(self.date_to)
        row1.addWidget(cap("工位"))
        row1.addWidget(self.cb_station)
        row1.addWidget(cap("配方"))
        row1.addWidget(self.cb_recipe)
        row1.addWidget(cap("结果"))
        row1.addWidget(self.cb_result)
        row1.addStretch(1)
        outer.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(6)
        row2.addWidget(self.ed_query, 1)
        row2.addWidget(btn_refresh)
        row2.addWidget(self.ck_auto)
        row2.addWidget(self.btn_data)
        row2.addWidget(self.btn_cancel_job)
        outer.addLayout(row2)

        self.date_from.dateChanged.connect(self._filter_changed)
        self.date_to.dateChanged.connect(self._filter_changed)
        self.date_to.dateChanged.connect(self._on_date_to_changed)
        for combo in (self.cb_station, self.cb_recipe, self.cb_result):
            combo.currentIndexChanged.connect(self._filter_changed)
        self.ed_query.returnPressed.connect(self._filter_changed)
        return bar

    def _filter_changed(self, *_args) -> None:
        self.page = 0
        self.refresh()

    def _on_date_to_changed(self, date: QDate) -> None:
        """只有用户把“到”停在今天时才跟随日期滚动；看历史区间不打扰。"""
        self._follow_today = (date == QDate.currentDate())

    def _build_table(self) -> QWidget:
        tabs = QTabWidget()
        self.left_tabs = tabs

        records = QWidget()
        v = QVBoxLayout(records)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(6)
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(
            ["时间", "工位", "配方", "节拍", "结果", "工步", "人工",
             "录像", "当班操作员/班次"])
        self.table.horizontalHeaderItem(6).setToolTip("人工确认工步次数；详情见右侧")
        self.table.horizontalHeaderItem(8).setToolTip(
            "开件时锁定的当班身份；具体工步由谁确认见右侧工步表")
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setShowGrid(False)
        self.table.setFrameShape(QFrame.NoFrame)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.horizontalHeader().setFixedHeight(28)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSortIndicatorShown(True)
        self.table.horizontalHeader().setSectionsClickable(True)
        self.table.setItemDelegateForColumn(4, _ResultDelegate(self.table))
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSortIndicator(0, Qt.DescendingOrder)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        self.table.setColumnWidth(0, 150)
        self.table.setColumnWidth(1, 148)
        self.table.setColumnWidth(2, 132)
        self.table.setColumnWidth(3, 64)
        self.table.setColumnWidth(4, 74)
        self.table.setColumnWidth(5, 56)
        self.table.setColumnWidth(6, 56)
        self.table.setColumnWidth(7, 44)
        self.table.itemSelectionChanged.connect(self._on_select)
        v.addWidget(self.table, 1)

        page_bar = QHBoxLayout()
        page_bar.setSpacing(6)
        self.lb_page = QLabel("第 1 / 1 页")
        self.lb_page.setProperty("role", "dim")
        self.btn_prev = QPushButton("上一页")
        self.btn_prev.setProperty("role", "tool")
        self.btn_prev.clicked.connect(lambda: self._turn_page(-1))
        self.btn_next = QPushButton("下一页")
        self.btn_next.setProperty("role", "tool")
        self.btn_next.clicked.connect(lambda: self._turn_page(1))
        page_bar.addWidget(self.lb_page)
        page_bar.addStretch(1)
        page_bar.addWidget(self.btn_prev)
        page_bar.addWidget(self.btn_next)
        v.addLayout(page_bar)
        tabs.addTab(records, "记录")

        stats = QWidget()
        sv = QVBoxLayout(stats)
        sv.setContentsMargins(10, 10, 10, 10)
        sv.setSpacing(8)
        row_stats = QHBoxLayout()
        row_stats.setSpacing(6)
        row_stats.addWidget(QLabel("图表"))
        self.cb_stats = QComboBox()
        self.cb_stats.addItem("工步耗时中位", "step")
        self.cb_stats.addItem("节拍分布", "bins")
        self.cb_stats.addItem("NG 原因", "ng")
        self.cb_stats.currentIndexChanged.connect(self._update_stats_chart)
        row_stats.addWidget(self.cb_stats)
        row_stats.addStretch(1)
        sv.addLayout(row_stats)
        self.stats_label = QLabel("—")
        self.stats_label.setWordWrap(True)
        self.stats_label.setProperty("role", "dim")
        sv.addWidget(self.stats_label)
        self.stats_chart = HBarChart()
        sv.addWidget(self.stats_chart)
        sv.addStretch(1)
        tabs.addTab(stats, "统计")
        return tabs

    def _build_detail(self) -> QWidget:
        host = QWidget()
        outer = QVBoxLayout(host)
        outer.setContentsMargins(6, 0, 0, 0)
        outer.setSpacing(0)
        self.detail_stack = QStackedWidget()
        outer.addWidget(self.detail_stack, 1)

        empty = QWidget()
        ev = QVBoxLayout(empty)
        ev.setContentsMargins(24, 24, 24, 24)
        ev.addStretch(1)
        self.empty_title = QLabel("选择一条记录")
        self.empty_title.setProperty("role", "emptyTitle")
        self.empty_title.setAlignment(Qt.AlignCenter)
        self.empty_hint = QLabel("从左侧列表点一条记录，查看工步、录像与信号。")
        self.empty_hint.setProperty("role", "dim")
        self.empty_hint.setAlignment(Qt.AlignCenter)
        self.empty_hint.setWordWrap(True)
        ev.addWidget(self.empty_title)
        ev.addSpacing(4)
        ev.addWidget(self.empty_hint)
        ev.addStretch(1)
        self.empty_page = empty
        self.detail_stack.addWidget(empty)

        page = QWidget()
        pv = QVBoxLayout(page)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.setSpacing(8)
        pv.addWidget(self._build_summary())

        scroll = QScrollArea()
        self.detail_scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        sections_host = QWidget()
        self.sections_layout = QVBoxLayout(sections_host)
        self.sections_layout.setContentsMargins(0, 0, 4, 0)
        self.sections_layout.setSpacing(8)
        self.sections_layout.setAlignment(Qt.AlignTop)
        self._sections: dict[str, Card] = {}
        self._section_actions: dict[str, tuple] = {}
        self._section_chevrons: dict[str, QToolButton] = {}
        self._section_open: dict[str, bool] = {}
        self._section_order = self._load_section_order()
        self._build_sections()
        self._apply_section_order()
        self._init_section_states()
        scroll.setWidget(sections_host)
        pv.addWidget(scroll, 1)
        self.detail_page = page
        self.detail_stack.addWidget(page)
        self.detail_stack.setCurrentWidget(empty)
        return host

    def _summary_kpi(self, layout: QHBoxLayout, caption: str) -> QLabel:
        box = QVBoxLayout()
        box.setSpacing(0)
        value = QLabel("—")
        value.setProperty("role", "summaryKpi")
        label = QLabel(caption)
        label.setProperty("role", "kpiLabel")
        box.addWidget(value)
        box.addWidget(label)
        layout.addLayout(box)
        return value

    def _build_summary(self) -> QWidget:
        card = QFrame()
        card.setObjectName("SummaryCard")
        h = QHBoxLayout(card)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        self.summary_accent = QFrame()
        self.summary_accent.setObjectName("SummaryAccent")
        self.summary_accent.setFixedWidth(4)
        h.addWidget(self.summary_accent)

        body = QWidget()
        bv = QVBoxLayout(body)
        bv.setContentsMargins(12, 10, 12, 10)
        bv.setSpacing(6)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.detail_id = QLabel("—")
        self.detail_id.setProperty("role", "summaryId")
        self.detail_id.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.detail_badge = QLabel("—")
        self.detail_badge.setAlignment(Qt.AlignCenter)
        self.detail_badge.setMinimumWidth(64)
        top.addWidget(self.detail_id, 1)
        top.addWidget(self.detail_badge)
        bv.addLayout(top)

        kpis = QHBoxLayout()
        kpis.setSpacing(28)
        self.detail_cycle = self._summary_kpi(kpis, "节拍")
        self.detail_steps = self._summary_kpi(kpis, "工步")
        self.detail_manual = self._summary_kpi(kpis, "人工确认")
        kpis.addStretch(1)
        bv.addLayout(kpis)

        line = QFrame()
        line.setObjectName("HLine")
        line.setFixedHeight(1)
        bv.addWidget(line)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        self._meta_values: dict[str, QLabel] = {}
        fields = ((0, 0, "工位", "station"), (0, 2, "配方", "recipe"),
                  (1, 0, "标定", "calibration"), (1, 2, "操作员", "operator"),
                  (2, 0, "开始", "started"), (2, 2, "结束", "ended"))
        for row, col, caption, key in fields:
            label = QLabel(caption)
            label.setProperty("role", "metaLabel")
            value = QLabel("—")
            value.setProperty("role", "metaValue")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            grid.addWidget(label, row, col)
            grid.addWidget(value, row, col + 1)
            self._meta_values[key] = value
        for row, caption, key in ((3, "源", "source"), (4, "录像", "video")):
            label = QLabel(caption)
            label.setProperty("role", "metaLabel")
            value = ElidedLabel("—")
            value.setProperty("role", "metaValue")
            grid.addWidget(label, row, 0)
            grid.addWidget(value, row, 1, 1, 3)
            self._meta_values[key] = value
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        bv.addLayout(grid)

        self.detail_note = QLabel("")
        self.detail_note.setWordWrap(True)
        self.detail_note.setProperty("role", "caption")
        self.detail_note.setStyleSheet(f"color:{theme.WARN};")
        self.detail_note.hide()
        bv.addWidget(self.detail_note)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.btn_detail_open = QPushButton("定位源视频")
        self.btn_detail_open.setProperty("role", "tool")
        self.btn_detail_open.clicked.connect(self._open_source)
        self.btn_detail_open.setEnabled(False)
        actions.addWidget(self.btn_detail_open)
        self.btn_export = QPushButton("导出")
        self.btn_export.setProperty("role", "tool")
        export_menu = QMenu(self.btn_export)
        self.btn_detail_json = export_menu.addAction("导出详情", self._export_detail)
        self.btn_detail_csv = export_menu.addAction("导出信号", self._export_signals)
        self.btn_detail_clip = export_menu.addAction("导出当前视角录像",
                                                     self._export_clip)
        self.btn_detail_clip.setToolTip(
            "导出右侧「本件录像」当前选中视角的 mp4（原分辨率/编码）；"
            "没有录像时退回源视频片段裁剪")
        self.btn_export.setMenu(export_menu)
        self.btn_export.setEnabled(False)
        actions.addWidget(self.btn_export)
        actions.addStretch(1)
        bv.addLayout(actions)

        h.addWidget(body, 1)
        return card

    # ------------------------------------------------------------ 详情分区
    def _make_section(self, key: str) -> QVBoxLayout:
        card = Card(SECTION_TITLES.get(key, key))
        if card.title_label is not None:
            card.title_label.setProperty("role", "bodyStrong")
        chevron = QToolButton()
        chevron.setAutoRaise(True)
        chevron.setFixedSize(20, 20)
        chevron.setCheckable(True)
        chevron.setChecked(True)
        chevron.setArrowType(Qt.DownArrow)
        chevron.setToolTip("展开 / 收起")
        chevron.toggled.connect(
            lambda checked, k=key: self._set_section_open(k, checked))

        menu_btn = QToolButton()
        menu_btn.setAutoRaise(True)
        menu_btn.setFixedSize(22, 20)
        menu_btn.setText("…")
        menu_btn.setToolTip("分区操作")
        menu_btn.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(menu_btn)
        up_act = menu.addAction("上移")
        down_act = menu.addAction("下移")
        up_act.triggered.connect(
            lambda _=False, k=key: self._move_section(k, -1))
        down_act.triggered.connect(
            lambda _=False, k=key: self._move_section(k, 1))
        menu_btn.setMenu(menu)

        if card.head_layout is not None:
            card.head_layout.insertWidget(0, chevron)
            card.head_layout.addWidget(menu_btn)
        self._sections[key] = card
        self._section_chevrons[key] = chevron
        self._section_actions[key] = (up_act, down_act)
        return card.body

    def _set_section_open(self, key: str, open_: bool) -> None:
        card = self._sections.get(key)
        if card is None:
            return
        self._section_open[key] = bool(open_)
        card.set_collapsed(not open_)
        chevron = self._section_chevrons.get(key)
        if chevron is not None:
            chevron.blockSignals(True)
            chevron.setChecked(bool(open_))
            chevron.setArrowType(Qt.DownArrow if open_ else Qt.RightArrow)
            chevron.blockSignals(False)

    def _init_section_states(self) -> None:
        for key in self._sections:
            self._set_section_open(key, key == "steps")

    def _build_sections(self) -> None:
        # 1) 工步时序
        body = self._make_section("gantt")
        self.gantt = StepGantt()
        body.addWidget(self.gantt)

        # 2) 工步明细表
        body = self._make_section("steps")
        self.steps_table = QTableWidget(0, 7)
        self.steps_table.setHorizontalHeaderLabels(
            ["工步", "状态", "进度", "用时", "人工", "确认帧", "说明"])
        self.steps_table.horizontalHeaderItem(4).setToolTip(
            "该工步是否由人工确认完成；悬停单元格看确认人/原因")
        self.steps_table.horizontalHeaderItem(5).setToolTip(
            "工步首次判定时的确认帧缩略图；旧记录或关闭缩略图时为空")
        self.steps_table.verticalHeader().setVisible(False)
        self.steps_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.steps_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.steps_table.setWordWrap(False)
        self.steps_table.setShowGrid(False)
        self.steps_table.setFrameShape(QFrame.NoFrame)
        self.steps_table.setAlternatingRowColors(True)
        self.steps_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.steps_table.verticalHeader().setDefaultSectionSize(26)
        for col, width in enumerate((150, 52, 48, 52, 52, 46)):
            self.steps_table.setColumnWidth(col, width)
        self.steps_table.horizontalHeader().setStretchLastSection(True)
        self.steps_table.horizontalHeader().setFixedHeight(26)
        self.steps_table.setMaximumHeight(240)
        body.addWidget(self.steps_table)

        # 3) 本件录像
        body = self._make_section("video")
        self.video_card_body = body
        self.video_info = QLabel("未选择记录")
        self.video_info.setWordWrap(True)
        self.video_info.setProperty("role", "dim")
        body.addWidget(self.video_info)
        self.cb_view = QComboBox()
        self.cb_view.setVisible(False)
        self.cb_view.setToolTip("多相机记录：切换要回放的视角")
        self.cb_view.currentIndexChanged.connect(self._on_video_view_changed)
        body.addWidget(self.cb_view)
        self.player = None
        self.audio = None
        self.video_widget = None
        self._video_path: Path | None = None
        self._video_offset_ms = 0
        self._video_offset_pending = False
        self._video_pending: Path | None = None
        self._seeking = False
        self._video_poll = QTimer(self)
        self._video_poll.setSingleShot(True)
        self._video_poll.timeout.connect(self._poll_video)
        if MULTIMEDIA_OK:
            self.video_widget = QVideoWidget()
            self.video_widget.setMinimumHeight(210)
            self.video_widget.setMaximumHeight(320)
            self.video_widget.setAspectRatioMode(Qt.KeepAspectRatio)
            self.player = QMediaPlayer(self)
            self.audio = QAudioOutput(self)
            self.audio.setMuted(True)
            self.player.setAudioOutput(self.audio)
            self.player.setVideoOutput(self.video_widget)
            self.player.mediaStatusChanged.connect(self._on_media_status)
            self.player.positionChanged.connect(self._on_position)
            self.player.durationChanged.connect(self._on_duration)
            self.player.errorOccurred.connect(self._on_media_error)
            body.addWidget(self.video_widget)
            row = QHBoxLayout()
            self.btn_play = QPushButton("▶ 播放")
            self.btn_play.setFixedWidth(76)
            self.btn_play.clicked.connect(self._toggle_play)
            self.slider = SeekSlider(Qt.Horizontal)
            self.slider.setRange(0, 1)
            self.slider.setMinimumHeight(18)
            self.slider.setToolTip("点击或拖动进度条跳转")
            self.slider.sliderPressed.connect(lambda: setattr(self, "_seeking", True))
            self.slider.sliderReleased.connect(self._on_slider_released)
            self.slider.userSeek.connect(self._on_slider_moved)
            self.slider.setStyleSheet(
                "QSlider::groove:horizontal{height:4px;background:#E2E8F0;"
                "border-radius:2px;}QSlider::handle:horizontal{width:12px;"
                f"margin:-4px 0;border-radius:6px;background:{theme.ACCENT};}}")
            self.lb_time = QLabel("00:00 / 00:00")
            self.lb_time.setProperty("role", "mono")
            self.btn_mute = QPushButton("静音")
            self.btn_mute.setCheckable(True)
            self.btn_mute.setChecked(True)
            self.btn_mute.setFixedWidth(58)
            self.btn_mute.toggled.connect(self._toggle_mute)
            row.addWidget(self.btn_play)
            row.addWidget(self.slider, 1)
            row.addWidget(self.lb_time)
            row.addWidget(self.btn_mute)
            body.addLayout(row)
        else:
            self.btn_play = QPushButton("▶ 播放")
            self.slider = None
            self.lb_time = None
            self.btn_mute = None
            hint = QLabel("当前环境缺少 QtMultimedia，可用系统播放器打开录像。")
            hint.setWordWrap(True)
            hint.setProperty("role", "dim")
            body.addWidget(hint)
        row2 = QHBoxLayout()
        self.btn_jump = QPushButton("跳到本件起点")
        self.btn_jump.clicked.connect(self._jump_to_record)
        self.btn_open_video = QPushButton("打开文件")
        self.btn_open_video.clicked.connect(self._open_video)
        self.btn_save_video = QPushButton("另存为")
        self.btn_save_video.clicked.connect(self._save_video)
        for btn in (self.btn_jump, self.btn_open_video, self.btn_save_video):
            btn.setEnabled(False)
            row2.addWidget(btn)
        row2.addStretch(1)
        body.addLayout(row2)

        # 4) 信号曲线
        body = self._make_section("signals")
        row = QHBoxLayout()
        row.addWidget(QLabel("通道"))
        self.cb_channel = QComboBox()
        self.cb_channel.addItem("工步进度", "steps")
        self.cb_channel.addItem("焊环 / 吸尘", "weld")
        self.cb_channel.addItem("跟踪内点", "track")
        self.cb_channel.currentIndexChanged.connect(self._draw_signals)
        row.addWidget(self.cb_channel)
        row.addStretch(1)
        body.addLayout(row)
        self.chart = LineChart()
        self.chart.setMinimumHeight(220)
        body.addWidget(self.chart)

        # 5) 报警
        body = self._make_section("alarms")
        self.alarms = QListWidget()
        self.alarms.setMaximumHeight(130)
        body.addWidget(self.alarms)

        # 6) 配置快照（当轮配方/标定/工位，换配置后仍可复现）
        body = self._make_section("snapshot")
        self.snapshot_view = QPlainTextEdit()
        self.snapshot_view.setReadOnly(True)
        self.snapshot_view.setMaximumHeight(240)
        self.snapshot_view.setFont(theme.mono_font(11))
        self.snapshot_view.setStyleSheet(f"background:{theme.PANEL};")
        body.addWidget(self.snapshot_view)

        # 7) 原始数据（完整 JSON，不截断）
        body = self._make_section("raw")
        self.raw_view = QPlainTextEdit()
        self.raw_view.setReadOnly(True)
        self.raw_view.setMaximumHeight(280)
        self.raw_view.setFont(theme.mono_font(11))
        self.raw_view.setStyleSheet(f"background:{theme.PANEL};")
        body.addWidget(self.raw_view)

        defaults = {"gantt": "总耗时 —", "steps": "0 步",
                    "video": "未选择记录", "signals": "3 通道",
                    "alarms": "0 条", "snapshot": "配方 / 标定 / 工位",
                    "raw": "JSON"}
        for key, text in defaults.items():
            card = self._sections.get(key)
            if card is not None:
                card.set_sub(text)

    def _section_prefs_path(self) -> Path:
        return Path(self.store.root) / "ui_records.json"

    def _load_section_order(self) -> list[str]:
        order = list(DEFAULT_SECTION_ORDER)
        try:
            with open(self._section_prefs_path(), "r", encoding="utf-8") as fh:
                saved = json.load(fh).get("detail_order") or []
        except (OSError, json.JSONDecodeError, AttributeError):
            saved = []
        picked = [str(k) for k in saved if str(k) in SECTION_TITLES]
        for key in DEFAULT_SECTION_ORDER:
            if key not in picked:
                picked.append(key)
        return picked or order

    def _save_section_order(self) -> None:
        try:
            path = self._section_prefs_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"detail_order": self._section_order}, fh,
                          ensure_ascii=False, indent=2)
            tmp.replace(path)
        except OSError:
            pass

    def _apply_section_order(self) -> None:
        if not self._sections:
            return
        for card in self._sections.values():
            self.sections_layout.removeWidget(card)
        for key in self._section_order:
            card = self._sections.get(key)
            if card is not None:
                self.sections_layout.addWidget(card)
        self._update_section_buttons()

    def _update_section_buttons(self) -> None:
        last = len(self._section_order) - 1
        for index, key in enumerate(self._section_order):
            pair = self._section_actions.get(key)
            if pair:
                pair[0].setEnabled(index > 0)
                pair[1].setEnabled(index < last)

    def _move_section(self, key: str, delta: int) -> None:
        try:
            index = self._section_order.index(key)
        except ValueError:
            return
        target = max(0, min(len(self._section_order) - 1, index + int(delta)))
        if target == index:
            return
        self._section_order[index], self._section_order[target] = \
            self._section_order[target], self._section_order[index]
        self._apply_section_order()
        self._save_section_order()


    # ------------------------------------------------------------ 数据
    def refresh_choices(self) -> None:
        for combo, items, current in (
                (self.cb_station, [("", "全部工位")] +
                 [(st.id, f"{st.id}  {st.name}") for st in self.store.list_stations()],
                 self.cb_station.currentData()),
                (self.cb_recipe, [("", "全部配方")] +
                 [(rp.id, f"{rp.id}  {rp.name}") for rp in
                  self.store.list_recipes(include_archived=True)],
                 self.cb_recipe.currentData())):
            combo.blockSignals(True)
            combo.clear()
            for key, label in items:
                combo.addItem(label, key)
            idx = combo.findData(current)
            combo.setCurrentIndex(max(0, idx))
            combo.blockSignals(False)

    def _filter_args(self) -> dict:
        return {
            "date_from": self.date_from.date().toString("yyyy-MM-dd"),
            "date_to": self.date_to.date().toString("yyyy-MM-dd"),
            "station_id": str(self.cb_station.currentData() or ""),
            "recipe_id": str(self.cb_recipe.currentData() or ""),
            "result": str(self.cb_result.currentData() or ""),
            "query": self.ed_query.text().strip(),
        }

    def refresh(self, preserve_detail: bool = False) -> None:
        if not hasattr(self, "table"):
            return
        keep_id = (str(self._current.get("id") or "")
                   if preserve_detail and self._current else "")
        self._skip_detail_id = keep_id
        header = self.table.horizontalHeader()
        sort_col = header.sortIndicatorSection()
        sort_order = header.sortIndicatorOrder()
        self.table.setSortingEnabled(False)
        self._loading = True
        try:
            args = self._filter_args()
            self.total = self.records.count_records(**args)
            pages = max(1, (self.total + self.page_size - 1) // self.page_size)
            self.page = max(0, min(self.page, pages - 1))
            self._rows = self.records.list_records(
                **args, limit=self.page_size, offset=self.page * self.page_size)
            self.table.setRowCount(0)
            for row in self._rows:
                self._append_row(row)
            self.lb_page.setText(
                f"共 {self.total} 条 · 第 {self.page + 1} / {pages} 页")
            self.left_tabs.setTabText(0, f"记录 {self.total}")
            self.btn_prev.setEnabled(self.page > 0)
            self.btn_next.setEnabled(self.page + 1 < pages)
            # 统计用筛选结果的前 500 条，避免只统计当前页导致数字跳动
            stats_rows = self.records.list_records(**args, limit=500)
            self._stats = self.records.stats(stats_rows)
            self._update_stats()
            self.status.setText(f"记录目录 {self.records.root}")
        finally:
            self.table.setSortingEnabled(True)
            if sort_col >= 0:
                self.table.sortItems(sort_col, sort_order)
            self._loading = False
        if self._rows:
            if self._current:
                self._select_id(str(self._current.get("id")))
            if not self._current or not self.table.selectionModel().hasSelection():
                self.table.selectRow(0)
        else:
            self._clear_detail()
        self._skip_detail_id = ""

    def _turn_page(self, delta: int) -> None:
        self.page = max(0, self.page + int(delta))
        self.refresh()

    def _append_row(self, row: dict) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        created = str(row.get("created_at") or "")
        video_mark, video_color = self._video_mark(row)
        manual_count = int(row.get("manual_count") or 0)
        manual_text = f"{manual_count} 次" if manual_count else "—"
        values = (
            created.replace("T", " ")[:19],
            f"{row.get('station_id', '')} {row.get('station_name', '')}".strip(),
            f"{row.get('recipe_id', '')} v{row.get('recipe_version', '')}".strip(),
            f"{float(row.get('cycle_time_s') or 0):.1f}s",
            result_label(effective_result(row)),
            f"{row.get('required_done', 0)}/{row.get('required_total', 0)}",
            manual_text,
            video_mark,
            f"{row.get('operator', '')} {row.get('shift', '')}".strip() or "—",
        )
        numeric_font = theme.mono_font(theme.TYPE["monoSm"])
        for col, text in enumerate(values):
            item = _SortItem(str(text))
            if col in (0, 3, 5):
                item.setFont(numeric_font)
            if col == 0:
                item.setData(Qt.UserRole + 1, created)
            elif col == 3:
                item.setData(Qt.UserRole + 1, float(row.get("cycle_time_s") or 0))
            elif col == 4:
                item.setData(Qt.UserRole + 1, {
                    "OK": 0, "NG": 1, "中断": 2, "未完成": 3,
                    "试跑": 4}.get(str(text), 9))
            elif col == 5:
                try:
                    done, total = str(text).split("/", 1)
                    item.setData(Qt.UserRole + 1, (int(done), int(total)))
                except ValueError:
                    item.setData(Qt.UserRole + 1, str(text))
            elif col == 6:
                item.setData(Qt.UserRole + 1, manual_count)
            else:
                item.setData(Qt.UserRole + 1, str(text))
            if col == 6:
                item.setToolTip(
                    f"人工确认 {manual_count} 步；详情见右侧"
                    if manual_count else "无人工确认")
            else:
                item.setToolTip(str(text))
            if col in (3, 5):
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            elif col in (4, 6, 7):
                item.setTextAlignment(Qt.AlignCenter)
            if col == 4:
                color = {"OK": theme.DONE, "NG": theme.PENDING,
                         "中断": theme.WARN, "未完成": theme.IDLE,
                         "试跑": theme.IDLE}.get(str(text), theme.WARN)
                item.setForeground(QColor(color))
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            elif col == 6:
                item.setForeground(QColor(theme.WARN if manual_count
                                          else theme.DIM))
                if manual_count:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
            elif col == 7:
                item.setForeground(QColor(video_color))
            item.setData(Qt.UserRole, row)
            self.table.setItem(r, col, item)

    def _video_mark(self, row: dict) -> tuple[str, str]:
        videos = [v for v in (row.get("videos") or []) if isinstance(v, dict)]
        if len(videos) > 1:
            files = [self.records.root / str(v.get("file") or "")
                     for v in videos if v.get("file")]
            present = sum(1 for p in files if p.is_file())
            if files and present == len(files):
                return f"{present}路", theme.DONE
            if any(Path(str(p) + ".part").exists() for p in files):
                return f"{present}/{len(files)}", theme.WARN
            return f"{present}/{len(files)}", theme.PENDING
        rel = str(row.get("video_file") or "")
        if not rel:
            return "—", theme.DIM
        path = self.records.root / rel
        if path.is_file():
            return "●", theme.DONE
        if Path(str(path) + ".part").exists():
            return "◌", theme.WARN
        side = path.with_suffix(".video.json")
        if side.is_file():
            try:
                with open(side, "r", encoding="utf-8") as fh:
                    status = str(json.load(fh).get("status") or "")
            except (OSError, json.JSONDecodeError):
                status = ""
            if status == "failed":
                return "!", theme.PENDING
        return "—", theme.DIM

    def _table_menu(self, pos) -> None:
        """记录表右键：打开录像/文件夹、复制 ID/摘要、导出详情。"""
        menu = QMenu(self)
        index = self.table.indexAt(pos)
        row = {}
        if index.isValid():
            self.table.selectRow(index.row())
            item = self.table.item(index.row(), 0)
            row = (item.data(Qt.UserRole) if item is not None else None) or {}
        if row:
            rel = str(row.get("video_file") or "")
            path = self.records.root / rel if rel else None
            has_video = bool(path is not None and path.is_file())
            act_video = menu.addAction("打开录像")
            act_video.setEnabled(has_video)
            if has_video:
                act_video.triggered.connect(
                    lambda _=False, p=path:
                    QDesktopServices.openUrl(QUrl.fromLocalFile(str(p))))
            menu.addAction("打开录像所在文件夹",
                           lambda p=path: self._open_folder(p))
            menu.addSeparator()
            menu.addAction("复制记录 ID",
                           lambda rid=row.get("id", ""):
                           QApplication.clipboard().setText(str(rid)))
            menu.addAction("复制摘要",
                           lambda r=row: QApplication.clipboard().setText(
                               self._record_summary(r)))
            menu.addAction("导出这条详情", self._export_detail)
            menu.addSeparator()
        menu.addAction("刷新", self.refresh)
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _open_folder(self, path) -> None:
        folder = Path(path).parent if path is not None else self.records.root
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    @staticmethod
    def _record_summary(row: dict) -> str:
        return (f"{row.get('id', '')}  {row.get('created_at', '')}  "
                f"{row.get('station_id', '')}  {row.get('recipe_id', '')}  "
                f"{result_label(effective_result(row))}  "
                f"{float(row.get('cycle_time_s') or 0):.1f}s")

    def _select_id(self, rid: str) -> None:
        for i in range(self.table.rowCount()):
            item = self.table.item(i, 0)
            if item is not None and str(item.data(Qt.UserRole).get("id")) == rid:
                self.table.selectRow(i)
                return

    def _on_select(self) -> None:
        if self._loading:
            return
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        item = self.table.item(rows[0].row(), 0)
        if item is None:
            return
        row = item.data(Qt.UserRole)
        if not row:
            return
        rid = str(row.get("id") or "")
        if self._skip_detail_id and rid == self._skip_detail_id:
            # 自动刷新：选中记录没变，不要重新载入详情/录像（会把播放停掉）
            self._skip_detail_id = ""
            return
        data = self.records.get(rid)
        if data is None:
            self._clear_detail()
            self.status.setText(f"记录 {row.get('id')} 的详情文件缺失")
            return
        self._current = data
        self._show_detail(data)

    @staticmethod
    def _short_time(value) -> str:
        text = str(value or "—").strip()
        if not text or text == "—":
            return "—"
        text = text.replace("T", " ")
        for sep in ("+", "Z"):
            if sep in text:
                text = text.split(sep, 1)[0]
        return text[:19]

    def _show_detail(self, data: dict) -> None:
        if getattr(self, "detail_scroll", None) is not None:
            self.detail_scroll.verticalScrollBar().setValue(0)
        self.detail_stack.setCurrentWidget(self.detail_page)
        for btn in (getattr(self, "btn_detail_open", None),
                    getattr(self, "btn_detail_clip", None),
                    getattr(self, "btn_detail_json", None),
                    getattr(self, "btn_detail_csv", None),
                    getattr(self, "btn_export", None)):
            if btn is not None:
                btn.setEnabled(True)

        entry = data.get("_entry") or {}
        rid = str(entry.get("id", data.get("id", "")) or "")
        result = result_label(effective_result(data))
        role = {"OK": "ok", "NG": "ng", "中断": "warn",
                "未完成": "wait", "试跑": "wait"}.get(result, "wait")
        self.detail_id.setText(rid)
        self.detail_badge.setText(result or "—")
        self.detail_badge.setStyleSheet(
            theme.badge_qss(role)
            + f"font-size:{theme.TYPE['h3']}px;padding:3px 14px;"
              "border-radius:6px;")
        self.summary_accent.setStyleSheet(
            f"background:{theme.STATUS_COLORS.get(role, theme.IDLE)};")

        cycle = float(data.get("cycle_time_s") or 0)
        self.detail_cycle.setText(f"{cycle:.1f}s")
        self.detail_steps.setText(
            f"{data.get('required_done', 0)}/{data.get('required_total', 0)}")
        manual_steps = data.get("manual_steps") or []
        self.detail_manual.setText(
            f"{len(manual_steps)} 次" if manual_steps else "—")
        if manual_steps:
            details = []
            for s in manual_steps[:4]:
                name = str(s.get("name") or s.get("id") or "")
                who = " · ".join(
                    x for x in (str(s.get("by") or ""),
                                str(s.get("shift") or ""),
                                str(s.get("reason") or "")) if x)
                details.append(f"{name}（{who}）" if who else name)
            self.detail_manual.setToolTip(
                f"人工确认 {len(manual_steps)} 步：\n" + "\n".join(details))
            self.detail_manual.setStyleSheet(f"color:{theme.WARN};")
        else:
            self.detail_manual.setToolTip("")
            self.detail_manual.setStyleSheet("")

        video_file = str(data.get("video_file") or "")
        videos = [v for v in (data.get("videos") or [])
                  if isinstance(v, dict) and v.get("file")]
        if videos:
            first = videos[0]
            start = float(first.get("start_s") or
                          data.get("video_start_s") or 0)
            end = float(first.get("end_s") or
                        data.get("video_end_s") or 0)
            if len(videos) > 1:
                video_text = f"{len(videos)} 路视角 · {start:.1f}–{end:.1f}s"
            else:
                video_text = (f"{Path(str(first.get('file'))).name} · "
                              f"{start:.1f}–{end:.1f}s")
        elif video_file:
            video_text = (f"{Path(video_file).name} · "
                          f"{float(data.get('video_start_s') or 0):.1f}–"
                          f"{float(data.get('video_end_s') or 0):.1f}s")
        elif data.get("video_original_file"):
            video_text = "数据包未包含录像"
        else:
            video_text = "无录像"
        meta_values = {
            "station": f"{data.get('station_id') or '—'} "
                       f"{data.get('station_name') or ''}".strip(),
            "recipe": f"{data.get('recipe_id') or '—'} "
                      f"v{data.get('recipe_version') or '—'} "
                      f"r{data.get('recipe_revision') or '—'}",
            "calibration": str(data.get("calibration_id") or "—"),
            "operator": f"{data.get('operator') or '—'} · "
                        f"{data.get('shift') or '—'}",
            "started": self._short_time(data.get("started_at")),
            "ended": self._short_time(data.get("ended_at")),
            "source": f"{data.get('source') or '—'} · "
                      f"{float(data.get('source_time_start') or 0):.1f}–"
                      f"{float(data.get('source_time_end') or 0):.1f}s",
            "video": video_text,
        }
        for key, text in meta_values.items():
            label = self._meta_values.get(key)
            if label is not None:
                label.setText(str(text))
                label.setToolTip(str(text))

        note = str(data.get("note") or "")
        extra = []
        if data.get("import_source"):
            extra.append(f"导入自 {data.get('import_source')} · "
                         f"{data.get('imported_at') or '—'}")
        self.detail_note.setText(
            "\n".join(([f"结束原因：{note}"] if note else []) + extra))
        self.detail_note.setVisible(bool(note or extra))

        steps = data.get("steps") or []
        self.gantt.set_steps(steps, cycle)
        self._fill_steps_table(steps)
        alarms = data.get("alarms") or []
        self.alarms.clear()
        for alarm in alarms:
            repeat = int(alarm.get("repeat") or 0)
            suffix = f"  ×{repeat}" if repeat > 0 else ""
            self.alarms.addItem(
                f"{float(alarm.get('t_rel') or 0):6.1f}s  "
                f"{alarm.get('level', '')}  {alarm.get('text', '')}{suffix}")
        self.raw_view.setPlainText(json.dumps(
            {k: v for k, v in data.items() if not str(k).startswith("_")},
            ensure_ascii=False, indent=2))
        snapshots = {
            "recipe": data.get("recipe_snapshot"),
            "calibration": data.get("calibration_snapshot"),
            "station": data.get("station_snapshot"),
        }
        if any(snapshots.values()):
            self.snapshot_view.setPlainText(json.dumps(
                snapshots, ensure_ascii=False, indent=2))
        else:
            self.snapshot_view.setPlainText(
                "该记录没有配置快照（旧版本记录）。")
        self._load_video(data)
        self._draw_signals()

        ok_n = sum(1 for step in steps if str(step.get("status")) == "ok")
        ng_n = sum(1 for step in steps if str(step.get("status")) == "ng")
        self._sections["steps"].set_sub(
            f"{len(steps)} 步 · {ok_n} OK / {ng_n} NG")
        self._sections["gantt"].set_sub(f"总耗时 {cycle:.1f}s")
        self._sections["video"].set_sub(video_text)
        self._sections["alarms"].set_sub(f"{len(alarms)} 条")
        self._set_section_open("alarms", bool(alarms))

    def _fill_steps_table(self, steps: list[dict]) -> None:
        labels = {"ok": "OK", "ng": "NG", "ing": "进行中",
                  "wait": "未开始", "skip": "跳过"}
        self.steps_table.setRowCount(0)
        for step in steps or []:
            row = self.steps_table.rowCount()
            self.steps_table.insertRow(row)
            status = str(step.get("status") or "")
            started = step.get("started_at_s")
            done = step.get("done_at_s")
            manual = bool(step.get("manual"))
            by = str(step.get("manual_by") or "")
            shift = str(step.get("manual_shift") or "")
            reason = str(step.get("manual_reason") or "")
            manual_text = ("—" if not manual else
                           " · ".join(x for x in (by, shift, reason) if x) or "是")
            values = (
                str(step.get("name") or step.get("id") or ""),
                labels.get(status, status or "—"),
                f"{float(step.get('progress') or 0) * 100:.0f}%",
                f"{float(step.get('elapsed') or 0):.1f}s",
                "✓" if manual else "—",
                "",
                str(step.get("detail") or "—"),
            )
            tooltip = [str(values[0])]
            if started not in (None, ""):
                tooltip.append(f"开始 {float(started):.1f}s")
            if done not in (None, ""):
                tooltip.append(f"完成 {float(done):.1f}s")
            if manual:
                tooltip.append(f"人工确认 {manual_text}")
            tooltip_text = " · ".join(tooltip)
            numeric_font = theme.mono_font(theme.TYPE["monoSm"])
            for col, text in enumerate(values):
                item = QTableWidgetItem(str(text))
                if col in (2, 3):
                    item.setFont(numeric_font)
                if col == 4:
                    item.setToolTip(
                        f"人工确认：{manual_text}" if manual else "无人工确认")
                elif col == 5:
                    item.setToolTip("无确认帧")
                    rel = str(step.get("thumb") or "")
                    if rel:
                        path = self.records._safe_path(rel)
                        if path is not None and path.is_file():
                            pix = QPixmap(str(path))
                            if not pix.isNull():
                                item.setIcon(QIcon(pix.scaled(
                                    24, 24, Qt.KeepAspectRatio,
                                    Qt.SmoothTransformation)))
                                tip = [f"确认帧：{path}"]
                                kind = str(step.get("thumb_kind") or "")
                                if kind:
                                    tip.append(kind)
                                if step.get("thumb_t") not in (None, ""):
                                    tip.append(f"{float(step['thumb_t']):.1f}s")
                                if str(step.get("thumb_fallback")) == "full":
                                    tip.append("整帧回退")
                                item.setToolTip("\n".join(tip))
                else:
                    item.setToolTip(tooltip_text if col == 0 else str(text))
                if col == 1:
                    color = {"ok": theme.DONE, "ng": theme.PENDING,
                             "ing": theme.ACTIVE}.get(status, theme.DIM)
                    item.setForeground(QColor(color))
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                if col in (2, 3):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if col == 4:
                    item.setTextAlignment(Qt.AlignCenter)
                    item.setForeground(QColor(theme.WARN if manual
                                              else theme.DIM))
                    if manual:
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                if col == 5:
                    item.setTextAlignment(Qt.AlignCenter)
                if col == 6:
                    item.setForeground(QColor(theme.DIM))
                item.setData(Qt.UserRole, step)
                self.steps_table.setItem(row, col, item)
        height = 28 + 26 * max(1, len(steps or []))
        self.steps_table.setFixedHeight(min(240, max(90, height)))

    # ------------------------------------------------------------ 录像
    def _on_video_view_changed(self, _index: int) -> None:
        if self._current is not None:
            self._load_video(self._current, force=True)

    def _load_video(self, data: dict, force: bool = False) -> None:
        videos = [v for v in (data.get("videos") or [])
                  if isinstance(v, dict) and str(v.get("file") or "")]
        if not videos:
            videos = [{
                "camera_id": "CAM1", "name": "主视角",
                "file": str(data.get("video_file") or ""),
                "status": str(data.get("video_status") or ""),
                "start_s": float(data.get("video_start_s") or 0.0),
            }]
        ids = [str(v.get("camera_id") or "") for v in videos]
        if ids != getattr(self, "_video_ids", []):
            self._video_ids = ids
            self.cb_view.blockSignals(True)
            self.cb_view.clear()
            for v in videos:
                self.cb_view.addItem(
                    f"{v.get('name') or v.get('camera_id') or '视角'}"
                    f"（{v.get('camera_id') or ''}）", str(v.get("camera_id") or ""))
            self.cb_view.blockSignals(False)
        self.cb_view.setVisible(len(videos) > 1)
        idx = self.cb_view.findData(str(videos[0].get("camera_id") or "")) \
            if len(videos) == 1 else self.cb_view.currentIndex()
        idx = max(0, min(int(idx), len(videos) - 1))
        self.cb_view.blockSignals(True)
        self.cb_view.setCurrentIndex(idx)
        self.cb_view.blockSignals(False)
        item = videos[idx]
        rel = str(item.get("file") or "")
        path = self.records.root / rel if rel else None
        self._video_path = path
        self._video_offset_ms = int(max(
            0.0, float(data.get("source_time_start") or 0)
            - float(item.get("start_s") or data.get("video_start_s") or 0)) * 1000)
        self._video_pending = None
        self._video_poll.stop()
        # Qt 的 FFmpeg 后端每次 seek 之后都会重新发 LoadedMedia；
        # 只有换源后的第一次加载才应用“本件起点”，否则用户拖动会被打回起点。
        self._video_offset_pending = False
        if self.player is not None:
            self.player.stop()
            self.player.setSource(QUrl())
        for btn in (getattr(self, "btn_jump", None),
                    getattr(self, "btn_open_video", None),
                    getattr(self, "btn_save_video", None)):
            if btn is not None:
                btn.setEnabled(False)
        if getattr(self, "btn_play", None) is not None:
            self.btn_play.setEnabled(False)
        if not rel or path is None:
            if str(item.get("status") or data.get("video_status")) == "missing":
                self.video_info.setText(
                    "数据包未包含这段录像；原始路径见上方“配置/导入信息”。")
            else:
                self.video_info.setText(
                    "该记录没有逐件录像；可用下方「导出视频片段」从源视频生成。")
            if self.lb_time is not None:
                self.lb_time.setText("00:00 / 00:00")
            return
        side = path.with_suffix(".video.json")
        side_data = {}
        if side.is_file():
            try:
                with open(side, "r", encoding="utf-8") as fh:
                    side_data = json.load(fh)
            except (OSError, json.JSONDecodeError):
                side_data = {}
        if path.is_file():
            size_mb = path.stat().st_size / 1e6
            info = (f"[{item.get('name') or item.get('camera_id') or '视角'}] "
                    f"录像 {path.name} · {size_mb:.1f} MB")
            if len(videos) > 1:
                info += f" · 共 {len(videos)} 路"
            if side_data.get("duration_s"):
                info += f" · {float(side_data['duration_s']):.1f}s"
            if side_data.get("encoder"):
                info += f" · {side_data['encoder']}"
            if side_data.get("encode_ms_per_frame"):
                info += f" · {float(side_data['encode_ms_per_frame']):.1f}ms/帧"
            if side_data.get("truncated"):
                info += " · 已截断"
            self.video_info.setText(info)
            for btn in (getattr(self, "btn_jump", None),
                        getattr(self, "btn_open_video", None),
                        getattr(self, "btn_save_video", None)):
                if btn is not None:
                    btn.setEnabled(True)
            if self.player is not None:
                self.btn_play.setEnabled(True)
                self._video_offset_pending = True
                self.player.setSource(QUrl.fromLocalFile(str(path)))
            return
        marker = Path(str(path) + ".part")
        if marker.exists():
            self.video_info.setText("录制中… 完成后自动加载")
            self._video_pending = path
            self._video_poll.start(1500)
            return
        status = str(side_data.get("status") or item.get("status")
                     or data.get("video_status") or "")
        if status == "failed":
            self.video_info.setText(
                f"录像不可用：{side_data.get('error') or '编码失败'}")
        elif status == "missing":
            self.video_info.setText("数据包未包含这段录像。")
        else:
            self.video_info.setText("录像文件不存在（可能已被清理）。")

    def _poll_video(self) -> None:
        if self._video_pending is not None and self._video_pending.is_file():
            if self._current is not None:
                self._load_video(self._current)
            return
        if self._video_pending is not None and Path(
                str(self._video_pending) + ".part").exists():
            self._video_poll.start(1500)
            return
        if self._current is not None:
            self._load_video(self._current)

    def on_clip_event(self, token: str, event: dict) -> None:
        """写盘线程收尾后刷新对应记录（若正在查看）。"""
        for r in range(self.table.rowCount()):
            item = self.table.item(r, 0)
            if item is None:
                continue
            row = item.data(Qt.UserRole) or {}
            if str(row.get("id")) != str(token):
                continue
            cell = self.table.item(r, 7)
            if cell is not None:
                mark, color = self._video_mark(row)
                cell.setText(mark)
                cell.setForeground(QColor(color))
            break
        if self._current is not None and str(self._current.get("id")) == str(token):
            self._current["video_status"] = str(event.get("status") or "")
            try:
                end_s = float(event.get("end_s") or 0.0)
            except (TypeError, ValueError):
                end_s = 0.0
            if end_s > 0:
                self._current["video_end_s"] = round(end_s, 3)
            for src, dst in (("frames", "video_frames"), ("bytes", "video_bytes"),
                             ("encoder", "video_encoder")):
                if event.get(src) not in (None, ""):
                    self._current[dst] = event.get(src)
            self._show_detail(self._current)

    def _on_media_status(self, status) -> None:
        if self.player is None:
            return
        if status == QMediaPlayer.LoadedMedia:
            # seek 之后 FFmpeg 后端也会回到 LoadedMedia：只处理换源后的首次加载，
            # 否则每次拖动都会被 `_apply_video_offset` 打回本件起点。
            if self._video_offset_pending:
                self._video_offset_pending = False
                self._apply_video_offset()
        elif status == QMediaPlayer.InvalidMedia:
            if self._video_path is None:
                return
            self.video_info.setText("录像无法解码，可尝试用系统播放器打开。")
            self.btn_play.setEnabled(False)
        elif status == QMediaPlayer.EndOfMedia:
            self.btn_play.setText("▶ 播放")

    def _sync_slider_range(self, duration: int) -> None:
        if self.slider is None:
            return
        duration = max(1, int(duration))
        self.slider.setRange(0, duration)
        # 键盘/滚轮按秒级步进；刻度是毫秒，默认 1/10 太小
        self.slider.setSingleStep(1000)
        self.slider.setPageStep(max(5000, duration // 10))

    def _apply_video_offset(self) -> None:
        if self.player is None:
            return
        duration = max(0, int(self.player.duration()))
        self._sync_slider_range(duration)
        offset = max(0, int(self._video_offset_ms))
        position = offset if duration <= 0 or offset < duration else 0
        self.player.setPosition(position)
        self.player.pause()
        self._set_time_label(position, duration)

    def _on_media_error(self, _error, message: str) -> None:
        if message and self._video_path is not None:
            self.video_info.setText(f"录像播放失败：{message}")

    def _on_duration(self, duration: int) -> None:
        self._sync_slider_range(duration)
        self._set_time_label(int(self.player.position()) if self.player else 0,
                             int(duration))

    def _on_position(self, position: int) -> None:
        if self.slider is not None and not self._seeking:
            self.slider.setValue(max(0, int(position)))
        self._set_time_label(int(position),
                             int(self.player.duration()) if self.player else 0)

    def _set_time_label(self, position: int, duration: int) -> None:
        if self.lb_time is None:
            return
        self.lb_time.setText(
            f"{self._fmt_ms(position)} / {self._fmt_ms(duration)}")

    @staticmethod
    def _fmt_ms(value: int) -> str:
        seconds = max(0, int(value)) // 1000
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def _on_slider_moved(self, value: int) -> None:
        if self.player is not None:
            self.player.setPosition(int(value))
        self._set_time_label(int(value),
                             int(self.player.duration()) if self.player else 0)

    def _on_slider_released(self) -> None:
        self._seeking = False
        if self.player is not None and self.slider is not None:
            self.player.setPosition(int(self.slider.value()))

    def _toggle_play(self) -> None:
        if self.player is None or self._video_path is None:
            return
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
            self.btn_play.setText("▶ 播放")
            return
        if self.player.position() <= 0:
            self.player.setPosition(max(0, self._video_offset_ms))
        self.player.play()
        self.btn_play.setText("⏸ 暂停")

    def _toggle_mute(self, muted: bool) -> None:
        if self.audio is not None:
            self.audio.setMuted(bool(muted))
        if self.btn_mute is not None:
            self.btn_mute.setText("静音" if muted else "声音")

    def _jump_to_record(self) -> None:
        if self.player is None:
            return
        duration = max(0, int(self.player.duration()))
        offset = max(0, int(self._video_offset_ms))
        self.player.setPosition(offset if duration <= 0 or offset < duration else 0)
        self.player.pause()
        self.btn_play.setText("▶ 播放")

    def _open_video(self) -> None:
        if self._video_path is not None and self._video_path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._video_path)))
        else:
            QMessageBox.information(self, "打开录像", "录像文件不存在。")

    def _save_video(self) -> None:
        if self._video_path is None or not self._video_path.is_file():
            QMessageBox.information(self, "另存录像", "录像文件不存在。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "另存录像", self._video_path.name, "MP4 (*.mp4)")
        if not path:
            return
        try:
            shutil.copy2(self._video_path, path)
        except OSError as exc:
            QMessageBox.critical(self, "另存录像", f"写入失败：{exc}")
            return
        self.status.setText(f"录像已另存：{path}")

    def _draw_signals(self) -> None:
        if not self._current:
            return
        rows = self.records.signals(str(self._current.get("id")))
        if not rows:
            self.chart.clear()
            return
        mode = str(self.cb_channel.currentData() or "steps")
        series = []
        thresholds = []
        if mode == "steps":
            steps = self._current.get("steps") or []
            colors = [theme.ACCENT, theme.DONE, theme.WARN, theme.PENDING,
                      "#B58CFF", "#4FD1C5"]
            recipe = self.store.load_recipe(str(self._current.get("recipe_id") or ""))
            for i, step in enumerate(steps):
                sid = str(step.get("id"))
                points = []
                for row in rows:
                    value = row.get(f"step:{sid}:progress")
                    if value is not None:
                        points.append((row.get("cycle_t", row.get("t", 0)), value))
                if not points:
                    continue
                series.append({"name": str(step.get("name") or sid),
                               "color": colors[i % len(colors)],
                               "points": points})
                if recipe is not None:
                    sd = recipe.step_by_id(sid)
                    if sd is not None and str(sd.complete.mode) in (
                            "coverage", "ratio", "threshold"):
                        need = float(sd.complete.need)
                        if 0.0 <= need <= 1.0:
                            thresholds.append({"value": need,
                                               "label": f"{sid} ≥{need:.2f}",
                                               "color": colors[i % len(colors)]})
            self.chart.set_series(series, thresholds, "本轮时间 (s)", "进度", False)
        elif mode == "weld":
            self.chart.set_series([
                {"name": "焊环 marked", "color": theme.DONE,
                 "points": [(r.get("cycle_t", r.get("t", 0)), r.get("marked", 0))
                            for r in rows]},
                {"name": "焊环总数", "color": theme.DIM, "dashed": True,
                 "points": [(r.get("cycle_t", r.get("t", 0)), r.get("rings", 0))
                            for r in rows]},
                {"name": "吸尘覆盖", "color": theme.WARN,
                 "points": [(r.get("cycle_t", r.get("t", 0)), r.get("vacuum_cov", 0))
                            for r in rows]},
            ], [], "本轮时间 (s)", "计数 / 比例", False)
        else:
            self.chart.set_series([
                {"name": "跟踪内点", "color": theme.ACCENT,
                 "points": [(r.get("cycle_t", r.get("t", 0)), r.get("inliers", 0))
                            for r in rows]},
            ], [], "本轮时间 (s)", "内点", False)

    def _update_stats(self) -> None:
        stats = self._stats or {}
        if not stats.get("count"):
            for value in self.kpi_values.values():
                value.setText("—")
                value.setToolTip("")
            self.stats_label.setText("暂无统计")
            self.stats_chart.set_data([])
            return
        ng_text = "、".join(f"{k} {v}" for k, v in
                            sorted(stats.get("ng_reasons", {}).items(),
                                   key=lambda kv: -kv[1])[:4]) or "—"
        count = int(stats.get("count") or 0)
        sample = int(stats.get("sample") or 0)
        idle = int(stats.get("idle") or 0)
        total = int(self.total or 0)
        ok = int(stats.get("ok") or 0)
        ng = int(stats.get("ng") or 0)
        aborted = int(stats.get("aborted") or 0)
        completed = int(stats.get("completed") or 0)
        self.kpi_values["records"].setText(str(total or count))
        tip = f"共 {total} 条 · 统计 {count} 条"
        if idle:
            tip += f" · 试跑 {idle} 条（不计入良率/节拍）"
        self.kpi_values["records"].setToolTip(tip)
        self.kpi_values["ok"].setText(str(ok))
        self.kpi_values["ng"].setText(str(ng))
        self.kpi_values["partial"].setText(str(aborted))
        rate_text = f"{stats['ok_rate'] * 100:.1f}%" if completed else "—"
        self.kpi_values["rate"].setText(rate_text)
        self.kpi_values["ok"].setToolTip(f"OK {ok} / 完成件 {completed}")
        self.kpi_values["ng"].setToolTip(f"NG {ng} / 完成件 {completed}")
        self.kpi_values["partial"].setToolTip(
            f"中断/未完成 {aborted} / 非试跑样本 {sample}")
        self.kpi_values["rate"].setToolTip(
            f"完成件良率 = OK {ok} / (OK+NG) {completed}"
            f" · 中断率（非试跑） {stats['abort_rate'] * 100:.1f}%"
            f"（{aborted}/{sample}）")
        head = f"记录 {count} 条"
        if total > count:
            head += f"（共 {total} 条，统计最近 {count} 条）"
        idle_note = f" · 试跑 {idle} 条（不计入良率/节拍）" if idle else ""
        if sample <= 0:
            self.stats_label.setText(
                f"{head}{idle_note} · 暂无可统计的 OK / NG / 中断轮次")
        else:
            yield_note = (f"OK {ok} / 完成 {completed}" if completed
                          else "暂无完成件")
            self.stats_label.setText(
                f"{head}{idle_note} · OK {ok} · NG {ng} · 中断/未完成 {aborted}\n"
                f"完成件良率 {rate_text}（{yield_note}） · "
                f"中断率（非试跑） {stats['abort_rate'] * 100:.1f}%"
                f"（{aborted} / {sample}）\n"
                f"节拍中位 {stats['cycle_median']:.1f}s · "
                f"P90 {stats['cycle_p90']:.1f}s · 最大 {stats['cycle_max']:.1f}s"
                f"（完成件 {completed} 条） · NG 原因：{ng_text}")
        self._update_stats_chart()

    def _update_stats_chart(self, *_args) -> None:
        stats = self._stats or {}
        if not stats.get("count"):
            self.stats_chart.set_data([])
            return
        mode = str(self.cb_stats.currentData() or "step")
        if mode == "bins":
            items = [(b.get("label", ""), b.get("count", 0), theme.ACCENT)
                     for b in stats.get("cycle_bins") or []]
            self.stats_chart.set_data(items, suffix=" 轮")
        elif mode == "ng":
            items = [(name, count, theme.PENDING)
                     for name, count in sorted(
                         stats.get("ng_reasons", {}).items(),
                         key=lambda kv: -kv[1])]
            self.stats_chart.set_data(items, suffix=" 条")
        else:
            items = [(name, info["median"], theme.ACCENT)
                     for name, info in sorted(stats.get("per_step", {}).items())]
            self.stats_chart.set_data(items, suffix="s")

    def _clear_detail(self) -> None:
        self._current = None
        for btn in (getattr(self, "btn_detail_open", None),
                    getattr(self, "btn_detail_clip", None),
                    getattr(self, "btn_detail_json", None),
                    getattr(self, "btn_detail_csv", None),
                    getattr(self, "btn_export", None)):
            if btn is not None:
                btn.setEnabled(False)
        self.detail_stack.setCurrentWidget(self.empty_page)
        if int(self.total or 0) <= 0:
            self.empty_title.setText("没有符合条件的记录")
            self.empty_hint.setText("调整日期 / 工位 / 结果筛选，或先跑一轮检测。")
        else:
            self.empty_title.setText("选择一条记录")
            self.empty_hint.setText("从左侧列表点一条记录，查看工步、录像与信号。")
        self.detail_id.setText("—")
        self.detail_badge.setText("—")
        self.detail_badge.setStyleSheet(
            theme.badge_qss("wait")
            + f"font-size:{theme.TYPE['h3']}px;padding:3px 14px;"
              "border-radius:6px;")
        self.summary_accent.setStyleSheet(f"background:{theme.IDLE};")
        self.detail_cycle.setText("—")
        self.detail_steps.setText("—")
        self.detail_manual.setText("—")
        self.detail_manual.setStyleSheet("")
        self.detail_manual.setToolTip("")
        for label in self._meta_values.values():
            label.setText("—")
            label.setToolTip("")
        self.detail_note.setText("")
        self.detail_note.hide()
        self.gantt.set_steps([])
        self.steps_table.setRowCount(0)
        self.steps_table.setFixedHeight(90)
        self.chart.clear()
        self.alarms.clear()
        self.raw_view.setPlainText("")
        self.snapshot_view.setPlainText("")
        poll = getattr(self, "_video_poll", None)
        if poll is not None:
            poll.stop()
        if self.player is not None:
            self._video_offset_pending = False
            self.player.stop()
            self.player.setSource(QUrl())
        self._video_path = None
        self.video_info.setText("未选择记录")
        if self.lb_time is not None:
            self.lb_time.setText("00:00 / 00:00")
        self._sections["steps"].set_sub("0 步")
        self._sections["gantt"].set_sub("总耗时 —")
        self._sections["video"].set_sub("未选择记录")
        self._sections["alarms"].set_sub("0 条")

    # ------------------------------------------------------------ 导出/打开
    def _job_export_csv(self, ctx, args: dict, path: str) -> dict:
        rows = self.records.list_records(**args, limit=0)
        if ctx.cancelled():
            return {"ok": False, "error": "已取消"}
        self.records.export_csv(rows, path)
        return {"ok": True, "count": len(rows), "path": path}

    def _job_export_excel(self, ctx, args: dict, path: str) -> dict:
        try:
            from openpyxl import Workbook
        except Exception:                              # noqa: BLE001
            return {"ok": False, "error": "未安装 openpyxl，无法导出 Excel"}
        rows = self.records.list_records(**args, limit=0)
        if ctx.cancelled():
            return {"ok": False, "error": "已取消"}
        wb = Workbook()
        ws = wb.active
        ws.title = "记录"
        headers = ["记录 ID", "时间", "工位", "配方", "节拍(s)", "结果",
                   "工步", "录像", "操作员", "操作员工号", "班次", "班次代码",
                   "人工确认", "确认人", "确认原因"]
        ws.append(headers)
        manual_ws = wb.create_sheet("人工确认明细")
        manual_ws.append(["记录 ID", "时间", "工位", "配方", "工步",
                          "确认人", "工号", "班次", "班次代码",
                          "原因", "原因代码", "相对时间(s)"])

        def _joined(value) -> str:
            if isinstance(value, (list, tuple)):
                return "、".join(str(x) for x in value if x)
            return str(value or "")

        for row in rows:
            ws.append([
                row.get("id", ""),
                str(row.get("created_at") or "").replace("T", " ")[:19],
                f"{row.get('station_id', '')} {row.get('station_name', '')}".strip(),
                f"{row.get('recipe_id', '')} v{row.get('recipe_version', '')}".strip(),
                float(row.get("cycle_time_s") or 0),
                result_label(effective_result(row)),
                f"{row.get('required_done', 0)}/{row.get('required_total', 0)}",
                row.get("video_file", ""),
                row.get("operator", ""),
                row.get("operator_id", ""),
                row.get("shift", ""),
                row.get("shift_id", ""),
                int(row.get("manual_count") or 0),
                _joined(row.get("manual_by")),
                _joined(row.get("manual_reasons")),
            ])
            if int(row.get("manual_count") or 0) <= 0:
                continue
            data = self.records.get(str(row.get("id") or "")) or {}
            for step in data.get("manual_steps") or []:
                manual_ws.append([
                    row.get("id", ""),
                    str(row.get("created_at") or "").replace("T", " ")[:19],
                    f"{row.get('station_id', '')} {row.get('station_name', '')}".strip(),
                    f"{row.get('recipe_id', '')} v{row.get('recipe_version', '')}".strip(),
                    step.get("name") or step.get("id", ""),
                    step.get("by", ""),
                    step.get("by_id", ""),
                    step.get("shift", ""),
                    step.get("shift_id", ""),
                    step.get("reason", ""),
                    step.get("reason_code", ""),
                    step.get("at_s", ""),
                ])
        wb.save(path)
        return {"ok": True, "count": len(rows), "path": path}

    def _export_excel(self) -> None:
        if self.jobs.busy:
            QMessageBox.information(self, "导出记录", "已有导出任务在运行，请稍候。")
            return
        args = self._filter_args()
        total = self.records.count_records(**args)
        if total <= 0:
            QMessageBox.information(self, "导出记录", "当前筛选没有记录。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出筛选结果", f"records_{datetime.now():%Y%m%d_%H%M}.xlsx",
            "Excel (*.xlsx)")
        if not path:
            return
        self.status.setText(f"共 {total} 条，正在后台导出 Excel…")
        if not self.jobs.start("export_excel", self._job_export_excel, args, path):
            self.status.setText("已有任务在运行，请稍候再导出")

    def _export_csv(self) -> None:
        if self.jobs.busy:
            QMessageBox.information(self, "导出记录", "已有导出任务在运行，请稍候。")
            return
        args = self._filter_args()
        total = self.records.count_records(**args)
        if total <= 0:
            QMessageBox.information(self, "导出记录", "当前筛选没有记录。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出筛选结果", f"records_{datetime.now():%Y%m%d_%H%M}.csv",
            "CSV (*.csv)")
        if not path:
            return
        hint = f"共 {total} 条" + ("，后台导出全部" if total > 5000 else "")
        self.status.setText(f"{hint}，正在导出…")
        if not self.jobs.start("export_csv", self._job_export_csv, args, path):
            self.status.setText("已有任务在运行，请稍候再导出")

    def _export_detail(self) -> None:
        if not self._current:
            return
        data = {k: v for k, v in self._current.items() if not k.startswith("_")}
        path, _ = QFileDialog.getSaveFileName(
            self, "导出详情", f"{data.get('id', 'record')}.json", "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
        except OSError as exc:
            QMessageBox.critical(self, "导出详情", f"写入失败：{exc}")
            return
        self.status.setText(f"已导出 {path}")

    def _export_signals(self) -> None:
        if not self._current:
            return
        entry = self._current.get("_entry") or {}
        rel = str(entry.get("signals_file") or "")
        if not rel:
            QMessageBox.information(self, "导出信号", "这条记录没有信号文件。")
            return
        src = self.records.root / rel
        if not src.exists():
            QMessageBox.warning(self, "导出信号", "信号文件不存在。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出信号", Path(rel).name, "CSV (*.csv)")
        if not path:
            return
        try:
            shutil.copy2(src, path)
        except OSError as exc:
            QMessageBox.critical(self, "导出信号", f"写入失败：{exc}")
            return
        self.status.setText(f"已导出 {path}")

    def _wire_jobs(self) -> None:
        self.jobs.started.connect(
            lambda name: self.status.setText(f"{name} 运行中…"))
        self.jobs.progress.connect(
            lambda _name, pct, msg: self.status.setText(f"{msg} ({pct}%)"))
        self.jobs.finished.connect(self._on_job_finished)
        self.jobs.failed.connect(
            lambda _name, msg: self.status.setText(f"任务失败：{msg.splitlines()[0]}"))
        self.jobs.busyChanged.connect(self._on_job_busy)

    def _on_job_busy(self, busy: bool) -> None:
        self.btn_data.setEnabled(not busy)
        self.btn_cancel_job.setVisible(bool(busy))

    def _on_job_finished(self, name: str, result) -> None:
        if name in ("export_csv", "export_excel"):
            if isinstance(result, dict) and result.get("ok"):
                kind = "Excel" if name == "export_excel" else "CSV"
                self.status.setText(
                    f"已导出 {result.get('count', 0)} 条{kind}到 {result.get('path')}")
            else:
                error = (result or {}).get("error", "未知错误") if isinstance(result, dict) else "未知错误"
                self.status.setText(f"导出失败：{error}")
            return
        if name == "clip":
            if isinstance(result, dict) and result.get("ok"):
                self.status.setText(
                    f"视频片段已导出：{result.get('path')} · "
                    f"{result.get('frames')} 帧 @ {float(result.get('fps') or 0):.1f}fps")
            else:
                error = (result or {}).get("error", "未知错误") if isinstance(result, dict) else "未知错误"
                self.status.setText(f"片段导出失败：{error}")
            return
        if name == "export_bundle":
            if isinstance(result, dict) and result.get("ok"):
                self.status.setText(
                    f"完整数据包已导出：{result.get('path')} · "
                    f"{result.get('records', 0)} 条记录 / "
                    f"{result.get('videos', 0)} 段录像 / "
                    f"{float(result.get('bytes') or 0) / 1e9:.2f} GB")
            else:
                error = (result or {}).get("error", "未知错误") if isinstance(result, dict) else "未知错误"
                self.status.setText(f"数据包导出失败：{error}")
            return
        if name == "import_bundle":
            if isinstance(result, dict) and result.get("ok"):
                self._ensure_import_dates(result)
                self.refresh_choices()
                self.refresh()
                errors = result.get("errors") or []
                text = (f"导入完成：新增 {result.get('imported', 0)} · "
                        f"跳过 {result.get('skipped', 0)} · "
                        f"覆盖 {result.get('overwritten', 0)} · "
                        f"改名 {result.get('renamed', 0)} · "
                        f"录像 {result.get('videos', 0)}")
                if errors:
                    text += f" · {len(errors)} 条错误"
                self.status.setText(text)
            else:
                error = (result or {}).get("error", "未知错误") if isinstance(result, dict) else "未知错误"
                self.status.setText(f"数据包导入失败：{error}")

    def _ensure_import_dates(self, result: dict) -> None:
        """导入历史记录后自动放宽日期筛选，避免“导入成功但列表是空的”。"""
        changed = False
        lo = QDate.fromString(str(result.get("date_min") or ""), "yyyy-MM-dd")
        hi = QDate.fromString(str(result.get("date_max") or ""), "yyyy-MM-dd")
        if lo.isValid() and lo < self.date_from.date():
            self.date_from.blockSignals(True)
            self.date_from.setDate(lo)
            self.date_from.blockSignals(False)
            changed = True
        if hi.isValid() and hi > self.date_to.date():
            self.date_to.blockSignals(True)
            self.date_to.setDate(hi)
            self.date_to.blockSignals(False)
            changed = True
        if changed:
            self.page = 0

    def _export_bundle(self, include_video: bool) -> None:
        if self.jobs.busy:
            QMessageBox.information(self, "导出数据包", "已有任务在运行。")
            return
        rows = self.records.list_records(**self._filter_args(), limit=0)
        if not rows:
            QMessageBox.information(self, "导出数据包", "当前筛选没有记录。")
            return
        estimate = self.records.bundle_estimate(rows, include_video)
        size_gb = float(estimate.get("bytes") or 0) / 1e9
        extra = ""
        if estimate.get("missing_videos"):
            extra = f"\n其中 {estimate['missing_videos']} 条没有可用录像（会跳过录像文件）。"
        if estimate.get("recording"):
            extra += f"\n{estimate['recording']} 段录像仍在写入，将只导出记录本身。"
        text = (f"将导出 {len(rows)} 条记录"
                f"{' + ' + str(estimate.get('videos', 0)) + ' 段录像' if include_video else '（不含录像）'}"
                f"，约 {size_gb:.2f} GB。{extra}\n\n继续？")
        if QMessageBox.question(self, "导出完整数据包", text,
                                QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.Yes) != QMessageBox.Yes:
            return
        default = f"scope_records_{datetime.now():%Y%m%d_%H%M}.zip"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出完整数据包", default, "ZIP (*.zip)")
        if not path:
            return
        self.jobs.start("export_bundle", self.records.export_bundle,
                        rows, path, include_video, self._filter_args())

    def is_importing(self) -> bool:
        return bool(self.jobs.busy and self.jobs.name == "import_bundle")

    def _import_bundle(self) -> None:
        if self.jobs.busy:
            QMessageBox.information(self, "导入数据包", "已有任务在运行。")
            return
        if self._engine_busy():
            QMessageBox.information(
                self, "导入数据包",
                "检测正在运行。请先停止检测再导入，避免索引与记录同时写入。")
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "导入完整数据包（可多选）", "", "ZIP (*.zip)")
        if not paths:
            return
        preview = {"records": 0, "videos": 0}
        if len(paths) == 1:
            preview = self.records.preview_bundle(paths[0])
            if not preview.get("ok"):
                QMessageBox.critical(
                    self, "导入数据包",
                    f"无法读取数据包：{preview.get('error', '未知错误')}")
                return
        choice, ok = QInputDialog.getItem(
            self, "导入数据包",
            f"选择了 {len(paths)} 个数据包"
            + (f"（{preview.get('records', 0)} 条记录 / "
               f"{preview.get('videos', 0)} 段录像）" if len(paths) == 1 else "")
            + "。\n已存在的记录 ID 如何处理？",
            ["跳过已存在（推荐）", "覆盖已存在", "导入为新记录"], 0, False)
        if not ok:
            return
        policy = {"跳过已存在（推荐）": "skip", "覆盖已存在": "overwrite",
                  "导入为新记录": "new"}.get(str(choice), "skip")
        note = "\n\n建议先停止检测再导入，避免同时写同一批记录。" \
            if policy == "overwrite" else ""
        if QMessageBox.question(
                self, "导入数据包",
                f"开始导入 {len(paths)} 个数据包？\n\n策略：{choice}{note}",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes) != QMessageBox.Yes:
            return
        if self._engine_busy():
            QMessageBox.warning(
                self, "导入数据包",
                "检测已在导入确认期间启动，导入已取消。请先停止检测。")
            return
        self.jobs.start("import_bundle", self.records.import_bundles,
                        paths, policy)

    def _export_clip(self) -> None:
        if not self._current:
            return
        if self.jobs.busy:
            QMessageBox.information(self, "导出录像", "已有导出任务在运行。")
            return
        rid = str(self._current.get("id") or "record")
        # 多相机优先导出 cb_view 选中的那一路录像；已编码，直接复制
        video = self._video_path
        if video is not None and Path(video).is_file():
            cam = str(self.cb_view.currentData() or "CAM1")
            path, _ = QFileDialog.getSaveFileName(
                self, "导出当前视角录像",
                f"{rid}_{cam}.mp4", "MP4 (*.mp4)")
            if not path:
                return
            try:
                shutil.copy2(video, path)
            except OSError as exc:
                QMessageBox.critical(self, "导出录像", f"写入失败：{exc}")
                return
            self.status.setText(f"录像已导出：{path}")
            return
        source = str(self._current.get("source") or "")
        # 旧单相机记录 source 是 “CAM1 路径”；去掉相机前缀再试
        candidate = source
        parts = source.split(" ", 1)
        if len(parts) == 2 and parts[0].lower().startswith("cam"):
            candidate = parts[1]
        if not Path(candidate).is_file():
            QMessageBox.warning(
                self, "导出录像",
                f"当前记录没有可导出的本地录像：{source}\n"
                "多相机记录请先在右侧「本件录像」选择视角；"
                "实时相机/RTSP 记录无法离线导片段。")
            return
        start = float(self._current.get("source_time_start") or 0.0)
        end = float(self._current.get("source_time_end") or 0.0)
        path, _ = QFileDialog.getSaveFileName(
            self, "导出视频片段", f"{rid}_clip.mp4", "MP4 (*.mp4)")
        if not path:
            return
        self.jobs.start("clip", export_clip, candidate, start, end, path)

    def _open_source(self) -> None:
        if not self._current:
            return
        source = str(self._current.get("source") or "")
        start = float(self._current.get("source_time_start") or 0)
        end = float(self._current.get("source_time_end") or 0)
        path = Path(source)
        if path.exists() and path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
            self.status.setText(f"已打开源视频；请定位到 {start:.1f}s–{end:.1f}s")
        else:
            QMessageBox.information(
                self, "定位源视频",
                f"源不是可定位的本地文件：{source}\n时间码 {start:.1f}s–{end:.1f}s")

    # ------------------------------------------------------------ 生命周期
    def _on_record_added(self, _entry: dict) -> None:
        today = QDate.currentDate()
        if self.date_to.date() < today:
            if not self._follow_today:
                self.status.setText("新记录不在当前日期范围；点「查询」或把日期改到今天")
                return
            # 夜班跨午夜：跟随今天的区间整体向前滚一天
            span = max(0, self.date_from.date().daysTo(self.date_to.date()))
            self.date_from.blockSignals(True)
            self.date_to.blockSignals(True)
            self.date_from.setDate(today.addDays(-span))
            self.date_to.setDate(today)
            self.date_from.blockSignals(False)
            self.date_to.blockSignals(False)
        if not self.ck_auto.isChecked():
            self.status.setText("新记录已生成；自动刷新已关闭，点「查询」查看")
            return
        QTimer.singleShot(250, lambda: self.refresh(preserve_detail=True))

    def on_show(self) -> None:
        self.refresh_choices()
        self.refresh()

    def hideEvent(self, event) -> None:                       # noqa: N802
        if self.player is not None:
            self.player.pause()
        super().hideEvent(event)

    def on_config_changed(self) -> None:
        self.refresh_choices()
        self.refresh()

    def shutdown(self) -> None:
        self.jobs.shutdown()
