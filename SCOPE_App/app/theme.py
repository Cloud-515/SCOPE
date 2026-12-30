"""界面主题：浅色工程台配色（E 方案）与全局样式表。

语义色仍与视频叠加层保持同一套含义；浅色底上改用更深的文字色，
保证 12px 小字在白底/浅灰底上的对比度。
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QFont

# 语义色（浅色底版本）
PENDING = "#DC2626"      # 未完成 / NG
ACTIVE = "#B45309"       # 进行中
DONE = "#15803D"         # 已完成 / OK
IDLE = "#64748B"         # 未开始 / 未解锁
WARN = "#B45309"         # 警告（超时、置信偏低）
BLOCK = "#DC2626"        # 阻断（跟踪丢失、相机断开）

# 界面底色
BG = "#E9EEF5"
SHELL = "#F4F7FB"
PANEL = "#FFFFFF"
PANEL2 = "#F8FAFC"
LINE = "#DBE3EC"
LINE2 = "#C7D2DF"
TEXT = "#1C2733"
DIM = "#617184"
ACCENT = "#2563EB"

# 浅色主题里反复出现的功能色
HOVER = "#F1F5F9"
SELECTED = "#E8F0FF"
DISABLED_BG = "#F1F5F9"
DISABLED_FG = "#94A3B8"
TRACK = "#E2E8F0"

STATUS_COLORS = {"ok": DONE, "ing": ACTIVE, "wait": IDLE, "ng": PENDING,
                 "warn": WARN, "skip": IDLE, "late": WARN}

MONO = "Consolas, 'Cascadia Mono', 'DejaVu Sans Mono', monospace"
UI_FONT = "Microsoft YaHei UI, Microsoft YaHei, Segoe UI, sans-serif"

# 字体层级（px）；QSS 与画布绘制共用同一套尺寸
TYPE = {
    "display": 32,
    "h1": 22,
    "h2": 20,
    "h3": 14,
    "body": 13,
    "bodySm": 12,
    "bodyStrong": 13,
    "caption": 11,
    "kpi": 20,
    "kpiLarge": 22,
    "clock": 18,
    "mono": 12,
    "monoSm": 11,
    "metricValue": 15,
    # 触屏精简模式：比桌面端整体大 1–2px
    "touchTitle": 16,
    "touchBody": 14,
    "touchHint": 13,
    "touchBadge": 12,
}

_ASSET_DIR = Path(__file__).resolve().parent / "assets"
_CHEVRON_DOWN = (_ASSET_DIR / "chevron_down.png").as_posix()
_CHEVRON_UP = (_ASSET_DIR / "chevron_up.png").as_posix()
_CHECK_WHITE = (_ASSET_DIR / "check_white.png").as_posix()


def stylesheet() -> str:
    return f"""
* {{ outline: 0; }}
QWidget {{
    background: {SHELL};
    color: {TEXT};
    font-family: {UI_FONT};
    font-size: 12px;
}}
QMainWindow, QDialog {{ background: {BG}; }}

/* ---------- 顶栏 / 状态栏 ---------- */
#TopBar {{ background: {PANEL2}; border-bottom: 1px solid {LINE}; }}
#TopBar QLabel {{ background: transparent; }}
#Logo {{ font-size: 15px; font-weight: 600; letter-spacing: 1px; }}
#LogoAccent {{ color: {ACCENT}; font-size: 15px; font-weight: 600; }}
#Clock {{ font-family: {MONO}; font-size: 18px; color: {TEXT}; }}
#Clock[over="true"] {{ color: {WARN}; }}
#StatusBar {{ background: {PANEL2}; border-top: 1px solid {LINE}; color: {DIM}; }}
#StatusBar QLabel {{ color: {DIM}; }}

/* ---------- 左侧导航 ---------- */
#NavBar {{ background: {PANEL2}; border-right: 1px solid {LINE}; }}
QToolButton#NavBtn {{
    background: transparent; border: none; color: {DIM};
    padding: 7px 0 6px 0; font-size: 11px; min-width: 60px;
}}
QToolButton#NavBtn:hover {{ background: {HOVER}; color: {TEXT}; }}
QToolButton#NavBtn:checked {{ background: {SELECTED}; color: {ACCENT}; }}

/* ---------- 配置台任务栏 / 信息条 ---------- */
#StudioTaskBar {{ background: {PANEL}; border-bottom: 1px solid {LINE}; }}
#StudioTaskBar QLabel {{ background: transparent; }}
#StudioTitle {{ font-size: 14px; font-weight: 600; color: {TEXT}; }}
#StudioSep {{ background: {LINE}; border: none; }}
#StudioContextBar {{ background: {PANEL2}; border-bottom: 1px solid {LINE}; }}
#StudioContextBar QLabel {{ background: transparent; }}
QPushButton#StudioSource::menu-indicator,
QPushButton#StudioMore::menu-indicator {{ image: none; width: 0px; }}
QPushButton[role="tryrun"] {{
    background: {PANEL}; border: 1px solid {ACCENT}; color: {ACCENT};
}}
QPushButton[role="tryrun"]:hover {{ background: {SELECTED}; }}
QPushButton[role="tryrun"]:disabled {{
    background: {DISABLED_BG}; color: {DISABLED_FG}; border-color: {LINE};
}}
QToolButton#StudioHelp {{
    background: transparent; border: 1px solid {LINE2}; border-radius: 9px;
    color: {DIM}; font-size: 11px; min-width: 18px; max-width: 18px;
    min-height: 18px; max-height: 18px;
}}
QToolButton#StudioHelp:hover {{ color: {ACCENT}; border-color: {ACCENT}; }}
QFrame#CanvasTools {{
    background: {PANEL}; border: 1px solid {LINE}; border-radius: 6px;
}}
QFrame#CanvasTools QToolButton {{
    background: transparent; border: none; border-radius: 4px;
    color: {TEXT}; padding: 2px 7px;
}}
QFrame#CanvasTools QToolButton:hover {{ background: {HOVER}; }}
QFrame#CanvasTools QToolButton:checked {{
    background: {SELECTED}; color: {ACCENT};
}}
QFrame#CanvasTools QToolButton::menu-indicator {{ image: none; width: 0px; }}
QFrame#CanvasTools QLabel {{ background: transparent; }}

/* ---------- 卡片 ---------- */
QFrame#Card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; }}
QFrame#Card QLabel {{ background: transparent; }}
QFrame#FilterBar {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; }}
QFrame#SummaryCard {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; }}
QFrame#SummaryCard QLabel {{ background: transparent; }}
QFrame#SummaryAccent {{ border: none; }}
QLabel#CardTitle {{ color: {TEXT}; font-size: 14px; font-weight: 600; padding: 7px 10px; }}
QLabel#CardHint {{ color: {DIM}; font-size: 11px; padding: 0 10px 6px 10px; }}
QFrame#CardHead {{ border-bottom: 1px solid {LINE}; }}
QFrame#HintBanner {{
    background: {PANEL2}; border: 1px solid {LINE};
    border-left: 3px solid {ACCENT}; border-radius: 6px;
}}
QFrame#HintBanner QLabel {{ background: transparent; }}
QFrame#HLine {{ background: {LINE}; max-height: 1px; border: none; }}
QFrame#MetricSep {{ background: {LINE}; border: none; }}

/* ---------- 字体层级：UI 文本 vs 机器数据 ---------- */
QLabel[role="display"] {{
    font-family: {MONO}; font-size: 32px; font-weight: 600; color: {TEXT};
}}
QLabel[role="h1"] {{ font-size: 22px; font-weight: 600; color: {TEXT}; }}
QLabel[role="h2"] {{ font-size: 20px; font-weight: 600; color: {TEXT}; }}
QLabel[role="h3"] {{ font-size: 14px; font-weight: 600; color: {TEXT}; }}
QLabel[role="body"] {{ font-size: 13px; color: {TEXT}; }}
QLabel[role="bodySm"] {{ font-size: 12px; color: {TEXT}; }}
QLabel[role="bodyStrong"] {{ font-size: 13px; font-weight: 600; color: {TEXT}; }}
QLabel[role="caption"] {{ font-size: 11px; color: {DIM}; }}
QLabel[role="kpi"] {{
    font-family: {MONO}; font-size: 20px; font-weight: 600; color: {TEXT};
}}
QLabel[role="kpiLarge"] {{
    font-family: {MONO}; font-size: 22px; font-weight: 600; color: {TEXT};
}}
QLabel[role="clock"] {{
    font-family: {MONO}; font-size: 18px; color: {TEXT};
}}
QLabel[role="mono"] {{ font-family: {MONO}; font-size: 12px; color: {TEXT}; }}
QLabel[role="monoSm"] {{ font-family: {MONO}; font-size: 11px; color: {TEXT}; }}
QLabel[role="metricLabel"] {{ font-size: 11px; color: {DIM}; }}
QLabel[role="metricValue"] {{
    font-family: {MONO}; font-size: 15px; font-weight: 600; color: {TEXT};
}}
QLabel[role="metricUnit"] {{ font-size: 11px; color: {DIM}; }}

/* 兼容旧角色名，逐步迁移到上面的语义角色 */
QLabel[role="pageTitle"] {{ font-size: 20px; font-weight: 600; color: {TEXT}; }}
QLabel[role="pageSub"] {{ font-size: 11px; color: {DIM}; }}
QLabel[role="kpiValue"] {{
    font-family: {MONO}; font-size: 20px; font-weight: 600; color: {TEXT};
}}
QLabel[role="kpiLabel"] {{ font-size: 11px; color: {DIM}; }}
QLabel[role="summaryId"] {{
    font-family: {MONO}; font-size: 11px; color: {DIM};
}}
QLabel[role="summaryKpi"] {{
    font-family: {MONO}; font-size: 22px; font-weight: 600; color: {TEXT};
}}
QLabel[role="metaLabel"] {{ font-size: 11px; color: {DIM}; }}
QLabel[role="metaValue"] {{ font-size: 12px; color: {TEXT}; }}
QLabel[role="emptyTitle"] {{ font-size: 14px; font-weight: 600; color: {TEXT}; }}
QLabel[role="dim"] {{ color: {DIM}; font-size: 11px; }}
QLabel[role="value"] {{
    font-family: {MONO}; color: {TEXT}; font-size: 12px;
}}

/* ---------- 按钮 ---------- */
QPushButton {{
    background: {PANEL}; border: 1px solid {LINE2}; border-radius: 6px;
    color: {TEXT}; padding: 5px 11px; min-height: 18px;
}}
QPushButton:hover {{ border-color: {ACCENT}; background: {HOVER}; }}
QPushButton:pressed {{ background: {SELECTED}; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:disabled {{
    background: {DISABLED_BG}; color: {DISABLED_FG}; border-color: {LINE};
}}
QPushButton[role="primary"] {{
    background: {ACCENT}; border-color: {ACCENT}; color: #FFFFFF;
}}
QPushButton[role="run"] {{
    background: {ACCENT}; border-color: {ACCENT}; color: #FFFFFF;
}}
QPushButton[role="danger"] {{
    background: #FEF2F2; border-color: #FCA5A5; color: #B91C1C;
}}
/* role 规则写在 :disabled 之后，必须单独给禁用态 */
QPushButton[role="primary"]:disabled,
QPushButton[role="run"]:disabled,
QPushButton[role="danger"]:disabled {{
    background: {DISABLED_BG}; color: {DISABLED_FG}; border-color: {LINE};
}}
QPushButton[role="tool"] {{ padding: 4px 9px; }}
QPushButton[alarm="true"] {{ border-color: {WARN}; color: {WARN}; }}
QPushButton#NavBtn {{ text-align: left; }}

/* ---------- 人工确认弹窗（单选卡片） ---------- */
QDialog#ManualConfirm {{ background: {PANEL}; }}
QDialog#ManualConfirm QLabel {{ background: transparent; }}
QDialog#ManualConfirm QWidget#DialogHeader,
QDialog#ManualConfirm QWidget#DialogFooter,
QDialog#ManualConfirm QWidget#FieldRow,
QDialog#ManualConfirm QWidget#OptionGrid,
QDialog#ManualConfirm QDialogButtonBox {{ background: transparent; }}

QDialog#ManualConfirm QLabel#DialogTitle {{
    color: {TEXT}; font-size: 22px; font-weight: 700;
}}
QDialog#ManualConfirm QLabel#DialogMeta {{ color: {DIM}; font-size: 12px; }}
QDialog#ManualConfirm QLabel#StatusPill {{
    color: {WARN}; background: #FFFBEB; border: 1px solid #FDE68A;
    border-radius: 10px; padding: 4px 10px;
    font-size: 11px; font-weight: 600;
}}
QDialog#ManualConfirm QLabel#FieldLabel {{
    color: {TEXT}; font-size: 13px; font-weight: 600;
}}
QDialog#ManualConfirm QLabel#FieldBadge {{
    border-radius: 9px; padding: 3px 8px;
    font-size: 10px; font-weight: 600;
}}
QDialog#ManualConfirm QLabel#FieldBadge[required="true"] {{
    color: {WARN}; background: #FFFBEB; border: 1px solid #FDE68A;
}}
QDialog#ManualConfirm QLabel#FieldBadge[required="false"] {{
    color: {DIM}; background: #F8FAFC; border: 1px solid #E2E8F0;
}}
QDialog#ManualConfirm QLabel#FootHint {{ color: #94A3B8; font-size: 11px; }}

QDialog#ManualConfirm QPushButton#OptionCard {{
    background: #FFFFFF; border: 2px solid #E7EDF5;
    border-radius: 12px; padding: 0; min-height: 48px; text-align: left;
}}
QDialog#ManualConfirm QPushButton#OptionCard:hover {{
    border-color: #94A3B8; background: #FCFDFE;
}}
QDialog#ManualConfirm QPushButton#OptionCard:focus {{
    border-color: #94A3B8;
}}
QDialog#ManualConfirm QPushButton#OptionCard:checked {{
    border-color: {ACCENT}; background: #EFF6FF;
}}
QDialog#ManualConfirm QPushButton#OptionCard:checked:hover {{
    background: #E8F1FF;
}}
QDialog#ManualConfirm QPushButton#OptionCard[other="true"] {{
    border-style: dashed;
}}
QDialog#ManualConfirm QPushButton#OptionCard[other="true"]:checked {{
    border-style: solid;
}}

QDialog#ManualConfirm QLabel#OptionText {{
    color: #334155; font-size: 13px;
}}
QDialog#ManualConfirm QLabel#OptionText[selected="true"] {{
    color: #1E40AF; font-weight: 600;
}}
QDialog#ManualConfirm QLabel#OptionRadio {{
    border: 2px solid #CBD5E1; border-radius: 9px; background: #FFFFFF;
}}
QDialog#ManualConfirm QLabel#OptionRadio[other="true"] {{
    border-style: dashed;
}}
QDialog#ManualConfirm QLabel#OptionRadio[selected="true"] {{
    border-color: {ACCENT}; border-style: solid; background: {ACCENT};
}}
QDialog#ManualConfirm QLabel#OptionDot {{
    background: transparent; border-radius: 3px;
}}
QDialog#ManualConfirm QLabel#OptionDot[selected="true"] {{
    background: #FFFFFF;
}}
QDialog#ManualConfirm QLabel#OptionCheck {{
    color: transparent; background: transparent;
    border-radius: 10px; font-size: 11px; font-weight: 800;
}}
QDialog#ManualConfirm QLabel#OptionCheck[selected="true"] {{
    color: #FFFFFF; background: {ACCENT};
}}
QDialog#ManualConfirm QPushButton#DialogOk,
QDialog#ManualConfirm QPushButton#DialogCancel {{
    border-radius: 10px; font-size: 13px; padding: 6px 16px;
}}
QDialog#ManualConfirm QLineEdit {{
    border: 2px solid {ACCENT}; border-radius: 10px; padding: 0 13px;
}}

/* ---------- 下拉框 ---------- */
QComboBox {{
    background: {PANEL}; border: 1px solid {LINE2}; border-radius: 6px;
    padding: 4px 8px; min-height: 18px;
}}
QComboBox:hover {{ border-color: {ACCENT}; }}
QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox:disabled {{ color: {DISABLED_FG}; background: {DISABLED_BG}; border-color: {LINE}; }}
QComboBox::drop-down {{
    border: none; border-left: 1px solid {LINE}; width: 26px;
}}
QComboBox::down-arrow {{
    image: url("{_CHEVRON_DOWN}"); width: 12px; height: 12px;
}}
QComboBox QAbstractItemView {{
    background: {PANEL}; border: 1px solid {LINE2};
    selection-background-color: {SELECTED}; color: {TEXT};
}}

/* ---------- 单行输入 ---------- */
QLineEdit {{
    background: {PANEL}; border: 1px solid {LINE2}; border-radius: 6px;
    padding: 4px 8px; color: {TEXT}; selection-background-color: #DBEAFE;
}}
QLineEdit:hover {{ border-color: {ACCENT}; }}
QLineEdit:focus {{ border-color: {ACCENT}; }}
QLineEdit:read-only {{ background: {PANEL2}; color: {DIM}; }}
QLineEdit:disabled {{ color: {DISABLED_FG}; background: {DISABLED_BG}; border-color: {LINE}; }}

/* ---------- 勾选 ---------- */
QCheckBox {{ color: {DIM}; spacing: 6px; }}
QCheckBox:hover {{ color: {TEXT}; }}
QCheckBox:disabled {{ color: {DISABLED_FG}; }}
QCheckBox::indicator {{
    width: 12px; height: 12px; border: 1px solid {LINE2};
    border-radius: 3px; background: {PANEL};
}}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}

/* ---------- 进度条 ---------- */
QProgressBar {{
    background: {TRACK}; border: none; border-radius: 2px;
    height: 6px; text-align: center; color: transparent;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 2px; }}

/* ---------- 列表 / 表格 / 文本域 ---------- */
QListWidget, QTreeWidget, QPlainTextEdit, QTextEdit {{
    background: {PANEL}; border: 1px solid {LINE}; border-radius: 6px;
}}
QPlainTextEdit:focus, QTextEdit:focus {{ border-color: {ACCENT}; }}
QListWidget::item, QTreeWidget::item {{ padding: 3px 6px; }}
QListWidget::item:selected, QTreeWidget::item:selected {{
    background: {SELECTED}; color: {TEXT};
}}
QTableWidget {{
    background: {PANEL}; border: 1px solid {LINE}; gridline-color: {LINE};
    alternate-background-color: {PANEL2};
}}
QTableWidget::item:selected {{ background: {SELECTED}; color: {TEXT}; }}
QHeaderView::section {{
    background: {PANEL2}; color: {DIM}; border: none;
    border-right: 1px solid {LINE}; border-bottom: 1px solid {LINE};
    padding: 4px 6px;
}}
QDoubleSpinBox, QSpinBox {{
    background: {PANEL}; border: 1px solid {LINE2}; border-radius: 6px;
    padding: 3px 6px; color: {TEXT};
}}
QDoubleSpinBox:focus, QSpinBox:focus {{ border-color: {ACCENT}; }}
QDoubleSpinBox:disabled, QSpinBox:disabled {{
    color: {DISABLED_FG}; background: {DISABLED_BG}; border-color: {LINE};
}}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {LINE2}; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {LINE2}; border-radius: 4px; min-width: 24px; }}

/* ---------- 分隔条 / 页签 / 菜单 ---------- */
QSplitter::handle {{ background: {LINE}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:hover {{ background: {ACCENT}; }}
QTabWidget::pane {{ border: 1px solid {LINE}; border-radius: 6px; background: {PANEL}; }}
QTabBar::tab {{
    background: transparent; color: {DIM}; padding: 6px 12px;
    border: 1px solid transparent; border-bottom: none;
}}
QTabBar::tab:selected {{ color: {TEXT}; background: {PANEL}; border-color: {LINE}; }}
QMenu {{
    background: {PANEL}; border: 1px solid {LINE2}; color: {TEXT};
}}
QMenu::item:selected {{ background: {SELECTED}; }}

/* ---------- 设置页：分区卡片与字段层级 ---------- */
QWidget#SettingsPage {{ background: {BG}; }}
QWidget#SettingsPage QLabel {{ background: transparent; }}
QWidget#SettingsPage QWidget#SettingsRow,
QWidget#SettingsPage QWidget#SettingsField {{ background: transparent; }}
QWidget#SettingsPage QLabel#SettingsPageTitle {{
    color: {TEXT}; font-size: 20px; font-weight: 600;
}}
QWidget#SettingsPage QLabel#SettingsTabDesc {{
    color: {DIM}; font-size: 11px; padding: 2px 2px 0 2px;
}}
QWidget#SettingsPage QTabWidget#SettingsTabs::pane {{
    border: none; background: transparent;
}}
QWidget#SettingsPage QTabBar::tab {{
    background: transparent; color: {DIM};
    padding: 9px 18px; margin-right: 6px;
    border: 1px solid transparent; border-radius: 8px;
    font-size: 13px;
}}
QWidget#SettingsPage QTabBar::tab:hover {{
    background: {HOVER}; color: {TEXT};
}}
QWidget#SettingsPage QTabBar::tab:selected {{
    background: {PANEL}; color: {ACCENT};
    border-color: {LINE}; font-weight: 600;
}}
QWidget#SettingsPage QWidget#SettingsPanel {{
    background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px;
}}
QWidget#SettingsPage QFrame#SettingsSection {{
    background: transparent; border: none;
    border-bottom: 1px solid {LINE};
}}
QWidget#SettingsPage QFrame#SettingsSection QLabel {{ background: transparent; }}
QWidget#SettingsPage QLabel#SettingsSectionTitle {{
    color: {TEXT}; font-size: 14px; font-weight: 600;
}}
QWidget#SettingsPage QListWidget#SettingsNav {{
    background: {PANEL2}; border: 1px solid {LINE}; border-radius: 10px;
    padding: 8px; outline: none;
}}
QWidget#SettingsPage QListWidget#SettingsNav::item {{
    color: {DIM}; padding: 9px 12px; border-radius: 6px;
    border-left: 3px solid transparent;
}}
QWidget#SettingsPage QListWidget#SettingsNav::item:hover {{
    background: {HOVER}; color: {TEXT};
}}
QWidget#SettingsPage QListWidget#SettingsNav::item:selected {{
    background: {SELECTED}; color: {ACCENT};
    border-left-color: {ACCENT}; font-weight: 600;
}}
QWidget#SettingsPage QWidget#SettingsFooter {{ background: transparent; }}
QWidget#SettingsPage QLabel#SettingsDirty {{ color: {WARN}; font-size: 11px; }}
QWidget#SettingsPage QToolButton#SettingsAdvanced {{
    background: transparent; border: none; color: {ACCENT};
    padding: 0; margin-top: 2px;
}}
QWidget#SettingsPage QToolButton#SettingsAdvanced:hover {{ color: {TEXT}; }}
QWidget#SettingsPage QLabel#SettingsCardHint {{
    color: {DIM}; font-size: 11px;
}}
QWidget#SettingsPage QLabel#SettingsFieldLabel {{
    color: #475569; font-size: 12px; font-weight: 600;
}}
QWidget#SettingsPage QLabel#SettingsFieldHint {{
    color: {DIM}; font-size: 11px;
}}
QWidget#SettingsPage QLineEdit,
QWidget#SettingsPage QComboBox {{
    min-height: 34px; border-radius: 8px; padding: 6px 10px;
}}
QWidget#SettingsPage QSpinBox,
QWidget#SettingsPage QDoubleSpinBox {{
    min-height: 30px; border-radius: 8px;
}}
QWidget#SettingsPage QSpinBox::up-button,
QWidget#SettingsPage QDoubleSpinBox::up-button {{
    subcontrol-origin: border; subcontrol-position: top right;
    width: 24px; background: {PANEL2};
    border-left: 1px solid {LINE}; border-bottom: 1px solid {LINE};
    border-top-right-radius: 8px;
}}
QWidget#SettingsPage QSpinBox::down-button,
QWidget#SettingsPage QDoubleSpinBox::down-button {{
    subcontrol-origin: border; subcontrol-position: bottom right;
    width: 24px; background: {PANEL2};
    border-left: 1px solid {LINE};
    border-bottom-right-radius: 8px;
}}
QWidget#SettingsPage QSpinBox::up-arrow,
QWidget#SettingsPage QDoubleSpinBox::up-arrow {{
    image: url("{_CHEVRON_UP}"); width: 10px; height: 10px;
}}
QWidget#SettingsPage QSpinBox::down-arrow,
QWidget#SettingsPage QDoubleSpinBox::down-arrow {{
    image: url("{_CHEVRON_DOWN}"); width: 10px; height: 10px;
}}
QWidget#SettingsPage QCheckBox {{
    background: transparent; color: #334155; font-size: 12px; spacing: 8px;
}}
QWidget#SettingsPage QCheckBox::indicator {{
    width: 16px; height: 16px; border-radius: 4px;
}}
QWidget#SettingsPage QCheckBox::indicator:checked {{
    background: {ACCENT}; border-color: {ACCENT};
    image: url("{_CHECK_WHITE}");
}}
"""


def _rgb(hex_color: str) -> tuple[int, int, int]:
    """``#RRGGBB`` -> (r, g, b)。QSS 的 8 位十六进制是 #AARRGGBB。"""
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def badge_qss(role: str) -> str:
    col = STATUS_COLORS.get(role, IDLE)
    r, g, b = _rgb(col)
    return (f"color:{col}; border:1px solid rgba({r},{g},{b},102);"
            f"background:rgba({r},{g},{b},26);"
            f"border-radius:4px; padding:1px 6px; font-family:{MONO}; font-size:11px;")


def ui_font(px: int | None = None, weight: int = 400) -> QFont:
    """画布/图表用 UI 字体；与 QSS 的 px 尺寸保持同一口径。"""
    font = QFont()
    font.setFamilies(["Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI"])
    font.setPixelSize(int(px or TYPE["body"]))
    font.setWeight(QFont.Weight(int(weight)))
    return font


def mono_font(px: int | None = None, weight: int = 400) -> QFont:
    """画布/图表用等宽字体；只用于 ASCII 数字/ID/代码。"""
    font = QFont()
    font.setFamilies(["Cascadia Mono", "Consolas", "Courier New"])
    font.setPixelSize(int(px or TYPE["mono"]))
    font.setWeight(QFont.Weight(int(weight)))
    return font
