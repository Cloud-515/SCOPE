"""界面主题：浅色工程台配色（E 方案）与全局样式表。

语义色仍与视频叠加层保持同一套含义；浅色底上改用更深的文字色，
保证 12px 小字在白底/浅灰底上的对比度。
"""
from __future__ import annotations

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
#Clock {{ font-family: {MONO}; font-size: 17px; color: {TEXT}; }}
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
QLabel#CardTitle {{ color: {TEXT}; font-size: 12px; font-weight: 600; padding: 7px 10px; }}
QLabel#CardHint {{ color: {DIM}; font-size: 11px; padding: 0 10px 6px 10px; }}
QFrame#CardHead {{ border-bottom: 1px solid {LINE}; }}
QFrame#HLine {{ background: {LINE}; max-height: 1px; border: none; }}

/* ---------- 数值 / 文本 ---------- */
QLabel[role="kpi"] {{ font-family: {MONO}; font-size: 18px; color: {TEXT}; }}
QLabel[role="kpiLabel"] {{ color: {DIM}; font-size: 11px; }}
QLabel[role="pageTitle"] {{ font-size: 18px; font-weight: 600; color: {TEXT}; }}
QLabel[role="pageSub"] {{ font-size: 10px; color: {DIM}; }}
QLabel[role="kpiValue"] {{
    font-family: {MONO}; font-size: 18px; font-weight: 600; color: {TEXT};
}}
QLabel[role="kpiLabel"] {{ font-size: 10px; color: {DIM}; }}
QLabel[role="summaryId"] {{ font-family: {MONO}; font-size: 11px; color: {DIM}; }}
QLabel[role="summaryKpi"] {{
    font-family: {MONO}; font-size: 22px; font-weight: 600; color: {TEXT};
}}
QLabel[role="metaLabel"] {{ font-size: 10px; color: {DIM}; }}
QLabel[role="metaValue"] {{ font-size: 11px; color: {TEXT}; }}
QLabel[role="emptyTitle"] {{ font-size: 15px; font-weight: 600; color: {TEXT}; }}
QLabel[role="dim"] {{ color: {DIM}; font-size: 11px; }}
QLabel[role="mono"] {{ font-family: {MONO}; color: {TEXT}; }}
QLabel[role="value"] {{ font-family: {MONO}; color: {TEXT}; font-size: 12px; }}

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

/* ---------- 下拉框 ---------- */
QComboBox {{
    background: {PANEL}; border: 1px solid {LINE2}; border-radius: 6px;
    padding: 4px 8px; min-height: 18px;
}}
QComboBox:hover {{ border-color: {ACCENT}; }}
QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox:disabled {{ color: {DISABLED_FG}; background: {DISABLED_BG}; border-color: {LINE}; }}
QComboBox::drop-down {{ border: none; width: 16px; }}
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
