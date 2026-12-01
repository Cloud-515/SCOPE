"""配置台图标的运行时定位（源码 / PyInstaller 单文件通用）。"""
from __future__ import annotations

import sys
from pathlib import Path


def icon_path(name: str = "scope.ico") -> str:
    base = Path(__file__).resolve().parent / "assets" / name
    if base.is_file():
        return str(base)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        p = Path(meipass) / "studio" / "assets" / name
        if p.is_file():
            return str(p)
    return ""
