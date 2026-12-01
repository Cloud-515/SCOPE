#!/usr/bin/env python
"""主题回归：徽标/禁用按钮/输入框/省略标签的离屏像素断言。

用法::

    python tools/smoke_theme.py

这些断言针对曾经出过的问题：
* badge 的 8 位十六进制颜色顺序写反，徽标底色全部错色；
* role 按钮的 :disabled 被后面的 role 规则覆盖，禁用后仍像可用；
* QLineEdit 没有边框，输入框在深色页面上“隐形”；
* 状态条长消息不省略，把右侧时钟挤出屏幕。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def main() -> int:
    from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QPushButton

    from app import theme
    from app.widgets.common import ElidedLabel

    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(theme.stylesheet())
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
        if not ok:
            failures.append(name)

    def badge_bg(role: str) -> tuple[int, int, int]:
        lab = QLabel("OK")
        lab.setStyleSheet(theme.badge_qss(role))
        lab.setFixedSize(120, 30)
        lab.show()
        app.processEvents()
        c = lab.grab().toImage().pixelColor(60, 4)
        return c.red(), c.green(), c.blue()

    ok_bg = badge_bg("ok")
    ng_bg = badge_bg("ng")
    ing_bg = badge_bg("ing")
    wait_bg = badge_bg("wait")
    check("badge ok 偏绿", ok_bg[1] > ok_bg[0] and ok_bg[1] > ok_bg[2], str(ok_bg))
    check("badge ng 偏红", ng_bg[0] > ng_bg[1] and ng_bg[0] > ng_bg[2], str(ng_bg))
    check("badge ing 偏黄", ing_bg[0] > ing_bg[2] and ing_bg[1] > ing_bg[2], str(ing_bg))
    check("badge wait 为灰", max(wait_bg) - min(wait_bg) <= 60, str(wait_bg))

    def button_center(role: str, enabled: bool) -> str:
        btn = QPushButton("x")
        btn.setProperty("role", role)
        btn.setEnabled(enabled)
        btn.setFixedSize(120, 32)
        btn.show()
        app.processEvents()
        return btn.grab().toImage().pixelColor(60, 16).name()

    for role in ("run", "primary", "danger"):
        enabled_bg = button_center(role, True)
        disabled_bg = button_center(role, False)
        check(f"{role} 禁用后外观变化", enabled_bg != disabled_bg,
              f"{enabled_bg} -> {disabled_bg}")
        rgb = tuple(int(disabled_bg[i:i + 2], 16) for i in (1, 3, 5))
        check(f"{role} 禁用后为中性灰", max(rgb) - min(rgb) <= 24,
              disabled_bg)

    edit = QLineEdit("abc")
    edit.setFixedSize(160, 32)
    edit.show()
    edit.clearFocus()
    app.processEvents()
    img = edit.grab().toImage()
    edge = img.pixelColor(0, 16).name()
    center = img.pixelColor(80, 16).name()
    check("QLineEdit 有可见边框", edge != center, f"edge={edge} center={center}")

    label = ElidedLabel("这是一条很长的状态消息，用来确认省略号和 tooltip 都生效")
    label.resize(120, 24)
    label.show()
    app.processEvents()
    check("长消息被省略", label.text() != label.full_text(),
          f"shown={label.text()!r}")
    check("tooltip 保留全文", label.toolTip() == label.full_text())
    label.resize(1000, 24)
    app.processEvents()
    check("宽度足够时恢复全文", label.text() == label.full_text())

    print("\n" + ("PASS 主题回归全部通过" if not failures
                  else f"FAIL {len(failures)} 项：" + "、".join(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
