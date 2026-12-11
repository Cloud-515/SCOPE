"""人工确认弹窗回归：全部点选也能提交，只有“其他…”才需要文字。

离屏运行：python tools/test_manual_confirm_dialog.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QMessageBox

from app.dialogs.manual_confirm import UNSPECIFIED, ManualConfirmDialog
from scope.config.roster import (OTHER_CODE, default_roster, roster_from_dict,
                                 validate_roster)
from scope.config.store import DEFAULT_APP


def check(cond, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print("ok -", msg)


def ok_button(dlg: ManualConfirmDialog):
    return dlg.btns.button(QDialogButtonBox.Ok)


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    warnings: list[str] = []
    QMessageBox.warning = staticmethod(          # type: ignore[assignment]
        lambda _p, _t, text, *a, **k: warnings.append(str(text)))

    # 1) 默认选中：操作员、班次来自设置；原因必须点一下
    dlg = ManualConfirmDialog(
        "四角螺丝垫片拆装", "张三", "白班",
        operators=["张三", "李四"], shifts=["白班", "夜班", "中班"],
        reasons=["原因A", "原因B"])
    check(dlg.values() == ("张三", "", "白班"),
          "default operator/shift selected, reason not preselected")
    check(dlg.row_operator.select("李四"), "operator chip selectable")
    check(dlg.values()[0] == "李四", "operator value follows chip")
    check(dlg.row_reason.select("原因A"), "reason chip selectable")
    check(dlg.values() == ("李四", "原因A", "白班"),
          "tap-only submission values")

    # 2) 其他…：展开输入框，切回选项后收起
    dlg.row_reason.other_button.click()
    check(dlg.row_reason.is_other(), "other chip checked")
    check(not dlg.row_reason.editor.isHidden(), "other editor shown")
    dlg.row_reason.editor.setText("自定义原因")
    check(dlg.values()[1] == "自定义原因", "other editor value used")
    dlg.row_reason.select("原因B")
    check(dlg.row_reason.editor.isHidden(), "other editor hidden again")
    check(dlg.values()[1] == "原因B", "chip value restored")

    # 3) 无操作员名单：给「未指定」，点选后仍要求原因
    warnings.clear()
    dlg2 = ManualConfirmDialog("测试工步")
    check(dlg2.row_operator.select(UNSPECIFIED), "unspecified fallback exists")
    ok_button(dlg2).click()
    check(warnings and "原因" in warnings[-1],
          "reason required before accept")
    check(dlg2.result() != QDialog.Accepted, "dialog not accepted yet")
    check(dlg2.row_reason.select("人工复核已确认"), "default reason exists")
    ok_button(dlg2).click()
    check(dlg2.result() == QDialog.Accepted, "tap-only accept works")
    check(dlg2.values() == (UNSPECIFIED, "人工复核已确认", ""),
          "unspecified operator accepted, shift optional")

    # 4) 选了「其他…」但没填：提示并聚焦，填完可提交
    dlg3 = ManualConfirmDialog("测试工步", "张三", "白班")
    dlg3.row_reason.select("人工复核已确认")
    dlg3.row_operator.other_button.click()
    warnings.clear()
    ok_button(dlg3).click()
    check(warnings and "其他" in warnings[-1] and "操作员" in warnings[-1],
          "empty other operator blocked")
    check(dlg3.result() != QDialog.Accepted, "not accepted with empty other")
    dlg3.row_operator.editor.setText("王五")
    ok_button(dlg3).click()
    check(dlg3.result() == QDialog.Accepted, "typed other operator accepted")
    check(dlg3.values()[0] == "王五", "typed other operator value used")

    # 5) 班次可留空；配置外的当前班次自动成为选项
    dlg4 = ManualConfirmDialog("测试工步", "张三", "")
    check(dlg4.values()[2] == "", "shift may stay empty")
    check(dlg4.row_shift.select("夜班"), "default shift option exists")
    dlg5 = ManualConfirmDialog("测试工步", "张三", "中班",
                               shifts=["白班", "夜班"])
    check(dlg5.values()[2] == "中班", "configured shift appended and selected")
    dlg5b = ManualConfirmDialog("测试工步", "", "",
                                operators="张三、李四", reasons="原因A,原因B")
    check(dlg5b.row_operator.select("李四"), "string option list tolerated")
    check(dlg5b.row_reason.select("原因B"), "string reason list tolerated")

    # 6) 主数据 ID/代码随选择返回
    dlg6 = ManualConfirmDialog(
        "测试工步", "E001", "day",
        operators=[{"id": "E001", "name": "张三"},
                   {"id": "E002", "name": "李四"}],
        shifts=[{"id": "day", "name": "白班"}],
        reasons=[{"code": "R01", "label": "原因A"}])
    check(dlg6.values()[0] == "张三", "operator selected by id")
    check(dlg6.selection()["operator_id"] == "E001",
          "operator id returned")
    check(dlg6.row_reason.select("原因A"), "reason by label")
    check(dlg6.selection()["reason_code"] == "R01",
          "reason code returned")
    dlg6.row_reason.other_button.click()
    dlg6.row_reason.editor.setText("自定义原因")
    sel = dlg6.selection()
    check(sel["reason"] == "自定义原因" and sel["reason_code"] == OTHER_CODE,
          "other reason gets OTHER code")

    # 7) roster 默认值 / 迁移 / 校验
    roster = default_roster()
    check([e.name for e in roster.shifts] == ["白班", "夜班"],
          "default shifts present")
    check(all(e.code for e in roster.manual_reasons),
          "default reasons have codes")
    legacy = roster_from_dict({
        "operators": ["张三", "李四"],
        "shifts": ["白班", "夜班"],
        "manual_reasons": ["原因A", "原因B"],
    })
    check([(e.id, e.name) for e in legacy.operators]
          == [("张三", "张三"), ("李四", "李四")],
          "legacy operator list migrated")
    check([(e.code, e.label) for e in legacy.manual_reasons]
          == [("原因A", "原因A"), ("原因B", "原因B")],
          "legacy reason list migrated")
    check(not validate_roster(roster), "default roster valid")
    rec = DEFAULT_APP["records"]
    check("operators" not in rec and "shifts" not in rec,
          "app.json no longer duplicates roster lists")

    print("manual_confirm_dialog OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
