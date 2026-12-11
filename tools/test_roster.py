"""主数据 roster.json：默认值、旧 app.json 迁移、保存/校验。

离屏运行：python tools/test_roster.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))

from scope.config.store import ConfigStore, DEFAULT_APP
from scope.config.roster import (OperatorEntry, ReasonEntry, Roster,
                                 ShiftEntry, default_roster, validate_roster)


def check(cond, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print("ok -", msg)


def main() -> int:
    check("operators" not in DEFAULT_APP["records"],
          "app.json no longer duplicates operator list")
    check("shifts" not in DEFAULT_APP["records"],
          "app.json no longer duplicates shift list")

    with tempfile.TemporaryDirectory(prefix="scope_roster_") as tmp:
        root = Path(tmp)
        (root / "app.json").write_text(json.dumps({
            "records": {
                "operator": "张三", "shift": "白班",
                "operators": ["张三", "李四"],
                "shifts": ["白班", "夜班"],
                "manual_reasons": ["原因A", "原因B"],
            }
        }, ensure_ascii=False), encoding="utf-8")
        store = ConfigStore(root)
        roster = store.load_roster()
        check([(e.id, e.name) for e in roster.operators]
              == [("张三", "张三"), ("李四", "李四")],
              "legacy operator list migrated")
        check([e.name for e in roster.shifts] == ["白班", "夜班"],
              "legacy shift list migrated")
        check([e.label for e in roster.manual_reasons] == ["原因A", "原因B"],
              "legacy reason list migrated")
        check(not (root / "roster.json").exists(),
              "load_roster does not write without ensure_defaults")

        store.save_roster(roster)
        check((root / "roster.json").exists(), "save_roster writes file")
        check(str(root / "roster.json") in store.snapshot_mtimes(),
              "roster is watched by hot reload")

        roster.operators.append(OperatorEntry("E001", "王五"))
        roster.shifts.append(ShiftEntry("mid", "中班"))
        roster.manual_reasons.append(ReasonEntry("other-reason", "其他原因"))
        store.save_roster(roster)
        again = store.load_roster()
        check([(e.id, e.name) for e in again.operators][-1] == ("E001", "王五"),
              "explicit operator id round-trips")
        check([e.name for e in again.shifts][-1] == "中班",
              "explicit shift id round-trips")
        check([e.code for e in again.manual_reasons][-1] == "other-reason",
              "explicit reason code round-trips")

        bad = Roster(operators=[OperatorEntry("E1", "张三"),
                                OperatorEntry("E1", "李四")])
        check(any("重复" in e for e in validate_roster(bad)),
              "duplicate operator id rejected")
        try:
            store.save_roster(bad)
        except ValueError:
            check(True, "save_roster refuses invalid roster")
        else:
            raise AssertionError("save_roster accepted invalid roster")

        blank = default_roster()
        blank.shifts = []
        check(any("班次" in e for e in validate_roster(blank)),
              "empty active shifts rejected")

    print("test_roster OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
