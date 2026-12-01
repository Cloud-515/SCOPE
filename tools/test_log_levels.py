"""日志级别/报警标记的回归：WARN 日志不自动等于报警中心。"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication
from app.services.alarms import is_alarm
from app.services.events import EventBus, LEVELS, SOURCES


def main() -> int:
    app = QCoreApplication(sys.argv[:1])
    events = EventBus(Path(tempfile.mkdtemp()) / "logs")
    info = events.info("普通信息", kind="test")
    warn = events.warn("需要操作的报警", kind="test")
    err = events.error("失败报警", kind="test")
    log_only = events.log("WARN", "ENGINE", "只是日志", kind="test", alarm=False)
    alarm_on = events.log("INFO", "ENGINE", "提示但报警", kind="test", alarm=True)
    print("levels", LEVELS, "sources", SOURCES)
    print("flags", info.get("alarm"), warn.get("alarm"),
          err.get("alarm"), log_only.get("alarm"), alarm_on.get("alarm"))
    assert is_alarm(warn) and is_alarm(err) and is_alarm(alarm_on)
    assert not is_alarm(info) and not is_alarm(log_only)
    # 旧日志没有 alarm 字段：按级别回退
    assert is_alarm({"level": "WARN", "text": "old"})
    assert not is_alarm({"level": "INFO", "text": "old"})
    assert "TRIGGER" in SOURCES and "DIAG" in SOURCES
    print("log levels OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
