"""结构化事件日志：内存环形缓冲 + 按天 JSONL。

界面上的「日志」页、诊断任务输出、配置热重载、报警都走这里，避免各处
自己 print / 只写状态栏。写入是低频的（状态变化而不是每一帧），文件句柄
按天复用，任何写盘异常都不能反过来影响检测或界面。
"""
from __future__ import annotations

import csv
import json
import os
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

from PySide6.QtCore import QObject, Signal

LEVELS = ("DEBUG", "INFO", "WARN", "ERROR")
SOURCES = ("APP", "ENGINE", "CONFIG", "RECORD", "JOB", "UI", "TRIGGER", "DIAG")

_FIELDS = ("ts", "level", "source", "kind", "text", "station", "recipe",
           "record_id", "detail")


def _now() -> datetime:
    return datetime.now().astimezone()


class EventBus(QObject):
    """线程安全由 Qt 信号保证：工作线程通过信号回到界面线程再写。"""

    added = Signal(dict)

    def __init__(self, root: str | Path | None = None, max_items: int = 5000,
                 parent=None) -> None:
        super().__init__(parent)
        if root is None:
            try:
                from scope.runtime import workspace_root
                root = workspace_root() / "logs"
            except Exception:
                root = Path("logs")
        self.root = Path(root)
        self.max_items = max(100, int(max_items))
        self._items: deque[dict] = deque(maxlen=self.max_items)
        self._day = ""
        self._handle = None
        self._pending = 0
        self.history_days = 7
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        # 日志页要能看上一次启动的记录，不能只显示本次进程的内存事件。
        self.load_history(self.history_days)

    # ------------------------------------------------------------ 写入
    def log(self, level: str, source: str, text: str, kind: str = "",
            alarm: bool | None = None, **fields) -> dict:
        """写一条事件。

        ``level`` 只描述日志严重度；``alarm`` 显式决定是否进入报警中心/横幅。
        不传 ``alarm`` 时保留旧行为（WARN/ERROR 视为报警），新代码应显式传：
        - ``_log(...)`` 默认 ``alarm=False``，只记日志；
        - ``_on_alarm(...)`` / ``EventBus.warn/error()`` 传 ``True``。
        """
        entry = {
            "ts": _now().isoformat(timespec="milliseconds"),
            "level": str(level or "INFO").upper(),
            "source": str(source or "APP").upper(),
            "kind": str(kind or ""),
            "text": str(text or ""),
        }
        if alarm is not None:
            entry["alarm"] = bool(alarm)
        for key in ("station", "recipe", "record_id", "detail"):
            value = fields.get(key)
            if value:
                entry[key] = str(value)
        extra = {k: v for k, v in fields.items()
                 if k not in entry and isinstance(v, (str, int, float, bool))}
        entry.update(extra)
        self._items.append(entry)
        self._write(entry)
        self.added.emit(entry)
        return entry

    def debug(self, text: str, source: str = "APP", kind: str = "", **fields) -> dict:
        return self.log("DEBUG", source, text, kind, alarm=False, **fields)

    def info(self, text: str, source: str = "APP", kind: str = "", **fields) -> dict:
        return self.log("INFO", source, text, kind, alarm=False, **fields)

    def warn(self, text: str, source: str = "APP", kind: str = "", **fields) -> dict:
        return self.log("WARN", source, text, kind, alarm=True, **fields)

    def error(self, text: str, source: str = "APP", kind: str = "", **fields) -> dict:
        return self.log("ERROR", source, text, kind, alarm=True, **fields)

    def _write(self, entry: dict) -> None:
        try:
            day = _now().strftime("%Y%m%d")
            if self._handle is None or day != self._day:
                self._close_handle()
                self._day = day
                self._handle = open(self.root / f"events-{day}.jsonl",
                                    "a", encoding="utf-8", newline="\n")
                self._pending = 0
            self._handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._pending += 1
            # 日志量不高（状态变化级），逐条 flush：崩溃时最多丢当前正在写的
            # 这一条，而不是整批 20 条。
            self._handle.flush()
            self._pending = 0
        except OSError:
            # 日志写不进去不能影响主流程；内存里的仍可查看
            self._close_handle()

    def _close_handle(self) -> None:
        if self._handle is not None:
            try:
                self._handle.flush()
                self._handle.close()
            except OSError:
                pass
        self._handle = None
        self._pending = 0

    def flush(self) -> None:
        if self._handle is not None:
            try:
                self._handle.flush()
            except OSError:
                pass

    # ------------------------------------------------------------ 历史回读
    def load_history(self, days: int = 7) -> int:
        """从按天 JSONL 回读最近 N 天事件，供日志页跨进程查看。

        读之前先 flush 并关掉当天的写句柄，避免 Windows 下同一文件同时读写
        的共享问题；下一次 ``log`` 会自动重新打开。
        """
        days = max(1, int(days))
        self.history_days = days
        self._close_handle()
        cutoff = (_now() - timedelta(days=days - 1)).date()
        entries: list[dict] = []
        try:
            paths = sorted(self.root.glob("events-*.jsonl"))
        except OSError:
            paths = []
        for path in paths:
            try:
                stamp = datetime.strptime(path.stem.split("-", 1)[1], "%Y%m%d").date()
            except (ValueError, IndexError):
                continue
            if stamp < cutoff:
                continue
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(entry, dict):
                            entries.append(entry)
            except OSError:
                continue
        entries.sort(key=lambda e: str(e.get("ts") or ""))
        self._items.clear()
        for entry in entries[-self.max_items:]:
            self._items.append(entry)
        return len(self._items)

    def reload_history(self, days: int = 7) -> int:
        """先 flush 当前会话，再按天数重建内存；日志页切换范围时用。"""
        self.flush()
        return self.load_history(days)

    # ------------------------------------------------------------ 查询
    def recent(self, level: str = "", source: str = "", query: str = "",
               limit: int = 500) -> list[dict]:
        level = (level or "").upper()
        source = (source or "").upper()
        needle = (query or "").lower()
        out = []
        for entry in reversed(self._items):
            if level and entry.get("level") != level:
                continue
            if source and entry.get("source") != source:
                continue
            if needle and needle not in json.dumps(entry, ensure_ascii=False).lower():
                continue
            out.append(entry)
            if len(out) >= max(1, int(limit)):
                break
        return out

    def all_items(self) -> list[dict]:
        return list(self._items)

    def counts(self) -> dict:
        out = {level: 0 for level in LEVELS}
        for entry in self._items:
            level = entry.get("level", "INFO")
            out[level] = out.get(level, 0) + 1
        return out

    # ------------------------------------------------------------ 导出/清理
    def export_csv(self, path: str | Path, entries: list[dict] | None = None) -> Path:
        rows = list(entries if entries is not None else self._items)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(_FIELDS)
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in keys})
        return path

    def clear(self, delete_file: bool = False) -> None:
        self._items.clear()
        if delete_file:
            self._close_handle()
            try:
                path = self.root / f"events-{_now():%Y%m%d}.jsonl"
                if path.exists():
                    path.unlink()
            except OSError:
                pass

    def cleanup(self, days: int) -> int:
        days = max(0, int(days))
        if days <= 0:
            return 0
        cutoff = _now() - timedelta(days=days)
        removed = 0
        for path in sorted(self.root.glob("events-*.jsonl")):
            try:
                stamp = datetime.strptime(path.stem.split("-", 1)[1], "%Y%m%d")
                stamp = stamp.replace(tzinfo=cutoff.tzinfo)
                if stamp < cutoff:
                    path.unlink()
                    removed += 1
            except (OSError, ValueError, IndexError):
                continue
        return removed

    def close(self) -> None:
        self.flush()
        self._close_handle()


def default_log_dir() -> Path:
    try:
        from scope.runtime import workspace_root
        return workspace_root() / "logs"
    except Exception:
        return Path(os.getcwd()) / "logs"
