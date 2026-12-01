"""报警确认状态：把 WARN/ERROR 事件里“操作员已经处理过”的部分持久化。

只存事件指纹，不复制日志内容；日志按保留策略清理后，旧指纹留着也无害。
"""
from __future__ import annotations

import json
from pathlib import Path

ALARM_LEVELS = {"WARN", "ERROR"}
MAX_ACK_KEYS = 3000


class AlarmThrottle:
    """同类报警冷却与合并；只影响提示，不影响记录与判定。

    ``cooldown_s <= 0`` 时完全关闭（返回总是允许），用于封版默认/回退。
    持续报警在 ``repeat_notice_s`` 内只再提醒一次，避免一直响。
    """

    def __init__(self, cooldown_s: float = 0.0,
                 repeat_notice_s: float = 30.0,
                 critical_bypass: bool = True) -> None:
        self.cooldown_s = max(0.0, float(cooldown_s or 0.0))
        self.repeat_notice_s = max(0.0, float(repeat_notice_s or 0.0))
        self.critical_bypass = bool(critical_bypass)
        self._state: dict[str, dict] = {}

    def reset(self) -> None:
        self._state.clear()

    def allow(self, key: str, now: float,
              level: str = "warning") -> tuple[bool, int]:
        """返回 ``(是否提示, 已合并次数)``。"""
        key = str(key or "")
        if self.cooldown_s <= 0.0:
            return True, 0
        if self.critical_bypass and str(level).lower() == "critical":
            return True, 0
        state = self._state.get(key)
        if state is None or (now - float(state["last"])) > self.cooldown_s:
            self._state[key] = {"first": now, "last": now,
                                "count": 0, "noticed": now}
            return True, 0
        state["last"] = now
        state["count"] = int(state.get("count", 0)) + 1
        if (self.repeat_notice_s > 0.0
                and now - float(state.get("noticed", now))
                >= self.repeat_notice_s):
            state["noticed"] = now
            return True, int(state["count"])
        return False, int(state["count"])


def is_alarm(entry: dict) -> bool:
    """是否进入报警中心/横幅。

    新事件带显式 ``alarm`` 字段；旧日志没有该字段时按级别回退，
    保证升级前留下的 WARN/ERROR 仍能被看到。
    """
    if "alarm" in (entry or {}):
        return bool(entry.get("alarm"))
    return str(entry.get("level") or "").upper() in ALARM_LEVELS


def alarm_key(entry: dict) -> str:
    return "|".join(str(entry.get(k) or "") for k in
                    ("ts", "level", "kind", "text"))


def _path(root: str | Path) -> Path:
    return Path(root) / "alarm_ack.json"


def load_acked(root: str | Path) -> set[str]:
    path = _path(root)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    if isinstance(data, dict):
        data = data.get("keys") or []
    if not isinstance(data, list):
        return set()
    return {str(key) for key in data if key}


def save_acked(root: str | Path, keys: set[str]) -> None:
    path = _path(root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = sorted(str(key) for key in keys)[-MAX_ACK_KEYS:]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass
