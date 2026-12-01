"""报警确认状态：把 WARN/ERROR 事件里“操作员已经处理过”的部分持久化。

只存事件指纹，不复制日志内容；日志按保留策略清理后，旧指纹留着也无害。
"""
from __future__ import annotations

import json
from pathlib import Path

ALARM_LEVELS = {"WARN", "ERROR"}
MAX_ACK_KEYS = 3000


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
