"""人员 / 班次 / 人工确认原因主数据（config/roster.json）。

记录里同时保存显示名和稳定 ID/代码：改名不影响历史统计，MES/导出可按
ID/代码聚合；「其他…」不放进主数据，由弹窗固定追加。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

ROSTER_SCHEMA = 1
OTHER_CODE = "OTHER"
_MAX_TEXT = 64


@dataclass
class OperatorEntry:
    id: str = ""
    name: str = ""
    active: bool = True


@dataclass
class ShiftEntry:
    id: str = ""
    name: str = ""
    active: bool = True


@dataclass
class ReasonEntry:
    code: str = ""
    label: str = ""
    active: bool = True


@dataclass
class Roster:
    schema: int = ROSTER_SCHEMA
    operators: list[OperatorEntry] = field(default_factory=list)
    shifts: list[ShiftEntry] = field(default_factory=list)
    manual_reasons: list[ReasonEntry] = field(default_factory=list)

    def active_operators(self) -> list[OperatorEntry]:
        return [e for e in self.operators if e.active and e.name]

    def active_shifts(self) -> list[ShiftEntry]:
        return [e for e in self.shifts if e.active and e.name]

    def active_reasons(self) -> list[ReasonEntry]:
        return [e for e in self.manual_reasons if e.active and e.label]

    def operator(self, ref: str) -> OperatorEntry | None:
        """按工号或姓名匹配；用于设置页默认身份回填。"""
        text = str(ref or "").strip()
        if not text:
            return None
        for entry in self.operators:
            if text in (entry.id, entry.name):
                return entry
        return None

    def shift(self, ref: str) -> ShiftEntry | None:
        text = str(ref or "").strip()
        if not text:
            return None
        for entry in self.shifts:
            if text in (entry.id, entry.name):
                return entry
        return None

    def reason(self, ref: str) -> ReasonEntry | None:
        text = str(ref or "").strip()
        if not text:
            return None
        for entry in self.manual_reasons:
            if text in (entry.code, entry.label):
                return entry
        return None


def default_roster() -> Roster:
    return Roster(
        operators=[],
        shifts=[ShiftEntry("day", "白班"), ShiftEntry("night", "夜班")],
        manual_reasons=[
            ReasonEntry("recheck", "人工复核已确认"),
            ReasonEntry("occluded", "相机遮挡/画面不清"),
            ReasonEntry("lighting", "反光/光线异常"),
            ReasonEntry("missed", "检测未识别/漏检"),
        ],
    )


def _text(value, limit: int = _MAX_TEXT) -> str:
    return str(value or "").strip()[:limit]


def _active(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(value) if value is not None else True


def _dicts(items) -> list[dict]:
    if isinstance(items, str):
        items = re.split(r"[,，、;；\n\r]+", items)
    return [item for item in (items or []) if item]


def _norm_operators(items) -> list[OperatorEntry]:
    out: list[OperatorEntry] = []
    seen: set[str] = set()
    for raw in _dicts(items):
        if isinstance(raw, str):
            raw = {"name": raw}
        if not isinstance(raw, dict):
            continue
        name = _text(raw.get("name") or raw.get("label"))
        op_id = _text(raw.get("id") or raw.get("code") or name)
        if not name:
            continue
        key = op_id or name
        if key in seen:
            continue
        seen.add(key)
        out.append(OperatorEntry(op_id, name, _active(raw.get("active", True))))
    return out


def _norm_shifts(items) -> list[ShiftEntry]:
    out: list[ShiftEntry] = []
    seen: set[str] = set()
    for raw in _dicts(items):
        if isinstance(raw, str):
            raw = {"name": raw}
        if not isinstance(raw, dict):
            continue
        name = _text(raw.get("name") or raw.get("label"))
        shift_id = _text(raw.get("id") or raw.get("code") or name)
        if not name:
            continue
        key = shift_id or name
        if key in seen:
            continue
        seen.add(key)
        out.append(ShiftEntry(shift_id, name, _active(raw.get("active", True))))
    return out


def _norm_reasons(items) -> list[ReasonEntry]:
    out: list[ReasonEntry] = []
    seen: set[str] = set()
    for raw in _dicts(items):
        if isinstance(raw, str):
            raw = {"label": raw}
        if not isinstance(raw, dict):
            continue
        label = _text(raw.get("label") or raw.get("name"))
        code = _text(raw.get("code") or raw.get("id") or label)
        if not label:
            continue
        key = code or label
        if key in seen:
            continue
        seen.add(key)
        out.append(ReasonEntry(code, label, _active(raw.get("active", True))))
    return out


def roster_from_dict(data) -> Roster:
    """兼容字符串名单、{id,name}、{code,label} 三种写法。"""
    if isinstance(data, Roster):
        return data
    raw = data if isinstance(data, dict) else {}
    roster = Roster(
        schema=int(raw.get("schema", ROSTER_SCHEMA) or ROSTER_SCHEMA),
        operators=_norm_operators(raw.get("operators")),
        shifts=_norm_shifts(raw.get("shifts")),
        manual_reasons=_norm_reasons(
            raw.get("manual_reasons") or raw.get("reasons")),
    )
    if not roster.active_shifts():
        roster.shifts = default_roster().shifts
    if not roster.active_reasons():
        roster.manual_reasons = default_roster().manual_reasons
    return roster


def roster_to_dict(roster: Roster) -> dict:
    return {
        "schema": ROSTER_SCHEMA,
        "operators": [asdict(e) for e in roster.operators],
        "shifts": [asdict(e) for e in roster.shifts],
        "manual_reasons": [asdict(e) for e in roster.manual_reasons],
    }


def validate_roster(roster: Roster) -> list[str]:
    """保存前校验；返回人类可读错误列表。"""
    errors: list[str] = []
    for title, entries, label in (
            ("操作员", roster.operators, "姓名"),
            ("班次", roster.shifts, "名称"),
            ("原因", roster.manual_reasons, "名称")):
        ids: dict[str, int] = {}
        names: dict[str, int] = {}
        for index, entry in enumerate(entries, start=1):
            name = str(getattr(entry, "name", "") or
                       getattr(entry, "label", "") or "").strip()
            entry_id = str(getattr(entry, "id", "") or
                           getattr(entry, "code", "") or "").strip()
            if not name:
                errors.append(f"{title}第 {index} 行：{label}不能为空")
                continue
            if len(name) > _MAX_TEXT:
                errors.append(f"{title}第 {index} 行：{label}超过 {_MAX_TEXT} 字")
            if len(entry_id) > _MAX_TEXT:
                errors.append(f"{title}第 {index} 行：ID/代码超过 {_MAX_TEXT} 字")
            if name == "其他…" or entry_id.upper() == OTHER_CODE:
                errors.append(f"{title}第 {index} 行：「其他…」/OTHER 是保留项")
                continue
            key = entry_id or name
            if key in ids:
                errors.append(f"{title}第 {index} 行：ID/代码「{key}」重复")
            ids[key] = index
            if name in names:
                errors.append(f"{title}第 {index} 行：{label}「{name}」重复")
            names[name] = index
    if not roster.active_shifts():
        errors.append("班次至少保留一条启用项")
    if not roster.active_reasons():
        errors.append("原因至少保留一条启用项")
    return errors
