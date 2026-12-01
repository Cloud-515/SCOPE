"""多视角 item 级证据融合。

为什么需要这一层
----------------
同一个工步由多个相机看时，有两种情况：

1. 每个视角都看全同一个部位，只是透视/遮挡导致 ROI 四边形不同。
   这时用工步级 ``primary/any/all/quorum`` 融合即可。
2. 每个视角只看得到部位的一部分（例如 CAM1 看左半、CAM2 看右半）。
   这时不能只融合“done”，必须按 ROI item 取并集，再按配方的
   ``complete`` 规则重新算进度/完成。

本模块只做纯计算，不依赖 OpenCV/Qt/标定类，便于单测：

* ``items_from_*``：把检测器 state 列表归一化成 ``ItemEvidence``；
* ``fuse_step``：按 ``StepDef.fusion`` 融合多个视角的工步证据；
* item key 约定为 ``ROI组名:item标识``，同名 key 视为同一个物理部位。

进度语义（写进文档，避免现场误解）：

* ``any``：有效视角的最大进度；
* ``all``：所有 assigned 视角的最小进度；缺视角时 done=False；
* ``quorum``：有效视角的平均进度；
* ``items_any``：并集 item 的完成比例/平均进度；
* ``items_all``：每个 item 在“包含它的所有视角”都 done 才算完成；
  有 assigned 视角失效时整体 done=False，避免静默放过。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


def _clamp(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, v))


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


@dataclass
class ItemEvidence:
    """一个 ROI item 在某个视角下的状态。"""
    key: str
    done: bool = False
    progress: float = 0.0
    state: str = ""
    detail: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class ViewStepEvidence:
    """某个视角对某个工步的证据。"""
    view_id: str
    progress: float = 0.0
    done: bool = False
    detail: str = ""
    items: dict = field(default_factory=dict)   # item_key -> ItemEvidence
    valid: bool = True
    t: float = 0.0


@dataclass
class FusedStepEvidence:
    """融合后的工步证据；交给全局 SequenceFsm。"""
    progress: float = 0.0
    done: bool = False
    detail: str = ""
    source: str = ""
    items: dict = field(default_factory=dict)
    done_views: list = field(default_factory=list)
    valid_views: list = field(default_factory=list)
    view_counts: dict = field(default_factory=dict)


# --------------------------------------------------------------------- item 归一化
def item_key(group: str, key: str) -> str:
    return f"{str(group or '').strip()}:{str(key or '').strip()}"


def _name_of(obj: Any, index: int = 0, prefix: str = "item") -> str:
    return str(_get(obj, "name", "") or _get(obj, "label", "")
               or f"{prefix}{index}")


def items_from_corner_states(states: Iterable[Any],
                             group: str = "corners") -> dict:
    out: dict = {}
    for i, s in enumerate(states or []):
        name = _name_of(s, i, "角")
        done = bool(_get(s, "done", False) or _get(s, "changed", False))
        out[item_key(group, name)] = ItemEvidence(
            key=item_key(group, name), done=done,
            progress=1.0 if done else 0.0,
            state=str(_get(s, "state", "") or ""),
            detail=name,
        )
    return out


def items_from_edge_states(states: Iterable[Any],
                           group: str = "long_edges") -> dict:
    out: dict = {}
    for i, s in enumerate(states or []):
        name = _name_of(s, i, "长边")
        done = bool(_get(s, "done", False))
        out[item_key(group, name)] = ItemEvidence(
            key=item_key(group, name), done=done,
            progress=_clamp(_get(s, "coverage", 1.0 if done else 0.0)),
            state="done" if done else "ing",
            detail=name,
        )
    return out


def items_from_sticker_states(states: Iterable[Any],
                              group: str = "long_sticker") -> dict:
    out: dict = {}
    for i, s in enumerate(states or []):
        name = _name_of(s, i, "长边")
        done = bool(_get(s, "done", False))
        occluded = bool(_get(s, "occluded", False))
        state = "遮挡" if occluded else ("已撕好" if done else "待撕")
        out[item_key(group, name)] = ItemEvidence(
            key=item_key(group, name), done=done,
            progress=1.0 if done else 0.0,
            state=state, detail=name,
            meta={"count": int(_get(s, "count", 0) or 0)},
        )
    return out


def items_from_checkpoint_states(states: Iterable[Any],
                                 group: str = "long_edges") -> dict:
    out: dict = {}
    for i, s in enumerate(states or []):
        name = _name_of(s, i, "长边")
        done = bool(_get(s, "done", False))
        out[item_key(group, name)] = ItemEvidence(
            key=item_key(group, name), done=done,
            progress=_clamp(_get(s, "progress", 1.0 if done else 0.0)),
            state="done" if done else "ing", detail=name,
            meta={"passed": int(_get(s, "passed", 0) or 0),
                  "gates": int(_get(s, "gates", 0) or 0),
                  "order_ok": bool(_get(s, "order_ok", True))},
        )
    return out


def items_from_ring_states(states: Iterable[Any],
                           group: str = "weld_rings") -> dict:
    out: dict = {}
    for i, s in enumerate(states or []):
        row = int(_get(s, "row", i) or 0)
        col = int(_get(s, "col", 0) or 0)
        label = f"R{row}C{col}"
        done = bool(_get(s, "marked", False) or _get(s, "done", False))
        out[item_key(group, label)] = ItemEvidence(
            key=item_key(group, label), done=done,
            progress=1.0 if done else 0.0,
            state=str(_get(s, "state", "") or ""),
            detail=label,
            meta={"line_ratio": float(_get(s, "line_ratio", 0.0) or 0.0),
                  "row": row, "col": col},
        )
    return out


def items_from_dust_items(items: Iterable[Any], group: str = "weld_rings",
                          zone: bool = False) -> dict:
    """吸尘 ring/zone 模式的公开 item 列表归一化。

    ``items`` 元素可以是 dict 或对象，至少包含 label/name、done/passed、
    progress/coverage 之一。zone 模式的标签统一加 ``Z`` 前缀，避免和焊环
    ``R#C#`` 命名空间混用。
    """
    out: dict = {}
    for i, s in enumerate(items or []):
        label = str(_get(s, "label", "") or _get(s, "name", "")
                    or f"item{i}")
        if zone and not label.startswith("Z"):
            label = f"Z{label}"
        done = bool(_get(s, "done", False) or _get(s, "passed", False))
        progress = _get(s, "progress", None)
        if progress is None:
            progress = _get(s, "coverage", 1.0 if done else 0.0)
        key = item_key(group, label)
        out[key] = ItemEvidence(
            key=key, done=done, progress=_clamp(progress),
            state=str(_get(s, "state", "") or ("done" if done else "ing")),
            detail=label,
            meta={"row": _get(s, "row", None), "col": _get(s, "col", None)},
        )
    return out


# --------------------------------------------------------------------- 融合
def _view_label(evs: list) -> str:
    return " / ".join(f"{e.view_id} {e.progress * 100:.0f}%"
                      + ("✓" if e.done else "") for e in evs)


def _fuse_item_states(evs: list, mode: str) -> tuple[dict, list[str], list[str]]:
    """返回 (fused_items, done_views, invalid_views)。

    ``items_any``：任一有效视角 done 即 done；
    ``items_all``：包含该 item 的所有视角都 done 才 done；有视角失效时
    该 item（以及整体）不判完成。
    """
    fused: dict = {}
    done_views: list[str] = []
    invalid_views = [e.view_id for e in evs if not e.valid]
    keys: list[str] = []
    seen: set[str] = set()
    for ev in evs:
        for key in (ev.items or {}):
            if key not in seen:
                seen.add(key)
                keys.append(key)
    for key in keys:
        states = [ev.items[key] for ev in evs if key in (ev.items or {})]
        valid_states = [ev.items[key] for ev in evs
                        if key in (ev.items or {}) and ev.valid]
        owners = [ev.view_id for ev in evs if key in (ev.items or {})]
        any_done = any(s.done for s in valid_states)
        if mode == "items_all":
            if len(valid_states) != len(states) or not valid_states:
                done = False
            else:
                done = all(s.done for s in valid_states)
        else:
            done = any_done
        if mode == "items_all":
            progress = min((s.progress for s in valid_states), default=0.0)
        else:
            progress = max((s.progress for s in valid_states), default=0.0)
        if done:
            progress = 1.0
        base = valid_states[0] if valid_states else states[0]
        fused[key] = ItemEvidence(
            key=key, done=done, progress=_clamp(progress),
            state=base.state if not done else "done",
            detail=base.detail,
            meta={"views": ",".join(owners)},
        )
        if done:
            done_views.extend(v for v in owners if v not in done_views)
    return fused, done_views, invalid_views


def _complete_rule(step: Any) -> tuple[str, float]:
    complete = _get(step, "complete", None)
    mode = str(_get(complete, "mode", "coverage") or "coverage")
    try:
        need = float(_get(complete, "need", 0.85) or 0.0)
    except (TypeError, ValueError):
        need = 0.0
    return mode, need


def _fuse_items(step: Any, evs: list, mode: str) -> FusedStepEvidence:
    fused_items, done_views, invalid_views = _fuse_item_states(evs, mode)
    total = len(fused_items)
    done_n = sum(1 for x in fused_items.values() if x.done)
    mode_c, need = _complete_rule(step)
    if total <= 0:
        return FusedStepEvidence(
            progress=0.0, done=False, source="",
            detail="并集没有可判定的 item",
            items={}, done_views=done_views, valid_views=[],
            view_counts={e.view_id: len(e.items or {}) for e in evs})
    if mode_c == "count_changed":
        progress = done_n / max(1, total)
        done = done_n >= max(1, int(round(need)))
    else:
        progress = sum(x.progress for x in fused_items.values()) / total
        done = progress >= need
    if mode == "items_all" and invalid_views:
        # 有 assigned 视角失效：并集 item 可能缺证据，不能静默判完成。
        done = False
    # detail：每路数量 + 并集数量 + 缺失 item（最多列 6 个）
    parts = []
    for ev in evs:
        n_done = sum(1 for x in (ev.items or {}).values() if x.done)
        mark = "" if ev.valid else "（失效）"
        parts.append(f"{ev.view_id}{mark} {n_done}/{len(ev.items or {})}")
    parts.append(f"并集 {done_n}/{total}")
    missing = [x.key for x in fused_items.values() if not x.done]
    if missing:
        shown = "、".join(missing[:6])
        if len(missing) > 6:
            shown += f" 等 {len(missing)} 项"
        parts.append(f"缺失：{shown}")
    if invalid_views:
        parts.append("视角失效：" + "、".join(invalid_views))
    return FusedStepEvidence(
        progress=_clamp(progress), done=bool(done),
        source=",".join(done_views),
        detail=" · ".join(parts),
        items=fused_items, done_views=done_views,
        valid_views=[e.view_id for e in evs if e.valid],
        view_counts={e.view_id: len(e.items or {}) for e in evs},
    )


def fuse_step(step: Any, view_evidence: Iterable[ViewStepEvidence],
              view_order: Iterable[str] | None = None) -> FusedStepEvidence:
    """按 ``step.fusion`` 融合多视角证据。

    ``view_order`` 是工步配置的 assigned 视角顺序；缺结果的视角按“失效”
    处理，让 ``all``/``items_all`` 不会静默跳过。
    """
    by_view = {str(e.view_id): e for e in (view_evidence or [])}
    order = [str(v) for v in (view_order or []) if str(v).strip()]
    if not order:
        order = list(by_view)
    evs: list[ViewStepEvidence] = []
    for vid in order:
        ev = by_view.get(vid)
        if ev is None:
            ev = ViewStepEvidence(view_id=vid, valid=False,
                                  detail="无信号")
        evs.append(ev)
    if not evs:
        return FusedStepEvidence(detail="没有可用的视角证据")
    fusion = str(_get(step, "fusion", "primary") or "primary")
    valid = [e for e in evs if e.valid]
    if fusion == "primary":
        ev = evs[0]
        if not ev.valid:
            return FusedStepEvidence(
                progress=0.0, done=False, source=ev.view_id,
                detail=f"主视角 {ev.view_id} 信号中断",
                valid_views=[], view_counts={e.view_id: len(e.items or {})
                                             for e in evs})
        return FusedStepEvidence(
            progress=_clamp(ev.progress), done=bool(ev.done),
            source=ev.view_id, detail=ev.detail or _view_label([ev]),
            items=dict(ev.items or {}), done_views=[ev.view_id] if ev.done else [],
            valid_views=[ev.view_id],
            view_counts={e.view_id: len(e.items or {}) for e in evs})
    if fusion == "any":
        if not valid:
            return FusedStepEvidence(
                progress=0.0, done=False, detail="所有视角信号中断",
                view_counts={e.view_id: len(e.items or {}) for e in evs})
        best = max(valid, key=lambda e: (bool(e.done), float(e.progress)))
        done_views = [e.view_id for e in valid if e.done]
        return FusedStepEvidence(
            progress=_clamp(best.progress), done=bool(done_views),
            source=best.view_id,
            detail=_view_label(valid),
            items=dict(best.items or {}), done_views=done_views,
            valid_views=[e.view_id for e in valid],
            view_counts={e.view_id: len(e.items or {}) for e in evs})
    if fusion == "all":
        missing = [e.view_id for e in evs if not e.valid]
        done = bool(valid) and not missing and all(e.done for e in valid)
        progress = min((e.progress for e in valid), default=0.0)
        detail = _view_label(valid)
        if missing:
            detail += " · 视角失效：" + "、".join(missing)
        return FusedStepEvidence(
            progress=_clamp(progress), done=done,
            source=",".join(e.view_id for e in valid if e.done),
            detail=detail,
            valid_views=[e.view_id for e in valid],
            view_counts={e.view_id: len(e.items or {}) for e in evs})
    if fusion == "quorum":
        try:
            quorum = max(1, int(_get(step, "quorum", 1) or 1))
        except (TypeError, ValueError):
            quorum = 1
        done_views = [e.view_id for e in valid if e.done]
        progress = (sum(e.progress for e in valid) / len(valid)) if valid else 0.0
        return FusedStepEvidence(
            progress=_clamp(progress), done=len(done_views) >= quorum,
            source=",".join(done_views), detail=_view_label(valid),
            valid_views=[e.view_id for e in valid],
            view_counts={e.view_id: len(e.items or {}) for e in evs})
    if fusion in ("items_any", "items_all"):
        return _fuse_items(step, evs, fusion)
    # 未知模式按主视角；校验里已经报错
    ev = evs[0]
    return FusedStepEvidence(
        progress=_clamp(ev.progress) if ev.valid else 0.0,
        done=bool(ev.done) if ev.valid else False,
        source=ev.view_id, detail=ev.detail or "",
        valid_views=[ev.view_id] if ev.valid else [],
        view_counts={e.view_id: len(e.items or {}) for e in evs})


def assigned_views(step: Any, primary_id: str = "") -> list:
    """工步实际 assigned 的视角 id；空 views = 主相机。"""
    views = [str(v).strip() for v in (_get(step, "views", None) or [])
             if str(v).strip()]
    if views:
        return views
    return [str(primary_id)] if str(primary_id).strip() else []
