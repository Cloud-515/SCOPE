"""顺序执行器：把配方的工步数组变成可推进的运行时状态。

与旧 ``ProcessFsm`` 的区别
--------------------------
* 旧 FSM 的状态键是固定的四个工序枚举，顺序写死；
  这里的状态键是工步 id，顺序完全由 ``StepPlan`` 数组决定。
* 每个工步有自己的解锁门（gate）和容差（tolerance）：
  超时未完成时可以放行后续工步，并在 ``keep_until`` 指定的范围内继续补做；
  补做窗口结束仍未完成则记 NG，但整轮检测继续。
* 所有判定按“工步 id”索引，不再按检测器类型索引，因此同类型工步不会串状态。

一帧的调用顺序
--------------
1. ``active_detectors()``：告诉流水线这一帧要“真正计数”的检测器；
   未解锁的检测器仍可更新基线（影子评估），但不会累计完成证据。
2. 流水线更新检测器，得到每个工步的 ``progress/done/detail``。
3. ``update(t, signals)``：推进解锁、完成、容差与当前工步。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config.schema import StepPlan


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass
class StepRuntime:
    """单个工步的运行时状态。"""
    id: str
    seq: int
    name: str
    detector: str
    enabled: bool
    required: bool
    timeout_s: float
    gate: Any
    complete: Any
    tolerance: Any
    status: str = "wait"          # wait | ing | ok | ng | skip
    progress: float = 0.0
    detail: str = ""
    done: bool = False
    done_at: float = 0.0
    started_at: float = -1.0       # 本步第一次被解锁的时刻
    gate_pending_at: float = -1.0  # 第一次开始等待解锁的时刻（兜底计时用）
    released_at: float = -1.0      # 容差放行的时刻
    forced: bool = False           # 已按容差放行后续（本步仍可补做）
    late: bool = False             # 处于补做窗口
    tolerated: bool = False        # 补做窗口结束仍未完成，记 NG
    gate_forced: bool = False      # 由 gate.fallback_s 兜底解锁
    blocked: bool = False          # 容差设置为 block，超时后继续等
    manual: bool = False           # 手动放行/人工确认完成
    manual_by: str = ""
    manual_by_id: str = ""
    manual_reason: str = ""
    manual_reason_code: str = ""
    manual_shift: str = ""
    manual_shift_id: str = ""
    manual_at: float = 0.0


@dataclass
class SequenceState:
    """一帧的顺序状态；HUD/界面只读这个对象。"""
    time: float = 0.0
    order: list = field(default_factory=list)
    steps: dict = field(default_factory=dict)      # step_id -> StepRuntime
    current: str = ""
    current_name: str = ""
    finished: bool = False
    cycle_time: float = 0.0
    forced_count: int = 0
    ng_count: int = 0
    rows: list = field(default_factory=list)       # HUD 用的扁平行


class SequenceFsm:
    """按 StepPlan 顺序推进工步状态。"""

    def __init__(self, plan: list[StepPlan]) -> None:
        self.plan = list(plan or [])
        self.index = {p.id: i for i, p in enumerate(self.plan)}
        self.order = [p.id for p in self.plan]
        self.steps: dict[str, StepRuntime] = {}
        for p in self.plan:
            self.steps[p.id] = StepRuntime(
                id=p.id, seq=p.seq, name=p.display_name(), detector=p.detector,
                enabled=bool(p.enabled), required=bool(p.required),
                timeout_s=float(p.timeout_s), gate=p.gate, complete=p.complete,
                tolerance=p.tolerance, status="wait" if p.enabled else "skip",
            )
        self.t0: float | None = None
        self.t_end: float | None = None
        self._last_state = SequenceState()

    # ------------------------------------------------------------ 外部操作
    def release(self, step_id: str) -> None:
        """手动放行某一步（调试/现场应急用）。"""
        st = self.steps.get(step_id)
        if st is not None:
            st.manual = True

    def confirm(self, step_id: str, reason: str, operator: str,
                at: float, shift: str = "", *, operator_id: str = "",
                shift_id: str = "", reason_code: str = "") -> bool:
        """人工确认某工步已完成；记录确认人/班次/原因/时间供追溯。"""
        st = self.steps.get(step_id)
        if (st is None or not st.enabled or st.done or st.tolerated):
            return False
        st.manual = True
        st.manual_by = str(operator or "")
        st.manual_by_id = str(operator_id or "")
        st.manual_reason = str(reason or "")
        st.manual_reason_code = str(reason_code or "")
        st.manual_shift = str(shift or "")
        st.manual_shift_id = str(shift_id or "")
        st.manual_at = float(at)
        st.done = True
        st.done_at = float(at)
        st.status = "ok"
        st.progress = 1.0
        st.late = False
        if st.started_at < 0:
            st.started_at = float(at)
        detail = "人工确认完成"
        if st.manual_by:
            detail += f" · {st.manual_by}"
        if st.manual_shift:
            detail += f" · {st.manual_shift}"
        if st.manual_reason:
            detail += f" · {st.manual_reason}"
        st.detail = detail
        return True

    def reset(self) -> None:
        for st in self.steps.values():
            st.status = "wait" if st.enabled else "skip"
            st.progress = 0.0
            st.detail = ""
            st.done = False
            st.done_at = 0.0
            st.started_at = -1.0
            st.gate_pending_at = -1.0
            st.released_at = -1.0
            st.forced = False
            st.late = False
            st.tolerated = False
            st.gate_forced = False
            st.blocked = False
            st.manual = False
            st.manual_by = ""
            st.manual_by_id = ""
            st.manual_reason = ""
            st.manual_reason_code = ""
            st.manual_shift = ""
            st.manual_shift_id = ""
            st.manual_at = 0.0
        self.t0 = None
        self.t_end = None

    # ------------------------------------------------------------ 查询
    def _prev_ids(self, step_id: str) -> list[str]:
        i = self.index.get(step_id, 0)
        return [sid for sid in self.order[:i] if self.steps[sid].enabled]

    def _satisfied(self, st: StepRuntime) -> bool:
        return bool(st.done or st.tolerated or
                    (st.forced and str(st.tolerance.on_expire) == "continue"))

    def _gate_open(self, step_id: str, now: float) -> bool:
        st = self.steps.get(step_id)
        if st is None or not st.enabled or st.done or st.tolerated:
            return False
        plan = self.plan[self.index[step_id]]
        mode = str(plan.gate.mode or "after_step")
        if mode == "manual":
            return bool(st.manual)
        if mode == "at_start":
            return True
        prev_ids = self._prev_ids(step_id)
        after = str(plan.gate.after or "")
        if not after and prev_ids:
            after = prev_ids[-1]
        if mode == "after_step":
            if not after:
                return True
            other = self.steps.get(after)
            # 依赖的工步被停用时视为已满足，否则后续会永远卡住
            if other is None or not other.enabled:
                return True
            return self._satisfied(other)
        if mode == "after_progress":
            if not after:
                return True
            other = self.steps.get(after)
            if other is None or not other.enabled:
                return True
            if self._satisfied(other):
                return True
            if other.progress >= float(plan.gate.need):
                return True
            # 容差放行也算“进度让步”
            return bool(other.forced and str(other.tolerance.on_expire) == "continue")
        if mode == "after_any_prev":
            return (not prev_ids) or any(
                self._satisfied(self.steps[sid]) for sid in prev_ids)
        if mode == "after_all_prev":
            required = [sid for sid in prev_ids if self.steps[sid].required]
            if not required:
                return True
            return all(self._satisfied(self.steps[sid]) for sid in required)
        # 未知模式：按前一步处理，校验里已经报错
        if prev_ids:
            return self._satisfied(self.steps[prev_ids[-1]])
        return True

    def active_detectors(self) -> set[str]:
        """本帧需要累计完成证据的检测器；未列出的检测器只做影子评估。"""
        out: set[str] = set()
        for sid in self.active_steps():
            st = self.steps[sid]
            out.add(st.detector)
        return out

    def active_steps(self) -> set[str]:
        """本帧需要累计完成证据的工步 id（多视角按视角分配检测器用）。"""
        now = 0.0
        out: set[str] = set()
        for sid in self.order:
            st = self.steps[sid]
            if not st.enabled or st.done or st.tolerated:
                continue
            if st.status == "ing" or self._gate_open(sid, now):
                out.add(sid)
        return out

    # ------------------------------------------------------------ 主更新
    def update(self, t: float, signals: dict[str, dict] | None = None) -> SequenceState:
        signals = signals or {}
        for sid in self.order:
            st = self.steps[sid]
            plan = self.plan[self.index[sid]]
            if not st.enabled:
                st.status = "skip"
                continue
            if st.done:
                st.status = "ok"
                continue
            if st.tolerated:
                st.status = "ng"
                continue

            gate = self._gate_open(sid, t)
            if gate:
                st.gate_pending_at = -1.0
                if st.started_at < 0:
                    st.started_at = t
                    st.released_at = t
                st.status = "ing"
            else:
                if st.gate_pending_at < 0:
                    st.gate_pending_at = t
                fallback = float(plan.gate.fallback_s or 0.0)
                if (fallback > 0 and str(plan.gate.on_fallback) == "unlock"
                        and t - st.gate_pending_at >= fallback):
                    st.gate_forced = True
                    gate = True
                    if st.started_at < 0:
                        st.started_at = t
                        st.released_at = t
                    st.status = "ing"
                else:
                    st.status = "wait"
                    if fallback > 0 and str(plan.gate.on_fallback) == "unlock":
                        left = max(0.0, fallback - (t - st.gate_pending_at))
                        st.detail = f"等待前序解锁 · 兜底 {left:.0f}s"
                    else:
                        st.detail = "等待前序解锁"
                    continue

            sig = signals.get(sid)
            if sig:
                st.progress = _clamp(sig.get("progress", st.progress))
                detail = str(sig.get("detail") or "")
                if detail:
                    st.detail = detail
                if bool(sig.get("done")) and not st.done:
                    st.done = True
                    st.done_at = t
                    st.status = "ok"
                    if st.forced:
                        st.detail = (st.detail + " · 补做后完成").strip()
                    st.late = False
                    continue
            if st.status != "ok":
                st.status = "ing"

        self._apply_tolerance(t)

        if self.t0 is None and any(st.started_at >= 0 for st in self.steps.values()):
            self.t0 = min((st.started_at for st in self.steps.values()
                           if st.started_at >= 0), default=t)
        state = self._build_state(t)
        if state.finished and self.t_end is None:
            self.t_end = t
            state.cycle_time = float(t - (self.t0 if self.t0 is not None else t))
        self._last_state = state
        return state

    def _build_state(self, t: float) -> SequenceState:
        """按当前工步状态组装一帧快照；不推进门控/超时/计时。

        ``update()`` 与 ``peek()`` 共用。``peek`` 用于“产品还没到位、本帧
        不计证据”的场景：界面仍要显示正确的 ``state.time``，但不能让
        started_at/t0/t_end 提前推进。
        """
        current = ""
        for sid in self.order:
            st = self.steps[sid]
            if st.enabled and not st.done and not st.tolerated:
                current = sid
                break
        if not current:
            enabled = [sid for sid in self.order if self.steps[sid].enabled]
            current = enabled[-1] if enabled else ""

        required = [self.steps[sid] for sid in self.order
                    if self.steps[sid].enabled and self.steps[sid].required]
        finished = bool(required) and all(
            st.done or st.tolerated for st in required)

        rows = []
        for sid in self.order:
            st = self.steps[sid]
            rows.append({
                "id": sid, "seq": st.seq, "name": st.name,
                "status": st.status, "progress": st.progress, "detail": st.detail,
                "late": st.late, "tolerated": st.tolerated, "forced": st.forced,
                "manual": st.manual, "manual_by": st.manual_by,
                "manual_by_id": st.manual_by_id,
                "manual_reason": st.manual_reason,
                "manual_reason_code": st.manual_reason_code,
                "manual_shift": st.manual_shift,
                "manual_shift_id": st.manual_shift_id,
                "manual_at": st.manual_at,
                "required": st.required, "enabled": st.enabled,
            })
        current_name = self.steps[current].name if current else ""
        start = self.t0 if self.t0 is not None else t
        end = self.t_end if self.t_end is not None else t
        return SequenceState(
            time=float(t), order=list(self.order), steps=self.steps,
            current=current, current_name=current_name, finished=finished,
            cycle_time=float(end - start),
            forced_count=sum(1 for s in self.steps.values() if s.forced),
            ng_count=sum(1 for s in self.steps.values() if s.tolerated),
            rows=rows,
        )

    def peek(self, t: float) -> SequenceState:
        """只读快照：不推进任何工步/门控/超时，时间戳用当前 ``t``。"""
        return self._build_state(t)

    # ------------------------------------------------------------ 容差
    def _apply_tolerance(self, t: float) -> None:
        for sid in self.order:
            st = self.steps[sid]
            if not st.enabled or st.done or st.tolerated or st.started_at < 0:
                continue
            plan = self.plan[self.index[sid]]
            tol = st.tolerance
            if not bool(tol.enabled):
                continue
            if str(tol.on_expire) == "block":
                if st.status == "ing" and t - st.started_at >= max(0.0, st.timeout_s):
                    st.blocked = True
                    if not st.detail:
                        st.detail = "超时，容差设置为阻塞"
                continue
            deadline = st.started_at + max(0.0, st.timeout_s) + max(0.0, float(tol.grace_s))
            if t < deadline:
                continue
            if not st.forced:
                st.forced = True
                st.late = True
                st.released_at = t
                if st.status == "ing":
                    st.status = "ing"
                st.detail = f"超时放行，补做截止 {self._keep_label(sid)}"
            # 补做窗口：截止工步完成（或被容差）后，本步记 NG
            keep = str(tol.keep_until or "")
            if keep:
                kst = self.steps.get(keep)
                if kst is not None and (kst.done or kst.tolerated):
                    st.tolerated = True
                    st.late = False
                    st.status = "ng"
                    st.detail = f"容差到期未完成，已记 NG（截止 {kst.name}）"

        # 没有指定截止工步（“本轮结束”）：当其余必需工步都已完成时，
        # 容差中的工步也收口为 NG，否则整轮永远结束不了。
        required = [self.steps[sid] for sid in self.order
                    if self.steps[sid].enabled and self.steps[sid].required]
        pending = [s for s in required if not s.done and not s.tolerated]
        if pending and all(s.forced and not str(s.tolerance.keep_until or "")
                           for s in pending):
            for st in pending:
                st.tolerated = True
                st.late = False
                st.status = "ng"
                st.detail = "本轮结束仍未完成，已记 NG（容差）"

    def _keep_label(self, step_id: str) -> str:
        plan = self.plan[self.index[step_id]]
        keep = str(plan.tolerance.keep_until or "")
        if not keep:
            return "本轮结束"
        st = self.steps.get(keep)
        return st.name if st is not None else keep

    # ------------------------------------------------------------ 展示
    def snapshot(self) -> SequenceState:
        return self._last_state

