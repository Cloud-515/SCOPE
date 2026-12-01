"""工序状态机：按“拆角螺丝 → 长边清理 → 焊环画线 → 吸尘清灰”推进。

设计：四个工序并行评估（便于 Demo 实时展示各自进度），但对外给出“当前工序”
（第一个未完成的工序）与整体节拍信息；也支持严格顺序模式（strict=True），
即上一道工序未完成前不评估下一道。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Step(Enum):
    CORNERS = 0
    EDGES = 1
    WELD = 2
    VACUUM = 3


STEP_NAMES = {
    Step.CORNERS: "步骤1 四角螺丝垫片拆装",
    Step.EDGES: "步骤2 两长边清理（撕贴纸/塑料尺刮拉）",
    Step.WELD: "步骤3 焊环画线检验",
    Step.VACUUM: "步骤4 全局吸尘清扫",
}


@dataclass
class StepStatus:
    step: Step
    done: bool = False
    progress: float = 0.0            # 0~1
    detail: str = ""
    done_at: float = 0.0
    active: bool = False


@dataclass
class ProcessState:
    time: float = 0.0
    steps: dict = field(default_factory=dict)
    current: Step = Step.CORNERS
    finished: bool = False
    cycle_time: float = 0.0


class ProcessFsm:
    """把各检测器的输出汇总为工序状态。"""

    def __init__(self, strict: bool = False, corner_need: int = 4) -> None:
        self.strict = strict
        self.corner_need = max(1, int(corner_need))
        self.status = {
            Step.CORNERS: StepStatus(Step.CORNERS),
            Step.EDGES: StepStatus(Step.EDGES),
            Step.WELD: StepStatus(Step.WELD),
            Step.VACUUM: StepStatus(Step.VACUUM),
        }
        self.t0: float | None = None
        self.t_end: float | None = None

    def update(self, t: float, *, corners, edges, weld, vacuum) -> ProcessState:
        st = self.status

        # 步骤1：四角螺丝/垫片 —— 需要的“已拆”角数由配方 complete.need 决定
        c_done = sum(1 for c in corners if getattr(c, "done", c.changed))
        need = min(self.corner_need, len(corners))
        done = c_done >= need
        st[Step.CORNERS].progress = 1.0 if done else c_done / max(1, len(corners))
        st[Step.CORNERS].done = done
        st[Step.CORNERS].detail = f"{c_done}/{len(corners)} 角已完成拆装（判定 ≥{need}）"

        # 步骤2：两长边清理
        e_done = sum(1 for e in edges if e.done)
        st[Step.EDGES].progress = e_done / max(1, len(edges))
        st[Step.EDGES].done = e_done == len(edges)
        st[Step.EDGES].detail = (" ".join(
            f"{e.name}:{'OK' if e.done else f'{e.coverage * 100:.0f}%'}" for e in edges))

        # 步骤3：焊环画线
        st[Step.WELD].progress = weld.ratio
        st[Step.WELD].done = weld.done
        st[Step.WELD].detail = (f"{weld.marked_count}/{len(weld.states)} 个焊环已画线 "
                                f"({'/'.join(str(v) for v in weld.row_counts)} 每行)")

        # 步骤4：吸尘清灰
        st[Step.VACUUM].progress = min(1.0, vacuum.coverage)
        st[Step.VACUUM].done = vacuum.done
        st[Step.VACUUM].detail = f"热力覆盖率 {vacuum.coverage * 100:.0f}%"

        # 记录完成时刻
        for step, s in st.items():
            if s.done and not s.done_at:
                s.done_at = t

        # 严格模式下，只有前序工序完成才评估后续
        if self.strict:
            allowed = True
            for step in (Step.CORNERS, Step.EDGES, Step.WELD, Step.VACUUM):
                s = st[step]
                s.active = allowed and not s.done
                if s.done and not allowed:
                    s.done = False        # 未解锁则不计完成
                allowed = allowed and s.done

        current = Step.CORNERS
        for step in (Step.CORNERS, Step.EDGES, Step.WELD, Step.VACUUM):
            if not st[step].done:
                current = step
                break
        else:
            current = Step.VACUUM

        finished = all(s.done for s in st.values())
        if self.t0 is None and any(s.progress > 0 for s in st.values()):
            self.t0 = t
        if finished and self.t_end is None:
            self.t_end = t

        return ProcessState(
            time=t,
            steps=dict(st),
            current=current,
            finished=finished,
            cycle_time=(self.t_end or t) - (self.t0 or t),
        )
