"""顺序执行器/容差的最小自检（不依赖视频与界面）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scope.config.schema import (CompleteRule, GateRule, Recipe, StepDef,
                                 ToleranceRule, compile_plan)
from scope.sequence import SequenceFsm


def mk(i, det, need, timeout=5, tol=None):
    gate = (GateRule(mode="at_start") if i == 1
            else GateRule(mode="after_step", after=f"s{i-1}"))
    return StepDef(id=f"s{i}", name=f"动作{i}", action=f"动作{i}", detector=det,
                   gate=gate, complete=CompleteRule(mode="coverage", need=need),
                   timeout_s=timeout, tolerance=tol or ToleranceRule())


def show(tag, s):
    print(tag, "current=", s.current,
          [(r["id"], r["status"], "late" if r["late"] else "",
            "tol" if r["tolerated"] else "") for r in s.rows],
          "finished=", s.finished)


def main():
    r = Recipe(steps=[mk(1, "corner_shim", 1), mk(2, "edge_sweep", 1),
                      mk(3, "weld_mark", 1), mk(4, "dust_coverage", 1)])
    plan = compile_plan(r)
    print("plan", [(p.seq, p.id, p.gate.mode, p.gate.after) for p in plan])
    fsm = SequenceFsm(plan)
    print("active0", fsm.active_detectors())
    show("t0", fsm.update(0.0, {"s1": {"progress": 0.5, "done": False}}))
    show("t1", fsm.update(1.0, {"s1": {"progress": 1.0, "done": True}}))
    print("active1", fsm.active_detectors())
    show("t2", fsm.update(2.0, {"s2": {"progress": 1.0, "done": True}}))
    print("active2", fsm.active_detectors())

    tol = ToleranceRule(enabled=True, grace_s=0, keep_until="s3",
                        on_expire="continue")
    r2 = Recipe(steps=[mk(1, "corner_shim", 1, timeout=1, tol=tol),
                       mk(2, "edge_sweep", 1), mk(3, "weld_mark", 1),
                       mk(4, "dust_coverage", 1)])
    f2 = SequenceFsm(compile_plan(r2))
    for t in (0.0, 0.5, 1.0, 1.1, 2.0):
        show(f"tol t={t}", f2.update(t, {}))
    print("tol active", f2.active_detectors())
    f2.update(3.0, {"s2": {"progress": 1, "done": True}})
    f2.update(4.0, {"s3": {"progress": 1, "done": True}})
    show("tol end", f2.update(5.0, {}))

    # 超时 0：激活即放行（本步不阻塞）
    tol0 = ToleranceRule(enabled=True, grace_s=0, keep_until="s3",
                         on_expire="continue")
    r3 = Recipe(steps=[mk(1, "corner_shim", 1, timeout=0, tol=tol0),
                       mk(2, "edge_sweep", 1), mk(3, "weld_mark", 1),
                       mk(4, "dust_coverage", 1)])
    f3 = SequenceFsm(compile_plan(r3))
    show("zero t=0", f3.update(0.0, {}))
    show("zero t=0.1", f3.update(0.1, {}))

    # 截止工步为空：其余必需步完成后，容差步收口为 NG，整轮结束
    tol1 = ToleranceRule(enabled=True, grace_s=0, keep_until="",
                         on_expire="continue")
    r4 = Recipe(steps=[mk(1, "corner_shim", 1, timeout=0, tol=tol1),
                       mk(2, "edge_sweep", 1), mk(3, "weld_mark", 1),
                       mk(4, "dust_coverage", 1)])
    f4 = SequenceFsm(compile_plan(r4))
    f4.update(0.0, {})
    f4.update(1.0, {"s2": {"progress": 1, "done": True}})
    f4.update(2.0, {"s3": {"progress": 1, "done": True}})
    show("cycle end", f4.update(3.0, {"s4": {"progress": 1, "done": True}}))

    # peek：只读快照，不能推进 started_at / 门控 / 超时 / t0/t_end
    p = SequenceFsm(plan)
    peek0 = p.peek(7.5)
    assert peek0.time == 7.5
    assert all(r["status"] == "wait" for r in peek0.rows)
    p.update(0.0, {"s1": {"progress": 1.0, "done": True}})
    before = [(s.status, s.started_at, s.done) for s in p.steps.values()]
    t0_before, t_end_before = p.t0, p.t_end
    peek1 = p.peek(9.0)
    after = [(s.status, s.started_at, s.done) for s in p.steps.values()]
    assert before == after, (before, after)
    assert p.t0 == t0_before and p.t_end == t_end_before
    assert peek1.time == 9.0
    print("peek OK")


if __name__ == "__main__":
    main()
