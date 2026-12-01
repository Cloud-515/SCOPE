"""验证工步门控：吸尘热力图应只在"步骤5"期间累积，画线阶段的笔不应被计入。

做法：把配置的工步改为"只剩吸尘一步"与"完整五步"两种，对比吸尘区覆盖率与耗时；
并打印当前激活的工步与区域组。
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.studio_core import StudioConfig, StudioRuntime  # noqa: E402


def run(cfg: StudioConfig, t0: float, t1: float, tag: str) -> None:
    rt = StudioRuntime(cfg)
    t_start = time.perf_counter()
    n = 0
    active_log = {}
    dust_id = None
    for gid, g in cfg.groups.items():
        if g.name == "吸尘区":
            dust_id = gid

    def on_frame(idx, t, frame, states):
        nonlocal n
        n += 1
        ag = rt._active_groups()
        key = "全部" if ag is None else ("/".join(sorted(
            cfg.groups[g].name for g in ag)) or "（已完成）")
        active_log[key] = active_log.get(key, 0) + 1

    rt.run(start=t0, limit=t1 - t0, stride=2, on_frame=on_frame)
    el = time.perf_counter() - t_start
    cov = rt.blocks[dust_id].value(cfg.regions_of(dust_id)[0].id) if dust_id else 0.0
    print(f"\n[{tag}] {t0:.0f}~{t1:.0f}s  {n} 帧  耗时 {el:.1f}s（{n / el:.1f} FPS）")
    print(f"   吸尘区覆盖率 = {cov * 100:.0f}%")
    print("   各阶段激活的工步（帧数）:")
    for k, v in sorted(active_log.items(), key=lambda kv: -kv[1])[:5]:
        print(f"     {v:4d} 帧  {k}")


def main() -> None:
    # A) 完整五步（严格门控）—— 只应评估"步骤1"
    cfg = StudioConfig.load("config/studio.json")
    cfg.vision.strict_eval = True
    run(cfg, 30.0, 58.0, "五步·严格门控（画线阶段）")

    # B) 关掉门控 —— 所有检测器全跑（旧行为）
    cfg2 = StudioConfig.load("config/studio.json")
    cfg2.vision.strict_eval = False
    run(cfg2, 30.0, 58.0, "五步·不门控（画线阶段）")

    # C) 只保留吸尘一步，直接从吸尘阶段跑
    cfg3 = StudioConfig.load("config/studio.json")
    cfg3.vision.strict_eval = True
    keep = [s for s in cfg3.steps if "吸尘" in s.name]
    cfg3.steps = keep
    run(cfg3, 62.0, 88.0, "仅吸尘步（吸尘阶段）")


if __name__ == "__main__":
    main()
