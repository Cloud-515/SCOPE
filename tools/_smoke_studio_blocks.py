"""Studio 积木冒烟：strict_eval=False 跑一帧，验证 black_line/applicator_heat 不崩。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.studio_core import StudioConfig, StudioRuntime


def main():
    cfg = StudioConfig.load("config/studio.json")
    cfg.vision.strict_eval = False
    rt = StudioRuntime(cfg, scale=0.5, use_rectify=True)
    ok, frame = rt.cap.read()
    assert ok
    states = rt.process(frame, cfg.reference_time, force_targets=True)
    print("studio process ok, states", len(states))
    blk = rt.blocks.get("g001")
    print("black_line block", type(blk).__name__,
          "marked", sum(1 for r in cfg.regions if r.group == "g001" and blk.reached(r.id)))
    heat = rt.blocks.get("g006")
    print("applicator block", type(heat).__name__, "heat", None if heat.heat_rgba((640, 360)) is None else "ok")


if __name__ == "__main__":
    main()
