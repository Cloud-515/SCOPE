"""验证 P1 两个新积木在真实视频上的表现。

1) applicator_heat —— 吸尘阶段（t≈62~88s）涂抹器对"吸尘区"的覆盖
2) screw_state    —— 四角螺丝孔位的三态判定（t=6~30s，工人拆角螺丝的阶段）
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.studio_core import StudioConfig, StudioRuntime  # noqa: E402


def base_cfg() -> StudioConfig:
    return StudioConfig.from_roi_json("config/roi.json")


def run_applicator(t0: float, t1: float, out_png: str) -> None:
    cfg = base_cfg()
    gid = next(g for g, grp in cfg.groups.items() if grp.name == "吸尘区")
    cfg.groups = {gid: cfg.groups[gid]}
    g = cfg.groups[gid]
    g.block = "applicator_heat"
    g.params = {"radius_px": 90, "on": 0.6, "heat_min": 1, "down_scale": 4}
    g.color = [180, 120, 255]
    cfg.regions = [r for r in cfg.regions if r.group == gid]
    cfg.steps = []
    cfg.targets = {"applicator": {"enabled": True, "params": {}},
                   "hand": {"enabled": False, "params": {}}}
    rt = StudioRuntime(cfg)
    print(f"\n=== 涂抹器热力图覆盖（{t0}~{t1}s）===")
    saved = {"done": False}

    def on_frame(idx, t, frame, states):
        if not saved["done"] and t > t0 + 8:
            img = cfg.render_overlay(frame.copy(), states)
            # 注意：heat_rgba 的 size 按 OpenCV 约定是 (宽, 高)
            heat = rt.blocks[gid].heat_rgba((frame.shape[1], frame.shape[0]))
            if heat is not None:
                a = (heat[:, :, 3:4].astype(np.float32) / 255.0) * 0.55
                img = (img.astype(np.float32) * (1 - a)
                       + heat[:, :, :3].astype(np.float32) * a).astype(np.uint8)
            cfg.draw_targets(img, rt.target_positions_ref, scale=1.0 / max(1e-6, rt.scale))
            cv2.imwrite(out_png, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            saved["done"] = True
            print(f"  t={t:.1f}s 已输出 {out_png}")

    rt.run(start=t0, limit=t1 - t0, stride=1, on_frame=on_frame)
    blk = rt.blocks[gid]
    for r in cfg.regions_of(gid):
        print(f"  {r.name}: {blk.describe(r.id)}  达成={blk.reached(r.id)}（阈值 60%）")
    print(f"  累计涂抹点 {blk._painted} 次")


def run_screw(t0: float, t1: float) -> None:
    cfg = base_cfg()
    gid = next(g for g, grp in cfg.groups.items() if grp.name == "角位螺丝")
    cfg.groups = {gid: cfg.groups[gid]}
    g = cfg.groups[gid]
    g.block = "screw_state"
    g.params = {"want": "hole", "confirm": 6}
    cfg.regions = [r for r in cfg.regions if r.group == gid]
    cfg.steps = []
    cfg.targets = {"applicator": {"enabled": False, "params": {}},
                   "hand": {"enabled": False, "params": {}}}
    rt = StudioRuntime(cfg)
    print(f"\n=== 螺丝三态（{t0}~{t1}s，期望=已拆）===")
    timeline = {}

    def on_frame(idx, t, frame, states):
        blk = rt.blocks[gid]
        row = tuple(blk.state_of(r.id) for r in cfg.regions_of(gid))
        timeline[round(t)] = row

    rt.run(start=t0, limit=t1 - t0, stride=1, on_frame=on_frame)
    blk = rt.blocks[gid]
    for r in cfg.regions_of(gid):
        print(f"  {r.name}: {blk.describe(r.id)}  达成={blk.reached(r.id)}")
    print("  状态时间线（每 3 秒）：")
    for t in sorted(timeline)[::3]:
        print(f"    {t:5.0f}s  " + " | ".join(timeline[t]))


def main() -> None:
    os.makedirs("frames/p1", exist_ok=True)
    run_applicator(62.0, 88.0, "frames/p1/applicator_heat.jpg")
    run_screw(6.0, 30.0)


if __name__ == "__main__":
    main()
