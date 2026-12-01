"""验证 P0 新增能力：目标定位接入运行时 + 关卡积木在真实视频上的表现。

场景：用「关卡序列」积木检测"沿电池包长边刮拉/擦拭"是否走完全程。
数据源分别试 motion（运动前景）与 hand（手部定位）。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.studio_core import StudioConfig, StudioRuntime  # noqa: E402


def build_cfg(source: str) -> StudioConfig:
    cfg = StudioConfig.from_roi_json("config/roi.json")
    # 只保留一个组：两条长边 + 关卡积木
    gid = next(g for g, grp in cfg.groups.items() if grp.name == "长边")
    cfg.groups = {gid: cfg.groups[gid]}
    cfg.groups[gid].block = "checkpoint"
    cfg.groups[gid].params = {"gates": 10, "source": source, "require_order": 1,
                              "confirm": 2, "needs": 0, "motion_hot": 0.18}
    cfg.groups[gid].color = [90, 220, 90]
    cfg.regions = [r for r in cfg.regions if r.group == gid]
    cfg.steps = []
    cfg.targets = {
        "hand": {"enabled": source == "hand", "params": {}},
        "applicator": {"enabled": source == "applicator", "params": {}},
    }
    return cfg


def run(source: str, t0: float, t1: float, out_png: str) -> None:
    cfg = build_cfg(source)
    rt = StudioRuntime(cfg)
    print(f"\n=== 关卡积木（来源={source}）  时段 {t0}~{t1}s ===")
    frames = []
    last = {"t": 0.0}

    def on_frame(idx, t, frame, states):
        last["t"] = t
        if abs(t - (t0 + t1) / 2) < 1 / rt.fps or (not frames and t > t0 + 3):
            img = cfg.render_overlay(frame.copy(), states)
            rt.cfg.draw_gates(img, rt.blocks)
            rt.cfg.draw_targets(img, rt.target_positions_ref, scale=1.0 / max(1e-6, rt.scale))
            frames.append(img)

    rt.run(start=t0, limit=t1 - t0, stride=1, on_frame=on_frame)
    for i, img in enumerate(frames[:1]):
        cv2.imwrite(out_png, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"  已输出 {out_png}")
    for g in cfg.groups.values():
        blk = rt.blocks.get(g.id)
        for r in cfg.regions_of(g.id):
            print(f"  {r.name}: {blk.describe(r.id)}  达成={blk.reached(r.id)}")
            if hasattr(blk, "passed_map"):
                print(f"    关卡明细: {blk.passed_map(r.id).astype(int).tolist()}")
    print(f"  目标定位: " + (", ".join(
        f"{k}={len(v)}个点" for k, v in rt.target_positions.items()) or "（未启用）"))


def main() -> None:
    os.makedirs("frames/gates", exist_ok=True)
    run("motion", 6.0, 26.0, "frames/gates/checkpoint_motion.jpg")
    run("hand", 6.0, 26.0, "frames/gates/checkpoint_hand.jpg")
    run("applicator", 62.0, 88.0, "frames/gates/checkpoint_applicator.jpg")


if __name__ == "__main__":
    main()
