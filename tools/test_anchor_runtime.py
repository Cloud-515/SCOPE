"""验证运行时已接入边角贴合：开启后跑一段，检查区域点位是否被正确套入。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.studio_core import StudioConfig, StudioRuntime  # noqa: E402


def main() -> None:
    cfg = StudioConfig.load("config/studio.json")
    print("载入 OK；anchor 配置:", cfg.vision.anchor or "（未配置）")
    cfg.vision.anchor = {"enabled": True, "params": {"interval": 5}}
    rt = StudioRuntime(cfg)
    print("运行时构建 OK；anchor 启用:", rt.anchor is not None)

    # 只保留焊环组，便于观察
    gid = next(g for g, grp in cfg.groups.items() if grp.name == "焊环")
    keep = [r for r in cfg.regions if r.group == gid][:4]
    ids = {r.id for r in keep}
    base = {r.id: np.array(r.points, np.float32) for r in keep}

    print(f"\n{'时刻':>7}{'anchor内点':>10}{'缩放':>8}{'区域点最大偏移px':>18}")
    saved = {"n": 0}
    t0 = cfg.reference_time

    def on_frame(idx, t, frame, states):
        if (t - t0) < 2 or saved["n"] > 0:
            return
        saved["n"] += 1
        res = rt.anchor.last if rt.anchor else None
        dx = []
        for r in keep:
            cur = np.array(rt.points_override.get(r.id, r.points), np.float32)
            dx.append(float(np.max(np.linalg.norm(cur - base[r.id], axis=1))))
        img = cfg.render_overlay(frame.copy(), states, points_override=rt.points_override)
        os.makedirs("frames/p2", exist_ok=True)
        cv2.imwrite("frames/p2/anchor_on.jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"{t:7.1f}{res.found if res else 0:>10}"
              f"{res.scale if res else 1.0:>8.3f}{max(dx) if dx else 0:>18.1f}")
        print("  已输出 frames/p2/anchor_on.jpg")

    rt.run(start=cfg.reference_time, limit=6, stride=2, on_frame=on_frame)
    print("\n（偏移应接近 0：工件未变时边角贴合应保持恒等）")


if __name__ == "__main__":
    main()
