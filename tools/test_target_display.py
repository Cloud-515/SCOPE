"""验证：试跑/预览模式下目标定位是否被强制运行并画出来。

以吸尘阶段（t=70s）为例，检查：
1. 强制模式下 hand / rod_tool 都有结果；
2. 画面上能画出标记（输出图片核对）；
3. 门控模式下（生产路径）仍按需执行。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.studio_core import StudioConfig, StudioRuntime  # noqa: E402

OUT = "frames/target_display"


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    cfg = StudioConfig.load("config/studio.json")
    print("目标定位配置:", {k: ("启用" if v["enabled"] else "停用") for k, v in cfg.targets.items()})
    print("严格门控:", cfg.vision.strict_eval)
    rt = StudioRuntime(cfg)

    cap = rt.cap
    for t, force, tag in ((70.0, True, "诊断模式"), (70.0, False, "门控模式")):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * rt.fps))
        ok, frame = cap.read()
        if not ok:
            continue
        states = rt.process(frame, t, force_targets=force)
        print(f"\n[{tag}] t={t:.0f}s")
        print(f"  运行的目标定位: {sorted(rt.target_positions_ref.keys())}")
        for tid, pts in rt.target_positions_ref.items():
            pos = ", ".join(f"({x:.0f},{y:.0f})" for x, y in pts) or "—"
            print(f"    {tid:<10} {len(pts)} 个点  {pos}")
            print(f"      信息: {rt.targets[tid].last_info}")
        img = frame.copy()
        infos = {tid: tp.last_info for tid, tp in rt.targets.items()}
        cfg.draw_targets(img, rt.target_positions_ref,
                         scale=1.0 / max(1e-6, rt.scale), infos=infos)
        lines = [f"t={t:.1f}s  定位: " + (", ".join(
            f"{k}={len(v)}" for k, v in rt.target_positions_ref.items()) or "无")]
        img = cfg.render_overlay(img, states, panel_state={"title": f"SCOPE {tag}", "lines": lines})
        cv2.imwrite(f"{OUT}/{tag}.jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"  已输出 {OUT}/{tag}.jpg")
    cap.release()


if __name__ == "__main__":
    main()
