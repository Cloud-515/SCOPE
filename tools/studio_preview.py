"""无 GUI 的配置预览：读 config/studio.json（或从 roi.json 导入），
在若干时刻渲染叠加层并输出 PNG，用于快速检查配置效果。

用法:
    python tools/studio_preview.py                    # 用 config/studio.json
    python tools/studio_preview.py --from-roi         # 从 config/roi.json 导入后预览
    python tools/studio_preview.py --times 30,50,70 --run 12
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.studio_core import StudioConfig, StudioRuntime  # noqa: E402

OUT_DIR = "frames/studio"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/studio.json")
    ap.add_argument("--from-roi", action="store_true", help="从 config/roi.json 导入配置")
    ap.add_argument("--save-import", action="store_true", help="导入后写出 studio.json")
    ap.add_argument("--times", default="30,50,70", help="抽帧时刻（秒）")
    ap.add_argument("--run", type=float, default=0.0,
                    help="从参考帧起连续跑 N 秒再抽帧（用于需要时序的积木）")
    args = ap.parse_args()

    if args.from_roi or not os.path.exists(args.config):
        print("从 config/roi.json 导入配置…")
        cfg = StudioConfig.from_roi_json("config/roi.json")
        if args.save_import:
            cfg.save(args.config)
            print(f"已写出 {args.config}")
    else:
        cfg = StudioConfig.load(args.config)
        print(f"已载入 {args.config}")

    print(cfg.describe())
    problems = cfg.validate()
    print("\n配置校验：", "通过" if not problems else f"{len(problems)} 条提示")
    for m in problems:
        print("  -", m)

    os.makedirs(OUT_DIR, exist_ok=True)
    times = [float(v) for v in args.times.split(",")]
    rt = StudioRuntime(cfg)
    print(f"\n参考帧 {cfg.reference_time}s，区域 {len(cfg.regions)} 个")

    want_idx = {int(round(t * rt.fps)): t for t in times}
    saved = []

    def on_frame(idx, t, frame, states):
        if idx in want_idx:
            rt.cfg.draw_targets(frame, rt.target_positions_ref,
                                scale=1.0 / max(1e-6, rt.scale),
                                infos={tid: tp.last_info for tid, tp in rt.targets.items()})
            # 区域点必须换算到当前帧；否则框会停在参考帧位置而画面已经漂移
            ov = rt.display_points()
            only = rt.display_groups()
            img = rt.cfg.render_overlay(frame.copy(), states, points_override=ov,
                                        only_groups=only, panel_state={
                "title": "SCOPE 配置预览",
                "lines": [f"t={t:5.1f}s"] + [
                    f"[{'OK' if s['ok'] else ('>>' if s['active'] else '--')}] {s['step'].name} "
                    f"{s['n_ok']}/{s['n']}" for s in rt.step_status()]})
            rt.cfg.draw_gates(img, rt.blocks, points_override=ov, only_groups=only)
            path = os.path.join(OUT_DIR, f"t{t:06.1f}.jpg")
            cv2.imwrite(path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            saved.append(path)
            print(f"  写出 {path}")

    run_start = cfg.reference_time
    run_end = max([cfg.reference_time + (args.run or 0)] + times)
    # +1 帧，保证正好能采到最后一个时刻
    n = rt.run(start=run_start, limit=run_end - run_start + 1.0 / rt.fps,
               stride=1, on_frame=on_frame, force_targets=True)
    print(f"共处理 {n} 帧，输出 {len(saved)} 张预览图")

    # 逐区域状态摘要
    print("\n最终各区域状态（前 20 个）：")
    for i, (rid, (ok, txt)) in enumerate(rt.states.items()):
        if i >= 20:
            break
        print(f"  {'OK' if ok else '--'} {rid}: {txt}")


if __name__ == "__main__":
    main()
