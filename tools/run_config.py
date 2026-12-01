#!/usr/bin/env python
"""按配置跑视频并导出结果视频（配置驱动，不改代码）。

用法:
    python tools/run_config.py --config config/studio.json --out out/studio_demo.mp4
    python tools/run_config.py --limit 30 --stride 2 --show      # 只看 30 秒、每 2 帧处理
"""
import argparse
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.studio_core import StudioConfig, StudioRuntime  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="按配置运行（检测区域/检测方式/工步全部来自配置）")
    ap.add_argument("--config", default="config/studio.json")
    ap.add_argument("--out", default=None, help="输出视频路径（不填则不写文件）")
    ap.add_argument("--start", type=float, default=None, help="起始时间（秒），默认参考帧时刻")
    ap.add_argument("--limit", type=float, default=None, help="处理时长（秒）")
    ap.add_argument("--stride", type=int, default=1, help="每 N 帧处理一次")
    ap.add_argument("--out-scale", type=float, default=1.0, help="输出缩放（0.667≈720p）")
    ap.add_argument("--show", action="store_true", help="实时显示（Esc 退出）")
    ap.add_argument("--show-targets", action="store_true",
                    help="强制运行并显示所有已启用的目标定位（诊断用）")
    ap.add_argument("--log-csv", default=None)
    args = ap.parse_args()

    cfg = StudioConfig.load(args.config)
    problems = cfg.validate()
    if problems:
        print("配置提示（不影响运行，但建议先在配置台里处理）：")
        for m in problems:
            print("  -", m)

    rt = StudioRuntime(cfg)
    print(f"视频 {cfg.video}  参考帧 {cfg.reference_time}s  区域 {len(cfg.regions)} 个")
    print(f"工步：{' → '.join(s.name for s in cfg.steps)}")

    writer = None
    rows = []
    t0 = time.perf_counter()
    n = 0

    def on_frame(idx, t, frame, states):
        nonlocal writer, n
        lines = [f"t={t:5.1f}s"]
        for s in rt.step_status():
            tag = "OK" if s["ok"] else (">>" if s["active"] else "--")
            lines.append(f"[{tag}] {s['step'].name}  {s['n_ok']}/{s['n']}")
        if args.show_targets:
            cfg.draw_targets(frame, rt.target_positions_ref,
                             scale=1.0 / max(1e-6, rt.scale),
                             infos={tid: tp.last_info for tid, tp in rt.targets.items()})
        # 区域点必须换算到当前帧；否则框会停在参考帧位置而画面已经漂移
        ov = rt.display_points()
        only = rt.display_groups()
        img = cfg.render_overlay(frame.copy(), states, points_override=ov,
                                 only_groups=only,
                                 panel_state={"title": "SCOPE 配置驱动运行", "lines": lines})
        cfg.draw_gates(img, rt.blocks, points_override=ov, only_groups=only)
        n += 1
        if args.out:
            to_write = img
            if abs(args.out_scale - 1.0) > 1e-6:
                to_write = cv2.resize(img, None, fx=args.out_scale, fy=args.out_scale,
                                      interpolation=cv2.INTER_AREA)
            if writer is None:
                h, w = to_write.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                         rt.fps / max(1, args.stride), (w, h))
            writer.write(to_write)
        if args.show:
            cv2.imshow("SCOPE 配置运行", img)
            if cv2.waitKey(1) & 0xFF == 27:
                raise KeyboardInterrupt
        rows.append((t,) + tuple(s["n_ok"] for s in rt.step_status()))

    try:
        rt.run(start=args.start, limit=args.limit, stride=max(1, args.stride),
               on_frame=on_frame, force_targets=args.show_targets)
    except KeyboardInterrupt:
        print("用户中断")
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    el = time.perf_counter() - t0
    print(f"处理 {n} 帧，耗时 {el:.1f}s（{n / max(1e-6, el):.1f} FPS）")
    print("\n=== 最终工步状态 ===")
    for s in rt.step_status():
        print(f"  [{'OK' if s['ok'] else '--'}] {s['step'].name}  {s['n_ok']}/{s['n']} "
              f"({s['progress'] * 100:.0f}%)")
    if args.log_csv and rows:
        import csv
        os.makedirs(os.path.dirname(os.path.abspath(args.log_csv)), exist_ok=True)
        with open(args.log_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t"] + [s.name for s in cfg.steps])
            w.writerows(rows)
        print(f"\n逐帧信号写入 {args.log_csv}")


if __name__ == "__main__":
    main()
