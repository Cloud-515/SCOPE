"""吸尘 v3 验证：跑参考视频，打印分区覆盖/缺区并保存叠加图。

用法::

    python tools/_check_vac_zones.py                # 整幅矫正图
    python tools/_check_vac_zones.py --y-max 0.80   # 只统计上 80%（排除蓝色前脸）
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from app.services.engine import EnginePipeline  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--y-max", type=float, default=1.0,
                    help="清扫面下边界比例（0.3~1.0），0.8=排除下方蓝色前脸")
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "vac_zones.png"))
    args = ap.parse_args()

    store = ConfigStore(os.path.join(ROOT, "config"))
    pipe = EnginePipeline(store.load_station("ST01"), store.load_recipe("RP01"),
                          store.load_calibration("CL01"), hud_flags={})
    fps = pipe.pipe.fps or 30.0
    pipe.seek(pipe.start_index())
    vac = pipe.pipe.vacuum
    if args.y_max < 1.0:
        vac.clean_y_max = max(0.3, min(1.0, args.y_max))
        vac._build_surface()
        vac._build_zones()
    print(f"分区 {vac.zone_rows}x{vac.zone_cols}  need={vac.zone_need} "
          f"pass_ratio={vac.zone_pass_ratio:.2f} hard_min={vac.hard_min} "
          f"clean_y_max={vac.clean_y_max}")

    idx = pipe.start_index()
    n = tool = pred = none = 0
    last_rect = None
    while True:
        ok, frame = pipe.read()
        if not ok:
            break
        t = idx / fps
        pipe.track(frame)
        det = pipe.detect(frame, t)
        st = det["state"].steps.get("s5")
        if st is not None and st.status in ("ing", "ok", "ng"):
            n += 1
            last_rect = det["rect"].copy()
            src = vac._tip_source
            tool += int(src == "tool")
            pred += int(src == "predicted")
            none += int(src == "none")
        idx += 1
    if getattr(vac, "ring_mode", 0):
        print(f"s5 帧 {n}  吸尘环 {vac.passed_count}/{vac.valid_count} "
              f"({vac.coverage * 100:.1f}%)  每行 {vac.ring_row_counts}  "
              f"done {vac.done}")
        print("缺环:", " ".join(name for name, _ in vac.missed_zones[:24]) or "-")
    else:
        print(f"s5 帧 {n}  tool {tool} pred {pred} none {none}")
        print(f"覆盖 {vac.coverage * 100:.1f}%  分区 {vac.passed_count}/"
              f"{vac.valid_count}  done {vac.done}")
        print("缺区:", " ".join(f"{name}{v * 100:.0f}%"
                                for name, v in vac.missed_zones[:12]) or "-")
        for r in range(vac.zone_rows):
            row = vac.zone_coverage[r * vac.zone_cols:(r + 1) * vac.zone_cols]
            print("  " + "  ".join(f"{v * 100:5.1f}" for v in row))
    if last_rect is not None:
        rgba = vac.heat_overlay(vac.roi.rect_size)
        alpha = rgba[:, :, 3:4].astype("float32") / 255.0
        if not getattr(vac, "ring_mode", 0):
            alpha *= 0.6
        img = (last_rect.astype("float32") * (1 - alpha) +
               rgba[:, :, :3].astype("float32") * alpha).astype("uint8")
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        cv2.imwrite(args.out, img)
        print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
