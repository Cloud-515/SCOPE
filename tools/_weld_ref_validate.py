"""24s/66s 参考帧静态验证台。

24s = 无墨参考（应 0/52）；66s = 52 环全部画完（应 52/52）。
基线与生产一致：用 24s 帧重建，之后逐帧喂同一张图。
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scope.config.store import ConfigStore  # noqa: E402
from scope.detectors import WeldMarkDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

OUT = os.path.join(ROOT, "out", "_weld_cl01")


def run(img, frames: int, label: str, overrides: dict | None = None):
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    params = dict(store.load_recipe("RP01").detector_params().get("weld_mark", {}))
    params["keep_debug"] = 1
    params.update(overrides or {})
    weld = WeldMarkDetector(roi, **params)
    ref = cv2.imread(os.path.join(OUT, "rect_24.png"))
    n = weld.rebuild_baseline([ref] * 30)
    print(f"\n[{label}] baseline rebuilt {n}/52 overrides={overrides}")
    fps = 30.0
    first = {}
    for f in range(frames):
        t = f / fps
        weld.update(img, t=t, active=True)
        for i, s in enumerate(weld.states):
            if s.marked and s.name not in first:
                first[s.name] = round(t, 2)
        if f % 30 == 0:
            print(f"  t={t:.1f}s marked={weld.marked_count}/52 "
                  f"states={ {k: sum(1 for s in weld.states if s.state == k) for k in ('idle','contact','verify','candidate','marked')} }")
    missing = [s.name for s in weld.states if not s.marked]
    print(f"[{label}] marked={weld.marked_count}/52 missing={missing}")
    for name in ["R0C10", "R1C6", "R1C10", "R1C12", "R2C3"]:
        s = next(s for s in weld.states if s.name == name)
        print(f"  {name}: state={s.state} marked={s.marked} "
              f"line={s.line_ratio:.4f} dark={s.dark_ratio:.3f} glare={s.glare:.3f}")
    if len(missing) <= 12:
        for name in missing:
            s = next(s for s in weld.states if s.name == name)
            j = next(j for j, r in enumerate(roi.rings) if r.name == name)
            print(f"  MISS {name}: state={s.state} line={s.line_ratio:.4f} "
                  f"dark={s.dark_ratio:.3f} glare={s.glare:.3f} dbg={weld._dbg[j]}")
    # 调试：保存缺失环的 last_base/cur/raw/line
    for name in missing:
        i = next(j for j, r in enumerate(roi.rings) if r.name == name)
        panels = []
        for arr, lab in ((weld._last_base[i], "base"), (weld._last_cur[i], "cur"),
                         (weld._last_raw[i], "raw"), (weld._last_line[i], "line")):
            if arr is None:
                continue
            a = arr if arr.dtype == np.uint8 else np.clip(arr, 0, 255).astype(np.uint8)
            a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
            a = cv2.resize(a, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
            cv2.putText(a, lab, (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            panels.append(a)
        if panels:
            h = max(p.shape[0] for p in panels)
            panels = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0,
                                         cv2.BORDER_CONSTANT, value=0) for p in panels]
            cv2.imwrite(os.path.join(OUT, f"static_{label}_{name}.png"),
                        np.hstack(panels))
    return weld.marked_count


def main() -> None:
    a = cv2.imread(os.path.join(OUT, "rect_24.png"))
    b = cv2.imread(os.path.join(OUT, "rect_66.png"))
    if len(sys.argv) > 1 and sys.argv[1] == "variants":
        run(a, 120, "clean24_ecc0", {"order_gate": 0, "ecc_align": 0})
        run(a, 120, "clean24_pad0", {"order_gate": 0, "pad_align": 0})
        run(a, 120, "clean24_dil0", {"order_gate": 0, "persist_dilate": 0})
        run(a, 120, "clean24_nocontact0", {"order_gate": 0, "ink_no_contact": 0})
        return
    run(a, 150, "clean24", {"order_gate": 0})
    run(b, 300, "drawn66", {"order_gate": 0})
    run(b, 900, "drawn66_gate", {"order_gate": 1})


if __name__ == "__main__":
    main()
