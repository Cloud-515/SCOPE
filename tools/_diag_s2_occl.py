#!/usr/bin/env python
"""诊断 s2: 远长边为什么一直判"遮挡"。打印 occ/glare/贴纸块统计并存裁剪图。"""
from __future__ import annotations

import copy
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "SCOPE_App")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scope.config.store import ConfigStore  # noqa: E402
from app.services.engine import EnginePipeline  # noqa: E402


def imwrite_u(path, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(path)


def main() -> None:
    store = ConfigStore(os.path.join(ROOT, "config"))
    station = store.load_station("ST01")
    recipe = copy.deepcopy(store.load_recipe("RP01"))
    calib = store.load_calibration("CL01")
    ep = EnginePipeline(station, recipe, calib)
    ep.seek(0)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    det = ep.pipe.sticker
    names = [s.name for s in det.states]
    print("bands:", names, "occl_col", det.occl_col, "occl_frac", det.occl_frac,
          "glare", det.glare_v, det.glare_s, det.glare_frac)
    outdir = os.path.join(ROOT, "out", "s2_occl")
    os.makedirs(outdir, exist_ok=True)
    marks = [20, 25, 30, 35, 40, 45, 50, 55]
    mi = 0
    for idx in range(int(60 * fps)):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        ep.track(frame)
        ep.detect(frame, t)
        if mi >= len(marks) or t + 1e-6 < marks[mi]:
            continue
        mi += 1
        if mi > len(marks):
            break
        m = ep.pipe.tracker.frame_to_ref_matrix()
        rect = ep.pipe.roi.to_rectified(frame, m)
        hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        print(f"\n== t={t:.1f}")
        for i, (box, pmask, col_h, _poly) in enumerate(det.bands):
            x, y, w, h = box
            crop = rect[y:y + h, x:x + w]
            hc = hsv[y:y + h, x:x + w]
            is_band = pmask > 0
            skin = cv2.inRange(hc, (0, 40, 80), (22, 190, 255))
            glove = cv2.inRange(hc, (95, 60, 60), (135, 255, 255))
            occ = ((skin | glove) > 0) & is_band
            occ_cols = occ.sum(axis=0) / np.maximum(1.0, col_h)
            glare = ((hc[:, :, 2] > det.glare_v) & (hc[:, :, 1] < det.glare_s)) & is_band
            st = det.states[i]
            n_occ_cols = int((occ_cols > det.occl_col).sum())
            print(f"  band{i} {st.name}: occ={int(st.occluded)} "
                  f"occ_cols>{det.occl_col}: {n_occ_cols}/{crop.shape[1]} "
                  f"mean_frac={float((occ_cols > det.occl_col).mean()):.3f} "
                  f"glare={float(glare.sum()) / max(1, int(is_band.sum())):.3f} "
                  f"count={st.count} area={st.area} done={int(st.done)} "
                  f"occluded={int(st.occluded)}")
            vis = crop.copy()
            vis[occ] = (0, 0, 255)
            vis[glare] = (255, 0, 255)
            for bx, by, bw, bh, a in st.boxes:
                cv2.rectangle(vis, (bx - x, by - y), (bx - x + bw, by - y + bh),
                              (0, 255, 0), 1)
            if st.occluded:
                cv2.putText(vis, "OCC", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 0, 255), 2)
            big = cv2.resize(vis, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            imwrite_u(os.path.join(outdir, f"t{int(t):02d}_band{i}.png"), big)
            raw = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            imwrite_u(os.path.join(outdir, f"t{int(t):02d}_band{i}_raw.png"), raw)
            mk = crop.copy()
            mk[skin > 0] = (0, 0, 255)
            mk[glove > 0] = (255, 0, 0)
            mk = cv2.resize(mk, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            imwrite_u(os.path.join(outdir, f"t{int(t):02d}_band{i}_skin.png"), mk)
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()
