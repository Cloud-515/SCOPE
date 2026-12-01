"""原型 v11：多尺度/多角度模板匹配定位吸尘器吸头（黄胶带+灰管）。

模板取自 75s 的稳像参考视图；在 46~88s 上逐 0.5s 搜索，观察分数时序。
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.store import ConfigStore  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

OUT = os.path.join(ROOT, "out", "_vac_diag")
TEMPLATE_BOX = (345, 108, 402, 222)     # x0,y0,x1,y1 in ref view (70.2/75s)
TS = list(np.arange(46, 88.5, 0.5))


def rotated(img, angle):
    h, w = img.shape[:2]
    c = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(c, angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2.0 - c[0]
    M[1, 2] += nh / 2.0 - c[1]
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def match(img, templ):
    best = (-2.0, None, None)
    for ang in range(-40, 41, 10):
        t0 = rotated(templ, ang)
        for sc in (0.8, 0.9, 1.0, 1.1, 1.2):
            tw = max(8, int(round(t0.shape[1] * sc)))
            th = max(8, int(round(t0.shape[0] * sc)))
            if tw >= img.shape[1] or th >= img.shape[0]:
                continue
            t = cv2.resize(t0, (tw, th), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
            _mn, mx, _ml, ml = cv2.minMaxLoc(res)
            if mx > best[0]:
                best = (float(mx), (int(ml[0]), int(ml[1])), (tw, th, ang, sc))
    return best


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    wanted = {int(round(t * fps)): t for t in TS}
    # 先取 75s 模板
    template = None
    saved = 0
    while idx < int(round(88.5 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if template is None and idx >= int(round(75.0 * fps)):
            refv = tracker.warp_to_reference(frame)
            x0, y0, x1, y1 = TEMPLATE_BOX
            template = refv[y0:y1, x0:x1].copy()
            cv2.imwrite(os.path.join(OUT, "templ75.png"), template)
            print("template", template.shape)
        if idx in wanted and template is not None:
            t = wanted[idx]
            refv = tracker.warp_to_reference(frame)
            score, loc, info = match(refv, template)
            print(f"[{t:6.2f}s] score={score:.3f} loc={loc} "
                  f"scale/ang={None if info is None else info[2:]}")
            if saved < 18 and t in (50, 54, 58, 62, 66, 68, 69, 70, 70.5, 71,
                                    72, 74, 76, 78, 80, 81, 82, 84):
                im = refv.copy()
                if loc is not None:
                    tw, th = info[0], info[1]
                    cv2.rectangle(im, loc, (loc[0] + tw, loc[1] + th),
                                  (0, 255, 0), 2)
                    cv2.putText(im, f"{score:.2f}", (loc[0], max(16, loc[1] - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(im, f"{t:g}s {score:.2f}", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                cv2.imwrite(os.path.join(OUT, f"tmpl_{t:g}.jpg"), im,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                saved += 1
        idx += 1
    cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
