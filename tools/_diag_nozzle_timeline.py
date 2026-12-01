"""诊断：NozzleTarget 在焊线段(50~60s)与吸尘段(63~88s)的定位结果。

用于判断：(1) 吸嘴定位是否可靠；(2) 能否用“软管+吸嘴”把吸尘器和画线笔区分开。
"""
from __future__ import annotations

import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.store import ConfigStore  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from scope.targets import NozzleTarget  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

OUT = os.path.join(ROOT, "out", "_vac_diag")
TS = list(range(46, 89, 1))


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
    assert ok
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    nozzle = NozzleTarget({"use_hose": 1, "prefer_tool": 1, "allow_hand": 0})

    # 顺序读，避免反复 seek
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    wanted = {int(round(t * fps)): t for t in TS}
    saved = 0
    while idx < int(round(89 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in wanted:
            t = wanted[idx]
            refv = tracker.warp_to_reference(frame)
            hsv = cv2.cvtColor(refv, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(refv, cv2.COLOR_BGR2GRAY)
            pos = nozzle.update(refv, hsv, gray, t)
            st = nozzle.state
            print(f"[{t:5.1f}s] tip={st.tip} src={st.source} conf={st.conf:.2f} "
                  f"w={st.width:.0f} hose={nozzle.last_hose_tip}")
            if saved < 14 and t in (50, 52, 54, 56, 58, 62, 64, 66, 68, 69, 70, 71, 72, 74):
                im = refv.copy()
                if st.tip is not None:
                    p = (int(round(st.tip[0])), int(round(st.tip[1])))
                    cv2.drawMarker(im, p, (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
                    cv2.circle(im, p, int(st.width / 2), (0, 0, 255), 2)
                if nozzle.last_hose_tip is not None:
                    hp = (int(round(nozzle.last_hose_tip[0])),
                          int(round(nozzle.last_hose_tip[1])))
                    cv2.drawMarker(im, hp, (255, 0, 0), cv2.MARKER_TILTED_CROSS, 30, 2)
                cv2.putText(im, f"{t}s {st.source} {st.conf:.2f}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                cv2.imwrite(os.path.join(OUT, f"nozzle_{int(t):02d}.jpg"), im,
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                saved += 1
        idx += 1
    cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
