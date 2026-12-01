"""导出主程序在关键时刻的画面（含 HUD），用于核对四角状态。"""
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.config.store import ConfigStore
from SCOPE_App.app.services.engine import EnginePipeline

OUT = "out/screw_diag/renders"
os.makedirs(OUT, exist_ok=True)
TARGETS = [8.4, 9.2, 12.5, 13.6, 14.6, 16.0]


def main() -> None:
    store = ConfigStore("config")
    eng = EnginePipeline(store.load_station("ST01"), store.load_recipe("RP01"),
                         store.load_calibration("CL01"))
    pipe = eng.pipe
    fps = pipe.fps
    targets = [int(round(t * fps)) for t in TARGETS]
    ti = 0
    idx = 0
    eng.seek(0)
    while ti < len(targets):
        ok, frame = eng.read()
        if not ok:
            break
        eng.track(frame)
        det = eng.detect(frame, idx / fps)
        if idx >= targets[ti]:
            img = eng.render(frame, det, fps=0.0)
            name = os.path.join(OUT, f"t{TARGETS[ti]:05.1f}.png")
            ok2, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if ok2:
                buf.tofile(name)
                print("saved", name)
            ti += 1
        idx += 1


if __name__ == "__main__":
    main()
