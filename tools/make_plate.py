"""生成稳像后的“工件底图”（时序中值），可叠加坐标网格，作为 ROI 标定基准。

用法:
    python tools/make_plate.py 26.4 1.0            # 参考帧 t=26.4s，输出原始分辨率底图
    python tools/make_plate.py 26.4 0.5 --grid     # 半分辨率 + 100px 坐标网格
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
OUT_DIR = "frames/stable"


def draw_grid(img: np.ndarray, step: int = 100) -> np.ndarray:
    h, w = img.shape[:2]
    overlay = img.copy()
    for x in range(0, w, step):
        cv2.line(overlay, (x, 0), (x, h), (0, 0, 255), 1)
    for y in range(0, h, step):
        cv2.line(overlay, (0, y), (w, y), (0, 0, 255), 1)
    for x in range(0, w, 200):
        for y in range(0, h, 200):
            cv2.putText(overlay, f"{x},{y}", (x + 3, y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.5, img, 0.5, 0)


def main() -> None:
    ref_t = float(sys.argv[1]) if len(sys.argv) > 1 else 26.4
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    want_grid = "--grid" in sys.argv

    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(ref_t * fps))
    ok, ref = cap.read()
    if not ok:
        raise SystemExit("读取参考帧失败")

    tracker = SceneTracker(ref, scale=scale)
    start = int(ref_t * fps) + 1
    samples = []
    t0 = time.perf_counter()
    for fi in range(start, total, 5):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        samples.append(tracker.warp_to_reference(frame))
    cap.release()

    plate = np.median(np.stack(samples), axis=0).astype(np.uint8)
    sharp = cv2.Laplacian(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    os.makedirs(OUT_DIR, exist_ok=True)
    tag = f"t{ref_t:g}_s{scale:g}"
    path = os.path.join(OUT_DIR, f"plate_{tag}.jpg")
    cv2.imwrite(path, plate, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"写入 {path}  {plate.shape[1]}x{plate.shape[0]}  采样 {len(samples)} 帧 "
          f"耗时 {time.perf_counter() - t0:.1f}s  Laplacian方差={sharp:.0f}")
    if want_grid:
        gpath = os.path.join(OUT_DIR, f"plate_{tag}_grid.jpg")
        cv2.imwrite(gpath, draw_grid(plate), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        print(f"写入 {gpath}")


if __name__ == "__main__":
    main()
