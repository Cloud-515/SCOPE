"""用 SceneTracker 生成“稳像后的干净底图”并评估跟踪质量与速度。

底图若清晰无重影，说明运动模型足以把工件钉住；若有重影，说明模型/跟踪不够或工件
本身在移动。
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
OUT = "frames/stable/plate.jpg"
REF_T = 6.0
SCALE = 0.5


def main() -> None:
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else SCALE
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(REF_T * fps))
    ok, ref = cap.read()
    if not ok:
        raise SystemExit("读取参考帧失败")

    tracker = SceneTracker(ref, scale=scale)
    frames = []
    t_track = t_warp = t_read = 0.0
    n = 0
    start = int(REF_T * fps) + 1
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for fi in range(start, total, 6):
        t0 = time.perf_counter()
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        t1 = time.perf_counter()
        if not ok:
            break
        tracker.update(frame)
        t2 = time.perf_counter()
        warped = tracker.warp_to_reference(frame)
        t3 = time.perf_counter()
        t_read += t1 - t0
        t_track += t2 - t1
        t_warp += t3 - t2
        n += 1
        frames.append(warped)

    cap.release()
    plate = np.median(np.stack(frames), axis=0).astype(np.uint8)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    cv2.imwrite(OUT, plate, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"采样 {n} 帧，写入 {OUT}  尺寸={plate.shape[1]}x{plate.shape[0]}")
    print(f"平均耗时: 定位读帧 {t_read / n * 1000:.2f} ms | 跟踪 {t_track / n * 1000:.2f} ms | 稳像 {t_warp / n * 1000:.2f} ms")
    print(f"跟踪+稳像合计 {(t_track + t_warp) / n * 1000:.2f} ms/帧 -> {1000 / ((t_track + t_warp) / n):.0f} FPS 上限")
    # 锐度指标：Laplacian 方差越大越清晰
    print(f"底图 Laplacian 方差 = {cv2.Laplacian(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var():.1f}")


if __name__ == "__main__":
    main()
