"""对参考视频做量化分析：
1) 相邻采样帧的相位相关，判断画面/工件是否真的固定（固定视角是本方案的前提）。
2) 逐帧定位“翠绿色”色块（塑料尺），输出 bbox / 质心时间线，用于工序2检测参数标定。
"""
import os
import sys
import cv2
import numpy as np

VIDEO = "参考视频.mp4"
STEP = 0.5  # 采样间隔（秒）
OUT_CSV = "frames/analysis_green.csv"


def green_mask(hsv: np.ndarray) -> np.ndarray:
    mask = cv2.inRange(hsv, (35, 60, 50), (95, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return mask


def main() -> None:
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = count / fps

    times = np.arange(0.0, duration - 0.2, STEP)
    prev_gray = None
    rows = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dx = dy = 0.0
        if prev_gray is not None:
            # 相位相关：在 ROI 内估计平移量，用于判断是否固定视角
            win = cv2.createHanningWindow((1024, 1024), cv2.CV_32F)
            a = cv2.resize(prev_gray[300:900, 400:1500], (1024, 1024)).astype(np.float32)
            b = cv2.resize(gray[300:900, 400:1500], (1024, 1024)).astype(np.float32)
            (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
            dx *= 1100 / 1024
            dy *= 600 / 1024
        prev_gray = gray

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = green_mask(hsv)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 400:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if best is None or area > best[0]:
                best = (area, x, y, w, h)
        if best:
            area, x, y, w, h = best
            cx, cy = x + w / 2, y + h / 2
            rows.append((t, dx, dy, area, x, y, w, h, cx, cy))
        else:
            rows.append((t, dx, dy, 0, -1, -1, -1, -1, -1, -1))

    cap.release()
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8") as f:
        f.write("t,dx,dy,area,x,y,w,h,cx,cy\n")
        for r in rows:
            f.write(",".join(f"{v:.2f}" for v in r) + "\n")

    print("=== 画面平移量统计（判断是否固定视角）===")
    dxs = np.array([r[1] for r in rows])
    dys = np.array([r[2] for r in rows])
    print(f"dx: mean={dxs.mean():.2f}  abs_mean={np.abs(dxs).mean():.2f}  max={np.abs(dxs).max():.2f}")
    print(f"dy: mean={dys.mean():.2f}  abs_mean={np.abs(dys).mean():.2f}  max={np.abs(dys).max():.2f}")

    print("\n=== 绿色色块时间线（area>2000 的时刻）===")
    for r in rows:
        t, dx, dy, area, x, y, w, h, cx, cy = r
        if area > 2000:
            print(f"t={t:6.1f}s  area={area:8.0f}  bbox=({int(x):4d},{int(y):4d},{int(w):4d},{int(h):4d})  c=({cx:6.0f},{cy:6.0f})")


if __name__ == "__main__":
    main()
