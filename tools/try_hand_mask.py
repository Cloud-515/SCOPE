"""验证“颜色分割手部”的可行性：在若干帧上应用手套色掩膜，输出最大连通域的位置与贴合度。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VIDEO = "参考视频.mp4"
TIMES = [8, 12, 16, 20, 26.4, 35, 45, 55, 65, 75, 85]


def hand_mask(bgr: np.ndarray) -> np.ndarray:
    """手套/手部颜色掩膜：暖色（R>G>B）且中等饱和、足够亮。"""
    b, g, r = cv2.split(bgr.astype(np.int16))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    m = ((r - b) > 18) & (r >= g) & (g >= b) & (s < 150) & (v > 110)
    return (m.astype(np.uint8)) * 255


def main() -> None:
    cap = cv2.VideoCapture(VIDEO)
    vis_frames = {}
    print("时刻   掩膜占比   最大连通域 bbox(x,y,w,h)  面积   形状(长宽比)  面积占比")
    for t in TIMES:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, f = cap.read()
        if not ok:
            continue
        m = hand_mask(f)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
        best = None
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if best is None or area > best[0]:
                best = (area, stats[i], cent[i])
        if best is None:
            print(f"{t:6.1f}   {m.mean() / 255:.4f}   ——")
            continue
        area, st, c = best
        ratio = st[2] / max(1, st[3])
        print(f"{t:6.1f}   {m.mean() / 255:.4f}   ({st[0]:4d},{st[1]:4d},{st[2]:4d},{st[3]:4d})   "
              f"{area:6d}   {ratio:5.2f}        {area / (f.shape[0] * f.shape[1]):.4f}")
        vis_frames[t] = (f, m)
    cap.release()

    # 拼图：每行 = 原图 + 掩膜
    rows = []
    for t in sorted(vis_frames)[:6]:
        f, m = vis_frames[t]
        small = cv2.resize(f, (640, 360))
        msmall = cv2.resize(cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), (640, 360))
        cv2.putText(small, f"t={t}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        rows.append(np.hstack([small, msmall]))
    if rows:
        os.makedirs("frames/hand", exist_ok=True)
        cv2.imwrite("frames/hand/hand_mask_grid.jpg", np.vstack(rows),
                    [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print("写入 frames/hand/hand_mask_grid.jpg")


if __name__ == "__main__":
    main()
