"""调试 75s：打印手套邻域的黄色/灰色连通域，定位吸尘器检测失败的环节。"""
import cv2
import numpy as np

im = cv2.imread("out/_vac_diag/ref75_raw.png")
hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
hand = (290, 85)
yellow = ((h >= 18) & (h <= 40) & (s >= 120) & (v >= 110)).astype(np.uint8) * 255
grey = ((s <= 60) & (v >= 80) & (v <= 205)).astype(np.uint8) * 255
yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
grey = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def comps(mask, label):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    print("---", label)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x, y, w, hh = (int(stats[i, j]) for j in (0, 1, 2, 3))
        cx, cy = cent[i]
        d = float(np.hypot(cx - hand[0], cy - hand[1]))
        if d < 240:
            print(f"  area={area:6d} box=({x},{y},{w},{hh}) "
                  f"c=({cx:.0f},{cy:.0f}) d_hand={d:.0f} "
                  f"aspect={max(w,hh)/max(1,min(w,hh)):.2f}")


comps(yellow, "yellow near hand")
comps(grey, "grey near hand")
