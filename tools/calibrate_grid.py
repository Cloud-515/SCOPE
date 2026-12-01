"""标定焊盘网格：先用黄色 FPC 条估计工件倾斜角，再做行/列投影定位焊盘行列。

输出 config/weld_grid.json：列坐标列表 + 每行在参考 x 处的 y + 倾斜斜率 + 焊盘尺寸。
"""
import json
import os
import sys

import cv2
import numpy as np

PLATE = "frames/stable/plate_t26.4_s1.jpg"
OUT_JSON = "config/weld_grid.json"
OUT_VIS = "frames/stable/grid_fit_vis.jpg"


def estimate_slant(hsv: np.ndarray) -> tuple[float, list]:
    """用黄色 FPC 条估计工件在画面中的倾斜斜率 (dy/dx)。"""
    yellow = ((hsv[:, :, 0] > 15) & (hsv[:, :, 0] < 35) & (hsv[:, :, 1] > 90)).astype(np.uint8)
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    slopes = []
    info = []
    for c in cnts:
        if cv2.contourArea(c) < 20000:
            continue
        vx, vy, x0, y0 = cv2.fitLine(c, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        if abs(vx) < 1e-6:
            continue
        slope = float(vy / vx)
        if abs(slope) > 0.2:      # 只取近水平的长条
            continue
        slopes.append(slope)
        info.append((float(x0), float(y0), slope, cv2.contourArea(c)))
    if not slopes:
        return 0.0, info
    return float(np.median(slopes)), info


def main() -> None:
    img = cv2.imread(PLATE)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    slope, yinfo = estimate_slant(hsv)
    print(f"估计倾斜斜率 dy/dx = {slope:+.4f} ({np.degrees(np.arctan(slope)):+.2f}°)")
    for x0, y0, s, a in yinfo:
        print(f"  黄条: 点({x0:7.0f},{y0:7.0f}) 斜率{s:+.4f} 面积{a:9.0f}")

    # 焊盘掩膜：亮且低饱和
    V, S = hsv[:, :, 2], hsv[:, :, 1]
    pad_mask = ((V > 175) & (S < 70)).astype(np.uint8)

    # 沿倾斜方向的列投影：把 y 方向按斜率对齐
    xs = np.arange(W)
    ys = np.arange(H)
    col = np.zeros(W, np.float32)
    # 变换到“去斜”坐标系：y' = y - slope*x，用最近邻采样
    y_shift = np.round(slope * xs).astype(int)
    valid = (y_shift >= 0) & (y_shift < H)
    for band in [(300, 780)]:
        y0b, y1b = band
        for x in xs[valid]:
            sh = y_shift[x]
            col[x] += pad_mask[y0b + sh: y1b + sh if y1b + sh < H else H, x].sum()
    col_n = col / max(1, (780 - 300))
    # 平滑
    col_s = cv2.GaussianBlur(col_n.reshape(1, -1), (31, 1), 0).ravel()
    print(f"\n列投影: 最大 {col_s.max():.2f} 均值 {col_s.mean():.2f}")

    # 自相关求周期
    sig = col_s - col_s.mean()
    ac = np.correlate(sig, sig, mode="full")[len(sig) - 1:]
    ac /= ac[0]
    lo, hi = 60, 220
    period = lo + int(np.argmax(ac[lo:hi]))
    print(f"自相关主周期（列间距）= {period} px")
    for p in range(lo, hi, 5):
        pass

    # 找列峰
    thresh = col_s.mean() + 0.35 * (col_s.max() - col_s.mean())
    peaks = []
    i = 0
    while i < len(col_s):
        if col_s[i] > thresh:
            j = i
            while j < len(col_s) and col_s[j] > thresh:
                j += 1
            seg = col_s[i:j]
            peaks.append(i + int(np.argmax(seg)))
            i = j
        else:
            i += 1
    print(f"列峰数量 {len(peaks)}: {peaks}")

    # 行投影：在焊盘列位置上统计 y 方向的亮度
    row_prof = np.zeros(H, np.float32)
    inner = 10
    for x in peaks:
        for dx in range(-inner, inner + 1):
            xx = x + dx
            if 0 <= xx < W:
                sh = y_shift[xx]
                ys_idx = np.arange(300, min(780, H - sh))
                row_prof[ys_idx + sh] += pad_mask[ys_idx, xx]
    row_prof = cv2.GaussianBlur(row_prof.reshape(1, -1), (31, 1), 0).ravel()

    # 找行峰（间隔至少 60px）
    rt = row_prof.mean() + 0.35 * (row_prof.max() - row_prof.mean())
    rpeaks = []
    i = 0
    while i < len(row_prof):
        if row_prof[i] > rt:
            j = i
            while j < len(row_prof) and row_prof[j] > rt:
                j += 1
            seg = row_prof[i:j]
            rpeaks.append(i + int(np.argmax(seg)))
            i = j
        else:
            i += 1
    # 合并邻近
    merged = []
    for p in rpeaks:
        if merged and p - merged[-1] < 60:
            continue
        merged.append(p)
    print(f"行峰（去斜坐标系下的 y 偏移）= {merged}")

    vis = img.copy()
    for x in peaks:
        cv2.line(vis, (x, 300), (x, 780), (255, 0, 0), 1)
    for yb in merged:
        cv2.line(vis, (0, yb), (W, yb - int(slope * W)), (0, 0, 255), 1)
    cv2.imwrite(OUT_VIS, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(dict(slope=slope, cols=peaks, rows_deslanted=merged, period=period),
                  f, ensure_ascii=False, indent=2)
    print(f"\n写入 {OUT_VIS} 与 {OUT_JSON}")


if __name__ == "__main__":
    main()
