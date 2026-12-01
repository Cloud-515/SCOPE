"""可行性实测：以手部为锚点，在其邻域内找"手持棒状工具"（吸尘器杆/管）。

思路：手的位置已能稳定检出 → 以手为中心取搜索窗 → 在窗内找**细长**的暗色结构
（波纹软管/硬管）→ 用 fitLine 求轴线 → 取"离手最远的那一端"作为工作端（涂抹器）。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.roi import RoiConfig  # noqa: E402
from scope.targets import make_target  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
TIMES = [64.0, 68.0, 72.0, 76.0, 80.0, 85.0]
OUT = "frames/tool_probe"
WIN_SCALE = 2.2          # 搜索窗相对手框的放大倍数
WIN_MIN = 320            # 搜索窗最小边长


def find_rod(view: np.ndarray, hand: tuple, params: dict):
    """在手的邻域内找棒状结构，返回候选列表（按细长程度与面积排序）。"""
    h, w = view.shape[:2]
    hx, hy = hand
    # 手框（用暖色掩膜估计大概尺寸，这里用固定尺度近似）
    half = max(WIN_MIN // 2, int(60 * WIN_SCALE))
    x0, y0 = max(0, int(hx - half)), max(0, int(hy - half))
    x1, y1 = min(w, int(hx + half)), min(h, int(hy + half))
    win = view[y0:y1, x0:x1]
    if win.size == 0:
        return []
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    dark = (v < params.get("v_max", 105)).astype(np.uint8) * 255
    # 黑帽：突出细结构（波纹管/细杆）
    bh = cv2.morphologyEx(cv2.cvtColor(win, cv2.COLOR_BGR2GRAY), cv2.MORPH_BLACKHAT,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cand_mask = cv2.bitwise_or(dark, (bh > 40).astype(np.uint8) * 255)
    cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_CLOSE,
                                 np.ones((11, 11), np.uint8))
    n, _lab, stats, cent = cv2.connectedComponentsWithStats(cand_mask, 8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < params.get("min_area", 400):
            continue
        comp = (np.uint8(_lab == i))
        pts = cv2.findNonZero(comp)
        if pts is None or len(pts) < 20:
            continue
        rect = cv2.minAreaRect(pts)
        (cx, cy), (rw, rh), ang = rect
        long_side, short_side = max(rw, rh), max(1.0, min(rw, rh))
        elong = long_side / short_side
        if elong < params.get("min_elong", 2.5):
            continue
        if long_side < params.get("min_len", 90):
            continue
        if area / (rw * rh) < 0.35:          # 太稀疏（多为噪声）
            continue
        vx, vy, x1f, y1f = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        # 轴线两端点
        P = pts.reshape(-1, 2).astype(np.float32)
        proj = (P[:, 0] - x1f) * vx + (P[:, 1] - y1f) * vy
        p_a = np.array([x1f, y1f]) + np.array([vx, vy]) * float(proj.min())
        p_b = np.array([x1f, y1f]) + np.array([vx, vy]) * float(proj.max())
        # 转换回整幅视图坐标
        A = (p_a[0] + x0, p_a[1] + y0)
        B = (p_b[0] + x0, p_b[1] + y0)
        tip_is_b = np.hypot(B[0] - hx, B[1] - hy) > np.hypot(A[0] - hx, A[1] - hy)
        tip = B if tip_is_b else A
        out.append(dict(area=area, elong=float(elong), length=float(long_side),
                        a=A, b=B, tip=tip, angle=float(np.degrees(np.arctan2(vy, vx))),
                        comp=(int(x0 + cx), int(y0 + cy))))
    out.sort(key=lambda c: -(c["elong"] * min(c["area"], 20000)))
    return out, (x0, y0, x1 - x0, y1 - y0)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)
    hand = make_target("hand")

    want = {int(t * fps): t for t in TIMES}
    idx = ref_f
    print(f"{'时刻':>7}{'手数':>5}{'棒状候选':>9}{'最佳长宽比':>11}{'长度px':>8}"
          f"{'工作端(x,y)':>16}  说明")
    while want:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in want:
            view = tracker.warp_to_reference(frame)
            hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
            hands = hand.update(view, hsv, gray, idx / fps)
            info = "无手"
            best_all = []
            for hp in hands:
                found = find_rod(view, hp, {})
                if found:
                    cands, win = found
                    best_all.extend([(c, win, hp) for c in cands[:2]])
            if best_all:
                c, win, hp = best_all[0]
                info = f"手({hp[0]:.0f},{hp[1]:.0f}) 轴角{c['angle']:.0f}°"
                print(f"{idx / fps:7.1f}{len(hands):>5}{len(best_all):>9}"
                      f"{c['elong']:>11.1f}{c['length']:>8.0f}"
                      f"({c['tip'][0]:6.0f},{c['tip'][1]:6.0f})  {info}")
                # 可视化
                vis = view.copy()
                cv2.circle(vis, (int(hp[0]), int(hp[1])), 16, (60, 200, 255), 2)
                cv2.rectangle(vis, (win[0], win[1]), (win[0] + win[2], win[1] + win[3]),
                              (0, 255, 255), 1)
                cv2.line(vis, (int(c["a"][0]), int(c["a"][1])),
                         (int(c["b"][0]), int(c["b"][1])), (0, 0, 255), 3)
                cv2.circle(vis, (int(c["tip"][0]), int(c["tip"][1])), 10, (0, 255, 0), 3)
                cv2.putText(vis, f"tip elong={c['elong']:.1f}", (int(c["tip"][0]) + 12,
                                                                 int(c["tip"][1])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.imwrite(f"{OUT}/t{idx / fps:04.0f}.jpg", vis,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            else:
                print(f"{idx / fps:7.1f}{len(hands):>5}{0:>9}{'—':>11}{'—':>8}{'—':>16}  {info}")
            want.pop(idx)
        idx += 1
    cap.release()
    print(f"\n可视化已写入 {OUT}/")


if __name__ == "__main__":
    main()
