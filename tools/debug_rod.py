"""调试 RodToolTarget 在失败帧上的内部状态：掩膜统计 + 每个连通域的过滤结果。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.roi import RoiConfig  # noqa: E402
from scope.targets import RodToolTarget, make_target, _safe_crop  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
TIMES = [64.0, 70.0, 76.0, 82.0, 86.0]
OUT = "frames/rod_dbg"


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
    rod = make_target("rod_tool")

    want = {int(t * fps): t for t in TIMES}
    idx = ref_f
    while want:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in want:
            t = idx / fps
            view = tracker.warp_to_reference(frame)
            hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
            hands = hand.update(view, hsv, gray, t)
            print(f"\n=== t={t:.0f}s  手: {[(round(x), round(y)) for x, y in hands]} ===")
            if hands:
                hx, hy = hands[0]
                probe, px0, py0, _, _ = _safe_crop(view, hx - 90, hy - 90, hx + 90, hy + 90)
                ph = cv2.cvtColor(probe, cv2.COLOR_BGR2HSV)
                b, g, r = cv2.split(probe.astype(np.int16))
                warm = (((r - b) > 18) & (r >= g) & (g >= b) &
                        (ph[:, :, 1] < 150) & (ph[:, :, 2] > 110)).astype(np.uint8) * 255
                hb = rod._hand_box(warm, (hx - px0, hy - py0))
                hbw = max(60, hb[2])
                print(f"  手框 {hb}  自适应闭运算核 k={max(3, int(round(hbw * rod.p['morph_scale'])) | 1)}")
                half = max(int(rod.p["win_min"]) // 2, int(hbw * rod.p["win_scale"]))
                win, x0, y0, x1, y1 = _safe_crop(view, hx - half, hy - half, hx + half, hy + half)
                win_hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
                tool, yellow_win = rod._tool_mask(win, win_hsv, (hx - x0, hy - y0),
                                                  (hb[0] - x0, hb[1] - y0, hbw, hb[3]))
                V = win_hsv[:, :, 2]
                yellow = cv2.inRange(win_hsv,
                                     np.array([rod.p["h_lo"], rod.p["s_min"], rod.p["v_min"]]),
                                     np.array([rod.p["h_hi"], 255, 255]))
                dark = (V < rod.p["dark_v"]).astype(np.uint8) * 255
                print(f"  窗口 {win.shape[1]}x{win.shape[0]}  黄色像素 {int((yellow_win > 0).sum())}  "
                      f"深色像素 {int((dark > 0).sum())}  工具掩膜 {int((tool > 0).sum())}")
                n, lab, stats, cent = cv2.connectedComponentsWithStats(tool, 8)
                print(f"  连通域 {n - 1} 个（列出面积≥30 的）：")
                for i in range(1, n):
                    area = int(stats[i, cv2.CC_STAT_AREA])
                    if area < 30:
                        continue
                    pts = cv2.findNonZero((lab == i).astype(np.uint8))
                    (cx, cy), (rw, rh), _ = cv2.minAreaRect(pts)
                    elong = max(rw, rh) / max(1.0, min(rw, rh))
                    d = float(np.hypot(cx - (hx - x0), cy - (hy - y0)))
                    why = []
                    if area < int(rod.p["min_area"]):
                        why.append("面积过小")
                    if area > int(rod.p["max_area"]):
                        why.append("面积过大")
                    if elong < float(rod.p["min_elong"]):
                        why.append("不够细长")
                    if d > float(rod.p["max_dist_hand"]):
                        why.append("离手过远")
                    print(f"    面积{area:6d} 长宽比{elong:5.1f} 离手{d:6.0f}px  "
                          f"中心({cx + x0:6.0f},{cy + y0:6.0f})  "
                          f"{'通过' if not why else '被拒: ' + '/'.join(why)}")
                cv2.imwrite(f"{OUT}/mask_t{t:04.0f}.png", tool)
                vis = win.copy()
                cv2.circle(vis, (int(hx - x0), int(hy - y0)), 12, (60, 200, 255), 2)
                cv2.imwrite(f"{OUT}/win_t{t:04.0f}.jpg", vis,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            rod.reset()
            out = rod.update(view, hsv, gray, t, deps={"hand": hands})
            print(f"  → RodToolTarget: {'定位到 ' + str((round(out[0][0]), round(out[0][1]))) if out else '未定位'}"
                  f"  {rod.last_info}")
            want.pop(idx)
        idx += 1
    cap.release()
    print(f"\n调试图已写入 {OUT}/")


if __name__ == "__main__":
    main()
