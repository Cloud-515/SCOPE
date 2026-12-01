"""以手为中心裁出参考视图邻域，观察吸尘器杆/管在手附近的外观特征。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.roi import RoiConfig  # noqa: E402
from scope.targets import make_target  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
TIMES = [66.0, 70.0, 74.0, 78.0, 82.0, 86.0]
OUT = "frames/tool_probe"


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
    rows = []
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
            t = idx / fps
            if not hands:
                print(f"t={t:.0f}s 未检出人手")
                want.pop(idx)
                idx += 1
                continue
            hp = hands[0]
            R = 190                      # 参考视图（960x540）里的邻域半径
            x0, y0 = int(max(0, hp[0] - R)), int(max(0, hp[1] - R))
            x1 = int(min(view.shape[1], hp[0] + R))
            y1 = int(min(view.shape[0], hp[1] + R))
            crop = view[y0:y1, x0:x1].copy()
            if crop.size == 0:
                want.pop(idx)
                idx += 1
                continue
            # 标注手位置与不同亮度阈值下的暗区
            cv2.circle(crop, (int(hp[0] - x0), int(hp[1] - y0)), 12, (60, 200, 255), 2)
            cv2.putText(crop, f"t={t:.0f}s hand", (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (60, 200, 255), 1)
            big = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(f"{OUT}/hand_t{t:04.0f}.jpg", big, [int(cv2.IMWRITE_JPEG_QUALITY), 93])

            # 统计该邻域内的暗色像素占比（不同阈值）
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            hh = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            stats = {th: float((g < th).mean()) for th in (80, 100, 120, 140)}
            yellow = float(((hh[:, :, 0] > 15) & (hh[:, :, 0] < 35) &
                            (hh[:, :, 1] > 90) & (hh[:, :, 2] > 80)).mean())
            print(f"t={t:.0f}s 手({hp[0]:.0f},{hp[1]:.0f}) 邻域 {crop.shape[1]}x{crop.shape[0]} "
                  f"暗色占比 " + " ".join(f"<{k}:{v * 100:.0f}%" for k, v in stats.items())
                  + f" 黄色占比 {yellow * 100:.1f}%")
            rows.append((t, hp, stats, yellow))
            want.pop(idx)
        idx += 1
    cap.release()
    print(f"\n裁剪图已写入 {OUT}/hand_t*.jpg（放大 2 倍，橙圈=手位置）")


if __name__ == "__main__":
    main()
