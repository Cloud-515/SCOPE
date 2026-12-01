"""把若干 ROI 在多个时刻的“矫正图小图”拼成时间序列图，用于观察该区域是否发生变化。"""
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
TIMES = [float(t) for t in (sys.argv[1].split(",") if len(sys.argv) > 1 else
                            ["7", "9", "11", "13", "15", "18", "21", "24", "28", "32", "40", "60", "80"])]
GROUP = sys.argv[2] if len(sys.argv) > 2 else "corners"   # corners | edges
OUT = sys.argv[3] if len(sys.argv) > 3 else "frames/roi_timeline.png"


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    if GROUP == "corners":
        items = roi.corners
    else:
        items = roi.long_edges
    rects = [it.rect_in(roi.H_board) for it in items]

    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)
    start_f = int(TIMES[0] * fps)
    chunk = 300
    end = ref_f - 1
    while end >= start_f:
        s = max(start_f, end - chunk + 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, s)
        frames = []
        for _ in range(end - s + 1):
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        for k in range(len(frames) - 1, -1, -1):
            tracker.update(frames[k])
        end = s - 1
    tracker.reset(ref)

    target_set = {int(t * fps): t for t in TIMES}
    panels = {}
    pad = 4
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    idx = start_f
    while target_set:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in target_set:
            rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
            row_imgs = []
            for (x, y, w, h) in rects:
                tile = rect[max(0, y):y + h, max(0, x):x + w].copy()
                scale = 150 / max(1, tile.shape[1])
                tile = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
                cv2.putText(tile, f"{idx / fps:.0f}s", (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 255), 1)
                row_imgs.append(tile)
            hmax = max(t.shape[0] for t in row_imgs)
            row_imgs = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, pad,
                                           cv2.BORDER_CONSTANT, value=(30, 30, 30)) for t in row_imgs]
            panels[idx] = np.hstack(row_imgs)
            target_set.pop(idx)
        idx += 1
    cap.release()

    rows = [panels[k] for k in sorted(panels)]
    wmax = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, pad, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT,
                               value=(30, 30, 30)) for r in rows]
    out = np.vstack(rows)
    cv2.imwrite(OUT, out)
    print(f"写入 {OUT}  ({out.shape[1]}x{out.shape[0]})  ROI 组={GROUP} 时刻={TIMES}")


if __name__ == "__main__":
    main()
