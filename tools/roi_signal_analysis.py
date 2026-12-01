"""全片 ROI 信号分析：在稳像坐标系下逐帧统计各 ROI 的特征量，输出 CSV 与时间线摘要。

用途：用数据确定各工序检测器的阈值（而不是拍脑袋）。
"""
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
OUT_CSV = "frames/roi_signals.csv"
SAMPLE_STEP = 3          # 每 3 帧取样一次


def roi_stats(warped: np.ndarray, plate_gray: np.ndarray, rect, scale):
    x, y, w, h = [int(round(v * scale)) for v in rect]
    x, y = max(0, x), max(0, y)
    patch = warped[y:y + h, x:x + w]
    if patch.size == 0:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    S, V, H = hsv[:, :, 1], hsv[:, :, 2], hsv[:, :, 0]
    ref = plate_gray[y:y + h, x:x + w]
    return dict(
        bright=float((V > 160).mean()),
        whiteish=float(((V > 150) & (S < 60)).mean()),
        dark=float((V < 90).mean()),
        green=float(((H > 35) & (H < 95) & (S > 80) & (V > 70)).mean()),
        mean_v=float(V.mean()),
        diff=float(cv2.absdiff(gray, ref).mean()),
    )


def main() -> None:
    roi = json.load(open("config/roi.json", encoding="utf-8"))
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ref_f = int(roi["reference_time"] * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    if not ok:
        raise SystemExit("读参考帧失败")
    tracker = SceneTracker(ref, scale=0.5)
    scale = tracker.scale

    # 收集用于生成参考底图的稳像帧（避免手部遮挡影响 diff 基线）
    samples = []
    tmp = []
    step = 11
    for fi in range(ref_f, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            break
        tracker.update(fr)
        tmp.append(tracker.warp_to_reference(fr))
        if len(tmp) >= 25:
            samples.append(np.median(np.stack(tmp), axis=0).astype(np.uint8))
            tmp = []
    if tmp:
        samples.append(np.median(np.stack(tmp), axis=0).astype(np.uint8))
    plate = np.median(np.stack(samples), axis=0).astype(np.uint8)
    plate_gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    cv2.imwrite("frames/stable/plate_analysis.jpg", plate, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    # 正向逐帧统计
    rows = []
    def scan(fi_range):
        nonlocal tracker
        for fi in fi_range:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok:
                continue
            tracker.update(fr)
            if fi % SAMPLE_STEP:
                continue
            warped = tracker.warp_to_reference(fr)
            t = fi / fps
            row = {"t": round(t, 3)}
            for i, c in enumerate(roi["roi_corners"]):
                st = roi_stats(warped, plate_gray, c["rect"], scale)
                if st:
                    for k, v in st.items():
                        row[f"corner{i}_{k}"] = round(v, 4)
            for i, e in enumerate(roi["roi_long_edges"]):
                st = roi_stats(warped, plate_gray, e["rect"], scale)
                if st:
                    for k, v in st.items():
                        row[f"edge{i}_{k}"] = round(v, 4)
            st = roi_stats(warped, plate_gray, roi["roi_main_board"]["rect"], scale)
            if st:
                for k, v in st.items():
                    row[f"board_{k}"] = round(v, 4)
            row["track_ok"] = int(tracker.fail_streak == 0)
            rows.append(row)

    scan(range(ref_f, total))
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    cap.release()
    print(f"写入 {OUT_CSV}，共 {len(rows)} 行，字段 {len(keys)} 个")

    # 打印关键信号的时间线摘要（每 2 秒）
    print("\n时刻   " + "  ".join(f"C{i}_white" for i in range(4)) +
          "   " + "  ".join(f"E{i}_green" for i in range(2)) +
          "   board_bright  board_diff")
    last_t = -99
    for r in rows:
        if r["t"] - last_t < 2.0:
            continue
        last_t = r["t"]
        line = f"{r['t']:6.1f} " + "".join(f"{r.get(f'corner{i}_whiteish', 0):9.3f}" for i in range(4))
        line += "   " + "".join(f"{r.get(f'edge{i}_green', 0):8.4f}" for i in range(2))
        line += f"   {r.get('board_bright', 0):11.3f} {r.get('board_diff', 0):10.2f}"
        print(line)


if __name__ == "__main__":
    main()
