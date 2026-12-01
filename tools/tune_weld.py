"""标定焊环“画线”判据：在若干时刻导出每个焊环的黑线/暗像素指标，统计前后差异。

用法: python tools/tune_weld.py
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = "参考视频.mp4"
TIMES = [22.0, 26.0, 34.0, 42.0, 50.0, 58.0, 64.0, 72.0, 80.0, 86.0]


def ring_metrics(rect_bgr, roi, shrink=6, k=13, bh_thresh=45, dark_v=105):
    """每个焊环输出：
    - line: 黑帽细黑线占比
    - dark: 绝对暗像素占比
    - in_mark: 焊点白斑内部“深色笔迹”占比（关键指标，抗背景干扰）
    """
    gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    line = (bh > bh_thresh).astype(np.uint8)
    dark = (gray < dark_v).astype(np.uint8)
    out = []
    for rect in roi.ring_rects:
        x, y, w, h = rect
        x += shrink; y += shrink; w -= 2 * shrink; h -= 2 * shrink
        patch = gray[y:y + h, x:x + w]
        if patch.size == 0:
            out.append((0.0, 0.0, 0.0, 0, 0))
            continue
        lp = line[y:y + h, x:x + w]
        dp = dark[y:y + h, x:x + w]
        # 焊点白斑：ROI 内的亮区（用 Otsu 自适应，避免曝光差异）
        blur = cv2.GaussianBlur(patch, (5, 5), 0)
        t_otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        blob = blur > t_otsu
        if blob.sum() < 25:
            blob = blur >= np.percentile(blur, 90)
        if blob.sum() >= 25:
            bm = float(blur[blob].mean())
            in_mark = float(((blur < bm - 55) & blob).sum() / blob.sum())
        else:
            in_mark = 0.0
        col_max = lp.sum(axis=0).max() if lp.size else 0
        row_max = lp.sum(axis=1).max() if lp.size else 0
        out.append((float(lp.mean()), float(dp.mean()), in_mark, int(col_max), int(row_max)))
    return out, line, dark


def main() -> None:
    roi = RoiConfig.load("config/roi.json")
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_f = int(roi.reference_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_f)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5)

    # 预计算到各时刻的跟踪（顺序推进，避免反复 seek 太慢）
    targets = sorted(int(t * fps) for t in TIMES)
    idx = ref_f
    results = {}
    while targets:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in targets:
            rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
            metrics, line, dark = ring_metrics(rect, roi)
            results[idx] = (frame.copy(), rect, metrics)
            targets.remove(idx)
        idx += 1
    cap.release()

    print("时刻   黑线: 中位/均值   暗像素: 中位   白斑内笔迹: 中位/均值/max  "
          "判定(in_mark>=0.25)")
    for idx in sorted(results):
        frame, rect, metrics = results[idx]
        lr = np.array([m[0] for m in metrics])
        dr = np.array([m[1] for m in metrics])
        im = np.array([m[2] for m in metrics])
        verdict = int((im >= 0.25).sum())
        print(f"{idx / fps:6.1f}  {np.median(lr):.4f}/{lr.mean():.4f}   "
              f"{np.median(dr):.4f}   {np.median(im):.3f}/{im.mean():.3f}/{im.max():.3f}   "
              f"{verdict}/52")
        # 保存最“干净”的对照图：第 0 行前 6 个焊环的放大图
        row0 = [i for i, r in enumerate(roi.rings) if r.extra.get("row", 0) == 0][:6]
        tiles = []
        for i in row0:
            x, y, w, h = roi.ring_rects[i]
            tiles.append(cv2.resize(rect[y:y + h, x:x + w], (120, 120)))
        strip = np.hstack(tiles)
        cv2.imwrite(f"frames/weld_t{idx / fps:05.1f}.png", strip)

    # 取“划线前 22s”和“划线后 80s”的比值分布，推荐阈值
    if len(results) >= 2:
        keys = sorted(results)
        for key, tag in ((keys[0], "最早"), (keys[len(keys) // 2], "中间"), (keys[-1], "最晚")):
            im = np.array([m[2] for m in results[key][2]])
            print(f"{tag}时刻({key / fps:.0f}s) 白斑内笔迹占比 p50={np.median(im):.3f} "
                  f"p90={np.percentile(im, 90):.3f} p95={np.percentile(im, 95):.3f} "
                  f">0.25 的比例={(im >= 0.25).mean() * 100:.0f}%")


if __name__ == "__main__":
    main()
