"""用 24s（无墨）与 66s（52 环已画线）两帧做逐环诊断。

输出到 out/_weld_ref/：
  rect_24.png / rect_264.png / rect_66.png   矫正图原图
  diff_24_66.png                             差分热图
  montage_24.png / montage_66.png / montage_diff.png  52 环放大拼图（4x13）
  rings.csv                                  逐环统计
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "参考视频.mp4")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "_weld_ref")


def read_at(cap, fps, t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, fr = cap.read()
    if not ok:
        raise RuntimeError(f"read {t}s failed")
    return fr


def track_reverse(cap, fps, ref_idx, targets):
    """参考帧之前的时刻：分块读入后倒序 update（与 build_tracks 相同）。"""
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    tr = SceneTracker(ref, scale=0.5)
    out = {}
    tr.reset(ref)
    # 从 ref 往前整段倒序跟踪
    start = min(int(round(t * fps)) for t in targets)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(ref_idx - start + 1):
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    for k in range(len(frames) - 1, -1, -1):
        tr.update(frames[k])
        idx = start + k
        for t in targets:
            if idx == int(round(t * fps)):
                out[t] = (tr.frame_to_ref_matrix().copy(), frames[k].copy())
    return tr, out


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    roi = RoiConfig.load(os.path.join(os.path.dirname(OUT), "..", "config", "roi.json"))
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_t = roi.reference_time
    ref_idx = int(round(ref_t * fps))
    ref_frame = read_at(cap, fps, ref_t)
    tracker = SceneTracker(ref_frame, scale=0.5)

    # 24s：倒序跟踪
    _, before = track_reverse(cap, fps, ref_idx, [24.0])
    # 66s：从参考帧正向跟踪
    tracker.reset(ref_frame)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    got = {}
    target_idx = int(round(66.0 * fps))
    while idx <= target_idx:
        ok, fr = cap.read()
        if not ok:
            break
        tracker.update(fr)
        if idx in (int(round(t * fps)) for t in (40.0, 50.0, 60.0, 66.0)):
            got[idx / fps] = (tracker.frame_to_ref_matrix().copy(), fr.copy())
        idx += 1
    cap.release()

    frames = {"24.0": before[24.0], f"{ref_t:.1f}": (np.eye(3), ref_frame),
              **{f"{t:.1f}": v for t, v in got.items()}}
    rects = {}
    for tag, (M, fr) in frames.items():
        rect = roi.to_rectified(fr, M)
        rects[tag] = rect
        cv2.imwrite(os.path.join(OUT, f"rect_{tag.replace('.', '_')}.png"), rect)

    W, H = roi.rect_size
    g24 = cv2.cvtColor(rects["24.0"], cv2.COLOR_BGR2GRAY)
    g66 = cv2.cvtColor(rects["66.0"], cv2.COLOR_BGR2GRAY)
    diff = g24.astype(np.int16) - g66.astype(np.int16)
    vis = np.clip(128 - diff, 0, 255).astype(np.uint8)  # 变暗处变亮
    cv2.imwrite(os.path.join(OUT, "diff_24_66.png"), vis)
    print("rectified saved", rects.keys())

    # 逐环统计（几何与 WeldMarkDetector 一致：环四边形向内收）
    geom = []
    for r in roi.rings:
        quad = np.asarray(r.quad, np.float32).reshape(-1, 1, 2)
        poly = cv2.perspectiveTransform(quad, roi.H_board).reshape(-1, 2)
        x0 = max(0, int(np.floor(poly[:, 0].min())) - 4)
        y0 = max(0, int(np.floor(poly[:, 1].min())) - 4)
        x1 = min(W, int(np.ceil(poly[:, 0].max())) + 4)
        y1 = min(H, int(np.ceil(poly[:, 1].max())) + 4)
        poly_local = (poly - np.array([x0, y0], np.float32)).astype(np.float32)
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mask, [np.int32(np.round(poly_local))], 255)
        region = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 127
        if region.sum() < 0.3 * (mask > 0).sum():
            region = mask > 0
        # 焊盘亮区（24s 帧上估计，和运行时 pad_v_min/pad_s_max 一致）
        s24 = cv2.cvtColor(rects["24.0"][y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[:, :, 1]
        v24 = cv2.cvtColor(rects["24.0"][y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[:, :, 2]
        pad = (v24 > 150) & (s24 < 80) & (mask > 0)
        if pad.sum() < 0.15 * max(1, (mask > 0).sum()):
            pad = mask > 0
        geom.append((x0, y0, x1, y1, region, pad))

    rows = []
    for i, r in enumerate(roi.rings):
        x0, y0, x1, y1, region, pad = geom[i]
        d = diff[y0:y1, x0:x1].astype(np.float32)
        cur = g66[y0:y1, x0:x1]
        dmask = (d > 26) & region
        # 墨迹自身灰度（66s）与 24s 的对比
        ink_gray = float(np.median(cur[dmask])) if dmask.any() else 255.0
        rows.append({
            "ring": r.name, "row": r.extra.get("row"), "col": r.extra.get("col"),
            "a0": int(region.sum()), "a1": int(pad.sum()),
            "d26": round(float(dmask.sum() / max(1, region.sum())), 5),
            "d40": round(float(((d > 40) & region).sum() / max(1, region.sum())), 5),
            "dmed": round(float(np.median(d[region])), 2),
            "dmax": round(float(np.percentile(d[region], 99)), 2),
            "ink_gray": round(ink_gray, 1),
            "base_med": round(float(np.median(g24[y0:y1, x0:x1][region])), 1),
        })
    with open(os.path.join(OUT, "rings.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("ring  row col  diff>26  diff>40  d99  ink_gray base_med")
    for r in rows:
        print(f"{r['ring']:6s} {r['row']} {r['col']:2d}  {r['d26']:.4f}  {r['d40']:.4f}"
              f"  {r['dmax']:5.1f}  {r['ink_gray']:6.1f} {r['base_med']:6.1f}")

    # 拼图：每环 180x140（3x 放大）
    tw, th = 180, 140
    for tag, img in (("24", rects["24.0"]), ("66", rects["66.0"])):
        tiles = []
        for i, r in enumerate(roi.rings):
            x0, y0, x1, y1, region, pad = geom[i]
            crop = img[y0:y1, x0:x1]
            crop = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_NEAREST)
            cv2.putText(crop, r.name, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (0, 0, 255), 1, cv2.LINE_AA)
            tiles.append(crop)
        tile_rows = []
        for rr in range(roi.ring_rows):
            strip = tiles[rr * roi.ring_cols:(rr + 1) * roi.ring_cols]
            if len(strip) < roi.ring_cols:
                strip += [np.zeros((th, tw, 3), np.uint8)] * (roi.ring_cols - len(strip))
            tile_rows.append(np.hstack(strip))
        cv2.imwrite(os.path.join(OUT, f"montage_{tag}.png"), np.vstack(tile_rows))

    # 差分拼图（红=新墨）
    tiles = []
    for i, r in enumerate(roi.rings):
        x0, y0, x1, y1, region, pad = geom[i]
        d = np.clip(diff[y0:y1, x0:x1], 0, 255).astype(np.uint8)
        d = cv2.applyColorMap(d, cv2.COLORMAP_JET)
        d = cv2.resize(d, (tw, th), interpolation=cv2.INTER_NEAREST)
        cv2.putText(d, r.name, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(d)
    tile_rows = []
    for rr in range(roi.ring_rows):
        strip = tiles[rr * roi.ring_cols:(rr + 1) * roi.ring_cols]
        if len(strip) < roi.ring_cols:
            strip += [np.zeros((th, tw, 3), np.uint8)] * (roi.ring_cols - len(strip))
        tile_rows.append(np.hstack(strip))
    cv2.imwrite(os.path.join(OUT, "montage_diff.png"), np.vstack(tile_rows))
    print("saved to", OUT)


if __name__ == "__main__":
    main()
