"""诊断：在 CL01 平面矫正图上，比较现有黑帽判据与"基线差分 + 焊盘掩膜"判据。

输出 frames/_diag/weld_v2_report.txt 与若干放大图。
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.roi import RoiConfig
from scope.tracking import SceneTracker

VIDEO = "参考视频.mp4"
REF_T = 15.0
TIMES = [34, 42, 50, 58, 64, 72, 80, 86]
PICK = ["R0C0", "R0C6", "R1C0", "R2C5", "R3C4", "R3C12"]
OUT = os.path.join("frames", "_diag")


def rect_ring_polys(calib):
    roi = RoiConfig(calib)
    H = roi.H_board
    polys = {}
    for r in roi.rings:
        pts = np.float32(r.quad).reshape(-1, 1, 2)
        polys[r.name] = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    return roi, polys


def patch_from_poly(img, poly, pad=0):
    x0, y0 = np.floor(poly.min(axis=0)).astype(int)
    x1, y1 = np.ceil(poly.max(axis=0)).astype(int)
    x0 -= pad
    y0 -= pad
    x1 += pad
    y1 += pad
    h, w = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    return img[y0:y1, x0:x1].copy(), (x0, y0), (x1 - x0, y1 - y0)


def poly_mask(poly, origin, size):
    m = np.zeros((size[1], size[0]), np.uint8)
    pts = np.round(poly - np.array(origin, np.float32)).astype(np.int32)
    cv2.fillPoly(m, [pts], 255)
    return m > 0


def line_stats(mask):
    """最大连通域的长度/厚度（近似：外接框长边 / 面积比）。"""
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    best = (0.0, 0.0, 0)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 8:
            continue
        length = float(max(w, h))
        thick = float(area / max(1.0, length))
        if area > best[2]:
            best = (length, thick, area)
    return best


def main():
    os.makedirs(OUT, exist_ok=True)
    calib = json.load(open("config/calib/CL01.json", encoding="utf-8"))
    calib = dict(calib)
    # Calibration -> RoiConfig 字段
    groups = {g["name"]: g for g in calib["groups"]}
    calib["roi_main_board"] = {"quad": groups["main_board"]["rois"][0]["quad"]}
    calib["roi_weld_rings"] = []
    for r in groups["weld_rings"]["rois"]:
        rr = dict(r)
        rr.update(r.get("extra", {}))
        calib["roi_weld_rings"].append(rr)
    calib["roi_corners"] = groups["corners"]["rois"]
    calib["roi_long_edges"] = groups["long_edges"]["rois"]
    calib["grid"] = groups["weld_rings"]["grid"]
    roi, polys = rect_ring_polys(calib)

    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_idx = int(round(REF_T * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    assert ok
    tracker = SceneTracker(ref, scale=0.5)
    tracker.reset(ref)

    current = ref_idx
    out_lines = []
    for t in TIMES:
        target = int(round(t * fps))
        while current < target:
            ok, frame = cap.read()
            if not ok:
                break
            tracker.update(frame)
            current += 1
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        current += 1
        m = tracker.frame_to_ref_matrix()
        rect = roi.to_rectified(frame, m)
        cv2.imwrite(os.path.join(OUT, "rect_%d.png" % t), rect)
        gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        V, S = hsv[:, :, 2], hsv[:, :, 1]

        for name in PICK:
            poly = polys[name]
            patch, org, size = patch_from_poly(gray, poly, pad=4)
            patch_v, _, _ = patch_from_poly(V, poly, pad=4)
            patch_s, _, _ = patch_from_poly(S, poly, pad=4)
            inner = poly_mask(poly, org, size)
            if patch.size == 0 or inner.sum() < 30:
                continue
            pmed = float(np.median(patch[inner]))
            glare = float(((patch_v > 235) & (patch_s < 45) & inner).sum() / inner.sum())
            bh = cv2.morphologyEx(patch, cv2.MORPH_BLACKHAT,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
            bh_ratio = float(((bh > 45) & inner).sum() / inner.sum())
            # 焊盘掩膜：亮、低饱和（取当前帧内的焊盘；只用于统计）
            pad = ((patch_v > 120) & (patch_s < 80) & inner)
            # 局部对比：patch - blur
            blur = cv2.GaussianBlur(patch.astype(np.float32), (0, 0), 6)
            dark = (blur - patch.astype(np.float32)) > 25
            dark_in_pad = float((dark & pad).sum() / max(1, pad.sum()))
            length, thick, area = line_stats(dark & pad)
            out_lines.append(
                "%2d %-6s med=%5.1f glare=%.2f bh=%.3f pad=%.2f dark_pad=%.3f "
                "maxlen=%4.0f thick=%.1f area=%d"
                % (t, name, pmed, glare, bh_ratio, pad.sum() / inner.sum(),
                   dark_in_pad, length, thick, area))

            if t in (34, 64, 86):
                color = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
                zoom = cv2.resize(color, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(os.path.join(OUT, "ring_%s_%d.png" % (name, t)), zoom)

        print("t=%d done" % t)

    cap.release()
    with open(os.path.join(OUT, "weld_v2_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines))
    print("\n".join(out_lines))


if __name__ == "__main__":
    main()
