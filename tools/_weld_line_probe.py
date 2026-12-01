"""离线复现 WeldMarkDetector 的差分/线形过滤：24s 基线 vs 66s 已画线。

目的：判断 5 个漏检环是「线形过滤把它们判掉」还是「运行时基线/时序问题」。
输出 out/_weld_ref/probe_lines.csv 与 probe_lines_montage.png
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.store import ConfigStore  # noqa: E402
from scope.detectors import WeldMarkDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

REF = os.path.join(ROOT, "out", "_weld_ref")


def filter_diag(weld: WeldMarkDetector, mask, region, base_grad, dt_region, relax):
    """复刻 _filter_lines，但记录每个连通域的淘汰原因。"""
    h, w = mask.shape
    keep = np.zeros_like(mask, dtype=bool)
    rejects = []
    if not mask.any():
        return keep, rejects
    area_min = max(2, weld.line_area_min - (2 if relax else 0))
    len_min = max(2, weld.line_len_min - (1 if relax else 0))
    if dt_region is None:
        dt_region = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        info = dict(x=int(x), y=int(y), w=int(bw), h=int(bh), area=int(area),
                    cx=round(float(cent[k][0]), 1), cy=round(float(cent[k][1]), 1),
                    cur="", base="", thick=round(float(area) / max(1.0, max(bw, bh)), 2))
        if area < area_min:
            info["why"] = "area"
            rejects.append(info)
            continue
        length = float(max(bw, bh))
        if length < len_min or length > weld.line_len_max:
            info["why"] = "len"
            rejects.append(info)
            continue
        thick = float(area) / max(1.0, length)
        if thick < weld.line_w_min or thick > weld.line_w_max:
            info["why"] = "thick"
            rejects.append(info)
            continue
        if float(max(bw, bh)) / max(1.0, float(min(bw, bh))) < weld.line_elong:
            info["why"] = "elong"
            rejects.append(info)
            continue
        ix, iy = int(round(cent[k][0])), int(round(cent[k][1]))
        if not (0 <= ix < w and 0 <= iy < h) or not region[iy, ix]:
            info["why"] = "outside_region"
            rejects.append(info)
            continue
        if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
            info["why"] = "touch_crop"
            rejects.append(info)
            continue
        comp = lab[y:y + bh, x:x + bw] == k
        dvals = dt_region[y:y + bh, x:x + bw][comp]
        info["edge_dist"] = round(float(dvals.mean()), 2)
        if float(dvals.mean()) < 1.0:
            info["why"] = "near_region_edge"
            rejects.append(info)
            continue
        if base_grad is not None and weld.edge_max > 0:
            gvals = base_grad[y:y + bh, x:x + bw][comp]
            if float(np.median(gvals)) > weld.edge_max:
                info["why"] = "base_edge"
                rejects.append(info)
                continue
        dt = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3)
        info["max_thick"] = round(float(dt.max()), 2)
        if float(dt.max()) > weld.line_w_max * 0.8:
            info["why"] = "too_thick_dt"
            rejects.append(info)
            continue
        keep[y:y + bh, x:x + bw] |= comp
        info["why"] = "KEEP"
        rejects.append(info)
    return keep, rejects


def main() -> None:
    store = ConfigStore(os.path.join(ROOT, "config"))
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    params = dict(recipe.detector_params().get("weld_mark", {}))
    # 配方 complete.ratio 会注入 min_marked_ratio，这里对线判定无影响
    weld = WeldMarkDetector(roi, **params)

    a = cv2.imread(os.path.join(REF, "rect_24_0.png"))
    b = cv2.imread(os.path.join(REF, "rect_66_0.png"))
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb_ = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    hsv_a = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    hsv_b = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)

    rows = []
    tiles = []
    for i, r in enumerate(roi.rings):
        g = weld._geom[i]
        if g is None:
            continue
        x0, y0, x1, y1 = g["x0"], g["y0"], g["x1"], g["y1"]
        poly = g["poly"]
        va, sa = hsv_a[y0:y1, x0:x1, 2], hsv_a[y0:y1, x0:x1, 1]
        vb, sb = hsv_b[y0:y1, x0:x1, 2], hsv_b[y0:y1, x0:x1, 1]
        glare_a = float(((va > weld.glare_v) & (sa < weld.glare_s) & poly).sum()
                        / max(1, poly.sum()))
        # 单帧基线
        info = weld._build_base(i, [(ga[y0:y1, x0:x1], va, sa, glare_a)] * 6)
        if info is None:
            continue
        cur = gb_[y0:y1, x0:x1]
        cur_v, cur_s = vb, sb
        glare = float(((cur_v > weld.glare_v) & (cur_s < weld.glare_s) & poly).sum()
                      / max(1, poly.sum()))
        info = weld._pad_align(i, cur, cur_v, cur_s, poly, info, refine=True)
        pad, region = info["pad"], info["region"]
        if not pad.any() or not region.any():
            continue
        pmed0 = info["pmed"]
        cur_pmed = float(np.median(cur[pad]))
        gain = cur_pmed / max(1.0, pmed0)
        high_glare = glare > 0.25
        cur_use = (cur.astype(np.float32) / max(0.55, gain)).astype(np.float32)
        diff = info["base"] - cur_use
        thr = min(max(weld.diff_thr, weld.diff_k * weld._noise[i]), weld.diff_thr_max)
        if high_glare:
            thr = min(thr, max(12.0, weld.diff_thr * 0.7))
        raw = (diff > thr) & region
        ink_cap = weld.ink_abs_max
        ink_ratio = weld.ink_ratio
        if high_glare:
            ink_cap = min(220, int(weld.ink_abs_max * 1.35))
            ink_ratio = weld.ink_ratio + 0.12
        ink_limit = min(float(ink_cap), ink_ratio * (cur_pmed / max(1.0, gain)))
        bright_min = max(80.0, 0.55 * (cur_pmed / max(1.0, gain)))
        raw2 = raw & (cur < ink_limit) & (info["base"] > bright_min)
        if glare > 0.10:
            raw2 &= ~((cur_v > weld.glare_v) & (cur_s < weld.glare_s) & poly)
        dt = info.get("dt_region")
        if dt is None:
            dt = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
            info["dt_region"] = dt
        keep, rej = filter_diag(weld, raw2, region, info.get("grad"), dt, high_glare)
        score = float(keep.sum() / max(1, region.sum()))
        rows.append(dict(ring=r.name, gain=round(gain, 3), cur_pmed=round(cur_pmed, 1),
                         base_pmed=round(pmed0, 1), glare=round(glare, 3),
                         raw=int(raw.sum()), raw2=int(raw2.sum()),
                         line=int(keep.sum()), score=round(score, 5),
                         region=int(region.sum()),
                         rejects=";".join(f"{q['why']}({q['area']}@{q['cx']},{q['cy']})"
                                          for q in rej[:8])))
        # 拼图：base | cur | raw | line
        panels = []
        for lab, arr in (("base", info["base"]), ("cur", cur_use.astype(np.uint8)),
                         ("raw", (raw2.astype(np.uint8) * 255)),
                         ("line", (keep.astype(np.uint8) * 255))):
            p = arr if arr.dtype == np.uint8 else np.clip(arr, 0, 255).astype(np.uint8)
            p = cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)
            p = cv2.resize(p, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
            cv2.putText(p, lab, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            panels.append(p)
        row = np.hstack(panels)
        cv2.putText(row, f"{r.name} keep={int(keep.sum())} score={score:.4f}", (3, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        tiles.append(row)

    with open(os.path.join(REF, "probe_lines.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for rr in rows:
        print(f"{rr['ring']:6s} gain={rr['gain']:.3f} raw2={rr['raw2']:4d} "
              f"line={rr['line']:3d} score={rr['score']:.4f} {rr['rejects']}")
    # 每 13 环一行，拼成 4 行
    hmax = max(t.shape[0] for t in tiles)
    wmax = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, wmax - t.shape[1],
                                cv2.BORDER_CONSTANT, value=0) for t in tiles]
    rows_img = []
    for rr in range(roi.ring_rows):
        strip = tiles[rr * roi.ring_cols:(rr + 1) * roi.ring_cols]
        rows_img.append(np.hstack(strip))
    cv2.imwrite(os.path.join(REF, "probe_lines_montage.png"), np.vstack(rows_img))


if __name__ == "__main__":
    main()
