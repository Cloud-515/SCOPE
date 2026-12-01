"""逐环真值：每环“划线前 / 划线后”的图像、秒数、帧号，并与检测器点亮时刻对比。

原理
----
1. 用 24s（无墨）→66s（全画完）学出每环“新画上去的线”掩膜（黑帽增量+基线差分）。
2. 整段视频按生产 CL01 标定逐帧矫正；对每环做梯度模板局部对齐后，量线掩膜
   与焊盘亮区的灰度差，得到“线对比度”——和检测器独立。
3. 状态机：干净→起笔（连续 3 帧超阈值）→稳定（连续 8 帧更高阈值），
   输出 before（起笔前最干净帧）、touch（起笔）、stable/after（手离开后稳定帧）。
4. 同一次回放里记录检测器真正 marked 的帧，输出提前/准点/滞后。

输出 out/_weld_truth/
  rings.csv                     每环时间/帧号/检测器时刻/偏差
  before/<ring>.png after/<ring>.png
  montage_rowN.png              分行前后对比拼图
  line_templates.png            66s 线模板校验图
"""
from __future__ import annotations

import csv
import os
import sys
from collections import deque

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from app.services.engine import EnginePipeline  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402

REF = os.path.join(ROOT, "out", "_weld_cl01")
OUT = os.path.join(ROOT, "out", "_weld_truth")
ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))


def grad(img):
    gx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def tm_shift(base_grad, cur, r=6):
    """当前 crop 相对 base 的整数平移（base→cur）。"""
    ig = grad(cur)
    ip = cv2.copyMakeBorder(ig, r, r, r, r, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(ip, base_grad, cv2.TM_CCOEFF_NORMED)
    _, sc, _, loc = cv2.minMaxLoc(res)
    if sc < 0.25 or float(res[r, r]) >= sc - 0.02:
        return 0, 0
    return loc[0] - r, loc[1] - r


def keep_line_components(cand, poly, pad_dil=None):
    """只留细线连通域，返回掩膜；有焊盘亮区时只保留落在焊盘上的线。"""
    keep = np.zeros_like(cand, bool)
    n, lab, st, cent = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
    for k in range(1, n):
        x, y, bw, bh, area = st[k]
        length = max(bw, bh)
        thick = area / max(1.0, length)
        if area < 4 or length < 3 or length > 50 or thick < 0.8 or thick > 7:
            continue
        ix, iy = int(round(cent[k][0])), int(round(cent[k][1]))
        if not (0 <= ix < cand.shape[1] and 0 <= iy < cand.shape[0]):
            continue
        if not poly[iy, ix]:
            continue
        comp = (lab[y:y + bh, x:x + bw] == k)
        if pad_dil is not None and not (comp & pad_dil[y:y + bh, x:x + bw]).any():
            continue
        if cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3).max() > 5.6:
            continue
        keep[y:y + bh, x:x + bw] |= comp
    return keep


def build_templates(roi, geom, gray24, gray66):
    out = []
    for i, g in enumerate(geom):
        x0, y0, x1, y1 = g["x0"], g["y0"], g["x1"], g["y1"]
        poly = g["poly"]
        ba = gray24[y0:y1, x0:x1]
        bb = gray66[y0:y1, x0:x1]
        bg = grad(ba)
        dx, dy = tm_shift(bg, bb, r=10)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        ba_w = cv2.warpAffine(ba, M, (ba.shape[1], ba.shape[0]),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        p85a = float(np.percentile(ba_w[poly], 85)) if poly.any() else 1.0
        p85b = float(np.percentile(bb[poly], 85)) if poly.any() else 1.0
        gain = p85b / max(1.0, p85a)
        # 焊盘亮区先算：线模板只认焊盘上的新笔迹，模块边框/环边/印刷暗记都不算
        v = cv2.cvtColor(cv2.imread(os.path.join(REF, "rect_30.5.png")),
                         cv2.COLOR_BGR2HSV)[y0:y1, x0:x1, 2]
        s = cv2.cvtColor(cv2.imread(os.path.join(REF, "rect_30.5.png")),
                         cv2.COLOR_BGR2HSV)[y0:y1, x0:x1, 1]
        pad = (v > 150) & (s < 80) & poly
        pad_dil = cv2.dilate(pad.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        base_pad_med = float(np.median(ba[pad])) if pad.any() else \
            float(np.median(ba[poly]))
        diff = ba_w.astype(np.float32) * gain - bb.astype(np.float32)
        bh = cv2.morphologyEx(bb, cv2.MORPH_BLACKHAT, ELL).astype(np.float32)
        bhb = cv2.morphologyEx(ba_w, cv2.MORPH_BLACKHAT, ELL).astype(np.float32)
        expected = ba_w.astype(np.float32) * gain
        # 基线在该处必须是亮的焊盘：排除本来就暗的印刷中心记号
        base_bright = ba_w > 0.80 * base_pad_med
        bg_w = grad(ba_w)
        base_safe = (ba_w <= 245) & (bg_w < 30)
        cand_all = ((bh - bhb * gain > 25) & (diff > 12)
                    & (bb < 0.97 * expected) & (expected > 60) & poly)
        cand = cand_all & base_bright & base_safe
        q = cv2.perspectiveTransform(
            np.asarray(roi.rings[i].quad, np.float32).reshape(-1, 1, 2),
            roi.H_board).reshape(-1, 2) - np.array([x0, y0], np.float32)
        line = keep_line_components(cand, poly, pad_dil)
        if not line.any():
            line = keep_line_components(cand_all, poly, pad_dil)
        if not line.any():
            line = keep_line_components(cand_all, poly, None)
        if not line.any():
            line = cand_all & pad_dil
        line_d = cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        pad_ring = pad & ~line_d
        if pad_ring.sum() < 30:
            pad_ring = poly & ~line_d
        ys, xs = np.nonzero(line)
        yp, xp = np.nonzero(pad_ring)
        if len(ys) == 0:
            out.append({
                "i": i, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "poly": poly,
                "quad": q, "base_grad": bg, "line": line, "pad_ring": pad_ring,
                "ys": ys, "xs": xs, "yp": yp, "xp": xp,
                "base_pad_med": base_pad_med, "base_contrast": 0.0,
                "exp_abs": 999.0,
            })
            continue
        base_line = float(np.percentile(ba[ys, xs], 20))
        base_contrast = base_pad_med - base_line
        # 66s 对齐后量一遍，得到该环“画完后”的绝对对比度（灰度计数）作为阈值
        H, W = bb.shape
        yp_s = np.clip(yp + dy, 0, H - 1)
        xp_s = np.clip(xp + dx, 0, W - 1)
        ys_s = np.clip(ys + dy, 0, H - 1)
        xs_s = np.clip(xs + dx, 0, W - 1)
        exp_pad = float(np.median(bb[yp_s, xp_s])) if len(yp) else base_pad_med
        exp_line = float(np.percentile(bb[ys_s, xs_s], 20))
        scale66 = exp_pad / max(1.0, base_pad_med)
        exp_abs = max(12.0, (exp_pad - exp_line) - base_contrast * scale66)
        out.append({
            "i": i, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "poly": poly,
            "quad": q,
            "base_grad": bg, "line": line, "pad_ring": pad_ring,
            "ys": ys, "xs": xs, "yp": yp, "xp": xp,
            "base_pad_med": base_pad_med,
            "base_contrast": base_contrast,
            "exp_abs": exp_abs,
        })
    return out


def save_line_templates(roi, tmpl, gray66, path):
    tiles = []
    for t in tmpl:
        x0, y0, x1, y1 = t["x0"], t["y0"], t["x1"], t["y1"]
        crop = cv2.cvtColor(gray66[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
        crop[t["line"]] = (0, 0, 255)
        crop = cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        cv2.putText(crop, f"{roi.rings[t['i']].name} exp={t['exp_abs']:.0f}",
                    (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tiles.append(crop)
    h = max(x.shape[0] for x in tiles)
    w = max(x.shape[1] for x in tiles)
    tiles = [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, w - x.shape[1],
                                cv2.BORDER_CONSTANT, value=0) for x in tiles]
    rows = []
    for rr in range(roi.ring_rows):
        rows.append(np.hstack(tiles[rr * roi.ring_cols:(rr + 1) * roi.ring_cols]))
    cv2.imwrite(path, np.vstack(rows))


def label_crop(crop, text, shift, quad):
    img = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    p = np.asarray(quad, np.int32) + np.array([shift[0], shift[1]], np.int32)
    cv2.polylines(img, [p], True, (0, 220, 0), 1)
    img = cv2.resize(img, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    cv2.putText(img, text, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 255, 255), 1, cv2.LINE_AA)
    return img


def main() -> None:
    os.makedirs(os.path.join(OUT, "before"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "after"), exist_ok=True)
    a = cv2.imread(os.path.join(REF, "rect_30.5.png"))
    if a is None:
        a = cv2.imread(os.path.join(REF, "rect_24.png"))
    b = cv2.imread(os.path.join(REF, "rect_66.png"))
    gray24 = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gray66 = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)

    store = ConfigStore(os.path.join(ROOT, "config"))
    pipe = EnginePipeline(store.load_station("ST01"), store.load_recipe("RP01"),
                          store.load_calibration("CL01"))
    weld = pipe.pipe.weld
    roi = weld.roi
    geom = weld._geom
    tmpl = build_templates(roi, geom, gray24, gray66)
    save_line_templates(roi, tmpl, gray66, os.path.join(OUT, "line_templates.png"))
    print("templates ready", sum(1 for t in tmpl if t["line"].any()), "/52")
    if len(sys.argv) > 1 and sys.argv[1] == "templates":
        return

    n = len(tmpl)
    buf = [deque(maxlen=45) for _ in range(n)]
    state = [dict(clean=0, hit=0, touch_t=None, hit_start=None,
                  stable=0, stable_t=None, done_before=False, done_after=False,
                  before=None, after=None, after_at=None,
                  last_clean=None) for _ in range(n)]
    det_mark_t = [None] * n
    det_mark_at = [None] * n
    global_events = 0
    fps = pipe.pipe.fps
    pipe.seek(0)
    total = int(float(sys.argv[1]) * fps) if len(sys.argv) > 1 else int(88 * fps)
    t0 = 0.0
    for idx in range(total):
        ok, frame = pipe.read()
        if not ok:
            break
        t = idx / fps
        pipe.track(frame)
        det = pipe.detect(frame, t)
        if t < 30.5:                       # 只标定 s4 之后的划线
            continue
        rect = det["rect"]
        gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        # 先测量所有环，再统一判断“全局光照事件”（同一帧多环同时跳变）
        meas = []
        for i, tpl in enumerate(tmpl):
            if len(tpl["ys"]) == 0:
                meas.append((0.0, True, gray[:1, :1], (0, 0), 0.0))
                continue
            x0, y0, x1, y1 = tpl["x0"], tpl["y0"], tpl["x1"], tpl["y1"]
            crop = gray[y0:y1, x0:x1]
            dx, dy = tm_shift(tpl["base_grad"], crop, r=4)
            H, W = crop.shape
            ys = np.clip(tpl["ys"] + dy, 0, H - 1)
            xs = np.clip(tpl["xs"] + dx, 0, W - 1)
            yp = np.clip(tpl["yp"] + dy, 0, H - 1)
            xp = np.clip(tpl["xp"] + dx, 0, W - 1)
            pad_med = float(np.median(crop[yp, xp]))
            line_p20 = float(np.percentile(crop[ys, xs], 20))
            score = ((pad_med - line_p20)
                     - tpl["base_contrast"] * (pad_med / max(1.0, tpl["base_pad_med"])))
            occ = pad_med < 0.60 * tpl["base_pad_med"]
            buf[i].append((t, idx, crop.copy(), score, occ, (dx, dy), pad_med))
            meas.append((score, occ, crop, (dx, dy), pad_med))
        for i, st in enumerate(state):
            if det["rings"][i].marked and det_mark_t[i] is None:
                det_mark_t[i] = t
                det_mark_at[i] = det["rings"][i].marked_at
        hits = sum(1 for i, m in enumerate(meas)
                   if not m[1] and m[0] > max(0.45 * tmpl[i]["exp_abs"], 15.0))
        global_events += 1 if hits >= 12 else 0
        if t >= 32 and idx % 30 == 0:
            sample = [0, 6, 13, 25, 38, 51]
            print(f"t={t:5.1f}s hits={hits:2d} " + " ".join(
                f"{roi.rings[k].name}:{meas[k][0]:.0f}/{tmpl[k]['exp_abs']:.0f}"
                for k in sample))
        if hits >= 12:                     # 工人一次只画一个环，多环同时跳变是光照
            continue
        for i, tpl in enumerate(tmpl):
            score, occ, crop, shift, pad_med = meas[i]
            dx, dy = shift
            st = state[i]
            exp = tpl["exp_abs"]
            if occ:
                st["hit"] = 0
                continue
            if score < 8.0:
                st["clean"] += 1
                st["hit"] = 0
                st["last_clean"] = (t, idx, crop.copy(), (dx, dy), pad_med)
            elif score > max(0.45 * exp, 15.0):
                if st["hit"] == 0:
                    st["hit_start"] = t
                st["hit"] += 1
                if st["touch_t"] is None and st["clean"] >= 10 and st["hit"] >= 3:
                    st["touch_t"] = st["hit_start"]
                    # before：起笔前最近一帧干净图
                    cands = [q for q in buf[i] if q[0] < st["touch_t"] and not q[4]
                             and q[3] < 8.0]
                    pick = cands[-1] if cands else (buf[i][0] if buf[i] else None)
                    if pick is not None:
                        st["before"] = dict(t=pick[0], idx=pick[1], crop=pick[2],
                                            shift=pick[5])
                        st["done_before"] = True
                if st["touch_t"] is not None:
                    st["stable"] = st["stable"] + 1 if score > max(0.60 * exp, 20.0) else 0
                    if st["stable"] >= 8 and st["stable_t"] is None:
                        st["stable_t"] = t
            else:
                st["hit"] = 0
                st["stable"] = 0
            # 手离开后的稳定图：stable_t 之后 0.3s
            if (st["stable_t"] is not None and not st["done_after"]
                    and not occ and t >= st["stable_t"] + 0.3):
                st["after"] = dict(t=t, idx=idx, crop=crop.copy(), shift=(dx, dy))
                st["after_at"] = t
                st["done_after"] = True

    # 保存 before/after 与 CSV
    rows = []
    for i, tpl in enumerate(tmpl):
        st = state[i]
        name = roi.rings[i].name
        before = st["before"]
        after = st["after"]
        if before is not None:
            img = label_crop(before["crop"],
                             f"{name} BEFORE {before['t']:.2f}s f{before['idx']}",
                             before["shift"], tpl["quad"])
            cv2.imwrite(os.path.join(OUT, "before", f"{name}.png"), img)
        if after is not None:
            img = label_crop(after["crop"],
                             f"{name} AFTER {after['t']:.2f}s f{after['idx']}",
                             after["shift"], tpl["quad"])
            cv2.imwrite(os.path.join(OUT, "after", f"{name}.png"), img)
        touch = st["touch_t"]
        stable = st["stable_t"]
        dm = det_mark_t[i]
        rows.append({
            "ring": name,
            "before_t": round(before["t"], 2) if before else "",
            "before_frame": before["idx"] if before else "",
            "touch_t": round(touch, 2) if touch is not None else "",
            "touch_frame": int(round(touch * fps)) if touch is not None else "",
            "stable_t": round(stable, 2) if stable is not None else "",
            "stable_frame": int(round(stable * fps)) if stable is not None else "",
            "after_t": round(st["after_at"], 2) if st["after_at"] else "",
            "after_frame": after["idx"] if after else "",
            "exp_abs": round(tpl["exp_abs"], 1),
            "base_contrast": round(tpl["base_contrast"], 1),
            "det_mark_t": round(dm, 2) if dm is not None else "",
            "det_mark_frame": int(round(dm * fps)) if dm is not None else "",
            "det_marked_at": round(det_mark_at[i], 2) if det_mark_at[i] else "",
            "delta_vs_touch": round(dm - touch, 2) if dm is not None and touch is not None else "",
            "delta_vs_stable": round(dm - stable, 2) if dm is not None and stable is not None else "",
        })

    with open(os.path.join(OUT, "rings.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 分行拼图
    for rr in range(roi.ring_rows):
        tiles = []
        for r in rows[rr * roi.ring_cols:(rr + 1) * roi.ring_cols]:
            b = cv2.imread(os.path.join(OUT, "before", f"{r['ring']}.png"))
            af = cv2.imread(os.path.join(OUT, "after", f"{r['ring']}.png"))
            if b is None:
                b = np.zeros((200, 260, 3), np.uint8)
            if af is None:
                af = np.zeros((200, 260, 3), np.uint8)
            h = max(b.shape[0], af.shape[0])
            wdt = max(b.shape[1], af.shape[1])
            b = cv2.copyMakeBorder(b, 0, h - b.shape[0], 0, wdt - b.shape[1],
                                   cv2.BORDER_CONSTANT, value=0)
            af = cv2.copyMakeBorder(af, 0, h - af.shape[0], 0, wdt - af.shape[1],
                                    cv2.BORDER_CONSTANT, value=0)
            row = np.hstack([b, af])
            cv2.putText(row, f"det={r['det_mark_t']}s d_touch={r['delta_vs_touch']}",
                        (3, row.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (0, 200, 255), 1)
            tiles.append(row)
        h = max(x.shape[0] for x in tiles)
        w = max(x.shape[1] for x in tiles)
        tiles = [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, w - x.shape[1],
                                    cv2.BORDER_CONSTANT, value=0) for x in tiles]
        cv2.imwrite(os.path.join(OUT, f"montage_row{rr}.png"), np.vstack(tiles))

    early = [r for r in rows if r["delta_vs_touch"] != "" and r["delta_vs_touch"] < -0.2]
    late = [r for r in rows if r["delta_vs_touch"] != "" and r["delta_vs_touch"] > 1.0]
    miss = [r["ring"] for r in rows if r["det_mark_t"] == ""]
    lines = [f"rings={len(rows)} early={len(early)} late={len(late)} missing={miss}"]
    for r in rows:
        lines.append(f"{r['ring']:6s} before={r['before_t']:>6}s touch={r['touch_t']:>6}s "
                     f"stable={r['stable_t']:>6}s det={r['det_mark_t']:>6}s "
                     f"d_touch={r['delta_vs_touch']:>6} d_stable={r['delta_vs_stable']:>6}")
    lines.insert(1, f"global_events={global_events}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt)


if __name__ == "__main__":
    main()
