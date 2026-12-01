"""P1 焊环 v2 验证：逐帧喂检测器，出时间线、状态统计和关键环的差分/线证据图。"""
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.config.store import ConfigStore
from scope.detectors import WeldMarkDetector
from scope.roi import RoiConfig
from scope.tracking import SceneTracker

VIDEO = "参考视频.mp4"
REF_T = 15.0
END_T = 89.0
PICK = ["R0C0", "R0C6", "R1C0", "R2C5", "R3C4", "R3C12"]
SNAP_T = [34, 42, 50, 58, 64, 72, 80, 86]
OUT = os.path.join("frames", "_diag", "p1_weld")
CSV = os.path.join("out", "p1_weld_signals.csv")
PLOT = os.path.join("frames", "_diag", "p1_weld_timeline.png")


def ensure():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs("out", exist_ok=True)


def draw_overlay(rect, roi, weld, t):
    img = rect.copy()
    idx = {r.name: i for i, r in enumerate(roi.rings)}
    for r in roi.rings:
        i = idx[r.name]
        poly = cv2.perspectiveTransform(np.float32(r.quad).reshape(-1, 1, 2),
                                        roi.H_board).reshape(-1, 2)
        st = weld.states[i]
        col = (60, 220, 60) if st.marked else ((0, 180, 255) if st.contact else (80, 80, 235))
        cv2.polylines(img, [np.int32(np.round(poly))], True, col, 2 if st.marked else 1,
                      cv2.LINE_AA)
        if r.name in PICK:
            x, y = poly.mean(axis=0)
            cv2.putText(img, "%s %s %.3f" % (r.name, st.state, st.line_ratio),
                        (int(x) - 60, int(y) - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                        (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "t=%.1fs marked=%d/%d" % (t, weld.marked_count, len(weld.states)),
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2, cv2.LINE_AA)
    return img


def save_ring_montage(weld, roi, name, t):
    idx = {r.name: i for i, r in enumerate(roi.rings)}
    i = idx[name]
    base = weld._last_base[i]
    if base is None:
        base = weld._base_img[i]
    cur = weld._last_cur[i]
    diff = weld._last_diff[i]
    line = weld._last_line[i]
    raw = weld._last_raw[i]
    pad = weld._last_pad[i]
    ev = weld._evidence[i]
    if base is None or cur is None:
        return
    panels = []
    panels.append(("base", base))
    panels.append(("cur", cur))
    panels.append(("diff", np.clip(diff, 0, 90) * (255.0 / 90.0) if diff is not None else base))
    panels.append(("raw", (raw.astype(np.uint8) * 255) if raw is not None else base))
    panels.append(("pad", (pad.astype(np.uint8) * 255) if pad is not None else base))
    panels.append(("line", (line.astype(np.uint8) * 255) if line is not None else base))
    panels.append(("evidence", (np.clip(ev, 0, 1) * 255).astype(np.uint8) if ev is not None
                   else np.zeros_like(base, dtype=np.uint8)))
    tiles = []
    for label, arr in panels:
        a = arr if arr.dtype == np.uint8 else np.clip(arr, 0, 255).astype(np.uint8)
        if a.ndim == 2:
            a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        a = cv2.resize(a, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
        cv2.putText(a, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
                    cv2.LINE_AA)
        tiles.append(a)
    montage = np.hstack(tiles)
    cv2.imwrite(os.path.join(OUT, "ring_%s_%d.png" % (name, t)), montage)


def run():
    ensure()
    store = ConfigStore("config")
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    weld = WeldMarkDetector(roi, align=0, unmark_on_loss=0, persist_frames=5,
                            quiet_s=0.25, verify_s=0.6, evid_min=0.0015,
                            keep_debug=1)
    print("rings", len(weld.states), "geom ok", sum(g is not None for g in weld._geom))

    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(REF_T * fps))
    end_idx = int(round(END_T * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    assert ok
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)

    snap = set(int(round(t * fps)) for t in SNAP_T)
    rows = []
    idx = ref_idx
    while idx < end_idx:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        t = idx / fps
        rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
        hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        weld.update(rect, t=t, gray=gray, hsv=hsv, active=True)

        if idx % 15 == 0 or idx in snap:
            counts = {s: 0 for s in ("idle", "contact", "verify", "marked")}
            for st in weld.states:
                counts[st.state] = counts.get(st.state, 0) + 1
            rows.append([t, weld.marked_count, counts["idle"], counts["contact"],
                         counts["verify"], counts["marked"]] + [
                "%.4f" % weld.states[i].line_ratio for i in
                [next(j for j, r in enumerate(roi.rings) if r.name == n) for n in PICK]
            ])
        if idx in snap:
            tt = int(round(t))
            cv2.imwrite(os.path.join(OUT, "overlay_%d.png" % tt), draw_overlay(rect, roi, weld, t))
            for name in PICK:
                save_ring_montage(weld, roi, name, tt)
            if 86 == tt:
                for dbg_name in ("R0C6", "R1C0", "R3C4"):
                    j = next(j for j, r in enumerate(roi.rings) if r.name == dbg_name)
                    raw = weld._last_raw[j]
                    pad = weld._last_pad[j]
                    ln = weld._last_line[j]
                    if raw is None or pad is None:
                        continue
                    dm = (weld._last_diff[j] > 30).astype(np.uint8)
                    n2, lab2, st2, c2 = cv2.connectedComponentsWithStats(dm, 8)
                    order = np.argsort(-st2[1:, cv2.CC_STAT_AREA])[:4] + 1
                    print("%s debug: pad=%d raw=%d line=%d noise=%.0f" % (
                        dbg_name, int(pad.sum()), int(raw.sum()), int(ln.sum()),
                        float(weld._noise[j])))
                    for k in order:
                        comp = lab2 == k
                        cur_m = float(weld._last_cur[j][comp].mean())
                        base_m = float(weld._last_base[j][comp].mean())
                        print("  d>30 area=%d padfrac=%.2f cur=%.0f base=%.0f d=%.0f" % (
                            st2[k, cv2.CC_STAT_AREA], float(pad[comp].mean()),
                            cur_m, base_m, base_m - cur_m))
            print("t=%4.1f marked=%2d  %s" % (
                t, weld.marked_count,
                " ".join("%s=%s/%.3f" % (n, weld.states[next(j for j, r in enumerate(roi.rings)
                                                          if r.name == n)].state,
                                         weld.states[next(j for j, r in enumerate(roi.rings)
                                                          if r.name == n)].line_ratio)
                         for n in PICK)))
        idx += 1
    cap.release()

    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "marked", "idle", "contact", "verify", "marked_n"] + PICK)
        w.writerows(rows)
    print("csv ->", CSV)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        arr = np.array([[float(x) for x in row[:2]] for row in rows])
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(arr[:, 0], arr[:, 1], color="#d62728", label="marked rings")
        ax.axvline(34, color="gray", ls="--", lw=1, label="manual marking starts ~34s")
        ax.set_ylim(0, 53)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("marked rings")
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(PLOT, dpi=120)
        print("plot ->", PLOT)
        for t in (34, 42, 50, 58, 64, 72, 80, 86):
            sel = [r for r in rows if abs(float(r[0]) - t) < 0.1]
            if sel:
                print("t=%d marked=%d" % (t, int(sel[0][1])))
    except Exception as exc:  # noqa: BLE001
        print("plot failed:", exc)


if __name__ == "__main__":
    run()
