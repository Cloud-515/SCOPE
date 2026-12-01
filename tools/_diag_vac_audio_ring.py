"""验证：697Hz 电机音门控 + 环框灰管遮挡，能否把吸尘窗口限定在 70~81s。"""
from __future__ import annotations

import os
import sys
from collections import deque

import av
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.store import ConfigStore  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

BASE_T0, BASE_T1 = 62.0, 68.0
TEST_T0, TEST_T1 = 46.0, 88.0
CONFIRM = 3
MAX_NEW = 2


def goertzel(x, f, sr):
    n = len(x)
    k = int(round(n * f / sr))
    w = 2.0 * np.pi * k / n
    c = 2.0 * np.cos(w)
    s1 = s2 = 0.0
    for v in x:
        s0 = float(v) + c * s1 - s2
        s2, s1 = s1, s0
    return s1 * s1 + s2 * s2 - c * s1 * s2


def audio_gate(tone=697.0, ratio_on=8.0):
    container = av.open(os.path.join(ROOT, "参考视频.mp4"))
    stream = next(s for s in container.streams if s.type == "audio")
    sr = stream.codec_context.sample_rate
    chunks = []
    for frame in container.decode(stream):
        arr = frame.to_ndarray()
        if arr.ndim == 2:
            arr = arr.mean(axis=0)
        chunks.append(arr.astype(np.float32))
    container.close()
    audio = np.concatenate(chunks)
    win = int(0.1 * sr)
    n = len(audio) // win
    e = np.array([goertzel(audio[i * win:(i + 1) * win], tone, sr) / win
                  for i in range(n)])
    base = float(np.median(e[:int(40 / 0.1)]))
    ratio = e / max(1e-20, base)
    # 电机启动有很强的涌入尖峰；尖峰回落后才是稳定运行（≈接触板面）
    out = np.zeros(len(ratio), bool)
    started = False
    ready = False
    for i, r in enumerate(ratio):
        if r > 1000.0:
            started = True
        if started and r < 1000.0:
            ready = True
        if r < 20.0:
            started = False
            ready = False
        out[i] = ready
    # 0.3s 平滑
    k = np.ones(3) / 3.0
    sm = np.convolve(out.astype(float), k, mode="same")
    return sm > 0.5


def main() -> int:
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    rects = [r.rect_in(roi.H_board) for r in roi.rings]
    labels = [r.name for r in roi.rings]
    n = len(rects)
    acc = [[] for _ in range(n)]
    base = [None] * n
    occ = [0] * n
    visited = [False] * n
    first = {}
    gate = audio_gate()

    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    while idx < int(round(TEST_T1 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        tracker.update(frame)
        if t < BASE_T0:
            idx += 1
            continue
        rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
        hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        s_all = hsv[:, :, 1]
        v_all = hsv[:, :, 2]
        on = bool(gate[min(len(gate) - 1, int(t / 0.1))])
        if t < BASE_T1:
            for i, (x, y, w, h) in enumerate(rects):
                acc[i].append(v_all[y:y + h, x:x + w].copy())
        else:
            if base[0] is None:
                base = [np.median(np.stack(a, axis=0), axis=0).astype(np.uint8)
                        for a in acc]
                print("base ready", len(acc[0]))
            if not on:
                occ = [0] * n
                idx += 1
                continue
            hot = []
            for i, (x, y, w, h) in enumerate(rects):
                cur = v_all[y:y + h, x:x + w]
                b = base[i]
                if b.shape != cur.shape:
                    continue
                neutral = ((s_all[y:y + h, x:x + w] <= 45) &
                           (cur >= 90) & (cur <= 205))
                nfrac = float(neutral.mean())
                changed = neutral & (np.abs(cur.astype(np.float32)
                                            - b.astype(np.float32)) > 20)
                thick = 0.0
                aspect = 0.0
                if changed.any():
                    nc, _lc, sc, _cc = cv2.connectedComponentsWithStats(
                        changed.astype(np.uint8), 8)
                    best_c = None
                    for k in range(1, nc):
                        if int(sc[k, cv2.CC_STAT_AREA]) < 80:
                            continue
                        if best_c is None or sc[k, cv2.CC_STAT_AREA] > sc[best_c, cv2.CC_STAT_AREA]:
                            best_c = k
                    if best_c is not None:
                        cw = int(sc[best_c, cv2.CC_STAT_WIDTH])
                        ch = int(sc[best_c, cv2.CC_STAT_HEIGHT])
                        aspect = max(cw, ch) / max(1, min(cw, ch))
                        comp = (_lc == best_c).astype(np.uint8)
                        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 3)
                        thick = float(dist.max())
                bm = float(np.median(b))
                cm = float(np.median(cur))
                if (thick >= 4.0 and aspect >= 1.4 and cm < bm * 0.98
                        and nfrac >= 0.55):
                    occ[i] += 1
                else:
                    occ[i] = max(0, occ[i] - 1)
                if occ[i] >= CONFIRM and not visited[i]:
                    hot.append(i)
            if len(hot) > MAX_NEW:
                for i in hot:
                    occ[i] = 0
                hot = []
            for i in hot:
                visited[i] = True
                first[labels[i]] = t
                print(f"[{t:6.2f}s] +{labels[i]:5s}")
            if abs(t - round(t)) < 1e-6 and int(round(t)) % 2 == 0:
                print(f"[{t:6.2f}s] on={on} {sum(visited)}/{n}")
        idx += 1
    cap.release()
    print("final", sum(visited), "/", n)
    print("first", sorted(first.items(), key=lambda kv: kv[1]))
    print("by81", sum(1 for v in first.values() if v <= 81.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
