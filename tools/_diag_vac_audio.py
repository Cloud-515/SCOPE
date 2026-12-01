"""分析参考视频的音轨：按 0.1s 统计 RMS 与频带能量，找吸尘器启停时刻。"""
from __future__ import annotations

import os
import sys

import av
import numpy as np
from scipy import signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    path = os.path.join(ROOT, "参考视频.mp4")
    container = av.open(path)
    astream = None
    for s in container.streams:
        print("stream", s.type, getattr(s, "codec_context", None)
              and s.codec_context.name, s.duration, s.time_base)
        if s.type == "audio":
            astream = s
    if astream is None:
        print("no audio stream")
        return 1
    sr = astream.codec_context.sample_rate
    print("audio sr", sr, "channels", astream.codec_context.channels)
    chunks = []
    for frame in container.decode(astream):
        arr = frame.to_ndarray()
        if arr.ndim == 2:
            arr = arr.mean(axis=0)
        chunks.append(arr.astype(np.float32))
    container.close()
    audio = np.concatenate(chunks)
    print("samples", len(audio), "dur", len(audio) / sr)
    win = int(0.1 * sr)
    n = len(audio) // win
    rms = []
    bands = []
    for i in range(n):
        seg = audio[i * win:(i + 1) * win]
        rms.append(float(np.sqrt(np.mean(seg ** 2))))
        f, p = signal.welch(seg, fs=sr, nperseg=min(1024, len(seg)))
        low = float(p[(f >= 50) & (f < 300)].sum())
        mid = float(p[(f >= 300) & (f < 1500)].sum())
        high = float(p[(f >= 1500) & (f < 6000)].sum())
        bands.append((low, mid, high))
    rms = np.array(rms)
    bands = np.array(bands)
    base = np.median(rms[:int(40 / 0.1)])
    print("baseline rms", base)
    for i in range(int(40 / 0.1), n):
        t = i * 0.1
        if abs(t - round(t)) < 1e-6 and int(round(t)) % 1 == 0:
            r = rms[i]
            lo, mi, hi = bands[i]
            print(f"[{t:5.1f}s] rms={r:.5f} x{r / max(1e-9, base):5.2f} "
                  f"low={lo:.3e} mid={mi:.3e} high={hi:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
