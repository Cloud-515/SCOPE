"""697Hz 电机音能量包络：确认吸尘器启停时刻。"""
from __future__ import annotations

import os
import sys

import av
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def goertzel(x, f, sr):
    n = len(x)
    k = int(round(n * f / sr))
    w = 2.0 * np.pi * k / n
    c = 2.0 * np.cos(w)
    s0 = s1 = s2 = 0.0
    for v in x:
        s0 = float(v) + c * s1 - s2
        s2, s1 = s1, s0
    return s1 * s1 + s2 * s2 - c * s1 * s2


def main() -> int:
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
    vals = []
    for i in range(len(audio) // win):
        x = audio[i * win:(i + 1) * win]
        e = goertzel(x, 697.0, sr) / max(1, len(x))
        vals.append(e)
    vals = np.array(vals)
    base = float(np.median(vals[:400]))          # 0~40s
    print("base", base)
    for i in range(550, 890):
        t = i * 0.1
        if i % 5 == 0:
            print(f"{t:5.1f}s e={vals[i]:.3e} x{vals[i] / max(1e-20, base):6.1f}")
    # 找首次 > 8x 并持续 0.3s 的时刻
    on = vals > base * 8.0
    run = 0
    for i, b in enumerate(on):
        run = run + 1 if b else 0
        if run >= 3:
            print("onset", (i - 2) * 0.1)
            break
    # 找最后一次连续 on 的结束
    last = -1
    run = 0
    for i, b in enumerate(on):
        if b:
            last = i
    print("last on", last * 0.1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
