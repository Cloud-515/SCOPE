"""音轨频谱对比：无吸尘(55~66s) vs 吸尘(71~80s)，找电机特征峰。"""
from __future__ import annotations

import os
import sys

import av
import numpy as np
from scipy import signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_audio():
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
    return np.concatenate(chunks), sr


def band_spectrum(audio, sr, t0, t1):
    seg = audio[int(t0 * sr):int(t1 * sr)]
    nper = 8192
    f, p = signal.welch(seg, fs=sr, nperseg=nper)
    return f, p


def main() -> int:
    audio, sr = load_audio()
    f, p_off = band_spectrum(audio, sr, 55, 66)
    _, p_on = band_spectrum(audio, sr, 71, 80)
    ratio = p_on / np.maximum(p_off, 1e-20)
    # 平滑后找 100~3000Hz 的最大比值
    mask = (f >= 80) & (f <= 3000)
    ff = f[mask]
    rr = ratio[mask]
    order = np.argsort(rr)[-20:][::-1]
    print("top ratio bins:")
    for i in order:
        print(f"  {ff[i]:7.1f} Hz  ratio={rr[i]:6.2f}  on={p_on[mask][i]:.3e} off={p_off[mask][i]:.3e}")
    # 分频带总量
    for name, lo, hi in [("low", 50, 300), ("mid", 300, 1500), ("high", 1500, 6000)]:
        m = (f >= lo) & (f < hi)
        print(name, "on/off", float(p_on[m].sum() / max(1e-20, p_off[m].sum())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
