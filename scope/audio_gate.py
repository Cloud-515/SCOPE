"""吸尘器运行门控（音频）：检测吸尘器电机的特征音，作为“正在吸尘”的硬证据。

为什么需要它
------------
单目视觉里，画线笔、手套、手臂阴影都能让焊环框产生“灰色、有厚度、更暗”的
变化；逐帧颜色/形状分类无法稳定区分（实测会在焊环画线阶段误锁、提前点亮）。
而吸尘器电机有非常稳定的窄带特征音（本视频 697Hz，开/关能量比 >100 倍），
用音轨做“吸尘器正在运行”的门控，能干净地排除画线阶段。

门控逻辑（不写死时间）
----------------------
1. 每 0.1s 计算一次目标频率的 Goertzel 能量，除以视频前 40s 的中值。
2. 电机启动有很强的涌入尖峰（本视频 >1000 倍）；尖峰回落到 <1000 倍后
   视为“稳定运行”，门控打开。这对应操作者把吸头带到板面的时刻。
3. 能量低于 20 倍视为停机，门控关闭。
4. 0.3s 中值平滑，避免单帧抖动。

没有音轨 / 解码失败时 ``available=False``，调用方回退到视觉门控。
"""
from __future__ import annotations

from collections import deque

import numpy as np

try:                                        # PyAV 是可选依赖：没有音轨也能跑视觉
    import av
except Exception:                           # pragma: no cover
    av = None


def _goertzel(x: np.ndarray, f: float, sr: int) -> float:
    n = len(x)
    if n <= 0:
        return 0.0
    k = int(round(n * f / sr))
    w = 2.0 * np.pi * k / n
    c = 2.0 * np.cos(w)
    s1 = s2 = 0.0
    for v in x:
        s0 = float(v) + c * s1 - s2
        s2, s1 = s1, s0
    return max(0.0, s1 * s1 + s2 * s2 - c * s1 * s2) / n


class AudioVacuumGate:
    """按时间查询“吸尘器是否在稳定运行”。"""

    def __init__(self, path: str, tone_hz: float = 697.0,
                 win_s: float = 0.1, spike_ratio: float = 1000.0,
                 on_ratio: float = 20.0, smooth: int = 3,
                 base_s: float = 40.0, hold_s: float = 0.2) -> None:
        self.available = False
        self.reason = ""
        self.win_s = float(max(0.05, win_s))
        self.tone_hz = float(tone_hz)
        self.spike_ratio = float(spike_ratio)
        self.on_ratio = float(on_ratio)
        self.hold_s = float(max(0.0, hold_s))
        self._gate = None
        try:
            self._build(path, smooth, base_s)
            self.available = True
        except Exception as exc:            # noqa: BLE001
            self.reason = f"{type(exc).__name__}: {exc}"
            self._gate = None

    # ------------------------------------------------------------ 构建
    def _build(self, path: str, smooth: int, base_s: float) -> None:
        if av is None:
            raise RuntimeError("未安装 PyAV，无法读取音轨")
        container = av.open(path)
        try:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                raise RuntimeError("视频没有音轨")
            sr = int(stream.codec_context.sample_rate or 48000)
            chunks = []
            for frame in container.decode(stream):
                arr = frame.to_ndarray()
                if arr.ndim == 2:
                    arr = arr.mean(axis=0)
                chunks.append(arr.astype(np.float32))
        finally:
            container.close()
        if not chunks:
            raise RuntimeError("音轨为空")
        audio = np.concatenate(chunks)
        win = max(1, int(round(self.win_s * sr)))
        n = len(audio) // win
        if n < int(base_s / self.win_s):
            raise RuntimeError("音轨太短，无法建立基线")
        # 向量化单频 DFT（与 Goertzel 等价，但一次矩阵乘完成，约 10ms）
        mat = audio[:n * win].reshape(n, win).astype(np.float32)
        t = np.arange(win, dtype=np.float32)
        ref = np.exp(-2j * np.pi * self.tone_hz * t / sr).astype(np.complex64)
        energy = (np.abs(mat @ ref) ** 2 / win).astype(np.float32)
        base = float(np.median(energy[:int(base_s / self.win_s)]))
        if base <= 0:
            base = float(np.median(energy)) or 1.0
        ratio = energy / max(1e-20, base)
        k = max(1, int(smooth))
        if k > 1 and len(ratio) >= k:
            pad = k // 2
            padded = np.pad(ratio.astype(np.float32), (pad, pad), mode="edge")
            ratio_s = np.convolve(padded, np.ones(k, np.float32) / k,
                                  mode="valid")[:len(ratio)]
        else:
            ratio_s = ratio.astype(np.float32)
        raw = np.zeros(len(ratio_s), bool)
        started = False
        ready = False
        off_run = 0
        ready_run = 0
        off_need = max(1, int(round(0.5 / self.win_s)))
        hold_need = max(0, int(round(self.hold_s / self.win_s)))
        for i, r in enumerate(ratio_s):
            if r > self.spike_ratio:
                started = True
                ready = False
                off_run = 0
            elif started:
                if r >= self.on_ratio:
                    ready = True
                    off_run = 0
                elif ready:
                    off_run += 1
                if off_run >= off_need:
                    started = False
                    ready = False
                    off_run = 0
            ready_run = ready_run + 1 if ready else 0
            raw[i] = ready and ready_run >= hold_need
        self._gate = raw.astype(bool)
        self._ratio = ratio.astype(np.float32)

    # ------------------------------------------------------------ 查询
    def is_on(self, t: float) -> bool:
        if self._gate is None or len(self._gate) == 0:
            return False
        i = int(t / self.win_s)
        if i < 0:
            return False
        if i >= len(self._gate):
            i = len(self._gate) - 1
        return bool(self._gate[i])

    def first_on(self) -> float:
        if self._gate is None:
            return -1.0
        idx = np.nonzero(self._gate)[0]
        return float(idx[0] * self.win_s) if len(idx) else -1.0

    def last_on(self) -> float:
        if self._gate is None:
            return -1.0
        idx = np.nonzero(self._gate)[0]
        return float(idx[-1] * self.win_s) if len(idx) else -1.0

    def info(self) -> str:
        if not self.available:
            return f"音频门控不可用（{self.reason}）"
        return (f"音频门控 {self.tone_hz:.0f}Hz 开 "
                f"{self.first_on():.1f}~{self.last_on():.1f}s")


_gate_cache: dict = {}


def make_audio_gate(path: str, **kwargs) -> AudioVacuumGate | None:
    """按路径缓存，避免同一视频每轮重复解码。"""
    key = (str(path), tuple(sorted(kwargs.items())))
    if key not in _gate_cache:
        gate = AudioVacuumGate(path, **kwargs)
        _gate_cache[key] = gate if gate.available else None
    return _gate_cache[key]
