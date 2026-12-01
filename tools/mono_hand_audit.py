"""模块级审计：HandTarget 在彩色 vs 灰度帧上的差异。

按时间顺序喂帧，让 MOG2 前景/时序关联正常工作；只在采样时刻打印。
用法：python tools/mono_hand_audit.py 参考视频.mp4 [采样秒...]
"""
from __future__ import annotations

import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.targets import HandTarget  # noqa: E402

video = sys.argv[1] if len(sys.argv) > 1 else "参考视频.mp4"
samples = sorted(float(x) for x in sys.argv[2:]) or [26.4, 30, 35, 40, 45, 50, 55, 60, 65, 70]
t0 = max(0.0, min(samples) - 5.0)
t1 = min(samples) + 1.0 if len(samples) == 1 else max(samples) + 0.5

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
print(f"{video} fps={fps:.2f}  run {t0:.1f}~{t1:.1f}s")
color = HandTarget({"mono": 0, "half_res": 1})
mono = HandTarget({"mono": 1, "half_res": 1})
try:
    with open("config/roi.json", encoding="utf-8") as f:
        board = json.load(f)["roi_main_board"]["quad"]
    mono.set_work_area(board)
except Exception as exc:  # noqa: BLE001
    print("work area not set:", exc)

cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t0 * fps)))
i = 0
print(f"{'t':>5} | {'color':>5} {'mono':>5} | color positions -> mono positions")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = t0 + i / fps
    if t > t1:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mono_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def run(target, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        pos = target.update(img, hsv, g, t)
        return [tuple(round(v, 1) for v in p) for p in pos]

    pc = run(color, frame)
    pm = run(mono, mono_bgr)
    if any(abs(t - s) < 0.5 / fps for s in samples):
        print(f"{t:5.1f} | {len(pc):5d} {len(pm):5d} | {pc} -> {pm}")
    i += 1
cap.release()
