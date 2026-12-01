# -*- coding: utf-8 -*-
"""HUD 单测：构造“远长边有 2 处贴纸 / 近长边已撕好”的状态，画一帧看是否正常。"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scope.detectors import StickerState            # noqa: E402
from scope.hud import Hud                            # noqa: E402
from scope.roi import RoiConfig                      # noqa: E402


class FakeTracker:
    def ref_to_frame_matrix(self):
        return np.eye(3, dtype=np.float64)

    def ref_points_to_frame(self, pts):
        return np.asarray(pts, np.float32)


roi = RoiConfig.load(os.path.join(ROOT, "config", "roi.json"))
print("贴纸带:", [e.name for e in roi.long_sticker], "rect:", [e.rect_in(roi.H_board)
                                                               for e in roi.long_sticker])
hud = Hud(roi)
frame = np.full((1080, 1920, 3), 40, np.uint8)

far = StickerState("远长边", count=2, area=1200, present=True, seen=True,
                   boxes=[(300, 30, 62, 24, 1200), (800, 28, 58, 22, 1100)])
near = StickerState("近长边", count=0, done=True)
state = type("S", (), {"rows": [], "finished": False, "current": "", "current_name": "",
                       "time": 0.0, "ng_count": 0})()
hud.draw_overlay(frame, FakeTracker(), [], [], [], state,
                 sticker_states=[far, near])
out = os.path.join(ROOT, "out", "_sticker_e2e", "hud_present.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
cv2.imwrite(out, frame)
print("saved", out)
