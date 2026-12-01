"""诊断 f=2385：如果放宽模板搜索窗，现有姿态模板能不能匹配上并给出尖端。"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scope.tool_profile import ToolProfile  # noqa: E402

prof = ToolProfile.load(os.path.join(ROOT, "config", "tools", "vacuum.json"))
tpl_path = prof.template_profile
print("template profile", tpl_path)
data = json.load(open(tpl_path, encoding="utf-8-sig"))
tpls = data.get("templates") or data
print("templates", len(tpls))

cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 2385)
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit("read failed")

band = (1576.46, 469.74)
x0, y0, x1, y1 = 1250, 300, 1920, 900
search = frame[y0:y1, x0:x1]
for t in tpls:
    timg = cv2.imdecode(np.fromfile(os.path.join(os.path.dirname(tpl_path), t["image"]),
                                    np.uint8), cv2.IMREAD_COLOR)
    tmask = cv2.imdecode(np.fromfile(os.path.join(os.path.dirname(tpl_path), t["mask"]),
                                     np.uint8), cv2.IMREAD_GRAYSCALE)
    t["img"], t["mask"] = timg, tmask
    if timg.shape[0] > search.shape[0] or timg.shape[1] > search.shape[1]:
        print("skip big", t.get("id"), timg.shape)
        continue
    res = cv2.matchTemplate(search, timg, cv2.TM_CCORR_NORMED,
                            mask=tmask if tmask is not None else None)
    _mn, mx, _ml, ml = cv2.minMaxLoc(res)
    bx = x0 + ml[0] + t["band_off"][0]
    by = y0 + ml[1] + t["band_off"][1]
    tipx = x0 + ml[0] + t["tip"][0]
    tipy = y0 + ml[1] + t["tip"][1]
    print(f"t{t.get('id')}: score={mx:.3f} band=({bx:.0f},{by:.0f}) "
          f"dband={np.hypot(bx-band[0],by-band[1]):.0f} "
          f"tip=({tipx:.0f},{tipy:.0f})")
