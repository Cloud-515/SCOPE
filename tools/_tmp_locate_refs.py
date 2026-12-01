"""在视频里定位参考截图的来源帧（灰度模板匹配，抽样帧）。"""
import glob
import os

import cv2
import numpy as np

VIDEO = "参考视频.mp4"
REF = "视频内拧螺丝参考"
OUT = "out/screw_diag/locate"
os.makedirs(OUT, exist_ok=True)

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
step = 5
frames = list(range(0, total, step))
results = {os.path.basename(p): (-1, None, None) for p in glob.glob(os.path.join(REF, "*.png"))}
tpls = {}
for path in glob.glob(os.path.join(REF, "*.png")):
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        print("cannot read", path)
        continue
    if im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
    tpls[path] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

for k, idx in enumerate(frames):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    if not ok:
        break
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    for path, tp in tpls.items():
        if tp.shape[0] >= g.shape[0] or tp.shape[1] >= g.shape[1]:
            continue
        res = cv2.matchTemplate(g, tp, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        name = os.path.basename(path)
        if score > results[name][0]:
            results[name] = (float(score), idx / fps, (loc[0], loc[1]))
    if k % 50 == 0:
        print("scanned", k, "/", len(frames))

cap.release()
for name, (score, t, loc) in sorted(results.items()):
    print(f"{name}: score={score:.3f} t={t} loc={loc}")
