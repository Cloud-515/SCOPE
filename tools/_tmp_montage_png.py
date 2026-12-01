import cv2
import os
import sys

src = sys.argv[1] if len(sys.argv) > 1 else "out/screw_diag/montage_probe.mp4"
outdir = sys.argv[2] if len(sys.argv) > 2 else "out/screw_diag/frames"
os.makedirs(outdir, exist_ok=True)
cap = cv2.VideoCapture(src)
fps = cap.get(cv2.CAP_PROP_FPS) or 6.0
i = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    if i % 4 == 0:
        cv2.imwrite(os.path.join(outdir, f"m{i:04d}_t{i / fps:.1f}s.png"), f)
    i += 1
cap.release()
print("saved", len(os.listdir(outdir)), "frames, video frames", i, "fps", fps)
