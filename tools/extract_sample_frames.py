import os
import sys

import cv2

video = sys.argv[1] if len(sys.argv) > 1 else "参考视频.mp4"
out = sys.argv[2] if len(sys.argv) > 2 else "out/_camera_compare/frames"
times = [float(x) for x in sys.argv[3:]] or [0, 5, 10, 15, 20, 26.4, 35, 45, 60, 75]
os.makedirs(out, exist_ok=True)
cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
print("size", cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
      "fps", fps, "frames", cap.get(cv2.CAP_PROP_FRAME_COUNT))
for t in times:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, frame = cap.read()
    print(t, ok, None if not ok else frame.shape)
    if ok:
        cv2.imwrite(os.path.join(out, f"t{t:05.1f}.png"), frame)
cap.release()
