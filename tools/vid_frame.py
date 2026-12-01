"""从视频中抽取指定时刻的帧（用于查看渲染结果）。"""
import sys

import cv2

src = sys.argv[1]
times = [float(v) for v in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["1.0"])]
out = sys.argv[3] if len(sys.argv) > 3 else "frames/vid_frame.jpg"

cap = cv2.VideoCapture(src)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"{src}: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
      f"{fps:.2f}fps {n} 帧")
for i, t in enumerate(times):
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, int(t * fps)))
    ok, f = cap.read()
    if not ok:
        print(f"  取帧失败 t={t}")
        continue
    path = out if len(times) == 1 else out.replace(".", f"_{i}.")
    cv2.imwrite(path, f, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"  t={t}s -> {path}")
cap.release()
