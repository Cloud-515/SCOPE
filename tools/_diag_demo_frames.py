"""从演示视频抽取带热力图的帧，观察热区与实际吸尘头的位置关系。"""
import os
import cv2

VIDEO = "out/scope_demo.mp4"
OUT = os.path.join("frames", "_diag")

cap = cv2.VideoCapture(VIDEO)
print("opened", cap.isOpened())
print("fps", cap.get(cv2.CAP_PROP_FPS), "frames", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
for t in (50, 60, 70, 80):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, f = cap.read()
    if ok:
        p = os.path.join(OUT, "demo_%d.jpg" % t)
        print("write", p, cv2.imwrite(p, f))
    else:
        print("read fail", t)
cap.release()
