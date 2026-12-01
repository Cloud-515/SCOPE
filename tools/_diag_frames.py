"""抽取关键帧到 frames/_diag（ASCII 路径，避免中文路径写盘问题）。"""
import os
import cv2

VIDEO = "参考视频.mp4"
OUT = os.path.join("frames", "_diag")

def main():
    os.makedirs(OUT, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO)
    print("opened", cap.isOpened())
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print("fps", fps, "frames", n)
    for t in (34, 42, 50, 58, 64, 72, 80, 86):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        print("read", t, ok)
        if ok:
            p = os.path.join(OUT, "f%d.jpg" % int(t))
            print("write", p, cv2.imwrite(p, frame))
    cap.release()

if __name__ == "__main__":
    main()
