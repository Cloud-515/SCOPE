import cv2

c = cv2.VideoCapture("参考视频.mp4")
for i in [780, 800, 850, 880, 900, 920, 950, 1000, 1200]:
    c.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, f = c.read()
    if not ok:
        print(i, None)
        continue
    d = int((f[:, :, 2].astype(int) - f[:, :, 0]).max())
    print(i, "maxRB", d, "mean", f.mean(axis=(0, 1)))
c.release()
