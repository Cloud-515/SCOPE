"""按时间点抽取整帧或裁剪区域，用于人工查看画面细节。

用法:
    python tools/grab.py 26.4 50.0 73.5                 # 抽整帧到 frames/grab/
    python tools/grab.py 26.4 --crop 0,200,1920,700     # 抽指定时间并裁剪区域(x,y,w,h)
"""
import os
import sys
import cv2

VIDEO = "参考视频.mp4"
OUT_DIR = "frames/grab"


def main() -> None:
    args = sys.argv[1:]
    crop = None
    if "--crop" in args:
        i = args.index("--crop")
        crop = [int(v) for v in args[i + 1].split(",")]
        args = args[:i] + args[i + 2:]
    os.makedirs(OUT_DIR, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO)
    for a in args:
        t = float(a)
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            print(f"{t}s 读取失败")
            continue
        if crop:
            x, y, w, h = crop
            frame = frame[y:y + h, x:x + w]
        path = os.path.join(OUT_DIR, f"t{t:07.2f}s" + ("_crop" if crop else "") + ".jpg")
        scale = 1.0
        if frame.shape[1] > 1600:
            scale = 1600 / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        print(f"写入 {path}  size={frame.shape[1]}x{frame.shape[0]} scale={scale:.3f}")
    cap.release()


if __name__ == "__main__":
    main()
