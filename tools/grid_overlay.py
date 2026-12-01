"""在指定帧上叠加 100px 坐标网格，便于人工精确读取 ROI 像素坐标。"""
import os
import sys
import cv2

VIDEO = "参考视频.mp4"
OUT_DIR = "frames/grid"


def main() -> None:
    times = [float(a) for a in sys.argv[1:]] or [0.0]
    step = 100
    os.makedirs(OUT_DIR, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO)
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        overlay = frame.copy()
        for x in range(0, w, step):
            cv2.line(overlay, (x, 0), (x, h), (0, 0, 255), 1)
        for y in range(0, h, step):
            cv2.line(overlay, (0, y), (w, y), (0, 0, 255), 1)
        for x in range(0, w, step):
            for y in range(0, h, step):
                if x % 200 == 0 and y % 200 == 0:
                    cv2.putText(overlay, f"{x},{y}", (x + 3, y + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
        path = os.path.join(OUT_DIR, f"grid_t{t:07.2f}s.jpg")
        cv2.imwrite(path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        print(f"写入 {path}")
    cap.release()


if __name__ == "__main__":
    main()
