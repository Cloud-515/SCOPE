"""对固定机位视频做时序中值，得到一张'无人工件底图'（工人被中值滤除）。
用于后续无遮挡地标定 ROI 与探测焊环/长边等特征。
"""
import os
import cv2
import numpy as np

VIDEO = "参考视频.mp4"
OUT = "frames/clean_plate.jpg"
START, END = 6.0, 88.0
CHUNK = 40
STRIDE = 12


def main() -> None:
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    f0, f1 = int(START * fps), int(END * fps)
    chunk_medians = []
    buf = []

    for fi in range(f0, f1, STRIDE):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        buf.append(frame)
        if len(buf) == CHUNK:
            chunk_medians.append(np.median(np.stack(buf), axis=0).astype(np.uint8))
            buf = []
            print(f"  已处理至 frame {fi}")
    if buf:
        chunk_medians.append(np.median(np.stack(buf), axis=0).astype(np.uint8))
    cap.release()

    plate = np.median(np.stack(chunk_medians), axis=0).astype(np.uint8)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    cv2.imwrite(OUT, plate, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"写入 {OUT}  ({len(chunk_medians)} 个分块中值)")


if __name__ == "__main__":
    main()
