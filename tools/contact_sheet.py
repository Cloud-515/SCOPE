"""把视频按时间采样拼成一张网格图，便于一次性纵览整段工序流程。"""
import os
import sys
import cv2
import numpy as np

VIDEO = "参考视频.mp4"
OUT = "frames/contact_sheet.jpg"
COLS = 4
ROWS = 4
START = 0.0
END = None


def main() -> None:
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = count / fps
    end = float(sys.argv[1]) if len(sys.argv) > 1 else duration
    start = float(sys.argv[2]) if len(sys.argv) > 2 else START
    out = sys.argv[3] if len(sys.argv) > 3 else OUT
    cols = int(sys.argv[4]) if len(sys.argv) > 4 else COLS
    rows = int(sys.argv[5]) if len(sys.argv) > 5 else ROWS

    n = cols * rows
    times = np.linspace(start, end, n + 2)[1:-1]
    tile_w, tile_h = 480, 270
    sheet = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)

    for i, t in enumerate(times):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue
        small = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(small, (0, 0), (168, 30), (0, 0, 0), -1)
        cv2.putText(small, f"{t:5.1f}s", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        r, c = divmod(i, cols)
        sheet[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w] = small

    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    cap.release()
    print(f"写入 {out}  ({cols}x{rows}, {start:.1f}s~{end:.1f}s)")


if __name__ == "__main__":
    main()
