"""快速探查参考视频的基本信息并导出若干关键帧，便于人工/程序标定 ROI。"""
import os
import sys
import cv2

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "参考视频.mp4"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.join("frames", "probe")
N_SAMPLES = int(sys.argv[3]) if len(sys.argv) > 3 else 12


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {VIDEO}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = count / fps if fps else 0.0
    print(f"分辨率: {width}x{height}")
    print(f"帧率: {fps}")
    print(f"总帧数: {count}")
    print(f"时长: {duration:.2f} s")

    for i in range(N_SAMPLES):
        t = duration * i / max(N_SAMPLES - 1, 1)
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            print(f"  采样失败 @ {t:.2f}s")
            continue
        name = f"t{t:07.2f}s.jpg"
        path = os.path.join(OUT_DIR, name)
        cv2.imwrite(path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"  导出 {path}  (frame_index={int(cap.get(cv2.CAP_PROP_POS_FRAMES))})")

    cap.release()
    print("完成。")


if __name__ == "__main__":
    main()
