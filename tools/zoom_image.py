"""把图片的指定区域放大若干倍保存，便于观察细节。

用法: python tools/zoom_image.py <src> x,y,w,h <factor> <dst>
"""
import sys

import cv2

src = sys.argv[1]
x, y, w, h = [int(v) for v in sys.argv[2].split(",")]
factor = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
dst = sys.argv[4] if len(sys.argv) > 4 else "frames/zoom.png"

img = cv2.imread(src)
if img is None:
    raise SystemExit(f"无法读取 {src}")
sub = img[y:y + h, x:x + w]
big = cv2.resize(sub, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)
cv2.imwrite(dst, big)
print(f"写入 {dst}  {big.shape[1]}x{big.shape[0]}  (源区域 {x},{y},{w},{h} 放大 {factor}x)")
