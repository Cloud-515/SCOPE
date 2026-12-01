"""快速试验：不同阈值下的焊盘掩膜覆盖率，并输出掩膜图供查看。"""
import cv2
import numpy as np

img = cv2.imread("frames/stable/plate_t26.4_s1.jpg")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
V, S = hsv[:, :, 2].astype(np.int16), hsv[:, :, 1].astype(np.int16)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 只看工件上表面区域
y0, y1, x0, x1 = 300, 790, 150, 1780
sub = np.zeros_like(V, bool)
for vmin, smax in [(160, 60), (170, 50), (175, 70), (150, 45)]:
    m = (V > vmin) & (S < smax)
    ratio = m[y0:y1, x0:x1].mean()
    print(f"V>{vmin} & S<{smax}: 工件区覆盖率 {ratio*100:5.1f}%  全图 {(m).mean()*100:5.1f}%")
    if (vmin, smax) == (175, 70):
        cv2.imwrite("frames/mask_pad175_70.png", m.astype(np.uint8) * 255)
    if (vmin, smax) == (160, 60):
        cv2.imwrite("frames/mask_pad160_60.png", m.astype(np.uint8) * 255)

# 列投影
m = (V > 175) & (S < 70)
col = m[y0:y1, :].sum(axis=0) / (y1 - y0)
col_s = cv2.GaussianBlur(col.reshape(1, -1).astype(np.float32), (31, 1), 0).ravel()
np.set_printoptions(precision=2, suppress=True, linewidth=250)
print("\n列投影样本 (每 40 px 一个点):")
print(col_s[::40])
print(f"列投影 max={col_s.max():.2f} mean={col_s.mean():.2f}")
sig = col_s - col_s.mean()
ac = np.correlate(sig, sig, mode="full")[len(sig) - 1:]
ac /= ac[0]
print("自相关 60~220:", np.round(ac[60:220:10], 3))
print("自相关峰值位置:", 60 + int(np.argmax(ac[60:220])))
