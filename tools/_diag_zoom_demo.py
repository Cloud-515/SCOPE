"""放大演示帧中的吸尘头与热区，便于目测偏移。"""
import cv2

img = cv2.imread("frames/_diag/demo_80.jpg")
print(img.shape)
crop = img[180:560, 620:1320]
crop = cv2.resize(crop, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)
cv2.imwrite("frames/_diag/demo_80_zoom.jpg", crop)
print("ok")
