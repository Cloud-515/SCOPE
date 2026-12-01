import cv2
import numpy as np

im = cv2.imread("out/_vac_diag/ref75_raw.png")
hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
regions = {
    "tape_band": (364, 165, 394, 192),
    "fpc_bar_a": (100, 178, 160, 192),
    "fpc_bar_b": (500, 280, 580, 300),
    "fpc_bar_c": (250, 375, 330, 395),
    "board_metal": (500, 160, 560, 200),
}
for name, (x0, y0, x1, y1) in regions.items():
    sub = hsv[y0:y1, x0:x1].reshape(-1, 3)
    vals = {ch: np.round(np.percentile(sub[:, i], [10, 50, 90]), 0).tolist()
            for i, ch in enumerate("HSV")}
    print(name, vals)
