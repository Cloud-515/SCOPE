import cv2
import numpy as np

im = cv2.imread("out/_vac_diag/ref75_raw.png")
hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
regions = {
    "wand_grey": (358, 140, 388, 195),
    "wand_tip": (380, 190, 410, 225),
    "yellow_band": (350, 115, 385, 145),
    "glove": (300, 75, 355, 130),
    "sleeve_blue": (350, 75, 430, 130),
    "panel_yellow": (100, 170, 250, 190),
    "panel_metal": (395, 140, 440, 175),
}
for name, (x0, y0, x1, y1) in regions.items():
    sub = hsv[y0:y1, x0:x1].reshape(-1, 3)
    vals = {ch: np.round(np.percentile(sub[:, i], [10, 50, 90]), 0).tolist()
            for i, ch in enumerate("HSV")}
    print(name, vals)
