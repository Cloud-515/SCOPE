"""标记 ROI 检测的动态最小周长阈值回归（防 480px ROI 噪声候选爆炸）。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scope.marker_tool import (  # noqa: E402
    MarkerToolLocalizer, _ArucoBackend, _dictionary, family_info,
    generate_marker)


def main() -> int:
    fam = family_info("apriltag36h11")
    dictionary = _dictionary(fam)
    marker_img = generate_marker("apriltag36h11", 1, 200)
    # 1) 480px ROI 下按 min_edge_px=20 动态换算阈值（3.4×20/480≈0.142）：
    #    恰好 20px 的标记仍能检出，且噪声图不再出现候选爆炸。
    rate = min(1.0, max(0.01, 3.4 * 20.0 / 480.0))
    assert abs(rate - 0.1416667) < 1e-4, rate
    img = np.full((480, 480), 90, np.uint8)
    marker = cv2.resize(marker_img, (20, 20), interpolation=cv2.INTER_NEAREST)
    img[230:250, 230:250] = marker
    backend = _ArucoBackend(dictionary, min_perimeter_rate=rate)
    corners, ids, _ = backend.detect(img)
    assert ids is not None and len(ids) == 1, ids
    print("  dynamic minMarkerPerimeterRate keeps 20px marker OK")
    # min_edge=15 时仍能解码 16px 标记（接受门槛与候选预筛解耦）
    rate15 = min(1.0, max(0.01, 3.4 * 15.0 / 480.0))
    img15 = np.full((480, 480), 90, np.uint8)
    marker15 = cv2.resize(marker_img, (16, 16), interpolation=cv2.INTER_NEAREST)
    img15[232:248, 232:248] = marker15
    b15 = _ArucoBackend(dictionary, min_perimeter_rate=rate15)
    _c, ids15, _ = b15.detect(img15)
    assert ids15 is not None and len(ids15) == 1, ids15
    print("  min_edge=15 candidate filter still decodes 16px marker OK")
    noise = (np.random.default_rng(0).random((480, 480)) * 255).astype(np.uint8)
    t0 = time.perf_counter()
    _, ids, _ = backend.detect(noise)
    dt = (time.perf_counter() - t0) * 1000.0
    assert ids is None or len(ids) == 0
    assert dt < 150.0, f"noise ROI took {dt:.1f}ms"
    print(f"  noise ROI detect {dt:.1f}ms (<150ms) OK")
    # 2) 本地化器实际走 _min_edge_input()，不会退回全图 0.01。
    loc = MarkerToolLocalizer(
        {"enable": True, "pose": "board", "family": "apriltag36h11",
         "board_file": str(ROOT / "config/tools/"
                           "driver_crown_board_45deg_apriltag36h11.json"),
         "min_edge_px": 20.0},
        frame_size=(2448, 2048))
    b = loc._backend_for(img, min_edge_px=loc._min_edge_input())
    assert abs(float(b.params.minMarkerPerimeterRate) - rate) < 1e-3, \
        b.params.minMarkerPerimeterRate
    print("  _backend_for ROI rate OK")
    print("test_marker_roi_rate OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
