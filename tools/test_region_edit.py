"""区域框几何编辑的单元测试（无 GUI、无视频）。"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.region_edit import (MIN_SIZE, apply_handle_drag, as_points, as_rect,  # noqa: E402
                               bbox_wh, frame_points_to_ref, handle_points,
                               hit_handle, point_in_polygon, polygon_area,
                               rect_points_to_ref, ref_points_to_frame,
                               ref_points_to_rect, sanitize_points,
                               self_intersecting, translate_points, valid)

RECT = [[100.0, 100.0], [200.0, 100.0], [200.0, 160.0], [100.0, 160.0]]
ROT = [[10.0, 10.0], [110.0, 20.0], [100.0, 70.0], [0.0, 60.0]]


def approx(a, b, tol=1e-6) -> bool:
    return np.allclose(as_points(a), as_points(b), atol=tol)


def test_bbox_and_rect() -> None:
    assert as_rect(RECT) == (100.0, 100.0, 200.0, 160.0)
    assert as_rect(ROT) is None
    x, y, w, h = bbox_wh(RECT)
    assert (x, y, w, h) == (100.0, 100.0, 100.0, 60.0)
    assert abs(polygon_area(RECT) - 6000.0) < 1e-6


def test_handles() -> None:
    hs = handle_points(RECT)
    assert len(hs) == 8
    assert [k for k, _x, _y in hs] == [f"v{i}" for i in range(4)] + [f"e{i}" for i in range(4)]
    assert hit_handle(RECT, (100, 100), 5) == "v0"
    assert hit_handle(RECT, (150, 100), 5) == "e0"
    assert hit_handle(RECT, (150, 130), 5) is None


def test_point_in_polygon() -> None:
    assert point_in_polygon((150, 130), RECT)
    assert point_in_polygon((50, 40), ROT)
    assert not point_in_polygon((200, 200), RECT)
    assert point_in_polygon((100, 130), RECT)        # 边界算命中
    assert not point_in_polygon((110, 10), ROT)


def test_translate_and_body_drag() -> None:
    moved = translate_points(RECT, 10, -5)
    assert approx(moved, [[110, 95], [210, 95], [210, 155], [110, 155]])
    moved2 = apply_handle_drag(RECT, None, (150, 130), (170, 140))
    assert approx(moved2, translate_points(RECT, 20, 10))


def test_axis_aligned_vertex_and_edge() -> None:
    # 左上角
    p = apply_handle_drag(RECT, "v0", (100, 100), (90, 80))
    assert approx(p, [[90, 80], [200, 80], [200, 160], [90, 160]])
    # 右下角
    p = apply_handle_drag(RECT, "v2", (200, 160), (210, 175))
    assert approx(p, [[100, 100], [210, 100], [210, 175], [100, 175]])
    # 上边：只动 y，拖拽里的 dx 被忽略
    p = apply_handle_drag(RECT, "e0", (150, 100), (180, 120))
    assert approx(p, [[100, 120], [200, 120], [200, 160], [100, 160]])
    # 右边：只动 x
    p = apply_handle_drag(RECT, "e1", (200, 130), (220, 150))
    assert approx(p, [[100, 100], [220, 100], [220, 160], [100, 160]])


def test_center_and_aspect() -> None:
    # Alt 中心缩放：上边向下 10px，下边向上 10px
    p = apply_handle_drag(RECT, "e0", (150, 100), (150, 110), from_center=True)
    assert approx(p, [[100, 110], [200, 110], [200, 150], [100, 150]])
    # Shift 等比：右边向右 20px，高按 100:60 变成 72px
    p = apply_handle_drag(RECT, "e1", (200, 130), (220, 130), keep_aspect=True)
    x, y, w, h = bbox_wh(p)
    assert abs(w - 120.0) < 1e-6
    assert abs(h - 72.0) < 1e-6


def test_rotated_quad() -> None:
    # 顶点自由拖
    p = apply_handle_drag(ROT, "v1", (110, 20), (120, 25))
    assert approx(p[1], [120, 25])
    assert approx([p[0], p[2], p[3]], [ROT[0], ROT[2], ROT[3]])
    # 边沿法线平移：上边法线约 (-0.0995, 0.995)，只取法向分量
    p = apply_handle_drag(ROT, "e0", (60, 15), (60, 25))
    n = np.array([-10.0, 100.0])
    n /= np.linalg.norm(n)
    d = float(np.dot([0.0, 10.0], n))
    assert approx(p[0], as_points([ROT[0]])[0] + n * d, tol=1e-6)
    assert approx(p[1], as_points([ROT[1]])[0] + n * d, tol=1e-6)


def test_validity() -> None:
    assert valid(RECT)
    assert not valid([[0, 0], [10, 0], [10, 2], [0, 2]])       # 太扁
    bow = [[0, 0], [100, 100], [100, 0], [0, 100]]
    assert self_intersecting(bow)
    assert not valid(bow)
    # 钳制到画面内
    p = sanitize_points([[-10, -10], [50, -10], [50, 50], [-10, 50]], 40, 40)
    assert p is not None
    xs = [q[0] for q in p]
    ys = [q[1] for q in p]
    assert min(xs) >= 0 and max(xs) <= 39
    assert min(ys) >= 0 and max(ys) <= 39


def test_min_size() -> None:
    # 把右边拖到左边，最小宽度被钳制
    p = apply_handle_drag(RECT, "e1", (200, 130), (0, 130))
    _x, _y, w, _h = bbox_wh(p)
    assert w >= MIN_SIZE - 1e-9


def test_similarity_roundtrip() -> None:
    M = np.array([[1.1, 0.2, 10.0], [-0.1, 1.05, 20.0], [0.0, 0.0, 1.0]])
    frame = ref_points_to_frame(ROT, M, scale=0.5)
    back = frame_points_to_ref(frame, M, scale=0.5)
    assert approx(back, ROT, tol=1e-6)
    # SceneTracker.matrix 实际是 2x3 仿射矩阵，必须也能处理
    M23 = np.array([[1.1, 0.2, 10.0], [-0.1, 1.05, 20.0]])
    frame = ref_points_to_frame(ROT, M23, scale=0.5)
    back = frame_points_to_ref(frame, M23, scale=0.5)
    assert approx(back, ROT, tol=1e-6)


def test_homography_roundtrip() -> None:
    H = np.array([[1.0, 0.2, 10.0], [0.1, 1.0, 20.0], [0.001, 0.002, 1.0]])
    rect = ref_points_to_rect(ROT, H)
    back = rect_points_to_ref(rect, H)
    assert approx(back, ROT, tol=1e-6)


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  OK  {fn.__name__}")
        except Exception as exc:                       # noqa: BLE001
            failed += 1
            print(f" FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} 通过")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
