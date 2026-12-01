"""逐工步/逐点确认帧缩略图：裁剪、编码与异步写盘。

只做“留档”，不参与任何判定。默认关闭；由 ``records.thumbnails.enabled`` 打开。
"""
from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np


def _points(quad) -> np.ndarray:
    return np.asarray(quad, dtype=np.float32).reshape(-1, 2)


def transform_quads(quads: Iterable, matrix: np.ndarray) -> list[np.ndarray]:
    """参考视图四边形 -> 当前帧坐标；矩阵不可用时返回空列表。"""
    out: list[np.ndarray] = []
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (3, 3) or not np.isfinite(m).all():
        return out
    for quad in quads:
        pts = _points(quad)
        if pts.shape[0] < 3:
            continue
        warped = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), m)
        out.append(warped.reshape(-1, 2))
    return out


def crop_for_quads(frame: np.ndarray, quads: list[np.ndarray],
                   margin: float = 0.2,
                   max_area_frac: float = 0.6) -> tuple[np.ndarray, str]:
    """按四边形并集裁剪；无 ROI 或面积过大时回退整帧。

    返回 ``(crop, mode)``，mode 为 ``roi`` / ``full``。
    """
    h, w = frame.shape[:2]
    if not quads:
        return frame, "full"
    pts = np.concatenate([q for q in quads if q is not None and len(q)], axis=0)
    if pts.size == 0:
        return frame, "full"
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    bw, bh = float(x1 - x0), float(y1 - y0)
    if bw < 2.0 or bh < 2.0:
        return frame, "full"
    if bw * bh > float(w * h) * max(0.05, float(max_area_frac)):
        return frame, "full"
    mx, my = bw * max(0.0, float(margin)), bh * max(0.0, float(margin))
    ix0 = max(0, int(np.floor(x0 - mx)))
    iy0 = max(0, int(np.floor(y0 - my)))
    ix1 = min(w, int(np.ceil(x1 + mx)))
    iy1 = min(h, int(np.ceil(y1 + my)))
    if ix1 - ix0 < 2 or iy1 - iy0 < 2:
        return frame, "full"
    return frame[iy0:iy1, ix0:ix1], "roi"


def resize_long_edge(image: np.ndarray, long_edge: int) -> np.ndarray:
    h, w = image.shape[:2]
    target = max(24, int(long_edge))
    if max(h, w) <= 0:
        return image
    scale = target / float(max(h, w))
    if 0.98 <= scale <= 1.02:
        return image
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (max(1, int(round(w * scale))),
                              max(1, int(round(h * scale)))),
                      interpolation=interp)


def save_jpeg(path: str | Path, image: np.ndarray, long_edge: int = 200,
              quality: int = 80) -> bool:
    """JPEG 落盘；中文路径走 imencode + write_bytes，避免 imwrite 假成功。"""
    if image is None or getattr(image, "size", 0) == 0:
        return False
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        img = resize_long_edge(image, long_edge)
        ok, data = cv2.imencode(
            ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY),
                          max(40, min(95, int(quality)))])
        if not ok:
            return False
        path.write_bytes(data.tobytes())
        return True
    except OSError:
        return False


class ThumbnailWriter:
    """单线程异步写图；队列满丢最旧，写盘失败不影响检测线程。"""

    def __init__(self, log: Callable[[str], None] | None = None,
                 max_queue: int = 32) -> None:
        self._log = log
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(max_queue)))
        self._thread = threading.Thread(target=self._loop,
                                        name="scope-thumbs", daemon=True)
        self._stopped = False
        self._failed_logged = False
        self.written = 0
        self.failed = 0
        self.dropped = 0
        self._thread.start()

    def submit(self, path: str | Path, image: np.ndarray,
               long_edge: int, quality: int) -> bool:
        if self._stopped or image is None or getattr(image, "size", 0) == 0:
            return False
        item = (Path(path), image.copy(), int(long_edge), int(quality))
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            self.dropped += 1
            try:
                self._queue.put_nowait(item)
                return True
            except queue.Full:
                self.dropped += 1
                return False

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                path, image, long_edge, quality = item
                if save_jpeg(path, image, long_edge, quality):
                    self.written += 1
                else:
                    self.failed += 1
                    self._warn(f"缩略图写入失败：{path}")
            except Exception as exc:                     # noqa: BLE001
                self.failed += 1
                self._warn(f"缩略图写入异常：{exc}")
            finally:
                self._queue.task_done()

    def _warn(self, text: str) -> None:
        if self._failed_logged or self._log is None:
            return
        self._failed_logged = True
        try:
            self._log(text)
        except Exception:
            pass

    def shutdown(self, timeout: float = 3.0) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            while True:
                try:
                    self._queue.put(None, timeout=0.2)
                    break
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                        self._queue.task_done()
                    except queue.Empty:
                        break
        except Exception:
            pass
        self._thread.join(timeout=max(0.1, float(timeout)))
