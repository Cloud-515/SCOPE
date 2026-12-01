"""中文/任意 Unicode 文本绘制（OpenCV 的 putText 无法渲染中文）。

用 PIL + 系统 CJK 字体把文字渲染成带 alpha 的小贴图，再区域混合回 numpy 帧；
带字符串级缓存，避免每帧重复渲染同样的文字。
"""
from __future__ import annotations

import os

import cv2
import numpy as np

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "C:/Windows/Fonts/Deng.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


class TextRenderer:
    """带缓存的 CJK 文字绘制器；PIL 不可用时自动退回 cv2.putText。"""

    def __init__(self, size: int = 22, cache_limit: int = 512) -> None:
        self.fallback = False
        self.size = size
        self._cache: dict[tuple, tuple[np.ndarray, int, int]] = {}
        self._cache_limit = cache_limit
        self._fonts: dict[int, object] = {}
        try:
            from PIL import ImageFont  # noqa: F401
        except Exception:                     # noqa: BLE001
            self.fallback = True
            return
        self.font_path = next((p for p in _FONT_CANDIDATES if os.path.exists(p)), None)
        if self.font_path is None:
            self.fallback = True

    # ------------------------------------------------------------------ 内部
    def _font(self, size: int):
        from PIL import ImageFont
        if size not in self._fonts:
            self._fonts[size] = ImageFont.truetype(self.font_path, size)
        return self._fonts[size]

    def _render(self, text: str, size: int, color: tuple[int, int, int], bold: bool,
                bg: tuple[int, int, int] | None = None):
        from PIL import Image, ImageDraw
        font = self._font(size)
        tmp = Image.new("RGBA", (8, 8))
        draw = ImageDraw.Draw(tmp)
        box = draw.textbbox((0, 0), text, font=font)
        w, h = max(1, box[2] - box[0]), max(1, box[3] - box[1])
        img = Image.new("RGBA", (w + 4, h + 4), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        # 描边：黑色外轮廓，保证在亮背景上也清晰
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            draw.text((2 - box[0] + dx, 2 - box[1] + dy), text, font=font,
                      fill=(0, 0, 0, 255))
        draw.text((2 - box[0], 2 - box[1]), text, font=font,
                  fill=(color[2], color[1], color[0], 255))
        arr = np.asarray(img)                      # RGBA
        rgb = arr[:, :, :3][:, :, ::-1].copy()
        a = arr[:, :, 3].copy()
        if bg is not None:
            solid = np.empty_like(rgb)
            solid[:] = bg
            rgb = np.where((a > 0)[:, :, None], rgb, solid)
            a = np.full_like(a, 255)
        # 预生成 3 通道 alpha / 反 alpha：绘制时走 OpenCV 的乘加，
        # 比每次 astype(float32) 的 numpy 混合快一个数量级
        a3 = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        return rgb, a3, cv2.bitwise_not(a3), w + 4, h + 4

    def _store(self, key, patch) -> None:
        if len(self._cache) >= self._cache_limit:
            # 先进先出淘汰：动态文字（时间/进度）会不断产生新 key，
            # 只增不删会让缓存很快占满，之后所有文字都退化成每次重渲染
            self._cache.pop(next(iter(self._cache)), None)
        self._cache[key] = patch

    # ------------------------------------------------------------------ 公开
    def draw(self, frame: np.ndarray, text: str, xy: tuple[int, int],
             color: tuple[int, int, int] = (240, 240, 240), size: int | None = None,
             bg: tuple[int, int, int] | None = None) -> None:
        """在 ``frame`` 的 ``xy``（左上角）绘制文字。颜色为 BGR。"""
        size = size or self.size
        if self.fallback:
            cv2.putText(frame, text, (xy[0], xy[1] + size), cv2.FONT_HERSHEY_SIMPLEX,
                        size / 30.0, color, 1, cv2.LINE_AA)
            return
        key = (text, color, size, bg)
        patch = self._cache.get(key)
        if patch is None:
            patch = self._render(text, size, color, False, bg)
            self._store(key, patch)
        rgb, a3, inv3, w, h = patch
        H, W = frame.shape[:2]
        x0, y0 = xy
        x1, y1 = min(W, x0 + w), min(H, y0 + h)
        if x0 >= x1 or y0 >= y1 or x0 < 0 or y0 < 0:
            return
        hh, ww = y1 - y0, x1 - x0
        sub = frame[y0:y1, x0:x1]
        sub[:] = cv2.add(cv2.multiply(sub, inv3[:hh, :ww], scale=1 / 255.0),
                         cv2.multiply(rgb[:hh, :ww], a3[:hh, :ww], scale=1 / 255.0))

    def measure(self, text: str, size: int | None = None) -> tuple[int, int]:
        size = size or self.size
        if self.fallback:
            return int(len(text) * size * 0.62), size
        key = (text, (255, 255, 255), size, None)
        patch = self._cache.get(key)
        if patch is None:
            _, _, _, w, h = self._render(text, size, (255, 255, 255), False)
            self._store(key, (np.zeros((h, w, 3), np.uint8),
                              np.zeros((h, w, 3), np.uint8),
                              np.full((h, w, 3), 255, np.uint8), w, h))
            return w, h
        return patch[3], patch[4]
