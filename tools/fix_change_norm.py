"""让 ChangeBlock 对几何微调免疫：补丁归一化到固定尺寸后再比较。"""
import ast
import io

P = "scope/detector_blocks.py"
s = io.open(P, encoding="utf-8").read()

OLD = """    def update(self, ctx: DetectContext) -> None:
        cells = int(self.p["cells"])
        for i, r in enumerate(self.regions):
            rect = ctx.rects.get(r.id)
            if rect is None:
                continue
            patch = _crop(ctx.gray, rect, 2)
            if patch is None:
                continue
            if self._base[i] is None:
                self._acc[i].append(patch.astype(np.float32))
                if len(self._acc[i]) >= int(self.p["base_frames"]):
                    self._base[i] = np.median(np.stack(self._acc[i]), axis=0)
                    self._acc[i] = []
                continue"""

NEW = """    def _norm_patch(self, patch: np.ndarray) -> np.ndarray:
        \"\"\"把补丁归一化到固定尺寸：几何微调（如边角贴合）不会破坏基线比较。\"\"\"
        size = getattr(self, "_canon_size", None)
        if size is None:
            h, w = patch.shape[:2]
            size = (64, 48) if w >= h else (48, 64)
            self._canon_size = size
        return cv2.resize(patch, size, interpolation=cv2.INTER_AREA)

    def update(self, ctx: DetectContext) -> None:
        cells = int(self.p["cells"])
        for i, r in enumerate(self.regions):
            rect = ctx.rects.get(r.id)
            if rect is None:
                continue
            patch = _crop(ctx.gray, rect, 2)
            if patch is None or patch.size < 64:
                continue
            patch = self._norm_patch(patch)
            if self._base[i] is None or len(self._acc[i]) < int(self.p["base_frames"]):
                if self._acc[i] and self._acc[i][-1].shape != patch.shape:
                    self._acc[i] = []
                self._acc[i].append(patch.astype(np.float32))
                if len(self._acc[i]) >= int(self.p["base_frames"]):
                    self._base[i] = np.median(np.stack(self._acc[i]), axis=0)
                    self._acc[i] = []
                continue"""

if OLD in s:
    s = s.replace(OLD, NEW)
    io.open(P, "w", encoding="utf-8").write(s)
    print("已让 ChangeBlock 归一化补丁尺寸")
else:
    print("未找到目标片段")

try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
