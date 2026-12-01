"""把 ModelBlock（ONNX/YOLO 模型积木）写入 detector_blocks.py 并注册。"""
import ast
import io

P = "scope/detector_blocks.py"
s = io.open(P, encoding="utf-8").read()

MARK = "# --------------------------------------------------------------------- 注册表"
i = s.find(MARK)
print("注册表位置:", i)
print("注册表原文：")
print(s[i:i + 400])

NEW_CLASS = '''# --------------------------------------------- 积木10：模型检测（ONNX / YOLO）
class ModelBlock(Block):
    """在区域内调用 ONNX 检测模型，用类别得分作为判据。

    适用场景：某些目标用传统 CV 难以稳定区分时（例如"是不是手"、特定零件的有无），
    可以训练 / 下载一个小模型（YOLOv5/v8 导出的 .onnx），在**区域裁剪**上推理。

    说明
    ----
    * 走 ``cv2.dnn``，**运行时不需要 onnxruntime**（OpenCV 自带 DNN）；
    * 支持 YOLOv5/v8 常见输出布局（[1,N,85] 与 [1,84,N]）；
    * 推理较贵（CPU 上 20~60 ms/次），故提供 ``interval``：每 N 帧推理一次，
      中间帧沿用上次结果。
    """

    id = "model"
    name = "模型检测（ONNX / YOLO）"
    desc = ("在区域内调用 ONNX 检测模型（YOLO 系列输出格式），以类别得分作为判据。"
            "适合传统 CV 难分的目标；CPU 上推理较贵，建议把推理间隔调大。")
    params = [
        Param("model_path", "模型文件(.onnx)", "str", "", 0, 0, 0,
              help="YOLOv5/v8 导出的 onnx 路径；同目录同名 .names 文件可提供类别名"),
        Param("input_size", "输入尺寸", "int", 416, 160, 1280, 32),
        Param("conf", "置信度阈值", "float", 0.35, 0.05, 0.95, 0.05),
        Param("iou", "NMS IoU 阈值", "float", 0.45, 0.1, 0.9, 0.05),
        Param("target_class", "目标类别(名称或编号)", "str", "",
              help="留空=任意类别；COCO 模型可填 person；自定义模型填训练时的类名"),
        Param("scope", "推理范围", "choice", "region", 0, 0, 0,
              choices=["region", "frame"],
              help="region=只推理区域裁剪（快）；frame=整帧推理（慢）"),
        Param("region_margin", "区域外扩(像素)", "int", 60, 0, 400, 10),
        Param("count", "区域内至少检出几个", "int", 1, 1, 20, 1),
        Param("interval", "推理间隔(帧)", "int", 5, 1, 60, 1,
              help="每 N 帧推理一次，中间帧沿用上次结果"),
        Param("on", "判定达标的得分", "float", 0.4, 0.05, 0.99, 0.05),
    ]

    _CACHE: dict = {}          # 模型路径 -> (net, names)，多个区域组共用

    def __init__(self, regions, params=None) -> None:
        super().__init__(regions, params)
        self.reset()

    def reset(self) -> None:
        n = len(self.regions)
        self._val = [0.0] * n
        self._done = [False] * n
        self._count = [0] * n
        self._names: list = []
        self._frame = 0
        self._load_error = ""

    # ------------------------------------------------------------- 模型加载
    def _net(self):
        path = str(self.p["model_path"]).strip()
        if not path or not os.path.exists(path):
            self._load_error = f"模型文件不存在：{path or '（未填写）'}"
            return None
        if path in ModelBlock._CACHE:
            net, names = ModelBlock._CACHE[path]
            self._names = names
            return net
        try:
            net = cv2.dnn.readNetFromONNX(path)
        except Exception as exc:                     # noqa: BLE001
            self._load_error = f"读取模型失败：{exc}"
            return None
        names = []
        try:
            cand = os.path.splitext(path)[0] + ".names"
            if os.path.exists(cand):
                names = [ln.strip() for ln in open(cand, encoding="utf-8") if ln.strip()]
        except Exception:                            # noqa: BLE001
            names = []
        ModelBlock._CACHE[path] = (net, names)
        self._names = names
        self._load_error = ""
        return net

    def _letterbox(self, img: np.ndarray, size: int):
        h, w = img.shape[:2]
        r = min(size / max(1, w), size / max(1, h))
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(img, (max(1, nw), max(1, nh)), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, np.uint8)
        dx, dy = (size - nw) // 2, (size - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        return canvas, r, dx, dy

    def _target_index(self):
        t = str(self.p["target_class"]).strip()
        if not t:
            return None
        if t.isdigit():
            return int(t)
        if self._names and t in self._names:
            return self._names.index(t)
        return -1        # 名称未知：不过滤，仅记录

    # ---------------------------------------------------------------- 推理
    def _infer(self, img: np.ndarray, size: int):
        net = self._net()
        if net is None:
            return []
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (size, size), swapRB=True, crop=False)
        net.setInput(blob)
        out = np.squeeze(net.forward())
        if out.ndim != 2:
            return []
        if out.shape[0] < out.shape[1]:        # [84, N] -> [N, 84]
            out = out.T
        if out.shape[1] < 5:
            return []
        boxes, scores, classes = [], [], []
        for row in out:
            cx, cy, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            if row.shape[0] <= 6:              # 单类：只有 objectness
                cls_id, cls_score = 0, float(row[4])
            else:
                cls_scores = row[4:]
                cls_id = int(np.argmax(cls_scores))
                cls_score = float(cls_scores[cls_id])
            if cls_score < float(self.p["conf"]):
                continue
            boxes.append([int(cx - w / 2), int(cy - h / 2), int(w), int(h)])
            scores.append(cls_score)
            classes.append(cls_id)
        keep = []
        if boxes:
            idx = cv2.dnn.NMSBoxes(boxes, scores, float(self.p["conf"]), float(self.p["iou"]))
            for i in np.array(idx).reshape(-1):
                keep.append((boxes[i], scores[i], classes[i]))
        return keep

    def update(self, ctx: DetectContext) -> None:
        self._frame += 1
        if (self._frame - 1) % max(1, int(self.p["interval"])) != 0:
            return
        size = int(self.p["input_size"])
        scope = str(self.p["scope"])
        want = self._target_index()
        margin = int(self.p["region_margin"])
        n_ok = 0
        for i, r in enumerate(self.regions):
            rect = ctx.rects.get(r.id)
            if rect is None:
                continue
            x, y, w, h = rect
            if scope == "frame":
                x0, y0, x1, y1 = 0, 0, ctx.bgr.shape[1], ctx.bgr.shape[0]
            else:
                x0, y0 = max(0, x - margin), max(0, y - margin)
                x1 = min(ctx.bgr.shape[1], x + w + margin)
                y1 = min(ctx.bgr.shape[0], y + h + margin)
            crop = ctx.bgr[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            canvas, ratio, dx, dy = self._letterbox(crop, size)
            best, cnt = 0.0, 0
            for (box, score, cls_id) in self._infer(canvas, size):
                if want is not None and want >= 0 and cls_id != want:
                    continue
                bx, by, bw, bh = box
                cx = (bx + bw / 2 - dx) / max(1e-6, ratio) + x0
                cy = (by + bh / 2 - dy) / max(1e-6, ratio) + y0
                if x <= cx <= x + w and y <= cy <= y + h:
                    cnt += 1
                    best = max(best, score)
            self._count[i] = cnt
            self._val[i] = best
            self._done[i] = cnt >= int(self.p["count"]) and best >= float(self.p["on"])
            n_ok += 1 if self._done[i] else 0
        self._last = (self._load_error or
                      f"达标 {n_ok}/{len(self.regions)} 个区域，输入 {size}，范围 {scope}")

    # ---------------------------------------------------------------- 输出
    def value(self, region_id: str) -> float:
        i = self._idx(region_id)
        return self._val[i] if i is not None else 0.0

    def reached(self, region_id: str) -> bool:
        i = self._idx(region_id)
        return bool(self._done[i]) if i is not None else False

    def describe(self, region_id: str) -> str:
        i = self._idx(region_id)
        if i is None:
            return ""
        if self._load_error:
            return self._load_error
        return f"检出 {self._count[i]} 个，最好得分 {self._val[i]:.2f}"


'''

OLD_REG = """BLOCKS = {
    BlackLineBlock.id: BlackLineBlock,
    BrightBlock.id: BrightBlock,
    ColorBlock.id: ColorBlock,
    ChangeBlock.id: ChangeBlock,
    MotionBlock.id: MotionBlock,
    OcclusionBlock.id: OcclusionBlock,
    CheckpointBlock.id: CheckpointBlock,
    ApplicatorHeatBlock.id: ApplicatorHeatBlock,
    ScrewStateBlock.id: ScrewStateBlock,
}"""
NEW_REG = """BLOCKS = {
    BlackLineBlock.id: BlackLineBlock,
    BrightBlock.id: BrightBlock,
    ColorBlock.id: ColorBlock,
    ChangeBlock.id: ChangeBlock,
    MotionBlock.id: MotionBlock,
    OcclusionBlock.id: OcclusionBlock,
    CheckpointBlock.id: CheckpointBlock,
    ApplicatorHeatBlock.id: ApplicatorHeatBlock,
    ScrewStateBlock.id: ScrewStateBlock,
    ModelBlock.id: ModelBlock,
}"""

if "class ModelBlock" in s:
    print("ModelBlock 已存在，跳过")
else:
    if OLD_REG not in s:
        print("未找到注册表片段，需手动处理")
    else:
        s = s.replace(OLD_REG, NEW_REG)
        s = s.replace(MARK, NEW_CLASS + MARK, 1)
        io.open(P, "w", encoding="utf-8").write(s)
        print("已写入 ModelBlock 并注册")

try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
