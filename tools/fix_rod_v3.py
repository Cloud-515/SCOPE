"""RodToolTarget v3：排除工件平面内的像素，避免把 FPC 旁边的黑色塑料当成"杆"。

实测：v2 的非吸尘阶段误检率 93% —— 因为"深色 ∩ dilate(黄色)"把工件上 FPC 黄条
两侧的黑色塑料也纳入，PCA 顺着 FPC 走向拟合出 364px 的假"杆"。
对策：把作业区（工件平面）内的像素排除；吸头触到工件的那一小段由长度外推兜底。
"""
import ast
import io

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()

# 1) 新增 work_area 支持与参数
s = s.replace(
    """    def __init__(self, params=None) -> None:
        super().__init__(params)
        self._len_hist = deque(maxlen=int(self.p["len_history"]))
        self._prev_tip = None
        self._prev_dir = None
        self._cold = True          # 冷启动：第一帧直接信任观测（α=1）
        self.extrapolated = 0""",
    """    def __init__(self, params=None) -> None:
        super().__init__(params)
        self.work_area: list = []      # 由运行时注入（参考视图坐标的作业区多边形）
        self._len_hist = deque(maxlen=int(self.p["len_history"]))
        self._prev_tip = None
        self._prev_dir = None
        self._cold = True          # 冷启动：第一帧直接信任观测（α=1）
        self.extrapolated = 0

    def set_work_area(self, polygon: list) -> None:
        self.work_area = [[float(x), float(y)] for x, y in polygon] if polygon else []""")

s = s.replace(
    '''        Param("min_aspect", "主轴细长比(λ1/λ2)", "float", 1.4, 1.0, 8.0, 0.1,
              help="PCA 主次特征值之比，低于该值视为团状而非杆状"),''',
    '''        Param("min_aspect", "主轴细长比(λ1/λ2)", "float", 1.4, 1.0, 8.0, 0.1,
              help="PCA 主次特征值之比，低于该值视为团状而非杆状"),
        Param("exclude_board", "排除工件平面内像素(1=是)", "int", 1, 0, 1, 1,
              help="避免把 FPC 黄条旁的黑色塑料当成杆；被排除的杆尖由长度外推补上"),
        Param("board_shrink", "工件区收缩(像素)", "int", 18, 0, 120, 2,
              help="作业区向内收缩这么多再排除，保留工件边缘外的一小圈"),''')

# 2) _tool_mask 增加窗口原点参数并做工件区排除
s = s.replace(
    """    def _tool_mask(self, win_bgr: np.ndarray, win_hsv: np.ndarray,
                   hand_local: tuple, hand_box: tuple) -> np.ndarray:""",
    """    def _tool_mask(self, win_bgr: np.ndarray, win_hsv: np.ndarray,
                   hand_local: tuple, hand_box: tuple,
                   win_origin: tuple = (0, 0)) -> np.ndarray:""")

s = s.replace(
    """        tool = cv2.morphologyEx(tool, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        tool = cv2.morphologyEx(tool, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return tool, yellow""",
    """        # 排除工件平面内的像素（FPC 黄条旁的黑色塑料会被误当"杆"）
        if int(self.p["exclude_board"]) and self.work_area:
            poly = np.array(self.work_area, np.float32) - np.array(win_origin, np.float32)
            inner = np.zeros(win_hsv.shape[:2], np.uint8)
            cv2.fillPoly(inner, [np.int32(np.round(poly))], 255)
            sh = int(self.p["board_shrink"])
            if sh > 0:
                inner = cv2.erode(inner, np.ones((sh | 1, sh | 1), np.uint8))
            tool = cv2.bitwise_and(tool, cv2.bitwise_not(inner))

        tool = cv2.morphologyEx(tool, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        tool = cv2.morphologyEx(tool, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return tool, yellow""")

# 3) 调用处传入窗口原点
s = s.replace(
    """            tool, yellow_win = self._tool_mask(win, win_hsv, hl, hbl)""",
    """            tool, yellow_win = self._tool_mask(win, win_hsv, hl, hbl, (x0, y0))""")

io.open(P, "w", encoding="utf-8").write(s)
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
