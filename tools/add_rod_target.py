"""在 targets.py 中加入 RodToolTarget（手持棒状工具定位），并让目标定位支持依赖。

采纳的 4 条工程建议：
1. 闭运算核自适应（或显式参数 morph_kernel），不写死；
2. 掩膜偏短时按**历史杆长沿轴线外推**，防止吸头探入缝隙时热力图断触；
3. EMA 冷启动 α=1（首次定位 / 跳变恢复后第一帧直接信任观测）；
4. 所有局部 ROI 切片严格做边界截断，避免手在画面边缘时 IndexError。
"""
import ast
import io

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()

# ---------- 1) 基类与既有 provider 的 update 支持 deps ----------
s = s.replace(
    """    def update(self, bgr: np.ndarray, hsv: np.ndarray, gray: np.ndarray,
               t: float = 0.0) -> list:
        raise NotImplementedError""",
    """    def update(self, bgr: np.ndarray, hsv: np.ndarray, gray: np.ndarray,
               t: float = 0.0, deps: dict | None = None) -> list:
        raise NotImplementedError""")

s = s.replace(
    """    def update(self, bgr, hsv, gray, t: float = 0.0) -> list:
        scale = 0.5 if int(self.p["half_res"]) else 1.0
        img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \\
            if scale != 1.0 else bgr
        m = self._mask(img)""",
    """    def update(self, bgr, hsv, gray, t: float = 0.0, deps: dict | None = None) -> list:
        scale = 0.5 if int(self.p["half_res"]) else 1.0
        img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \\
            if scale != 1.0 else bgr
        m = self._mask(img)""")

s = s.replace(
    """    def update(self, bgr, hsv, gray, t: float = 0.0) -> list:
        scale = 0.5 if int(self.p["half_res"]) else 1.0
        img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \\
            if scale != 1.0 else bgr
        h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)""",
    """    def update(self, bgr, hsv, gray, t: float = 0.0, deps: dict | None = None) -> list:
        scale = 0.5 if int(self.p["half_res"]) else 1.0
        img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \\
            if scale != 1.0 else bgr
        h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)""")

# ---------- 2) 在注册表之前插入 RodToolTarget ----------
MARK = "# --------------------------------------------------------------------- 注册表"
NEW = '''# ------------------------------------------- 目标：手持棒状工具（吸尘器杆 / 撬棒）
def _safe_crop(img: np.ndarray, x0: int, y0: int, x1: int, y1: int):
    """边界安全的切片：手在画面边缘时也不会越界崩溃（建议 4）。"""
    h, w = img.shape[:2]
    x0 = max(0, min(int(x0), w - 1))
    y0 = max(0, min(int(y0), h - 1))
    x1 = max(x0 + 1, min(int(x1), w))
    y1 = max(y0 + 1, min(int(y1), h))
    return img[y0:y1, x0:x1], x0, y0, x1, y1


class RodToolTarget(TargetProvider):
    """手持棒状工具定位：以手为锚点，在邻域内找"黄黑相间 / 深色细长"的杆状物。

    为什么这样做
    ------------
    实测发现：全局找"最大深色块"会被画面里的机架暗区（8~12 万像素）抢走；
    而吸尘器杆本身是**黄黑相间**的，且其黄色段的色相 H≈27~32，
    与工件上黄色 FPC 条（H≈19~24）可分。因此改为：
    手部定位（已可靠）→ 手邻域内提取工具掩膜 → 连通域筛选 → 拟合轴线 → 取离手最远的端点。
    """

    id = "rod_tool"
    name = "手持棒状工具（吸尘器杆）"
    desc = ("以手为锚点，在手邻域内识别"黄黑相间 / 深色细长"的杆状工具，"
            "输出工作端（吸头/杆头）位置。比全局找深色块稳定得多。")
    depends = "hand"          # 需要手部定位结果

    params = [
        # ---- 颜色：工具黄段与黑段
        Param("h_lo", "工具黄段色相下限 H", "int", 25, 0, 179, 1,
              help="实测吸尘器杆 H≈27~32，工件 FPC 条 H≈19~24"),
        Param("h_hi", "工具黄段色相上限 H", "int", 40, 0, 179, 1),
        Param("s_min", "饱和度下限 S", "int", 110, 0, 255, 5),
        Param("v_min", "亮度下限 V", "int", 140, 0, 255, 5),
        Param("dark_v", "黑段判定上限 V", "int", 95, 20, 200, 5),
        # ---- 建议1：形态学核
        Param("morph_kernel", "闭运算核(0=按手框自适应)", "int", 0, 0, 41, 1,
              help="黄段与黑段之间可能有断层，用闭运算连通；0=按手框宽度自适应"),
        Param("morph_scale", "自适应核系数(×手框宽)", "float", 0.25, 0.05, 1.0, 0.05),
        # ---- 搜索与筛选
        Param("win_scale", "搜索窗倍数(×手框)", "float", 2.5, 1.2, 6.0, 0.1),
        Param("win_min", "搜索窗最小边长(px)", "int", 300, 100, 900, 20),
        Param("min_area", "连通域面积下限", "int", 120, 30, 5000, 10),
        Param("max_area", "连通域面积上限", "int", 3000, 200, 60000, 100,
              help="滤掉工件 FPC 条（面积常达数千）"),
        Param("min_elong", "最小长宽比", "float", 1.8, 1.0, 8.0, 0.1),
        Param("max_dist_hand", "与手的最大距离(px)", "int", 150, 30, 600, 10),
        Param("exclude_hand", "剔除手框内像素(1=是)", "int", 1, 0, 1, 1),
        # ---- 建议2：长度外推兜底
        Param("extrapolate", "启用长度外推兜底(1=是)", "int", 1, 0, 1, 1,
              help="吸头探入缝隙时掩膜会偏短，按历史杆长沿轴线外推补上"),
        Param("len_ratio", "低于历史均长的该比例即外推", "float", 0.5, 0.1, 1.0, 0.05),
        Param("len_history", "杆长历史样本数", "int", 30, 5, 200, 5),
        Param("max_extrap", "单次外推上限(px)", "int", 400, 50, 1200, 20),
        # ---- 建议3：时序
        Param("ema", "时序平滑系数 α", "float", 0.4, 0.05, 1.0, 0.05),
        Param("max_jump", "端点最大跳变(px)", "int", 120, 20, 600, 10),
        Param("max_turn", "轴线最大转角(度)", "float", 45.0, 5.0, 90.0, 1.0),
    ]

    def __init__(self, params=None) -> None:
        super().__init__(params)
        self._len_hist = deque(maxlen=int(self.p["len_history"]))
        self._prev_tip = None
        self._prev_dir = None
        self._cold = True          # 冷启动：第一帧直接信任观测（α=1）
        self.extrapolated = 0

    def reset(self) -> None:
        super().reset()
        self._len_hist = deque(maxlen=int(self.p["len_history"]))
        self._prev_tip = None
        self._prev_dir = None
        self._cold = True
        self.extrapolated = 0

    # ------------------------------------------------------------- 工具掩膜
    def _hand_box(self, warm: np.ndarray, hand: tuple) -> tuple:
        """用暖色掩膜估计手框，供搜索窗与自适应核使用。"""
        n, lab, stats, cent = cv2.connectedComponentsWithStats(warm, 8)
        hx, hy = hand
        best = None
        for i in range(1, n):
            cx, cy = cent[i]
            d = float(np.hypot(cx - hx, cy - hy))
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 200:
                continue
            if best is None or d < best[0]:
                best = (d, stats[i])
        if best is None:
            return int(hx - 60), int(hy - 60), 120, 120
        x, y, w, h = best[1][0], best[1][1], best[1][2], best[1][3]
        return int(x), int(y), int(w), int(h)

    def _tool_mask(self, win_bgr: np.ndarray, win_hsv: np.ndarray,
                   hand_local: tuple, hand_box: tuple) -> np.ndarray:
        V = win_hsv[:, :, 2]
        yellow = cv2.inRange(win_hsv,
                             np.array([int(self.p["h_lo"]), int(self.p["s_min"]),
                                       int(self.p["v_min"])]),
                             np.array([int(self.p["h_hi"]), 255, 255]))
        dark = (V < int(self.p["dark_v"])).astype(np.uint8) * 255
        tool = cv2.bitwise_or(yellow, dark)

        if int(self.p["exclude_hand"]):
            b, g, r = cv2.split(win_bgr.astype(np.int16))
            S = win_hsv[:, :, 1]
            warm = (((r - b) > 18) & (r >= g) & (g >= b) &
                    (S < 150) & (V > 110)).astype(np.uint8) * 255
            warm = cv2.dilate(warm, np.ones((9, 9), np.uint8))
            tool = cv2.bitwise_and(tool, cv2.bitwise_not(warm))

        # 建议1：核尺寸自适应（与手框宽度挂钩），避免写死
        k = int(self.p["morph_kernel"])
        if k <= 0:
            k = int(round(hand_box[2] * float(self.p["morph_scale"])))
        k = max(3, k | 1)
        tool = cv2.morphologyEx(tool, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        tool = cv2.morphologyEx(tool, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return tool

    # --------------------------------------------------------------- 主流程
    def update(self, bgr, hsv, gray, t: float = 0.0, deps: dict | None = None) -> list:
        hands = list((deps or {}).get("hand", []))
        self.positions = []
        if not hands:
            self.last_info = "未检测到手 → 无法定位手持工具"
            self._cold = True
            return self.positions

        H, W = gray.shape[:2]
        best = None
        for hp in hands:
            hx, hy = float(hp[0]), float(hp[1])
            # 先估手框（用一个小窗，边界安全）
            probe, px0, py0, _, _ = _safe_crop(bgr, hx - 90, hy - 90, hx + 90, hy + 90)
            if probe.size == 0:
                continue
            ph = cv2.cvtColor(probe, cv2.COLOR_BGR2HSV)
            b, g, r = cv2.split(probe.astype(np.int16))
            warm = (((r - b) > 18) & (r >= g) & (g >= b) &
                    (ph[:, :, 1] < 150) & (ph[:, :, 2] > 110)).astype(np.uint8) * 255
            hb = self._hand_box(warm, (hx - px0, hy - py0))
            hbx, hby, hbw, hbh = hb[0] + px0, hb[1] + py0, hb[2], hb[3]
            hbw = max(60, hbw)
            hbh = max(60, hbh)

            # 搜索窗（建议4：边界安全）
            half_x = max(int(self.p["win_min"]) // 2, int(hbw * float(self.p["win_scale"])))
            half_y = max(int(self.p["win_min"]) // 2, int(hbh * float(self.p["win_scale"])))
            win, x0, y0, x1, y1 = _safe_crop(bgr, hx - half_x, hy - half_y,
                                             hx + half_x, hy + half_y)
            if win.size == 0:
                continue
            win_hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
            hl = (hx - x0, hy - y0)
            hbl = (hbx - x0, hby - y0, hbw, hbh)
            tool = self._tool_mask(win, win_hsv, hl, hbl)

            n, lab, stats, cent = cv2.connectedComponentsWithStats(tool, 8)
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if not (int(self.p["min_area"]) <= area <= int(self.p["max_area"])):
                    continue
                pts = cv2.findNonZero((lab == i).astype(np.uint8))
                if pts is None or len(pts) < 15:
                    continue
                (cx, cy), (rw, rh), _ang = cv2.minAreaRect(pts)
                elong = max(rw, rh) / max(1.0, min(rw, rh))
                if elong < float(self.p["min_elong"]):
                    continue
                d_hand = float(np.hypot(cx - hl[0], cy - hl[1]))
                if d_hand > float(self.p["max_dist_hand"]):
                    continue
                vx, vy, xf, yf = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
                P = pts.reshape(-1, 2).astype(np.float32)
                proj = (P[:, 0] - xf) * vx + (P[:, 1] - yf) * vy
                pa = np.array([xf, yf]) + np.array([vx, vy]) * float(proj.min())
                pb = np.array([xf, yf]) + np.array([vx, vy]) * float(proj.max())
                A = np.array([pa[0] + x0, pa[1] + y0])
                B = np.array([pb[0] + x0, pb[1] + y0])
                hand_p = np.array([hx, hy])
                tip, other = (B, A) if np.hypot(*(B - hand_p)) >= np.hypot(*(A - hand_p)) \\
                    else (A, B)
                score = elong * min(area, 2000) / (1.0 + d_hand / 100.0)
                if best is None or score > best["score"]:
                    best = dict(score=score, tip=tip, other=other, hand=hand_p,
                                elong=elong, area=area, d_hand=d_hand)

        if best is None:
            self.last_info = "手邻域内未找到棒状工具"
            self._cold = True
            return self.positions

        tip = best["tip"].astype(np.float64)
        hand_p = best["hand"].astype(np.float64)
        length = float(np.hypot(*(tip - hand_p)))
        note = ""

        # 建议2：长度外推兜底（吸头探入缝隙 → 掩膜偏短）
        if int(self.p["extrapolate"]) and len(self._len_hist) >= 5:
            avg = float(np.mean(self._len_hist))
            if length < avg * float(self.p["len_ratio"]) and length > 1.0:
                dirv = (tip - hand_p) / length
                ext = min(avg, length + float(self.p["max_extrap"]))
                tip = hand_p + dirv * ext
                length = ext
                self.extrapolated += 1
                note = f"（掩膜偏短，按历史杆长 {avg:.0f}px 外推）"
        if length > 20:
            self._len_hist.append(length)

        # 建议3：冷启动 / 跳变恢复 → 直接信任观测
        dirv = (tip - hand_p) / max(1e-6, length)
        alpha = float(self.p["ema"])
        reason = ""
        if self._cold or self._prev_tip is None:
            alpha, reason = 1.0, "冷启动"
        else:
            jump = float(np.hypot(*(tip - self._prev_tip)))
            turn = float(np.degrees(np.arccos(np.clip(np.dot(dirv, self._prev_dir), -1, 1)))) \\
                if self._prev_dir is not None else 0.0
            if jump > float(self.p["max_jump"]) or turn > float(self.p["max_turn"]):
                alpha, reason = 1.0, "跳变恢复"
        if alpha < 1.0:
            tip = self._prev_tip * (1 - alpha) + tip * alpha
        self._prev_tip = tip
        self._prev_dir = dirv
        self._cold = False

        self.positions = [(float(tip[0]), float(tip[1]))]
        self.last_info = (f"杆长 {length:.0f}px 长宽比 {best['elong']:.1f} 离手 {best['d_hand']:.0f}px "
                          f"α={alpha:.1f}"
                          + (f" [{reason}]" if reason else "") + note)
        return self.positions


'''

if "class RodToolTarget" in s:
    print("RodToolTarget 已存在，跳过")
else:
    s = s.replace(MARK, NEW + MARK, 1)
    print("已插入 RodToolTarget")

# ---------- 3) 注册表 ----------
s = s.replace(
    """TARGETS = {
    HandTarget.id: HandTarget,
    ApplicatorTarget.id: ApplicatorTarget,
}""",
    """TARGETS = {
    HandTarget.id: HandTarget,
    ApplicatorTarget.id: ApplicatorTarget,
    RodToolTarget.id: RodToolTarget,
}""")

io.open(P, "w", encoding="utf-8").write(s)
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
