"""修正 RodToolTarget 的两处关键问题：

1. 闭运算核自适应公式太激进（手框宽×0.25 → 29~35px），把吸尘器杆与背景机架、
   阴影连成一大块后被 max_area 整块拒掉。改为小而有界的自适应（5~11px）并限制上限。
2. 深色分支过宽，把机架暗区/裤子/工件暗边都收进来。改为**要求连通域内必须含黄色像素**
   （吸尘器杆黄黑相间的独有特征），这能同时压掉误检与巨型块。
"""
import ast
import io

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()

# ---- 1) 参数：核尺寸说明与默认、新增 require_yellow / min_yellow
s = s.replace(
    '''        Param("morph_kernel", "闭运算核(0=按手框自适应)", "int", 0, 0, 41, 1,
              help="黄段与黑段之间可能有断层，用闭运算连通；0=按手框宽度自适应"),
        Param("morph_scale", "自适应核系数(×手框宽)", "float", 0.25, 0.05, 1.0, 0.05),''',
    '''        Param("morph_kernel", "闭运算核(0=自动)", "int", 0, 0, 21, 1,
              help="仅用于连通黄段与黑段之间的小断层；核太大会把背景也连进来，建议 5~11"),
        Param("morph_scale", "自适应核系数(×手框宽)", "float", 0.06, 0.02, 0.2, 0.01,
              help="自动核 = clamp(手框宽×该系数, 5, 11)"),
        Param("require_yellow", "要求含黄色(1=是)", "int", 1, 0, 1, 1,
              help="吸尘器杆是黄黑相间的；要求连通域内含黄色可排除机架暗区/裤子/阴影"),
        Param("min_yellow", "连通域内最少黄色像素", "int", 30, 1, 2000, 5),''')

# ---- 2) 核尺寸自适应公式
s = s.replace(
    """        # 建议1：核尺寸自适应（与手框宽度挂钩），避免写死
        k = int(self.p["morph_kernel"])
        if k <= 0:
            k = int(round(hand_box[2] * float(self.p["morph_scale"])))
        k = max(3, k | 1)""",
    """        # 建议1：核尺寸自适应，但必须**小而有界**——核太大会把背景一起连进来
        k = int(self.p["morph_kernel"])
        if k <= 0:
            k = int(round(hand_box[2] * float(self.p["morph_scale"])))
        k = max(3, min(21, k) | 1)""")

# ---- 3) 工具掩膜返回黄色掩膜，供"含黄色"判据使用
s = s.replace(
    """        tool = cv2.morphologyEx(tool, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return tool""",
    """        tool = cv2.morphologyEx(tool, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return tool, yellow""")

s = s.replace(
    """            tool = self._tool_mask(win, win_hsv, hl, hbl)

            n, lab, stats, cent = cv2.connectedComponentsWithStats(tool, 8)
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if not (int(self.p["min_area"]) <= area <= int(self.p["max_area"])):
                    continue""",
    """            tool, yellow_win = self._tool_mask(win, win_hsv, hl, hbl)

            n, lab, stats, cent = cv2.connectedComponentsWithStats(tool, 8)
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if not (int(self.p["min_area"]) <= area <= int(self.p["max_area"])):
                    continue
                if int(self.p["require_yellow"]):
                    ycount = int((yellow_win[lab == i] > 0).sum())
                    if ycount < int(self.p["min_yellow"]):
                        continue""")

io.open(P, "w", encoding="utf-8").write(s)
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
