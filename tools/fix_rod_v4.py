"""RodToolTarget v4：工具像素必须"紧邻手"，排除画面里其它黄色/深色大结构。

实测问题：t=70s 时杆端落在画面最右侧 —— 右侧**机架的黄色框架**被黄色掩膜收进来，
PCA 选到了那个更大的簇。而真正的杆就在手上（黄黑相间那截）。

对策：以手为原点，要求"离手最近的工具像素"在 hand_touch_px 以内
（手里握着的工具一定贴着手套；机架黄框离手 289px 会被排除）。
"""
import ast
import io

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()

# 1) 新增参数
s = s.replace(
    '''        Param("max_dist_hand", "与手的最大距离(px)", "int", 150, 30, 600, 10),''',
    '''        Param("hand_touch_px", "工具须紧邻手(px)", "int", 70, 10, 300, 5,
              help="离手最近的工具像素必须在此距离内——手里握着的工具一定贴着手套，"
                   "可排除画面里其它黄色/深色大结构（如机架黄框）"),
        Param("max_dist_hand", "工具像素离手上限(px)", "int", 420, 60, 1200, 20,
              help="超过该距离的工具像素不参与 PCA，避免远处大结构把主轴带偏"),''')

# 2) 在 PCA 之前做"紧邻手 + 距离上限"过滤
s = s.replace(
    """            # ---- PCA 主轴（不依赖连通域完整性）
            ys, xs = np.nonzero(tool)
            if len(xs) < int(self.p["min_pixels"]):
                continue""",
    """            # ---- 工具像素必须紧邻手，且在合理距离内
            ys, xs = np.nonzero(tool)
            if len(xs) < int(self.p["min_pixels"]):
                continue
            d2 = (xs - hl[0]) ** 2 + (ys - hl[1]) ** 2
            if float(np.sqrt(d2.min())) > float(self.p["hand_touch_px"]):
                continue                      # 这团东西没贴着手 → 不是手持工具
            near = d2 <= float(self.p["max_dist_hand"]) ** 2
            xs, ys = xs[near], ys[near]
            if len(xs) < int(self.p["min_pixels"]):
                continue""")

io.open(P, "w", encoding="utf-8").write(s)
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
