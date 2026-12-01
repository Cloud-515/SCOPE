"""RodToolTarget v6：用"从手连通生长"找工具末端（最终版）。

前几版的教训
------------
* PCA：画面里有多团同色物（手上杆 + 机架黄框）时主轴被大簇带偏；
* 射线扫描：把工具掩膜当作可自由穿越的集合，"深色∩近黄"的波纹软管与机架黄框
  连成一条路径，射线顺着软管指向了机架。

最终模型（贴合物理）：**工具与手属于同一个连通体**。做法：
1. 工具掩膜 = 黄色 ∪ (深色 ∩ dilate(黄色))；不再剔除手（手是这条连通体的一端）
2. 与"手（暖色掩膜）"求并集后做小幅膨胀（容忍手套造成的断裂）
3. 从手的位置做连通域标记，只保留与手连通的那一块
4. 在这块里的**工具像素**中取"离手最远"的点作为工作端
"""
import ast
import io

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()

# 1) 新增/调整参数
if 'Param("gap_px"' not in s:
    anchor = '        Param("ray_step", "射线扫描步长(px)"'
    idx = s.find(anchor)
    if idx < 0:
        raise SystemExit("未找到插入锚点")
    s = s[:idx] + '''        Param("gap_px", "容忍断裂(像素)", "int", 14, 2, 60, 2,
              help="手套/阴影会把工具与手分开，膨胀这么大再判断连通"),
        Param("use_dark", "并入暗段(1=是)", "int", 1, 0, 1, 1,
              help="吸尘器杆是黄黑相间的，并入暗段更完整；若波纹软管干扰可关掉"),
''' + s[idx:]

# 2) exclude_hand 默认改为 0（手是连通体的一端，不应剔除）
s = s.replace('Param("exclude_hand", "剔除手框内像素(1=是)", "int", 1, 0, 1, 1),',
              'Param("exclude_hand", "剔除手框内像素(1=是)", "int", 0, 0, 1, 1,\n'
              '              help="默认关：手与工具是同一连通体，剔除会切断连通性"),')

# 3) 工具掩膜：use_dark 开关
s = s.replace("""        dark = (V < int(self.p["dark_v"])).astype(np.uint8) * 255
        tool = cv2.bitwise_or(yellow, dark)""",
              """        dark = (V < int(self.p["dark_v"])).astype(np.uint8) * 255
        if int(self.p["use_dark"]) and int(self.p["link_dilate"]) > 0:
            near_y = cv2.dilate(yellow, np.ones((int(self.p["link_dilate"]) | 1,) * 2,
                                                np.uint8))
            tool = cv2.bitwise_or(yellow, cv2.bitwise_and(dark, near_y))
        else:
            tool = yellow.copy()""")

# 4) 用"连通生长"替换射线扫描段
lines = s.splitlines(keepends=True)
start = next(i for i, l in enumerate(lines) if "# ---- 射线扫描" in l)
end = next(i for i, l in enumerate(lines)
           if "elong=best_dir[\"frac\"], area=best_dir[\"hits\"], d_hand=0.0)" in l)
print(f"替换行区间: {start + 1} ~ {end + 1}")

CONNECTED = '''            # ---- 从手连通生长：工具与手是同一个连通体
            b_, g_, r_ = cv2.split(win_bgr.astype(np.int16))
            S_ = win_hsv[:, :, 1]
            V_ = win_hsv[:, :, 2]
            warm = (((r_ - b_) > 18) & (r_ >= g_) & (g_ >= b_) &
                    (S_ < 150) & (V_ > 110)).astype(np.uint8) * 255
            if int(self.p["exclude_hand"]):
                warm_for_mask = cv2.dilate(warm, np.ones((9, 9), np.uint8))
                tool = cv2.bitwise_and(tool, cv2.bitwise_not(warm_for_mask))
            else:
                tool = tool.copy()

            gap = max(2, int(self.p["gap_px"]))
            # 手 + 工具 一起膨胀后求连通，只保留与手连通的部分
            blob = cv2.bitwise_or(tool, warm)
            blob = cv2.morphologyEx(blob, cv2.MORPH_CLOSE,
                                    np.ones((gap | 1, gap | 1), np.uint8))
            n_lab, lab = cv2.connectedComponents(blob, 8)
            # 手所在连通域的标签
            hx_i = int(np.clip(round(hl[0]), 0, lab.shape[1] - 1))
            hy_i = int(np.clip(round(hl[1]), 0, lab.shape[0] - 1))
            seed = int(lab[hy_i, hx_i])
            if seed == 0:
                # 手心位置恰好落在空洞：取手区域内出现最多的标签
                vals, cnts = np.unique(lab[warm > 0], return_counts=True)
                cand = [(c, v) for v, c in zip(vals, cnts) if v > 0]
                if not cand:
                    continue
                seed = max(cand)[1]
            same = (lab == seed)
            tool_in = np.logical_and(tool > 0, same)
            ys_, xs_ = np.nonzero(tool_in)
            if len(xs_) < int(self.p["min_pixels"]):
                continue
            d2_ = (xs_ - hl[0]) ** 2 + (ys_ - hl[1]) ** 2
            far_i = int(np.argmax(d2_))
            length = float(np.sqrt(d2_[far_i]))
            if length < int(self.p["min_reach"]):
                continue
            A = np.array([xs_[far_i] + x0, ys_[far_i] + y0], np.float64)
            hand_p = np.array([hx, hy], np.float64)
            score = float(length) * len(xs_) / (1.0 + length / 300.0)
            if best is None or score > best["score"]:
                best = dict(score=score, tip=A, other=A, hand=hand_p,
                            elong=1.0, area=len(xs_), d_hand=0.0)
'''
new_lines = lines[:start] + [CONNECTED] + lines[end + 1:]
io.open(P, "w", encoding="utf-8").write("".join(new_lines))
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
