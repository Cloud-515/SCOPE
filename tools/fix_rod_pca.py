"""RodToolTarget v2：改用「黄色 ∪ 紧邻黄色的深色」像素做 PCA 主轴。

原因：吸尘器杆常被画面边缘裁断或被手挡住一截，基于**完整连通域**的筛选会把它滤掉
（实测 t=70/76/82 三帧全部因此漏检）。改为：
  工具像素 = 黄色 ∪ (深色 ∩ dilate(黄色))
  → 只保留"贴着黄段的暗段"（即杆的黑节），把机架暗区/阴影/裤子排除在外
  → 对这些像素做 PCA 求主轴，取"离手最远的投影点"作为工作端
这样不依赖连通域的完整性，也不依赖掩膜尺寸是否规则。
"""
import ast
import io

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()

# 新增参数
s = s.replace(
    '''        Param("require_yellow", "要求含黄色(1=是)", "int", 1, 0, 1, 1,
              help="吸尘器杆是黄黑相间的；要求连通域内含黄色可排除机架暗区/裤子/阴影"),
        Param("min_yellow", "连通域内最少黄色像素", "int", 30, 1, 2000, 5),''',
    '''        Param("link_dilate", "暗段与黄段的关联半径", "int", 25, 5, 80, 5,
              help="只保留贴着黄段的暗像素（杆的黑节），排除远处的机架暗区/阴影"),
        Param("min_pixels", "最少工具像素", "int", 150, 30, 5000, 10),
        Param("min_aspect", "主轴细长比(λ1/λ2)", "float", 1.4, 1.0, 8.0, 0.1,
              help="PCA 主次特征值之比，低于该值视为团状而非杆状"),''')

# 替换 update() 主体：改为 PCA 路线
OLD_UPDATE_START = """        H, W = gray.shape[:2]
        best = None
        for hp in hands:"""
NEW_UPDATE_START = """        H, W = gray.shape[:2]
        best = None
        for hp in hands:"""
assert OLD_UPDATE_START in s

# 找到从 "n, lab, stats, cent = cv2.connectedComponentsWithStats(tool, 8)" 到
# "if best is None:" 之间整段替换为 PCA 逻辑
i0 = s.find("            n, lab, stats, cent = cv2.connectedComponentsWithStats(tool, 8)",
            s.find("class RodToolTarget"))
i1 = s.find("        if best is None:", i0)
assert i0 > 0 and i1 > i0, (i0, i1)

PCA_BLOCK = '''            # ---- PCA 主轴（不依赖连通域完整性）
            ys, xs = np.nonzero(tool)
            if len(xs) < int(self.p["min_pixels"]):
                continue
            P = np.stack([xs, ys], axis=1).astype(np.float32)
            mean, eigvec = cv2.PCACompute(P, mean=None)
            if eigvec.shape[0] < 2:
                continue
            d1 = eigvec[0]                      # 主轴方向（图像坐标）
            d2 = eigvec[1]
            proj1 = (P - mean) @ d1
            proj2 = (P - mean) @ d2
            var1, var2 = float(proj1.var()), float(proj2.var())
            aspect = float(np.sqrt(var1 / max(1e-6, var2)))
            if aspect < float(self.p["min_aspect"]):
                continue
            hand_l = np.array([hx - x0, hy - y0], np.float32)
            # 主轴取"离手更远"的那一侧
            if np.dot(hand_l - mean[0], d1) > 0:
                d1 = -d1
            far = int(np.argmax(proj1 if np.dot(hand_l - mean[0], d1) <= 0 else -proj1))
            tip_l = P[far]
            A = np.array([tip_l[0] + x0, tip_l[1] + y0], np.float64)
            hand_p = np.array([hx, hy], np.float64)
            length = float(np.hypot(*(A - hand_p)))
            if length < 25:
                continue
            d_hand = float(np.hypot(*(mean[0] + [x0, y0] - hand_p)))
            score = aspect * min(len(xs), 3000) / (1.0 + d_hand / 100.0)
            if best is None or score > best["score"]:
                best = dict(score=score, tip=A, other=A, hand=hand_p,
                            elong=aspect, area=len(xs), d_hand=d_hand)

'''
s = s[:i0] + PCA_BLOCK + s[i1:]

io.open(P, "w", encoding="utf-8").write(s)
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
