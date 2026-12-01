"""RodToolTarget v5：用"从手出发的射线扫描"替代 PCA 求工具方向。

为什么换
--------
PCA 用的是像素整体走向。画面里有多团黄色（手上的杆 + 右侧机架黄框）时，
大簇会把主轴带偏——实测 t=70s 杆端被拉到右侧机架上。

新模型（贴合物理）：工具是**从手出发的一条射线**。沿 180 个方向从手向外扫描，
取"能连续触达工具像素最远"的方向；机架与手之间有断开，连续长度自然很短，
因此不会被选中。末端 = 手 + 方向 × 连续触达长度。
"""
import ast
import io

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()

# 新增/调整参数
s = s.replace(
    '''        Param("min_aspect", "主轴细长比(λ1/λ2)", "float", 1.4, 1.0, 8.0, 0.1,
              help="PCA 主次特征值之比，低于该值视为团状而非杆状"),''',
    '''        Param("ray_step", "射线扫描步长(px)", "int", 4, 2, 12, 1),
        Param("ray_band_dilate", "射线容差(像素)", "int", 9, 3, 31, 2,
              help="工具掩膜先膨胀这么多再做射线采样，容忍杆的宽度"),
        Param("min_reach", "最短连续触达(px)", "int", 70, 20, 400, 5,
              help="低于该值视为没找到杆（避免把噪声当工具）"),
        Param("min_hit_frac", "射线命中率下限", "float", 0.65, 0.2, 1.0, 0.05,
              help="连续段内工具像素的命中比例，太低说明是断续噪声"),''')

# 用射线扫描替换 PCA 段
i0 = s.find("            # ---- PCA 主轴（不依赖连通域完整性）")
i1 = s.find("        if best is None:", i0)
assert i0 > 0 and i1 > i0, (i0, i1)

RAY_BLOCK = '''            # ---- 射线扫描：工具是从手出发的一条射线
            tool_d = cv2.dilate(tool, np.ones((int(self.p["ray_band_dilate"]) | 1,) * 2,
                                              np.uint8))
            hgt, wid = tool_d.shape[:2]
            step = int(self.p["ray_step"])
            rmax = int(self.p["max_dist_hand"])
            best_dir = None
            for deg in range(0, 180, 3):
                th = np.deg2rad(deg)
                dx_, dy_ = float(np.cos(th)), float(np.sin(th))
                reach, hits, total = 0, 0, 0
                for r in range(10, rmax, step):
                    x = int(round(hl[0] + dx_ * r))
                    y = int(round(hl[1] + dy_ * r))
                    if not (0 <= x < wid and 0 <= y < hgt):
                        break
                    total += 1
                    if tool_d[y, x] > 0:
                        hits += 1
                        reach = r
                    elif total - hits > 2:      # 连续中断超过 2 个采样点即停止
                        break
                if total < 3:
                    continue
                frac = hits / max(1, total)
                score = reach * frac
                if best_dir is None or score > best_dir["score"]:
                    best_dir = dict(score=score, dx=dx_, dy=dy_, reach=reach, frac=frac,
                                    hits=hits)
            if best_dir is None:
                continue
            if (best_dir["reach"] < int(self.p["min_reach"]) or
                    best_dir["frac"] < float(self.p["min_hit_frac"])):
                continue
            tip_l = np.array([hl[0] + best_dir["dx"] * best_dir["reach"],
                              hl[1] + best_dir["dy"] * best_dir["reach"]], np.float64)
            A = np.array([tip_l[0] + x0, tip_l[1] + y0], np.float64)
            hand_p = np.array([hx, hy], np.float64)
            length = float(np.hypot(*(A - hand_p)))
            if length < 25:
                continue
            score = best_dir["score"] / (1.0 + length / 400.0)
            if best is None or score > best["score"]:
                best = dict(score=score, tip=A, other=A, hand=hand_p,
                            elong=best_dir["frac"], area=best_dir["hits"], d_hand=0.0)

'''
s = s[:i0] + RAY_BLOCK + s[i1:]

io.open(P, "w", encoding="utf-8").write(s)
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
