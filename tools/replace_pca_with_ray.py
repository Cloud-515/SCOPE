"""把 PCA 段替换为"从手出发的射线扫描"（精确按行号区间替换）。"""
import ast
import io

P = "scope/targets.py"
lines = io.open(P, encoding="utf-8").read().splitlines(keepends=True)

# 定位 PCA 段：从 "P = np.stack([xs, ys]" 到 "d_hand=d_hand)" 那一行
start = next(i for i, l in enumerate(lines) if "P = np.stack([xs, ys]" in l)
end = next(i for i, l in enumerate(lines) if "elong=aspect, area=len(xs), d_hand=d_hand)" in l)
print(f"替换行区间: {start + 1} ~ {end + 1}")
print("首行:", lines[start].rstrip())
print("末行:", lines[end].rstrip())

RAY = '''            # ---- 射线扫描：工具是从手出发的一条射线（比 PCA 抗多簇干扰）
            dil = int(self.p["ray_band_dilate"]) | 1
            tool_d = cv2.dilate(tool, np.ones((dil, dil), np.uint8))
            hgt, wid = tool_d.shape[:2]
            step = int(self.p["ray_step"])
            rmax = int(self.p["max_dist_hand"])
            best_dir = None
            for deg in range(0, 180, 3):
                th = np.deg2rad(deg)
                dx_, dy_ = float(np.cos(th)), float(np.sin(th))
                reach, hits, total = 0, 0, 0
                for r in range(10, rmax, step):
                    xx = int(round(hl[0] + dx_ * r))
                    yy = int(round(hl[1] + dy_ * r))
                    if not (0 <= xx < wid and 0 <= yy < hgt):
                        break
                    total += 1
                    if tool_d[yy, xx] > 0:
                        hits += 1
                        reach = r
                    elif total - hits > 2:      # 连续中断即停止（机架与手之间有断开）
                        break
                if total < 3:
                    continue
                frac = hits / max(1, total)
                score = reach * frac
                if best_dir is None or score > best_dir["score"]:
                    best_dir = dict(score=score, dx=dx_, dy=dy_, reach=reach,
                                    frac=frac, hits=hits)
            if best_dir is None:
                continue
            if (best_dir["reach"] < int(self.p["min_reach"]) or
                    best_dir["frac"] < float(self.p["min_hit_frac"])):
                continue
            hand_p = np.array([hx, hy], np.float64)
            A = np.array([hx + best_dir["dx"] * best_dir["reach"],
                          hy + best_dir["dy"] * best_dir["reach"]], np.float64)
            length = float(np.hypot(*(A - hand_p)))
            if length < 25:
                continue
            score = best_dir["score"] / (1.0 + length / 400.0)
            if best is None or score > best["score"]:
                best = dict(score=score, tip=A, other=A, hand=hand_p,
                            elong=best_dir["frac"], area=best_dir["hits"], d_hand=0.0)
'''

new_lines = lines[:start] + [RAY] + lines[end + 1:]
io.open(P, "w", encoding="utf-8").write("".join(new_lines))
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
