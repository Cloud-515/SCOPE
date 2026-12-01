"""补上射线扫描需要的参数（ray_step / ray_band_dilate / min_reach / min_hit_frac）。"""
import ast
import io

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()

if "ray_band_dilate" in s:
    print("参数已存在")
else:
    # 在 min_aspect 参数后插入（若不存在则插在 hand_touch_px 前）
    anchor = None
    for cand in ('        Param("min_aspect", "主轴细长比(λ1/λ2)"',
                 '        Param("hand_touch_px", "工具须紧邻手(px)"'):
        if cand in s:
            anchor = cand
            break
    if anchor is None:
        raise SystemExit("未找到插入锚点")
    idx = s.find(anchor)
    ins = '''        Param("ray_step", "射线扫描步长(px)", "int", 4, 2, 12, 1),
        Param("ray_band_dilate", "射线容差(像素)", "int", 9, 3, 31, 2,
              help="工具掩膜先膨胀这么多再做射线采样，容忍杆的宽度"),
        Param("min_reach", "最短连续触达(px)", "int", 70, 20, 400, 5,
              help="低于该值视为没找到杆（避免把噪声当工具）"),
        Param("min_hit_frac", "射线命中率下限", "float", 0.65, 0.2, 1.0, 0.05,
              help="连续段内工具像素的命中比例，太低说明是断续噪声"),
'''
    s = s[:idx] + ins + s[idx:]
    io.open(P, "w", encoding="utf-8").write(s)
    print("已插入射线参数")

try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
