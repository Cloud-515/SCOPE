"""按精确模式补上射线参数定义（上次的检查被代码里的引用字符串骗过了）。"""
import ast
import io

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()

NEEDLE = 'Param("ray_band_dilate"'
if NEEDLE in s:
    print("Param 定义已存在")
else:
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
              help="低于该值视为没找到杆"),
        Param("min_hit_frac", "射线命中率下限", "float", 0.65, 0.2, 1.0, 0.05,
              help="连续段内工具像素的命中比例，太低说明是断续噪声"),
'''
    s = s[:idx] + ins + s[idx:]
    io.open(P, "w", encoding="utf-8").write(s)
    print("已插入 4 个射线参数")

try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
