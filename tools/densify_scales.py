"""加密模板缩放档位后重测锚点（模板匹配对缩放敏感，档位密度决定精度）。"""
import io

p = "tools/test_anchor_quads.py"
s = io.open(p, encoding="utf-8").read()
old = 'params={"interval": 1, "min_score": 0.35}'
new = ('params={"interval": 1, "min_score": 0.35, '
       '"template_scales": "0.80,0.85,0.90,0.95,1.00,1.06,1.12,1.18,1.25", '
       '"max_residual": 20.0}')
if old in s:
    io.open(p, "w", encoding="utf-8").write(s.replace(old, new))
    print("已加密缩放档位并放宽残差阈值")
else:
    print("未找到目标串")
