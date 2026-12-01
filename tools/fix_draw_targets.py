"""统一修正各处 draw_targets 调用的坐标系（应使用参考视图坐标）。"""
import io

EDITS = [
    ("tools/test_p1.py",
     "cfg.draw_targets(img, rt.target_positions)",
     "cfg.draw_targets(img, rt.target_positions_ref, scale=1.0 / max(1e-6, rt.scale))"),
    ("tools/test_gates.py",
     "rt.cfg.draw_targets(img, rt.target_positions)",
     "rt.cfg.draw_targets(img, rt.target_positions_ref, scale=1.0 / max(1e-6, rt.scale))"),
    ("tools/config_studio.py",
     "rt.cfg.draw_targets(img, rt.target_positions)",
     "rt.cfg.draw_targets(img, rt.target_positions_ref, scale=1.0 / max(1e-6, rt.scale))"),
]

for path, old, new in EDITS:
    s = io.open(path, encoding="utf-8").read()
    if old in s:
        io.open(path, "w", encoding="utf-8").write(s.replace(old, new))
        print(f"已修正 {path}")
    else:
        print(f"未找到目标串：{path}")
