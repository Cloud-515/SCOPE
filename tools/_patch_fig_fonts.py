# -*- coding: utf-8 -*-
"""一次性调整示意图字号（脚本执行后可删除）。"""
from pathlib import Path

p = Path(__file__).with_name("make_copper_eval_figs.py")
s = p.read_text(encoding="utf-8")
repl = [
    ('"端子块 / 铜排", fontsize=8.5', '"端子块 / 铜排", fontsize=10.0'),
    ('"垫片", fontsize=8.2', '"垫片", fontsize=9.5'),
    ('"内六角", fontsize=7.0', '"内六角", fontsize=8.2'),
    ('"g", fontsize=10', '"g", fontsize=11.5'),
    ('"贴合", fontsize=9', '"贴合", fontsize=10.5'),
    ('"相机视线\\n（倾角 θ）", fontsize=8.5', '"相机视线\\n（倾角 θ）", fontsize=10.0'),
    ('title, fontsize=11.5', 'title, fontsize=13.0'),
    ('note, fontsize=8.3', 'note, fontsize=9.5'),
    ('"2 px 可分辨下限", fontsize=7.8', '"2 px 可分辨下限", fontsize=9.5'),
    ('"推荐 ≤30°", fontsize=8.0', '"推荐 ≤30°", fontsize=9.5'),
    ('夹角 θ（°）", fontsize=9', '夹角 θ（°）", fontsize=10.5'),
    ('投影间隙（px）", fontsize=9', '投影间隙（px）", fontsize=10.5'),
    ('fontsize=8, loc="upper right"', 'fontsize=9.5, loc="upper right"'),
    ('fontsize=9.8, color=INK, loc="left"', 'fontsize=11.2, color=INK, loc="left"'),
    ('"5 mm 遮挡风险线", fontsize=7.8', '"5 mm 遮挡风险线", fontsize=9.5'),
    ('投影位移 h·tanθ（mm）", fontsize=9', '投影位移 h·tanθ（mm）", fontsize=10.5'),
    ('fontsize=8, loc="upper left"', 'fontsize=9.5, loc="upper left"'),
    ('"端子块（银白色）", fontsize=7.6', '"端子块（银白色）", fontsize=9.2'),
    ('"径向剖面", fontsize=7.4', '"径向剖面", fontsize=9.2'),
    ('"单槽 patch", fontsize=7.8', '"单槽 patch", fontsize=9.2'),
    ('"可见侧（间隙朝相机）", fontsize=7.8', '"可见侧（间隙朝相机）", fontsize=9.2'),
    ('fontsize=8.4, color=color', 'fontsize=10.0, color=color'),
    ('fontsize=10.0, color=text_color', 'fontsize=11.2, color=text_color'),
    ('fontsize=7.4, color=text_color', 'fontsize=8.6, color=text_color'),
    ('fontsize=7.2, color=color', 'fontsize=8.5, color=color'),
    ('fontsize=8.0, color=MUTED', 'fontsize=9.2, color=MUTED'),
    ('fontsize=9.0, color=INK, fontweight="bold"', 'fontsize=10.5, color=INK, fontweight="bold"'),
    ('fontsize=7.2, color=MUTED, wrap=True', 'fontsize=8.8, color=MUTED, wrap=True'),
    ('fontsize=10.2, color=INK, fontweight="bold"', 'fontsize=11.5, color=INK, fontweight="bold"'),
]
for old, new in repl:
    if old in s:
        s = s.replace(old, new)
    else:
        print("MISS", old)
p.write_text(s, encoding="utf-8")
print("patched")
