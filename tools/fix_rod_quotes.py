"""修正 RodToolTarget 里误用的 ASCII 引号（又是这个坑，统一改中文引号）。"""
import ast
import io

P = "scope/targets.py"
s = io.open(P, encoding="utf-8").read()
FIX = [
    ('desc = ("以手为锚点，在手邻域内识别"黄黑相间 / 深色细长"的杆状工具，"',
     'desc = ("以手为锚点，在手邻域内识别「黄黑相间 / 深色细长」的杆状工具，"'),
    ('"""手持棒状工具定位：以手为锚点，在邻域内找"黄黑相间 / 深色细长"的杆状物。',
     '"""手持棒状工具定位：以手为锚点，在邻域内找「黄黑相间 / 深色细长」的杆状物。'),
    ('实测发现：全局找"最大深色块"会被画面里的机架暗区（8~12 万像素）抢走；',
     '实测发现：全局找「最大深色块」会被画面里的机架暗区（8~12 万像素）抢走；'),
    ('Param("exclude_hand", "剔除手框内像素(1=是)"',
     'Param("exclude_hand", "剔除手框内像素(1=是)"'),
]
for a, b in FIX:
    if a in s and a != b:
        s = s.replace(a, b)
        print("已改:", a[:34])

io.open(P, "w", encoding="utf-8").write(s)
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"仍有语法错误 {exc.lineno}: {exc.text}")
