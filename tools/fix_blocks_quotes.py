"""修正 detector_blocks.py 中新增积木里误用的 ASCII 引号，并做语法检查。"""
import ast
import io

P = "scope/detector_blocks.py"
FIXES = [
    ('区分"还在/已拆"的工步', "区分「还在 / 已拆」的工步"),
    ('desc = ("判断螺丝孔位是「有螺丝」「已拆」还是「被遮挡」。带状态翻转确认与遮挡保护，"\n            "适合「拆四角螺丝」这类需要区分"还在/已拆"的工步。")',
     'desc = ("判断螺丝孔位是「有螺丝」「已拆」还是「被遮挡」。带状态翻转确认与遮挡保护，"\n            "适合拆四角螺丝这类需要区分「还在 / 已拆」的工步。")'),
]
s = io.open(P, encoding="utf-8").read()
for a, b in FIXES:
    if a in s:
        s = s.replace(a, b)
        print("已替换片段:", a[:36].replace("\n", "\\n"))

# 兜底：编译检查，若失败则报告行号
try:
    ast.parse(s)
    print("语法 OK")
    io.open(P, "w", encoding="utf-8").write(s)
except SyntaxError as exc:
    print(f"语法错误 第 {exc.lineno} 行: {exc.text}")
    print("（未写回文件）")
