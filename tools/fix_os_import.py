"""给 detector_blocks.py 补上缺失的 os 导入。"""
import ast
import io

P = "scope/detector_blocks.py"
s = io.open(P, encoding="utf-8").read()
head = s.split("import cv2")[0]
if "\nimport os" in head:
    print("已有 import os")
else:
    s = s.replace("from collections import deque", "import os\nfrom collections import deque", 1)
    io.open(P, "w", encoding="utf-8").write(s)
    print("已补 import os")
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
