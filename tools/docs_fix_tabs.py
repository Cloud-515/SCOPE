"""小修文档措辞：页签数量与顺序（主题定位页插在工步页之前）。"""
import io

p = "docs/配置台使用说明.md"
s = io.open(p, encoding="utf-8").read()
repl = [
    ("## 2. 界面四个页签怎么用", "## 2. 界面五个页签怎么用"),
    ("### ③ 工步流程页", "### ④ 工步流程页"),
    ("### ④ 显示设置页", "### ⑤ 显示设置页"),
    ("③ 在「工步流程」页", "④ 在「工步流程」页"),
    ("在「② 检测方式」页，每个区域组从", "在「② 检测方式」页，每个区域组从"),
]
for a, b in repl:
    if a in s and a != b:
        s = s.replace(a, b)
        print("改写:", a, "->", b)
io.open(p, "w", encoding="utf-8").write(s)
print("完成")
