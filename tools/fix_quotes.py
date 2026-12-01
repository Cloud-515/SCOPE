"""修正 detector_blocks.py 中字符串内误用的 ASCII 引号（改为中文引号）。"""
import io

PATH = "scope/detector_blocks.py"
FIXES = [
    ('用于判断"已在焊环上画线"。', '用于判断“已在焊环上画线”。'),
    ('可判"有/无"。', '可判“有/无”。'),
    ('Param("on", "判定为"有"的占比"', 'Param("on", "判定为“有”的占比"'),
    ('Param("off", "判定为"无"的占比"', 'Param("off", "判定为“无”的占比"'),
    ('统计"持续变化"的横向分格比例。', '统计“持续变化”的横向分格比例。'),
    ('统计区域内"持续运动"的分格比例。', '统计区域内“持续运动”的分格比例。'),
    ('用于为工步确认提供"\n            "有人接触过该区域"的证据',
     '用于为工步确认提供“有人接触过该区域”的证据'),
    ('""有人接触过该区域"的证据', '“有人接触过该区域”的证据'),
]

src = io.open(PATH, encoding="utf-8").read()
for old, new in FIXES:
    if old in src:
        src = src.replace(old, new)
        print("已替换:", old[:40].replace("\n", "\\n"))
    else:
        print("未找到（可能已修）:", old[:40].replace("\n", "\\n"))

# 兜底：逐个字符串字面量检查——把 "xx" 形式的行内引号换成中文引号
lines = src.splitlines()
out = []
for ln in lines:
    # 仅处理 Param(...) 的 label 与 desc = (...) 这类定义的引号冲突
    if ln.count('"') > 2 and ('Param(' in ln or 'desc =' in ln or 'help=' in ln):
        # 把第 2、3 个引号（属于标签内部）替换为中文引号
        idx = [i for i, ch in enumerate(ln) if ch == '"']
        if len(idx) >= 4:
            ln2 = list(ln)
            # 保留最外两对引号，把中间成对出现的引号替换为中文
            for j in range(2, len(idx) - 2, 2):
                ln2[idx[j]] = '“'
                if j + 1 < len(idx) - 2:
                    ln2[idx[j + 1]] = '”'
            candidate = "".join(ln2)
            try:
                compile(candidate, "<t>", "exec")
                ln = candidate
            except SyntaxError:
                pass
    out.append(ln)
io.open(PATH, "w", encoding="utf-8").write("\n".join(out) + "\n")

try:
    compile(io.open(PATH, encoding="utf-8").read(), PATH, "exec")
    print("\n语法检查通过")
except SyntaxError as exc:
    print(f"\n仍有语法错误：第 {exc.lineno} 行: {exc.text}")
