"""把配置台的 choice 类参数渲染成下拉框（当前是输入框，需要手打字符串）。"""
import io
import re

P = "tools/config_studio.py"
s = io.open(P, encoding="utf-8").read()

OLD = """        for i, pa in enumerate(cls.params):
            cur = g.params.get(pa.key, pa.default)
            tk.Label(self.param_frame, text=pa.label, anchor=tk.W).grid(
                row=i, column=0, sticky=tk.W, pady=1)
            var = tk.StringVar(value=str(cur))
            e = ttk.Entry(self.param_frame, textvariable=var, width=10)
            e.grid(row=i, column=1, sticky=tk.W)
            var.trace_add("write", lambda *_a, _gid=gid, _k=pa.key, _v=var, _pa=pa:
                          self._apply_param(_gid, _k, _v, _pa))
            tip = f"{pa.lo}~{pa.hi}"
            if pa.help:
                tip += f"  {pa.help}"
            tk.Label(self.param_frame, text=tip, fg="#777", anchor=tk.W).grid(
                row=i, column=2, sticky=tk.W, padx=4)
            self.param_vars[pa.key] = var
"""

NEW = """        for i, pa in enumerate(cls.params):
            cur = g.params.get(pa.key, pa.default)
            tk.Label(self.param_frame, text=pa.label, anchor=tk.W).grid(
                row=i, column=0, sticky=tk.W, pady=1)
            var = tk.StringVar(value=str(cur))
            if pa.kind == "choice" and pa.choices:
                cb = ttk.Combobox(self.param_frame, textvariable=var, width=12,
                                  state="readonly", values=[str(c) for c in pa.choices])
                cb.grid(row=i, column=1, sticky=tk.W)
                cb.bind("<<ComboboxSelected>>",
                        lambda *_a, _gid=gid, _k=pa.key, _v=var:
                        self._apply_param_choice(_gid, _k, _v))
            else:
                ttk.Entry(self.param_frame, textvariable=var, width=10).grid(
                    row=i, column=1, sticky=tk.W)
                var.trace_add("write", lambda *_a, _gid=gid, _k=pa.key, _v=var, _pa=pa:
                              self._apply_param(_gid, _k, _v, _pa))
            tip = " / ".join(str(c) for c in pa.choices) if pa.kind == "choice" \\
                else f"{pa.lo}~{pa.hi}"
            if pa.help:
                tip += f"  {pa.help}"
            tk.Label(self.param_frame, text=tip, fg="#777", anchor=tk.W).grid(
                row=i, column=2, sticky=tk.W, padx=4)
            self.param_vars[pa.key] = var

    def _apply_param_choice(self, gid: str, key: str, var: tk.StringVar) -> None:
        \"\"\"下拉选择类参数：按字符串写入，并立刻作用到运行中的积木（会重置其统计）。\"\"\"
        val = var.get()
        self.cfg.groups[gid].params[key] = val
        if self.runtime:
            blk = self.runtime.blocks.get(gid)
            if blk:
                blk.p = {**blk.p, key: val}
                blk.reset()
        self.status.set(f"参数 {key} 已设为 {val}（积木重置，重新开始统计）")
"""

if OLD in s:
    s = s.replace(OLD, NEW)
    io.open(P, "w", encoding="utf-8").write(s)
    print("已把 choice 参数改为下拉框")
else:
    print("未找到目标片段，需手动改")

# 语法检查
try:
    import ast
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 第 {exc.lineno} 行: {exc.text}")
