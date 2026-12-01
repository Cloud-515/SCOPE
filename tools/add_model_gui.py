"""给配置台参数表单加：字符串参数（如模型文件路径）的浏览按钮。"""
import ast
import io

P = "tools/config_studio.py"
s = io.open(P, encoding="utf-8").read()

OLD = """            else:
                ttk.Entry(self.param_frame, textvariable=var, width=10).grid(
                    row=i, column=1, sticky=tk.W)
                var.trace_add("write", lambda *_a, _gid=gid, _k=pa.key, _v=var, _pa=pa:
                              self._apply_param(_gid, _k, _v, _pa))"""

NEW = """            elif pa.kind == "str":
                ttk.Entry(self.param_frame, textvariable=var, width=22).grid(
                    row=i, column=1, sticky=tk.W)
                var.trace_add("write", lambda *_a, _gid=gid, _k=pa.key, _v=var, _pa=pa:
                              self._apply_param(_gid, _k, _v, _pa))
                if pa.key in ("model_path", "names_path"):
                    ttk.Button(self.param_frame, text="浏览…", width=6,
                               command=lambda _v=var: self._browse_file(_v)).grid(
                        row=i, column=3, sticky=tk.W, padx=2)
            else:
                ttk.Entry(self.param_frame, textvariable=var, width=10).grid(
                    row=i, column=1, sticky=tk.W)
                var.trace_add("write", lambda *_a, _gid=gid, _k=pa.key, _v=var, _pa=pa:
                              self._apply_param(_gid, _k, _v, _pa))"""

if OLD in s:
    s = s.replace(OLD, NEW, 1)
    print("已加 str 参数分支")
else:
    print("未找到目标片段")

# 追加 _browse_file 方法（放在 _apply_param 之前）
ANCHOR = "    def _apply_param(self, gid: str, key: str, var: tk.StringVar, pa) -> None:"
BROWSE = '''    def _browse_file(self, var: tk.StringVar) -> None:
        """选择模型等文件，并把路径写回参数。"""
        p = filedialog.askopenfilename(title="选择文件",
                                       filetypes=[("ONNX 模型", "*.onnx"),
                                                  ("类别名文件", "*.names"),
                                                  ("全部", "*.*")])
        if p:
            var.set(p)
            self.status.set(f"已选择 {p}")

'''
if "_browse_file" not in s:
    s = s.replace(ANCHOR, BROWSE + ANCHOR, 1)
    print("已加 _browse_file 方法")

# _apply_param 需要支持 str 类型（否则 int() 转换失败会 return）
OLD2 = """    def _apply_param(self, gid: str, key: str, var: tk.StringVar, pa) -> None:
        txt = var.get().strip()
        try:
            val = float(txt) if pa.kind == "float" else int(float(txt))
        except ValueError:
            return"""
NEW2 = """    def _apply_param(self, gid: str, key: str, var: tk.StringVar, pa) -> None:
        txt = var.get().strip()
        if pa.kind == "str":
            val = txt
        else:
            try:
                val = float(txt) if pa.kind == "float" else int(float(txt))
            except ValueError:
                return"""
if OLD2 in s:
    s = s.replace(OLD2, NEW2, 1)
    print("已让 _apply_param 支持字符串参数")

io.open(P, "w", encoding="utf-8").write(s)
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
