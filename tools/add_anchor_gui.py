"""给配置台加「边角贴合」开关与参数（放在显示设置页末尾）。"""
import ast
import io

P = "tools/config_studio.py"
s = io.open(P, encoding="utf-8").read()

# 1) 在 _build_display_tab 末尾追加边角贴合区
OLD1 = """        self.lbl_alpha = tk.Label(tab, text=f"{self.cfg.vision.overlay_alpha:.2f}")
        self.lbl_alpha.pack(anchor=tk.W, padx=8)
"""
NEW1 = """        self.lbl_alpha = tk.Label(tab, text=f"{self.cfg.vision.overlay_alpha:.2f}")
        self.lbl_alpha.pack(anchor=tk.W, padx=8)

        # ---------------- 边角贴合（模板等比缩放套入） ----------------
        ttk.Separator(tab).pack(fill=tk.X, padx=8, pady=8)
        tk.Label(tab, text="边角贴合（换型号 / 换摆位时自动等比缩放套入）：",
                 anchor=tk.W).pack(fill=tk.X, padx=8)
        self.var_anchor = tk.BooleanVar(value=bool(self.cfg.vision.anchor.get("enabled")))
        ttk.Checkbutton(tab, text="启用边角贴合（定位工件后把模板缩放套入）",
                        variable=self.var_anchor,
                        command=self._apply_anchor).pack(anchor=tk.W, padx=8, pady=2)
        tk.Label(tab, text="锚点范围默认取『整体识别范围』；特征在稳像参考视图上匹配，"
                           "重复纹理不会造成错配。",
                 wraplength=430, justify=tk.LEFT, fg="#555").pack(fill=tk.X, padx=8)
        self.anchor_param_frame = ttk.Frame(tab)
        self.anchor_param_frame.pack(fill=tk.X, padx=8, pady=2)
        self.anchor_param_vars: dict = {}
        self._build_anchor_params()

    # ----------------------------------------------------------- 边角贴合参数
    def _build_anchor_params(self) -> None:
        for w in self.anchor_param_frame.winfo_children():
            w.destroy()
        self.anchor_param_vars = {}
        from scope.anchor import CornerAnchor
        params = self.cfg.vision.anchor.setdefault("params", {})
        for i, pa in enumerate(CornerAnchor.params):
            cur = params.get(pa.key, pa.default)
            tk.Label(self.anchor_param_frame, text=pa.label, anchor=tk.W).grid(
                row=i, column=0, sticky=tk.W, pady=1)
            var = tk.StringVar(value=str(cur))
            ttk.Entry(self.anchor_param_frame, textvariable=var, width=10).grid(
                row=i, column=1, sticky=tk.W)
            var.trace_add("write", lambda *_a, _k=pa.key, _v=var, _p=pa:
                          self._apply_anchor_param(_k, _v, _p))
            tk.Label(self.anchor_param_frame,
                     text=f"{pa.lo}~{pa.hi}  {pa.help}".strip(),
                     fg="#777", anchor=tk.W, wraplength=240, justify=tk.LEFT).grid(
                row=i, column=2, sticky=tk.W, padx=4)
            self.anchor_param_vars[pa.key] = var

    def _apply_anchor(self) -> None:
        a = self.cfg.vision.anchor
        a["enabled"] = bool(self.var_anchor.get())
        if not a.get("quad") and self.cfg.vision.work_area:
            a["quad"] = [[float(x), float(y)] for x, y in self.cfg.vision.work_area]
        self.status.set("已启用边角贴合（试跑时生效）" if a["enabled"] else "已关闭边角贴合")

    def _apply_anchor_param(self, key: str, var: tk.StringVar, pa) -> None:
        txt = var.get().strip()
        try:
            val = float(txt) if pa.kind == "float" else int(float(txt))
        except (ValueError, TypeError):
            val = txt
        self.cfg.vision.anchor.setdefault("params", {})[key] = val
"""

if OLD1 in s:
    s = s.replace(OLD1, NEW1, 1)
    io.open(P, "w", encoding="utf-8").write(s)
    print("已加入边角贴合界面")
else:
    print("未找到插入点")

try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
