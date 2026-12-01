"""给「涂抹器热力图」积木加 source=auto：优先用杆端定位，认不到就退回手位置。

理由：实测 rod_tool 精度高（认到时杆端确实落在杆上）但召回只有 34%
（参考视频里吸尘器杆常只有一小截在画面内）；而手部定位是稳定的。
降级到"手位置"虽不如杆端精确，但比整段丢帧好得多。
"""
import ast
import io

P = "scope/detector_blocks.py"
s = io.open(P, encoding="utf-8").read()

s = s.replace(
    """        Param("source", "涂抹器来源", "choice", "rod_tool", 0, 0, 0,
              choices=["rod_tool", "applicator", "hand"],
              help="rod_tool=手持棒状工具定位（推荐）；applicator=深色末端；hand=手位置"),""",
    """        Param("source", "涂抹器来源", "choice", "auto", 0, 0, 0,
              choices=["auto", "rod_tool", "applicator", "hand"],
              help="auto=优先杆端(rod_tool)，认不到退回手位置(hand)；也可强制指定其一"),""")

s = s.replace(
    """    def targets_needed(self) -> list:
        return [str(self.p["source"])]""",
    """    def targets_needed(self) -> list:
        src = str(self.p["source"])
        if src == "auto":
            return ["rod_tool", "hand"]      # 优先 rod_tool，退回 hand
        return [src]""")

s = s.replace(
    """    def update(self, ctx: DetectContext) -> None:
        ds = self._ensure_canvas(ctx)
        pts = list(ctx.targets_ref.get(str(self.p["source"]), []))""",
    """    def update(self, ctx: DetectContext) -> None:
        ds = self._ensure_canvas(ctx)
        src = str(self.p["source"])
        if src == "auto":
            pts = list(ctx.targets_ref.get("rod_tool") or ctx.targets_ref.get("hand") or [])
            self.fell_back = not ctx.targets_ref.get("rod_tool")
        else:
            pts = list(ctx.targets_ref.get(src, []))
            self.fell_back = False""")

s = s.replace(
    """        self._val = [0.0] * len(self.regions)
        self._done = [False] * len(self.regions)
        self._painted = 0""",
    """        self._val = [0.0] * len(self.regions)
        self._done = [False] * len(self.regions)
        self._painted = 0
        self.fell_back = False       # 本次是否退化到手位置""")

io.open(P, "w", encoding="utf-8").write(s)
try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")
