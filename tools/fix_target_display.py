"""修复：试跑/预览应强制运行所有已启用的目标定位，并把定位信息画在画面上。

背景：上一轮加入"按需执行目标定位"后，严格门控下若当前工步不需要目标定位
（例如步骤1 四角螺丝），手部/杆状工具定位就完全不跑 → 画面上看不到任何标记，
用户无法判断定位是否正确。

修改：
1. StudioRuntime.process / run 增加 force_targets 参数；
2. 配置台试跑、预览工具、run_config --show-targets 均强制开启；
3. draw_targets 支持显示每个定位器的文字信息；
4. 面板字号调大，缩略显示时也能看清。
"""
import ast
import io

# ---------------- 1) 运行时：force_targets ----------------
P1 = "scope/studio_core.py"
s1 = io.open(P1, encoding="utf-8").read()

s1 = s1.replace(
    """    def _update_targets(self, ref: np.ndarray, ref_hsv: np.ndarray, ref_gray: np.ndarray,
                        t: float) -> dict:""",
    """    def _update_targets(self, ref: np.ndarray, ref_hsv: np.ndarray, ref_gray: np.ndarray,
                        t: float, force: bool = False) -> dict:""")

s1 = s1.replace(
    """        # 只执行"当前工步的积木真正需要"的定位器（+ 其依赖），省算力
        need = self._needed_targets()
        if need is not None:""",
    """        # 只执行"当前工步的积木真正需要"的定位器（+ 其依赖），省算力；
        # force=True（诊断/试跑）时全部执行，便于观察定位是否正确
        need = None if force else self._needed_targets()
        if need is not None:""")

s1 = s1.replace(
    """    def process(self, frame: np.ndarray, t: float) -> dict:""",
    """    def process(self, frame: np.ndarray, t: float, force_targets: bool = False) -> dict:""")

s1 = s1.replace(
    """        self._update_targets(ref, ref_hsv, ref_gray, t)""",
    """        self._update_targets(ref, ref_hsv, ref_gray, t, force=force_targets)""")

s1 = s1.replace(
    """    def run(self, start: float | None = None, limit: float | None = None,
            stride: int = 1, on_frame=None, max_frames: int | None = None):""",
    """    def run(self, start: float | None = None, limit: float | None = None,
            stride: int = 1, on_frame=None, max_frames: int | None = None,
            force_targets: bool = False):""")

s1 = s1.replace(
    """                st = self.process(frame, t)""",
    """                st = self.process(frame, t, force_targets=force_targets)""")

# 2) draw_targets 支持信息文本 + 面板字号
s1 = s1.replace(
    """    def draw_targets(self, img: np.ndarray, positions: dict, scale: float = 1.0) -> None:""",
    """    def draw_targets(self, img: np.ndarray, positions: dict, scale: float = 1.0,
                     infos: dict | None = None) -> None:""")

s1 = s1.replace(
    """                cv2.putText(img, tid, (cx + 18, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, tid, (cx + 18, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, col, 1, cv2.LINE_AA)""",
    """                txt = tid if not infos or tid not in infos else f"{tid}: {infos[tid]}"
                cv2.putText(img, txt[:46], (cx + 18, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, txt[:46], (cx + 18, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, col, 1, cv2.LINE_AA)""")

s1 = s1.replace(
    """            cv2.putText(img, panel_state.get("title", ""), (20, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2, cv2.LINE_AA)
            for i, ln in enumerate(lines):
                cv2.putText(img, ln, (20, 60 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (235, 235, 235), 1, cv2.LINE_AA)""",
    """            cv2.putText(img, panel_state.get("title", ""), (20, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 220, 255), 2, cv2.LINE_AA)
            for i, ln in enumerate(lines):
                cv2.putText(img, ln, (20, 66 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (235, 235, 235), 1, cv2.LINE_AA)""")

s1 = s1.replace(
    """            lines = panel_state.get("lines", [])
            h = 30 + 22 * len(lines)""",
    """            lines = panel_state.get("lines", [])
            h = 40 + 30 * len(lines)""")

io.open(P1, "w", encoding="utf-8").write(s1)

# ---------------- 2) 配置台：试跑强制开启 + 显示信息 ----------------
P2 = "tools/config_studio.py"
s2 = io.open(P2, encoding="utf-8").read()
s2 = s2.replace(
    """        t = rt.cap.get(cv2.CAP_PROP_POS_FRAMES) / rt.fps
        states = rt.process(frame, t)""",
    """        t = rt.cap.get(cv2.CAP_PROP_POS_FRAMES) / rt.fps
        # 试跑是诊断模式：强制运行所有已启用的目标定位，便于核对定位是否正确
        states = rt.process(frame, t, force_targets=True)""")

s2 = s2.replace(
    """        rt.cfg.draw_gates(img, rt.blocks)
        rt.cfg.draw_targets(img, rt.target_positions_ref, scale=1.0 / max(1e-6, rt.scale))""",
    """        rt.cfg.draw_gates(img, rt.blocks)
        infos = {tid: tp.last_info for tid, tp in rt.targets.items()}
        rt.cfg.draw_targets(img, rt.target_positions_ref,
                            scale=1.0 / max(1e-6, rt.scale), infos=infos)""")

s2 = s2.replace(
    """            "lines": [f"t={t:5.1f}s"] + [
                f"[{'OK' if s['ok'] else ('>>' if s['active'] else '--')}] "
                f"{s['step'].name}  {s['n_ok']}/{s['n']}" for s in rt.step_status()]})""",
    """            "lines": [f"t={t:5.1f}s  目标定位: " + (", ".join(
                f"{tid}={len(v)}" for tid, v in rt.target_positions_ref.items()) or "无")] + [
                f"[{'OK' if s['ok'] else ('>>' if s['active'] else '--')}] "
                f"{s['step'].name}  {s['n_ok']}/{s['n']}" for s in rt.step_status()]})""")

io.open(P2, "w", encoding="utf-8").write(s2)

# ---------------- 3) 预览工具 & run_config ----------------
P3 = "tools/studio_preview.py"
s3 = io.open(P3, encoding="utf-8").read()
s3 = s3.replace(
    """    n = rt.run(start=run_start, limit=run_end - run_start + 1.0 / rt.fps,
               stride=1, on_frame=on_frame)""",
    """    n = rt.run(start=run_start, limit=run_end - run_start + 1.0 / rt.fps,
               stride=1, on_frame=on_frame, force_targets=True)""")
s3 = s3.replace(
    """            img = rt.cfg.render_overlay(frame.copy(), states, panel_state={""",
    """            rt.cfg.draw_targets(frame, rt.target_positions_ref,
                                scale=1.0 / max(1e-6, rt.scale),
                                infos={tid: tp.last_info for tid, tp in rt.targets.items()})
            img = rt.cfg.render_overlay(frame.copy(), states, panel_state={""")
io.open(P3, "w", encoding="utf-8").write(s3)

P4 = "tools/run_config.py"
s4 = io.open(P4, encoding="utf-8").read()
s4 = s4.replace(
    """    ap.add_argument("--show", action="store_true", help="实时显示（Esc 退出）")""",
    """    ap.add_argument("--show", action="store_true", help="实时显示（Esc 退出）")
    ap.add_argument("--show-targets", action="store_true",
                    help="强制运行并显示所有已启用的目标定位（诊断用）")""")
s4 = s4.replace(
    """        rt.run(start=args.start, limit=args.limit, stride=max(1, args.stride), on_frame=on_frame)""",
    """        rt.run(start=args.start, limit=args.limit, stride=max(1, args.stride),
               on_frame=on_frame, force_targets=args.show_targets)""")
s4 = s4.replace(
    """        img = cfg.render_overlay(frame.copy(), states,
                                 panel_state={"title": "SCOPE 配置驱动运行", "lines": lines})""",
    """        if args.show_targets:
            cfg.draw_targets(frame, rt.target_positions_ref,
                             scale=1.0 / max(1e-6, rt.scale),
                             infos={tid: tp.last_info for tid, tp in rt.targets.items()})
        img = cfg.render_overlay(frame.copy(), states,
                                 panel_state={"title": "SCOPE 配置驱动运行", "lines": lines})""")
io.open(P4, "w", encoding="utf-8").write(s4)

for p in (P1, P2, P3, P4):
    try:
        ast.parse(io.open(p, encoding="utf-8").read())
        print(f"{p} 语法 OK")
    except SyntaxError as exc:
        print(f"{p} 语法错误 {exc.lineno}: {exc.text}")
