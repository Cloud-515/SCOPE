#!/usr/bin/env python
"""SCOPE 图形化配置台（tkinter，无需安装任何新库）。

用途
----
不写代码就能完成：
  1. 划定「整体视觉识别范围」（作业区多边形）与排除区；
  2. 画检测区域（矩形 / 四边形），可对同一区域做**阵列克隆**（画一个自动生成一片）；
  3. 给每个区域组**下拉选择**检测方式（黑色细线 / 亮金属块 / 指定颜色 / 相对变化 /
     运动覆盖 / 遮挡接触），参数用滑块与输入框调整，全部中文标签；
  4. 定义工步顺序与完成条件（全部 / 比例 / 个数）；
  5. 勾选检测窗口上要显示的识别框、颜色、透明度、标签；
  6. 保存 / 载入配置，或直接「试跑」在视频上验证效果。

操作速查（窗口内也有提示）
--------------------------
  左键拖空白      画矩形区域（默认加到当前选中的区域组）
  左键拖框体      移动该区域
  左键拖手柄      缩放 / 改顶点（Shift=等比，Alt=中心缩放；轴对齐框）
  Ctrl+左键拖拽   画作业区（整体识别范围）
  Alt+左键拖拽    画排除区
  右键点击区域    选中该区域
  方向键          微调选中区域位置（Shift+方向键 = 更大步长）
  Delete          删除选中区域
  鼠标滚轮        以光标为中心缩放
  中键拖拽        平移画面
  双击区域        放大到该区域
  试跑中按下鼠标  自动暂停，松手继续
  Ctrl+Z / Ctrl+Y 撤销 / 重做
  Esc             取消本次拖动
"""
from __future__ import annotations

import math
import os
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

# 源码运行时把仓库根（含 scope/）放进 sys.path；exe 运行时 scope 已打包在内部。
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)                       # SCOPE_Studio
_ROOT = os.path.dirname(_PROJECT)                       # 仓库根
if not getattr(sys, "frozen", False):
    for _p in (_ROOT, _PROJECT):
        if os.path.isdir(os.path.join(_p, "scope")):
            if _p not in sys.path:
                sys.path.insert(0, _p)
            break

from scope.detector_blocks import BLOCKS, block_choices  # noqa: E402
from scope.region_edit import (apply_handle_drag, as_points, bbox,  # noqa: E402
                               frame_points_to_ref, handle_points,
                               point_in_polygon, polygon_area, rect_points_to_ref,
                               sanitize_points, ref_points_to_frame,
                               ref_points_to_rect, translate_points)
from scope.runtime import install_crash_handler, log_exception, prepare  # noqa: E402
from scope.studio_core import (Group, Region, Step, StudioConfig,  # noqa: E402
                               StudioRuntime)
from scope.targets import TARGETS, target_choices  # noqa: E402

CONFIG_PATH = "config/studio.json"
VIDEO_DEFAULT = "参考视频.mp4"
AUTOSAVE_MS = 500          # 松手后多久自动保存
RENDER_MIN_MS = 33         # 拖拽时的最大重绘频率（约 30Hz）
HANDLE_HIT = 10.0          # 角点手柄命中半径（屏幕像素）
EDGE_HIT = 7.0             # 边中点手柄命中半径（小框时避免抢框体）
SMALL_BOX_PX = 40.0        # 屏幕尺寸小于此值的框只画 4 个角手柄，避免手柄挤成一团
MAX_VIEW_SCALE = 2.5       # 放大上限（1080p 下约 4800x2700）


class StudioApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("SCOPE 实验配置台（不参与生产）—— 检测区域 / 检测方式 / 工步 / 显示")
        root.geometry("1500x900")

        self.cfg = StudioConfig.load(CONFIG_PATH) if os.path.exists(CONFIG_PATH) \
            else StudioConfig.from_roi_json("config/roi.json") \
            if os.path.exists("config/roi.json") else StudioConfig()
        self.frame = None            # 参考帧（BGR）
        self.current_group = None    # 当前用于新建区域的组
        self.selected: Region | None = None
        self.runtime: StudioRuntime | None = None
        self.states: dict = {}
        self._photo = None
        self.plane_pts: list = []     # 正在点的工件顶面四点（左上→右上→右下→左下）

        # 视图变换（ref=参考帧 / raw=当前帧 / rect=矫正图）
        self.view_mode = "ref"
        self.view_scale = 1.0
        self.view_offset = [0, 0]
        self.view_auto_fit = True
        self.view_image_size = (0, 0)
        self._view_frame = None       # 当前显示画面（不含叠加层，取色用）
        self._ref_base = None         # 参考帧缩放缓存
        self._ref_base_key = None

        # 拖拽/编辑
        self._drag = None             # {"kind","region","handle","orig","start_ref",...}
        self._pan = None
        self._row_of: dict = {}
        self._hover_handle = None
        self._selecting = False
        self.drag_start = None
        self.drag_last = None
        self.drag_mode = "region"     # region | work | exclude

        # 试跑
        self._run_paused = False
        self._auto_paused = False
        self._last_run = None
        self._run_token = 0

        # 撤销 / 自动保存
        self._history: list = []
        self._redo: list = []
        self._dirty = False
        self._autosave_after = None
        self._render_after = None
        self._last_render_t = 0.0

        self._build_ui()
        self._load_reference()
        self._refresh_all()
        root.bind("<Delete>", self._on_delete_key)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<ButtonPress-2>", self._on_pan_press)
        self.canvas.bind("<B2-Motion>", self._on_pan_drag)
        self.canvas.bind("<ButtonRelease-2>", self._on_pan_release)
        self.canvas.bind("<Motion>", self._on_hover)
        self.canvas.bind("<Leave>", lambda e: self.canvas.config(cursor=""))
        self.canvas.bind("<Double-1>", self._on_double_click)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        for seq, dx, dy in (("<Left>", -1, 0), ("<Right>", 1, 0),
                            ("<Up>", 0, -1), ("<Down>", 0, 1)):
            root.bind(seq, lambda e, _dx=dx, _dy=dy: self._on_arrow(e, _dx, _dy))
        root.bind("<Control-z>", lambda e: self._on_undo_key(e))
        root.bind("<Control-y>", lambda e: self._on_redo_key(e))
        root.bind("<Control-Shift-Z>", lambda e: self._on_redo_key(e))
        root.bind("<Escape>", lambda e: self._on_escape(e))
        root.bind("<Control-s>", lambda e: self.save_config())

    # ================================================================ 界面搭建
    def _build_ui(self) -> None:
        banner = tk.Label(
            self.root,
            text="实验台（不参与生产）：这里的检测方式、参数、工步和目标定位只用于沙盒试跑；"
                 "生产检测参数请在主程序「配方」页配置，生产 ROI 以「同步到主程序标定」为准。",
            bg="#fff3cd", fg="#8a5a00", anchor="w", padx=8, pady=4)
        banner.pack(side=tk.TOP, fill=tk.X)
        top = ttk.Frame(self.root)
        top.pack(side=tk.TOP, fill=tk.X, padx=6, pady=4)
        ttk.Button(top, text="打开视频…", command=self.choose_video).pack(side=tk.LEFT)
        ttk.Label(top, text="参考帧(秒):").pack(side=tk.LEFT, padx=(10, 2))
        self.var_ref = tk.StringVar(value=str(self.cfg.reference_time))
        ttk.Entry(top, textvariable=self.var_ref, width=7).pack(side=tk.LEFT)
        ttk.Button(top, text="取帧", command=self._load_reference).pack(side=tk.LEFT, padx=4)
        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        ttk.Button(top, text="保存配置", command=self.save_config).pack(side=tk.LEFT)
        ttk.Button(top, text="载入配置", command=self.load_config).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="校验配置", command=self.validate_config).pack(side=tk.LEFT)
        ttk.Button(top, text="▶ 试跑 20 秒", command=self.try_run).pack(side=tk.LEFT, padx=8)
        ttk.Button(top, text="■ 停止", command=self.stop_run).pack(side=tk.LEFT)
        self.btn_pause = ttk.Button(top, text="⏸ 暂停", command=self.toggle_pause)
        self.btn_pause.pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="⏭ 跳到下一步", command=self.skip_step).pack(side=tk.LEFT, padx=4)
        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        self.var_plane = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="画工件顶面(点4个角)", variable=self.var_plane,
                        command=self._toggle_plane).pack(side=tk.LEFT)
        ttk.Button(top, text="清空顶面", command=self.clear_plane).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="输出预览图", command=self.export_preview).pack(side=tk.LEFT, padx=8)
        ttk.Button(top, text="适应窗口", command=self.fit_view).pack(side=tk.LEFT, padx=4)
        self.var_pick = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="取色模式(点击画面取色)", variable=self.var_pick,
                        command=self._toggle_pick).pack(side=tk.LEFT, padx=6)

        body = ttk.Frame(self.root)
        body.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(body, bg="#202020", width=1000, height=620,
                                highlightthickness=0)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0), pady=4)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<ButtonPress-3>", self._on_right_click)

        right = ttk.Notebook(body, width=470)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=6, pady=4)
        self._build_region_tab(right)
        self._build_group_tab(right)
        self._build_target_tab(right)
        self._build_step_tab(right)
        self._build_display_tab(right)

        self.status = tk.StringVar(value="就绪")
        ttk.Label(self.root, textvariable=self.status, relief=tk.SUNKEN,
                  anchor=tk.W).pack(side=tk.BOTTOM, fill=tk.X)

    # ----------------------------------------------------------- 区域页
    def _build_region_tab(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb)
        nb.add(tab, text="① 检测区域")
        tk.Label(tab, text="新建区域时加入的组：", anchor=tk.W).pack(fill=tk.X, padx=6, pady=(8, 2))
        self.combo_newgroup = ttk.Combobox(tab, state="readonly", width=40)
        self.combo_newgroup.pack(fill=tk.X, padx=6)
        self.combo_newgroup.bind("<<ComboboxSelected>>", self._on_newgroup_change)

        tk.Label(tab, text="左键拖空白=新建；拖框体=移动；拖手柄=缩放。\n"
                           "滚轮以光标为中心缩放，中键拖拽平移，双击区域放大。",
                 fg="#555", justify=tk.LEFT).pack(padx=6, pady=6, anchor=tk.W)
        f0 = ttk.Frame(tab)
        f0.pack(fill=tk.X, padx=6, pady=(0, 2))
        ttk.Button(f0, text="撤销 (Ctrl+Z)", command=self.undo).pack(side=tk.LEFT)
        ttk.Button(f0, text="重做 (Ctrl+Y)", command=self.redo).pack(side=tk.LEFT, padx=4)
        ttk.Button(f0, text="适应窗口", command=self.fit_view).pack(side=tk.LEFT)
        ttk.Separator(tab).pack(fill=tk.X, padx=6, pady=4)
        tk.Label(tab, text="阵列克隆（画一个 → 自动生成一片）：", anchor=tk.W).pack(fill=tk.X, padx=6)
        f = ttk.Frame(tab)
        f.pack(fill=tk.X, padx=6, pady=4)
        self.var_rows = tk.StringVar(value="4")
        self.var_cols = tk.StringVar(value="13")
        self.var_dx = tk.StringVar(value="")
        self.var_dy = tk.StringVar(value="")
        for label, var, w in (("行数", self.var_rows, 5), ("列数", self.var_cols, 5),
                              ("横向间距", self.var_dx, 6), ("纵向间距", self.var_dy, 6)):
            ttk.Label(f, text=label).pack(side=tk.LEFT)
            ttk.Entry(f, textvariable=var, width=w).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Button(tab, text="对选中区域执行阵列克隆", command=self.clone_array).pack(padx=6, pady=2)
        tk.Label(tab, text="（间距留空 = 按区域尺寸自动，横 1.05 倍、纵 1.6 倍）",
                 fg="#555").pack(padx=6, anchor=tk.W)

        ttk.Separator(tab).pack(fill=tk.X, padx=6, pady=6)
        tk.Label(tab, text="区域列表（双击定位，选中后可删除 / 改组）：",
                 anchor=tk.W).pack(fill=tk.X, padx=6)
        cols = ("name", "group", "x", "y", "w", "h")
        self.tree = ttk.Treeview(tab, columns=cols, show="headings", height=14)
        for c, t, w in (("name", "名称", 170), ("group", "所属组", 90),
                        ("x", "X", 50), ("y", "Y", 50), ("w", "宽", 50), ("h", "高", 50)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor=tk.W)
        self.tree.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        self.tree.bind("<Double-1>", lambda e: self._zoom_to_selected())
        f2 = ttk.Frame(tab)
        f2.pack(fill=tk.X, padx=6, pady=4)
        ttk.Button(f2, text="删除选中", command=self.delete_selected).pack(side=tk.LEFT)
        ttk.Button(f2, text="改名", command=self.rename_selected).pack(side=tk.LEFT, padx=4)
        self.combo_movegroup = ttk.Combobox(f2, state="readonly", width=18)
        self.combo_movegroup.pack(side=tk.LEFT, padx=4)
        ttk.Button(f2, text="移动到该组", command=self.move_selected).pack(side=tk.LEFT)

    # ----------------------------------------------------------- 组与检测方式页
    def _build_group_tab(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb)
        nb.add(tab, text="② 检测方式")
        tk.Label(tab, text="区域组（同类区域归为一组，共用一种检测方式）：",
                 anchor=tk.W).pack(fill=tk.X, padx=6, pady=(8, 2))
        self.list_groups = tk.Listbox(tab, height=8, exportselection=False)
        self.list_groups.pack(fill=tk.X, padx=6)
        self.list_groups.bind("<<ListboxSelect>>", lambda e: self._on_group_select())
        f = ttk.Frame(tab)
        f.pack(fill=tk.X, padx=6, pady=4)
        ttk.Button(f, text="新增组", command=self.add_group).pack(side=tk.LEFT)
        ttk.Button(f, text="删除组", command=self.del_group).pack(side=tk.LEFT, padx=4)
        ttk.Button(f, text="重命名", command=self.rename_group).pack(side=tk.LEFT)

        ttk.Separator(tab).pack(fill=tk.X, padx=6, pady=6)
        tk.Label(tab, text="检测方式（积木）：", anchor=tk.W).pack(fill=tk.X, padx=6)
        self.combo_block = ttk.Combobox(tab, state="readonly", width=40,
                                       values=[f"{bid} — {name}" for bid, name in block_choices()])
        self.combo_block.pack(fill=tk.X, padx=6, pady=2)
        self.combo_block.bind("<<ComboboxSelected>>", self._on_block_change)
        self.lbl_block_desc = tk.Label(tab, text="", wraplength=430, justify=tk.LEFT, fg="#333")
        self.lbl_block_desc.pack(fill=tk.X, padx=6, pady=(0, 6))

        tk.Label(tab, text="参数（改完自动生效，试跑时可继续调）：", anchor=tk.W).pack(fill=tk.X, padx=6)
        self.param_frame = ttk.Frame(tab)
        self.param_frame.pack(fill=tk.X, padx=6, pady=2)
        self.param_vars: dict = {}

    # ----------------------------------------------------------- 目标定位页
    def _build_target_tab(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb)
        nb.add(tab, text="③ 目标定位")
        tk.Label(tab, text="目标定位给出「目标当前在哪」，供关卡序列等积木使用。",
                 wraplength=440, justify=tk.LEFT).pack(fill=tk.X, padx=6, pady=(8, 2))
        tk.Label(tab, text="手 / 吸尘器不在工件平面上，程序会在稳像参考视图里定位它们，"
                           "再换算给工件坐标系——所以这里配的是“怎么找到它们”。",
                 wraplength=440, justify=tk.LEFT, fg="#555").pack(fill=tk.X, padx=6, pady=(0, 6))

        self.list_targets = tk.Listbox(tab, height=4, exportselection=False)
        self.list_targets.pack(fill=tk.X, padx=6)
        self.list_targets.bind("<<ListboxSelect>>", lambda e: self._sync_target_widgets())
        self.target_enable_vars: dict = {}
        self.target_param_frame = ttk.Frame(tab)
        self.target_param_frame.pack(fill=tk.X, padx=6, pady=6)
        self.target_param_vars: dict = {}

    def _refresh_target_list(self) -> None:
        self.list_targets.delete(0, tk.END)
        for tid, name in target_choices():
            cfg = self.cfg.targets.get(tid, {})
            flag = "已启用" if cfg.get("enabled") else "未启用"
            self.list_targets.insert(tk.END, f"{name}  [{flag}]")

    def _current_target_id(self):
        sel = self.list_targets.curselection()
        if not sel:
            return None
        ids = [t[0] for t in target_choices()]
        return ids[sel[0]] if sel[0] < len(ids) else None

    def _sync_target_widgets(self) -> None:
        for w in self.target_param_frame.winfo_children():
            w.destroy()
        self.target_param_vars = {}
        tid = self._current_target_id()
        if not tid or tid not in TARGETS:
            return
        tcfg = self.cfg.targets.setdefault(tid, {"enabled": False, "params": {}})
        var = tk.BooleanVar(value=tcfg.get("enabled", False))
        ttk.Checkbutton(self.target_param_frame, text=f"启用「{TARGETS[tid].name}」",
                        variable=var,
                        command=lambda t=tid, v=var: self._apply_target_enable(t, v)
                        ).grid(row=0, column=0, columnspan=3, sticky=tk.W, pady=(0, 4))
        self.target_param_vars["__enable__"] = var
        cls = TARGETS[tid]
        for i, pa in enumerate(cls.params, start=1):
            cur = tcfg.get("params", {}).get(pa.key, pa.default)
            tk.Label(self.target_param_frame, text=pa.label, anchor=tk.W).grid(
                row=i, column=0, sticky=tk.W, pady=1)
            pvar = tk.StringVar(value=str(cur))
            ttk.Entry(self.target_param_frame, textvariable=pvar, width=10).grid(
                row=i, column=1, sticky=tk.W)
            pvar.trace_add("write", lambda *_a, _t=tid, _k=pa.key, _v=pvar, _pa=pa:
                           self._apply_target_param(_t, _k, _v, _pa))
            tip = f"{pa.lo}~{pa.hi}"
            if pa.help:
                tip += f"  {pa.help}"
            tk.Label(self.target_param_frame, text=tip, fg="#777", anchor=tk.W).grid(
                row=i, column=2, sticky=tk.W, padx=4)
            self.target_param_vars[pa.key] = pvar

    def _apply_target_enable(self, tid: str, var: tk.BooleanVar) -> None:
        self.cfg.targets.setdefault(tid, {"enabled": False, "params": {}})
        self.cfg.targets[tid]["enabled"] = bool(var.get())
        self._refresh_target_list()
        self.status.set(f"{TARGETS[tid].name} {'已启用' if var.get() else '已停用'}")

    def _apply_target_param(self, tid: str, key: str, var: tk.StringVar, pa) -> None:
        txt = var.get().strip()
        try:
            val = float(txt) if pa.kind == "float" else int(float(txt))
        except ValueError:
            return
        tcfg = self.cfg.targets.setdefault(tid, {"enabled": False, "params": {}})
        tcfg.setdefault("params", {})[key] = val
        if self.runtime:
            tp = self.runtime.targets.get(tid)
            if tp:
                tp.p = {**tp.p, key: val}
                tp.reset()

    # ----------------------------------------------------------- 取色模式
    def _toggle_pick(self) -> None:
        if self.var_pick.get():
            self.status.set("取色模式：点击画面上的目标颜色，写入当前组的颜色参数")
        else:
            self.status.set("已退出取色模式")

    def _pick_color(self, sx: int, sy: int) -> bool:
        """把画面点击处的颜色写入当前组积木的颜色参数。返回是否成功。"""
        ix, iy = self._screen_to_view(sx, sy)
        src = self._view_frame if self._view_frame is not None else self.frame
        if src is None or not (0 <= ix < src.shape[1] and 0 <= iy < src.shape[0]):
            return False
        patch = src[max(0, int(iy) - 3):int(iy) + 4, max(0, int(ix) - 3):int(ix) + 4]
        if patch.size == 0:
            return False
        bgr = np.median(patch.reshape(-1, 3), axis=0)
        hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
        gid = self._current_group_id() or self.current_group
        if not gid:
            self.status.set(f"取样颜色 BGR=({bgr[0]:.0f},{bgr[1]:.0f},{bgr[2]:.0f}) "
                            f"HSV=({h},{s},{v})，但未选中区域组")
            return True
        g = self.cfg.groups[gid]
        if g.block == "color":
            # 色相放宽 ±12，饱和度/亮度取实际值的 0.6 倍作为下限
            g.params.update({"h_lo": max(0, h - 12), "h_hi": min(179, h + 12),
                             "s_min": max(30, int(s * 0.6)), "v_min": max(40, int(v * 0.6))})
            self._build_param_form()
            self._mark_dirty()
            self.status.set(f"已把取到的颜色写入「{g.name}」：H {h - 12}~{h + 12}, "
                            f"S≥{max(30, int(s * 0.6))}, V≥{max(40, int(v * 0.6))}")
        else:
            self.status.set(f"取样 HSV=({h},{s},{v})；当前组「{g.name}」用的是"
                            f"{g.block}，取色仅对『指定颜色占比』生效")
        return True

    # ----------------------------------------------------------- 工步页
    def _build_step_tab(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb)
        nb.add(tab, text="③ 工步流程")
        tk.Label(tab, text="工步按从上到下顺序判定；只有当前工步在评估（省算力、防串扰）。",
                 wraplength=440, justify=tk.LEFT).pack(fill=tk.X, padx=6, pady=(8, 2))
        self.var_strict = tk.BooleanVar(value=bool(self.cfg.vision.strict_eval))
        ttk.Checkbutton(tab, text="只评估当前工步（省算力 + 防止前序动作污染后续判据）",
                        variable=self.var_strict,
                        command=self._apply_strict).pack(anchor=tk.W, padx=6, pady=(0, 4))
        self.list_steps = tk.Listbox(tab, height=9, exportselection=False)
        self.list_steps.pack(fill=tk.X, padx=6)
        self.list_steps.bind("<<ListboxSelect>>", lambda e: self._on_step_select())
        f = ttk.Frame(tab)
        f.pack(fill=tk.X, padx=6, pady=4)
        ttk.Button(f, text="新增工步", command=self.add_step).pack(side=tk.LEFT)
        ttk.Button(f, text="删除", command=self.del_step).pack(side=tk.LEFT, padx=4)
        ttk.Button(f, text="上移", command=lambda: self.move_step(-1)).pack(side=tk.LEFT)
        ttk.Button(f, text="下移", command=lambda: self.move_step(1)).pack(side=tk.LEFT, padx=4)

        ttk.Separator(tab).pack(fill=tk.X, padx=6, pady=6)
        tk.Label(tab, text="工步名称：", anchor=tk.W).pack(fill=tk.X, padx=6)
        self.var_stepname = tk.StringVar()
        ttk.Entry(tab, textvariable=self.var_stepname, width=48).pack(fill=tk.X, padx=6)
        self.var_stepname.trace_add("write", lambda *_: self._apply_step_edit())

        tk.Label(tab, text="包含的区域组（勾选）：", anchor=tk.W).pack(fill=tk.X, padx=6, pady=(6, 0))
        self.step_group_frame = ttk.Frame(tab)
        self.step_group_frame.pack(fill=tk.X, padx=6)
        self.step_group_vars: dict = {}

        f2 = ttk.Frame(tab)
        f2.pack(fill=tk.X, padx=6, pady=6)
        tk.Label(f2, text="完成条件：").pack(side=tk.LEFT)
        self.var_rule = tk.StringVar(value="ratio")
        ttk.Combobox(f2, textvariable=self.var_rule, state="readonly", width=10,
                     values=["all", "ratio", "count"]).pack(side=tk.LEFT)
        tk.Label(f2, text="阈值：").pack(side=tk.LEFT, padx=(8, 2))
        self.var_ruleval = tk.StringVar(value="1.0")
        ttk.Entry(f2, textvariable=self.var_ruleval, width=7).pack(side=tk.LEFT)
        tk.Label(f2, text="(all=全部 / ratio=比例 0~1 / count=个数)").pack(side=tk.LEFT, padx=6)
        self.var_rule.trace_add("write", lambda *_: self._apply_step_edit())
        self.var_ruleval.trace_add("write", lambda *_: self._apply_step_edit())

    # ----------------------------------------------------------- 显示页
    def _build_display_tab(self, nb: ttk.Notebook) -> None:
        tab = ttk.Frame(nb)
        nb.add(tab, text="④ 显示设置")
        self.var_show_work = tk.BooleanVar(value=self.cfg.vision.show_work_area)
        self.var_show_panel = tk.BooleanVar(value=self.cfg.vision.show_panel)
        self.var_show_labels = tk.BooleanVar(value=self.cfg.vision.show_labels)
        self.var_label_mode = tk.StringVar(value=self.cfg.vision.label_mode)
        for text, var in (("显示整体识别范围（作业区）", self.var_show_work),
                          ("显示左上角状态面板", self.var_show_panel),
                          ("显示区域标签", self.var_show_labels)):
            ttk.Checkbutton(tab, text=text, variable=var,
                            command=self._apply_display).pack(anchor=tk.W, padx=8, pady=3)
        f = ttk.Frame(tab)
        f.pack(fill=tk.X, padx=8, pady=4)
        tk.Label(f, text="标签显示范围：").pack(side=tk.LEFT)
        ttk.Combobox(f, textvariable=self.var_label_mode, state="readonly", width=14,
                     values=["reached", "all", "none"]).pack(side=tk.LEFT)
        tk.Label(f, text="reached=仅已完成").pack(side=tk.LEFT, padx=6)

        # ---------------- 工步分层显示 / 试跑视图 ----------------
        ttk.Separator(tab).pack(fill=tk.X, padx=8, pady=8)
        tk.Label(tab, text="工步分层显示（试跑时只显示当前工步的框与检测方式）：",
                 anchor=tk.W).pack(fill=tk.X, padx=8)
        f2 = ttk.Frame(tab)
        f2.pack(fill=tk.X, padx=8, pady=2)
        self.var_step_display = tk.StringVar(value=self.cfg.vision.step_display)
        ttk.Combobox(f2, textvariable=self.var_step_display, state="readonly", width=13,
                     values=["current", "keep_done", "all"]).pack(side=tk.LEFT)
        tk.Label(f2, text="current=只显示当前工步\nkeep_done=当前+已完成\nall=全部显示",
                 justify=tk.LEFT, fg="#555").pack(side=tk.LEFT, padx=6)
        self.var_step_display.trace_add("write", lambda *_: self._apply_display())
        self.var_rect_view = tk.BooleanVar(value=False)
        ttk.Checkbutton(tab, text="试跑显示『工件平面矫正视图』（各判据实际所在的空间）",
                        variable=self.var_rect_view).pack(anchor=tk.W, padx=8, pady=2)
        self.var_rect_view.trace_add("write", lambda *_: self._on_rect_view_changed())

        ttk.Separator(tab).pack(fill=tk.X, padx=8, pady=8)
        tk.Label(tab, text="各区域组的显示（勾选=显示框；可单独设颜色）：",
                 anchor=tk.W).pack(fill=tk.X, padx=8)
        self.group_disp_frame = ttk.Frame(tab)
        self.group_disp_frame.pack(fill=tk.X, padx=8, pady=4)
        self.group_disp_vars: dict = {}

        ttk.Separator(tab).pack(fill=tk.X, padx=8, pady=8)
        tk.Label(tab, text="叠加填充透明度：", anchor=tk.W).pack(fill=tk.X, padx=8)
        self.var_alpha = tk.DoubleVar(value=self.cfg.vision.overlay_alpha)
        ttk.Scale(tab, from_=0.0, to=0.5, variable=self.var_alpha,
                  command=lambda v: self._apply_display()).pack(fill=tk.X, padx=8)
        self.lbl_alpha = tk.Label(tab, text=f"{self.cfg.vision.overlay_alpha:.2f}")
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

    # ================================================================ 视频与画面
    def choose_video(self) -> None:
        p = filedialog.askopenfilename(title="选择视频",
                                       filetypes=[("视频", "*.mp4 *.avi *.mov *.mkv"), ("全部", "*.*")])
        if p:
            self.cfg.video = p
            self._load_reference()

    def _load_reference(self) -> None:
        try:
            self.cfg.reference_time = float(self.var_ref.get())
        except ValueError:
            pass
        cap = cv2.VideoCapture(self.cfg.video)
        if not cap.isOpened():
            messagebox.showerror("打不开视频", f"{self.cfg.video}\n请先点『打开视频…』")
            return
        cap.set(cv2.CAP_PROP_POS_MSEC, self.cfg.reference_time * 1000.0)
        ok, f = cap.read()
        cap.release()
        if not ok:
            messagebox.showerror("取帧失败", "读不到该时刻的画面")
            return
        self.frame = f
        self.runtime = None
        self.states = {}
        self._last_run = None
        self._run_paused = False
        self._auto_paused = False
        self.view_mode = "ref"
        self.view_auto_fit = True
        self._ref_base = None
        self._ref_base_key = None
        self._fit_view()
        self._refresh_view()
        self.status.set(f"已取参考帧 {self.cfg.reference_time}s  {f.shape[1]}x{f.shape[0]}")

    # --------------------------------------------------- 视图变换与缩放/平移
    def _fit_view(self, image_size=None) -> None:
        """让整幅画面（或指定尺寸）适配画布，并居中。"""
        if image_size is None:
            if self.view_mode == "rect" and self.runtime is not None and self.runtime.roi is not None:
                image_size = tuple(int(v) for v in self.runtime.roi.rect_size)
            elif self._last_run is not None:
                fr = self._last_run.get("frame")
                if fr is not None:
                    image_size = (fr.shape[1], fr.shape[0])
            if image_size is None and self.frame is not None:
                image_size = (self.frame.shape[1], self.frame.shape[0])
        if not image_size:
            return
        w, h = max(1, int(image_size[0])), max(1, int(image_size[1]))
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 80:
            cw = 1000
        if ch < 80:
            ch = 620
        self.view_scale = min(cw / w, ch / h) * 0.98
        self.view_offset = [int((cw - w * self.view_scale) / 2),
                            int((ch - h * self.view_scale) / 2)]
        self.view_image_size = (w, h)
        self.view_auto_fit = True

    def _screen_to_view(self, sx: float, sy: float) -> tuple:
        s = max(1e-6, self.view_scale)
        return ((sx - self.view_offset[0]) / s, (sy - self.view_offset[1]) / s)

    def _view_to_screen(self, vx: float, vy: float) -> tuple:
        return (vx * self.view_scale + self.view_offset[0],
                vy * self.view_scale + self.view_offset[1])

    def _to_screen(self, x: float, y: float) -> tuple:
        return self._view_to_screen(x, y)

    def _to_image(self, x: float, y: float) -> tuple:
        """兼容旧调用：屏幕 -> 当前视图像素。"""
        return self._screen_to_view(x, y)

    def _screen_to_ref(self, sx: float, sy: float) -> tuple:
        """屏幕像素 -> 参考帧原始像素（三种视图各自逆变换）。"""
        vx, vy = self._screen_to_view(sx, sy)
        return self._view_to_ref(vx, vy)

    def _view_to_ref(self, vx: float, vy: float) -> tuple:
        if self.view_mode == "raw" and self.runtime is not None:
            # tracker.matrix 定义在检测分辨率下，必须带 scale 才能对原始像素求逆
            p = frame_points_to_ref([[vx, vy]], self.runtime.tracker.matrix, self.runtime.scale)
            return float(p[0, 0]), float(p[0, 1])
        if self.view_mode == "rect" and self.runtime is not None and self.runtime.roi is not None:
            p = rect_points_to_ref([[vx, vy]], self.runtime.roi.H_board)
            return float(p[0, 0]), float(p[0, 1])
        return float(vx), float(vy)

    def _ref_points_to_view(self, points) -> np.ndarray:
        """参考帧原始像素 -> 当前视图像素（ref/raw/rect）。"""
        p = as_points(points)
        if self.view_mode == "raw" and self.runtime is not None:
            return ref_points_to_frame(p, self.runtime.tracker.matrix, self.runtime.scale)
        if self.view_mode == "rect" and self.runtime is not None and self.runtime.roi is not None:
            return ref_points_to_rect(p, self.runtime.roi.H_board)
        return p

    def _region_view_points(self, region: Region) -> np.ndarray:
        """某个区域在当前视图里的点；运行时优先用已经算好的叠加点。"""
        if self.runtime is not None and self.view_mode in ("raw", "rect"):
            ov = self.runtime.rect_points() if self.view_mode == "rect" \
                else self.runtime.display_points()
            pts = ov.get(region.id)
            if pts is not None:
                return as_points(pts)
        return as_points(region.points)

    def _frame_size(self) -> tuple:
        if self.frame is None:
            return (0, 0)
        return (self.frame.shape[1], self.frame.shape[0])

    def _anchor_enabled(self) -> bool:
        return bool((self.cfg.vision.anchor or {}).get("enabled"))

    def _on_wheel(self, event) -> str:
        if self.frame is None and self._last_run is None:
            return "break"
        vx, vy = self._screen_to_view(event.x, event.y)
        factor = 1.15 if event.delta > 0 else 1 / 1.15
        self.view_scale = max(0.05, min(MAX_VIEW_SCALE, self.view_scale * factor))
        self.view_offset = [int(event.x - vx * self.view_scale),
                            int(event.y - vy * self.view_scale)]
        self.view_auto_fit = False
        # 放大到 1:1 以上时自动冻结试跑：否则每帧都要按高倍率重绘，跟手性很差
        if self.runtime is not None and not self._run_paused and self.view_scale > 1.0:
            self._auto_paused = True
            self._set_paused(True)
        self._refresh_view_throttled()
        return "break"

    def _on_pan_press(self, event) -> None:
        if self.frame is None and self._last_run is None:
            return
        if self.runtime is not None and not self._run_paused and self.view_scale > 1.0:
            self._auto_paused = True
            self._set_paused(True)
        self._pan = (event.x, event.y, list(self.view_offset))
        self.canvas.config(cursor="fleur")

    def _on_pan_drag(self, event) -> None:
        if not self._pan:
            return
        x0, y0, off = self._pan
        new_offset = [off[0] + event.x - x0, off[1] + event.y - y0]
        dx = new_offset[0] - self.view_offset[0]
        dy = new_offset[1] - self.view_offset[1]
        self.view_offset = new_offset
        self.view_auto_fit = False
        # 平移只移动画布图元，不重新生成底图（高倍放大时重绘要 ~240ms）
        self.canvas.move("base", dx, dy)
        self._draw_selection_canvas()
        self._draw_rubber_band()

    def _on_pan_release(self, event) -> None:
        self._pan = None
        self.canvas.config(cursor="")

    def fit_view(self) -> None:
        self.view_auto_fit = True
        self._fit_view()
        self._refresh_view()

    def _on_canvas_configure(self, event) -> None:
        if event.widget is not self.canvas:
            return
        if self.frame is None and self._last_run is None:
            return
        if self.view_auto_fit:
            self._fit_view()
        self._refresh_view()

    def _on_hover(self, event) -> None:
        if self._drag or self._pan or (self.frame is None and self._last_run is None):
            return
        if self._anchor_enabled():
            return
        if self.selected is not None:
            key = self._hit_handle(event.x, event.y)
            if key:
                if key != self._hover_handle:
                    self._hover_handle = key
                    self._draw_selection_canvas()
                self.canvas.config(cursor="sizing")
                return
        if self._hover_handle is not None:
            self._hover_handle = None
            self._draw_selection_canvas()
        ref = self._screen_to_ref(event.x, event.y)
        self.canvas.config(cursor="fleur" if self._hit_region(*ref) is not None else "crosshair")

    # ================================================================ 绘制
    def _refresh_view(self) -> None:
        """按当前状态重绘（试跑画面或参考帧）。渲染异常只报错，不打断拖拽/after 链。"""
        try:
            if self.runtime is not None and self._last_run is not None:
                self._render_run_frame()
            else:
                self._redraw()
        except Exception as exc:                       # noqa: BLE001
            log_exception("SCOPE_Studio", type(exc), exc, exc.__traceback__)
            try:
                self.status.set(f"重绘失败：{exc}（详情见 logs/）")
            except Exception:
                pass

    def _refresh_view_throttled(self) -> None:
        """拖拽时最多约 30Hz 重绘，避免高频 Motion 把界面拖慢。"""
        now = time.perf_counter()
        if now - self._last_render_t >= RENDER_MIN_MS / 1000.0:
            self._last_render_t = now
            self._refresh_view()
        elif self._render_after is None:
            self._render_after = self.root.after(
                RENDER_MIN_MS, self._flush_render)

    def _flush_render(self) -> None:
        self._render_after = None
        self._last_render_t = time.perf_counter()
        self._refresh_view()

    def _reference_base(self) -> np.ndarray:
        """参考帧按当前缩放的缓存底图（不带叠加层）。"""
        key = (id(self.frame), self.frame.shape, round(self.view_scale, 6))
        if self._ref_base is not None and self._ref_base_key == key:
            return self._ref_base.copy()
        if abs(self.view_scale - 1.0) > 1e-9:
            img = cv2.resize(self.frame, None, fx=self.view_scale, fy=self.view_scale,
                             interpolation=cv2.INTER_AREA if self.view_scale < 1
                             else cv2.INTER_LINEAR)
        else:
            img = self.frame.copy()
        self._ref_base = img
        self._ref_base_key = key
        return img.copy()

    def _show_image(self, img_bgr: np.ndarray, offset=None) -> None:
        """底图只负责画面本身；选中框/手柄/橡皮筋是画布上的矢量图元。

        这样拖动时不需要重新生成整幅 PhotoImage（2.5 倍缩放下约 240ms/次），
        只移动几个 canvas item，拖动可以保持流畅。
        """
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        ox, oy = offset if offset is not None else self.view_offset
        self.canvas.create_image(ox, oy, anchor=tk.NW, image=self._photo, tags="base")
        self._draw_selection_canvas()
        self._draw_rubber_band()

    def _visible_handles(self, view_pts):
        """小框只保留 4 个角手柄；边中点留给放大后的精细调整。"""
        p = as_points(view_pts)
        hs = handle_points(p)
        x0, y0, x1, y1 = bbox(p)
        if min(x1 - x0, y1 - y0) * self.view_scale < SMALL_BOX_PX:
            hs = [h for h in hs if h[0].startswith("v")]
        return hs

    def _draw_selection_canvas(self) -> None:
        """在画布上画选中框 + 手柄 + 实时尺寸（屏幕坐标，不触发底图重绘）。"""
        self.canvas.delete("edit")
        if self.selected is None:
            return
        view = self._region_view_points(self.selected)
        pts = as_points(view)
        if len(pts) < 3:
            return
        s, ox, oy = self.view_scale, self.view_offset[0], self.view_offset[1]
        screen = [(float(x) * s + ox, float(y) * s + oy) for x, y in pts]
        self.canvas.create_polygon(*[c for p in screen for c in p],
                                   outline="#00ffff", fill="", width=2, tags="edit")
        for key, hx, hy in self._visible_handles(view):
            x, y = hx * s + ox, hy * s + oy
            color = "#00ffff" if key == self._hover_handle else "#ffffff"
            self.canvas.create_rectangle(x - 4, y - 4, x + 4, y + 4,
                                         fill=color, outline="#000000", tags="edit")
        x0, y0, x1, y1 = bbox(view)
        self.canvas.create_text(x0 * s + ox + 10, max(14, y0 * s + oy - 10),
                                text=f"{x1 - x0:.0f} x {y1 - y0:.0f}",
                                anchor="nw", fill="#00ffff",
                                font=("Consolas", 11, "bold"), tags="edit")
        self.canvas.tag_raise("edit")

    def _draw_rubber_band(self) -> None:
        self.canvas.delete("rubber")
        if not self.drag_start or not self.drag_last:
            return
        color = {"region": "#00ff00", "work": "#ffa03c", "exclude": "#505050"}[self.drag_mode]
        x0, y0 = self.drag_start
        x1, y1 = self.drag_last
        self.canvas.create_rectangle(x0, y0, x1, y1, outline=color, width=2, tags="rubber")
        self.canvas.tag_raise("rubber")

    def _redraw(self) -> None:
        if self.frame is None:
            return
        if self.runtime is not None and self._last_run is not None:
            self._render_run_frame()
            return
        self.view_mode = "ref"
        self._view_frame = self.frame
        img = self._reference_base()
        s = self.view_scale
        # 区域
        for g in self.cfg.groups.values():
            col = tuple(int(c) for c in g.color) if g.visible else (140, 140, 140)
            for r in self.cfg.regions_of(g.id):
                if self.selected is not None and r.id == self.selected.id:
                    continue          # 选中框由画布矢量层画，底图里不再烧录，拖动才不重影
                pts = np.int32(np.round(np.array(r.points) * s))
                reached = self.states.get(r.id, (False, ""))[0]
                c2 = col if reached else (90, 90, 235)
                thick = 2 if (self.selected and r.id == self.selected.id) else (2 if reached else 1)
                cv2.polylines(img, [pts], True, c2, thick, cv2.LINE_AA)
        # 作业区与排除区
        if self.cfg.vision.work_area:
            cv2.polylines(img, [np.int32(np.round(np.array(self.cfg.vision.work_area) * s))],
                          True, (255, 160, 60), 2, cv2.LINE_AA)
        for ex in self.cfg.vision.exclude:
            if ex:
                cv2.polylines(img, [np.int32(np.round(np.array(ex) * s))], True,
                              (80, 80, 80), 2, cv2.LINE_AA)
        # 工件顶面（决定透视矫正的那四条边）与正在点的四点
        bq = self.cfg.vision.board_quad
        if bq and len(bq) == 4:
            pts_bq = np.int32(np.round(np.array(bq) * s))
            cv2.polylines(img, [pts_bq], True, (90, 220, 90), 2, cv2.LINE_AA)
            self.cfg.text_renderer().draw(img, "工件顶面(透视基准)",
                                          (int(pts_bq[0][0]) + 6, int(pts_bq[0][1]) - 24),
                                          (90, 220, 90), 18)
        for i, p in enumerate(self.plane_pts):
            px, py = int(p[0] * s), int(p[1] * s)
            cv2.circle(img, (px, py), 5, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(img, str(i + 1), (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 255, 255), 2, cv2.LINE_AA)
        if len(self.plane_pts) > 1:
            cv2.polylines(img, [np.int32(np.round(np.array(self.plane_pts) * s))],
                          False, (0, 255, 255), 1, cv2.LINE_AA)
        # 关卡划分（关卡序列积木）
        for g in self.cfg.groups.values():
            blk_cls = BLOCKS.get(g.block)
            if blk_cls is None or blk_cls.id != "checkpoint":
                continue
            gates = int(g.params.get("gates", 8))
            for r in self.cfg.regions_of(g.id):
                if self.selected is not None and r.id == self.selected.id:
                    continue
                p = np.array(r.points, dtype=np.float32)
                x0, y0 = p.min(axis=0)
                x1, y1 = p.max(axis=0)
                axis = g.params.get("axis", "auto")
                horizontal = (axis == "horizontal") or (axis == "auto" and (x1 - x0) >= (y1 - y0))
                col = tuple(int(c) for c in g.color)
                for k in range(1, gates):
                    if horizontal:
                        xx = int((x0 + (x1 - x0) * k / gates) * s)
                        cv2.line(img, (xx, int(y0 * s)), (xx, int(y1 * s)), col, 1, cv2.LINE_AA)
                    else:
                        yy = int((y0 + (y1 - y0) * k / gates) * s)
                        cv2.line(img, (int(x0 * s), yy), (int(x1 * s), yy), col, 1, cv2.LINE_AA)
                cv2.putText(img, f"{gates}关", (int(x0 * s), int(y0 * s) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        self._show_image(img, self.view_offset)
        self.view_image_size = (self.frame.shape[1], self.frame.shape[0])

    drag_last = None

    # ================================================================ 鼠标操作
    def _begin_drag(self, kind: str, region: Region, handle, event) -> None:
        self._drag = {
            "kind": kind,
            "region": region,
            "handle": handle,
            "orig": [[float(x), float(y)] for x, y in region.points],
            "start_ref": self._screen_to_ref(event.x, event.y),
            "changed": False,
        }
        self._select_region(region)
        self.canvas.config(cursor="fleur" if kind == "move" else "sizing")

    def _on_press(self, event) -> None:
        if self.frame is None and self._last_run is None:
            return
        # 试跑中先冻结画面：拖拽期间 tracker 矩阵不再变化，坐标映射才稳定
        if self.runtime is not None and not self._run_paused:
            self._auto_paused = True
            self._set_paused(True)
        if self.var_plane.get():
            self._add_plane_point(*self._screen_to_ref(event.x, event.y))
            return
        if self.var_pick.get():
            if self._pick_color(event.x, event.y):
                return
        if self._anchor_enabled():
            self.status.set("边角贴合已启用：画布拖拽编辑已禁用；"
                            "请先在「④ 显示设置」关闭，或用右侧列表选中区域")
            return
        # 1) 选中框的手柄（Alt/Shift 是缩放约束，优先级最高）
        if self.selected is not None:
            handle = self._hit_handle(event.x, event.y)
            if handle:
                self._begin_drag("handle", self.selected, handle, event)
                return
        # 2) Ctrl/Alt + 拖 = 作业区/排除区（保留旧习惯，允许覆盖在已有框上）
        ctrl = bool(event.state & 0x4)
        alt = bool(event.state & 0x20000 or event.state & 0x8)
        if ctrl or alt:
            self.drag_start = (event.x, event.y)
            self.drag_last = (event.x, event.y)
            self.drag_mode = "work" if ctrl else "exclude"
            self._drag = None
            return
        # 3) 框体（重叠时选面积最小的，焊环场景优先点中小框）
        x, y = self._screen_to_ref(event.x, event.y)
        region = self._hit_region(x, y)
        if region is not None:
            self._begin_drag("move", region, None, event)
            return
        # 4) 空白：新建区域
        self.drag_start = (event.x, event.y)
        self.drag_last = (event.x, event.y)
        self.drag_mode = "region"
        self._drag = None

    def _on_drag(self, event) -> None:
        if self._drag:
            d = self._drag
            cur = self._screen_to_ref(event.x, event.y)
            if d["kind"] == "move":
                new = translate_points(d["orig"], cur[0] - d["start_ref"][0],
                                       cur[1] - d["start_ref"][1])
            else:
                new = apply_handle_drag(
                    d["orig"], d["handle"], d["start_ref"], cur,
                    keep_aspect=bool(event.state & 0x1),
                    from_center=bool(event.state & 0x20000 or event.state & 0x8))
            w, h = self._frame_size()
            clean = sanitize_points(new, w, h)
            if clean is not None:
                d["region"].points = [[float(x), float(y)] for x, y in clean]
                d["changed"] = True
                self._dirty = True
                self._update_region_row(d["region"])
                x0, y0, x1, y1 = bbox(clean)
                self.status.set(f"{d['region'].name}  {x1 - x0:.0f} x {y1 - y0:.0f}"
                                f"  @ ({x0:.0f},{y0:.0f})")
                # 底图里已经把选中框排除了，这里只移动画布上的矢量框/手柄
                self._draw_selection_canvas()
            else:
                self.status.set("位置无效（区域会自交或过小），已保留上一个有效位置")
            return
        if self.drag_start:
            self.drag_last = (event.x, event.y)
            self._draw_rubber_band()

    def _on_release(self, event) -> None:
        if self._drag:
            d = self._drag
            self._drag = None
            self.canvas.config(cursor="")
            if d["changed"]:
                self._commit_region_edit(d["region"], d["orig"],
                                         [[float(x), float(y)] for x, y in d["region"].points])
            self._resume_auto_pause()
            self._refresh_view()
            if d["changed"]:
                x0, y0, x1, y1 = bbox(d["region"].points)
                self.status.set(f"已更新 {d['region'].name}（{x1 - x0:.0f} x {y1 - y0:.0f}）")
            return
        if not self.drag_start or not self.drag_last:
            self._resume_auto_pause()
            return
        x0, y0 = self._screen_to_ref(*self.drag_start)
        x1, y1 = self._screen_to_ref(*self.drag_last)
        self.drag_start = self.drag_last = None
        if self.drag_mode == "region":
            if abs(x1 - x0) > 4 and abs(y1 - y0) > 4:
                gid = self.current_group
                if gid is None and self.cfg.groups:
                    gid = next(iter(self.cfg.groups))
                if gid is None:
                    messagebox.showinfo("先建组", "请先在「② 检测方式」里新增一个区域组")
                else:
                    pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                    w, h = self._frame_size()
                    clean = sanitize_points(pts, w, h) or pts
                    r = self.cfg.add_region(gid, clean)
                    # 先设成选中态，_refresh_all 就会把它从底图里排除、由画布矢量层画
                    self.selected = r
                    self.current_group = r.group
                    self.status.set(f"已添加区域 {r.name}（组：{self.cfg.groups[gid].name}）")
                    if self.runtime is not None:
                        self.runtime.rebuild_blocks()
                    self._mark_dirty()
                    self._refresh_all()
                    iid = next((k for k, v in self._row_of.items() if v == r.id), None)
                    if iid:
                        try:
                            self.tree.selection_set(iid)
                            self.tree.see(iid)
                        except tk.TclError:
                            pass
        else:
            if abs(x1 - x0) > 4 and abs(y1 - y0) > 4:
                quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                w, h = self._frame_size()
                clean = sanitize_points(quad, w, h) or quad
                if self.drag_mode == "work":
                    self.cfg.vision.work_area = clean
                    self.status.set("已设置整体视觉识别范围")
                else:
                    self.cfg.vision.exclude.append(clean)
                    self.status.set("已添加排除区")
                self._mark_dirty()
                self._refresh_view()
            else:
                self.status.set("范围太小，已忽略（避免误清空作业区）")
        self._resume_auto_pause()

    def _on_double_click(self, event) -> None:
        if self.frame is None and self._last_run is None:
            return
        ref = self._screen_to_ref(event.x, event.y)
        hit = self._hit_region(*ref)
        if hit is not None:
            self._select_region(hit)
            self._zoom_to_selected()
        else:
            self.fit_view()          # 双击空白 = 恢复整幅视图

    def _on_right_click(self, event) -> None:
        if self.frame is None and self._last_run is None:
            return
        ref = self._screen_to_ref(event.x, event.y)
        hit = self._hit_region(*ref)
        if hit is not None:
            self._select_region(hit)
            self.status.set(f"选中 {hit.name}")
        else:
            self.selected = None
            self._refresh_view()
            self.status.set("未选中（右键点在空白处）")

    def _on_arrow(self, event, dx: int, dy: int) -> None:
        if self._typing(event):
            return
        step = 10 if event.state & 0x1 else 1
        self.nudge(dx * step, dy * step)

    def _typing(self, event) -> bool:
        try:
            return event.widget.winfo_class() in ("Entry", "TEntry", "Text",
                                                  "TCombobox", "Spinbox", "TSpinbox")
        except Exception:
            return False

    def _hit_region(self, x: float, y: float):
        best = None
        best_area = None
        for r in self.cfg.regions:
            if point_in_polygon((x, y), r.points):
                a = polygon_area(r.points)
                if best_area is None or a < best_area:
                    best, best_area = r, a
        return best

    def _handle_screen_positions(self, region: Region):
        view = self._region_view_points(region)
        s, ox, oy = self.view_scale, self.view_offset[0], self.view_offset[1]
        return [(key, hx * s + ox, hy * s + oy)
                for key, hx, hy in self._visible_handles(view)]

    def _hit_handle(self, sx: float, sy: float):
        if self.selected is None:
            return None
        best, best_d = None, HANDLE_HIT
        for key, hx, hy in self._handle_screen_positions(self.selected):
            d = math.hypot(hx - sx, hy - sy)
            if key.startswith("v"):
                d -= 0.75
                limit = HANDLE_HIT
            else:
                limit = EDGE_HIT
            if d <= limit and d <= best_d:
                best, best_d = key, d
        return best

    def _select_region(self, region: Region) -> None:
        if region is None or self._selecting or region is self.selected:
            return
        self._selecting = True
        try:
            self.selected = region
            self.current_group = region.group
            iid = None
            for k, v in self._row_of.items():
                if v == region.id:
                    iid = k
                    break
            if iid and iid not in self.tree.selection():
                try:
                    self.tree.selection_set(iid)
                    self.tree.see(iid)
                except tk.TclError:
                    pass
        finally:
            self._selecting = False
        self._refresh_view()

    def nudge(self, dx: float, dy: float) -> None:
        if not self.selected:
            return
        old = [[float(x), float(y)] for x, y in self.selected.points]
        w, h = self._frame_size()
        clean = sanitize_points(translate_points(old, dx, dy), w, h)
        if clean is None:
            return
        self.selected.points = [[float(x), float(y)] for x, y in clean]
        self._commit_region_edit(self.selected, old, self.selected.points)
        self._draw_selection_canvas()

    def delete_selected(self) -> None:
        if not self.selected:
            return
        n = self.cfg.remove_regions([self.selected.id])
        self.selected = None
        if self.runtime is not None:
            self.runtime.rebuild_blocks()
        self._mark_dirty()
        self._refresh_all()
        self.status.set(f"已删除 {n} 个区域")

    # ------------------------------------------- 撤销 / 自动保存 / 试跑暂停
    def _find_region(self, rid: str):
        for r in self.cfg.regions:
            if r.id == rid:
                return r
        return None

    def _commit_region_edit(self, region: Region, old_points, new_points) -> None:
        old = [[float(x), float(y)] for x, y in old_points]
        new = [[float(x), float(y)] for x, y in new_points]
        if old == new:
            return
        self._history.append((region.id, old, new, region.group))
        if len(self._history) > 100:
            self._history.pop(0)
        self._redo.clear()
        # 几何变了，时序积木的基线必须按新区域重建，否则 change/black_line 会用旧基线误判
        if self.runtime is not None:
            self.runtime.reset_group(region.group)
        self._update_region_row(region)
        self._mark_dirty()

    def undo(self) -> None:
        if not self._history:
            self.status.set("没有可撤销的操作")
            return
        rid, old, new, _gid = self._history.pop()
        r = self._find_region(rid)
        if r is None:
            self.status.set("该区域已不存在，无法撤销")
            return
        r.points = [[float(x), float(y)] for x, y in old]
        self._redo.append((rid, old, new, r.group))
        if self.runtime is not None:
            self.runtime.reset_group(r.group)
        self._update_region_row(r)
        self._mark_dirty()
        self._refresh_view()
        self.status.set(f"已撤销：{r.name}")

    def redo(self) -> None:
        if not self._redo:
            self.status.set("没有可重做的操作")
            return
        rid, old, new, _gid = self._redo.pop()
        r = self._find_region(rid)
        if r is None:
            self.status.set("该区域已不存在，无法重做")
            return
        r.points = [[float(x), float(y)] for x, y in new]
        self._history.append((rid, old, new, r.group))
        if self.runtime is not None:
            self.runtime.reset_group(r.group)
        self._update_region_row(r)
        self._mark_dirty()
        self._refresh_view()
        self.status.set(f"已重做：{r.name}")

    def _on_undo_key(self, event):
        if self._typing(event):
            return None
        self.undo()
        return "break"

    def _on_redo_key(self, event):
        if self._typing(event):
            return None
        self.redo()
        return "break"

    def _on_delete_key(self, event):
        if self._typing(event):
            return None
        self.delete_selected()
        return "break"

    def _on_escape(self, event):
        if self._drag:
            d = self._drag
            self._drag = None
            d["region"].points = d["orig"]
            self._update_region_row(d["region"])
            self.canvas.config(cursor="")
            self._resume_auto_pause()
            self._refresh_view()
            self.status.set("已取消本次拖动")
            return "break"
        if self.drag_start:
            self.drag_start = self.drag_last = None
            self._refresh_view()
            return "break"
        return None

    def _update_region_row(self, region: Region) -> None:
        iid = None
        for k, v in self._row_of.items():
            if v == region.id:
                iid = k
                break
        if not iid:
            return
        x, y, w, h = region.bbox()
        gname = self.cfg.groups[region.group].name \
            if region.group in self.cfg.groups else region.group
        try:
            self.tree.item(iid, values=(region.name, gname, f"{x:.0f}", f"{y:.0f}",
                                        f"{w:.0f}", f"{h:.0f}"))
        except tk.TclError:
            pass

    def _mark_dirty(self, schedule: bool = True) -> None:
        self._dirty = True
        if schedule:
            self._schedule_autosave()

    def _schedule_autosave(self) -> None:
        if self._autosave_after is not None:
            try:
                self.root.after_cancel(self._autosave_after)
            except Exception:
                pass
        self._autosave_after = self.root.after(AUTOSAVE_MS, self._autosave)

    def _autosave(self) -> None:
        self._autosave_after = None
        if not self._dirty:
            return
        try:
            self.cfg.save(CONFIG_PATH)
            self._dirty = False
            self.status.set(f"✓ 已自动保存 {CONFIG_PATH}")
        except Exception as exc:                       # noqa: BLE001
            log_exception("SCOPE_Studio", type(exc), exc, exc.__traceback__)
            self.status.set(f"自动保存失败：{exc}")

    def toggle_pause(self) -> None:
        if self.runtime is None:
            messagebox.showinfo("先试跑", "请在试跑过程中使用暂停/继续")
            return
        if self._run_paused:
            self.resume_run()
        else:
            self.pause_run()

    def pause_run(self) -> None:
        if self.runtime is None:
            messagebox.showinfo("先试跑", "请在试跑过程中使用暂停")
            return
        self._set_paused(True)

    def resume_run(self) -> None:
        if self.runtime is None:
            return
        self._set_paused(False)

    def _refresh_pause_button(self) -> None:
        try:
            self.btn_pause.config(text="▶ 继续" if self._run_paused else "⏸ 暂停")
        except tk.TclError:
            pass

    def _set_paused(self, value: bool) -> None:
        self._run_paused = bool(value)
        if not value:
            self._auto_paused = False
        self._refresh_pause_button()
        self.status.set("试跑已暂停（可直接拖拽框；松手后继续）" if value else "试跑继续")

    def _resume_auto_pause(self) -> None:
        """松手后恢复“因拖拽而自动暂停”的试跑；手动暂停不在此恢复。"""
        if self._auto_paused:
            self._auto_paused = False
            self._run_paused = False
            self._refresh_pause_button()

    def on_close(self) -> None:
        """关窗时把未保存的拖拽结果落盘。"""
        if self._autosave_after is not None:
            try:
                self.root.after_cancel(self._autosave_after)
            except Exception:
                pass
            self._autosave_after = None
        if self._render_after is not None:
            try:
                self.root.after_cancel(self._render_after)
            except Exception:
                pass
            self._render_after = None
        if self._dirty:
            try:
                self.cfg.save(CONFIG_PATH)
            except Exception as exc:                   # noqa: BLE001
                log_exception("SCOPE_Studio", type(exc), exc, exc.__traceback__)
        if self.runtime is not None:
            try:
                self.runtime.cap.release()
            except Exception:
                pass
            self.runtime = None
        self.root.destroy()

    def rename_selected(self) -> None:
        if not self.selected:
            return
        from tkinter import simpledialog
        v = simpledialog.askstring("改名", "新的区域名称：", initialvalue=self.selected.name)
        if v:
            self.selected.name = v
            self._refresh_all()

    def move_selected(self) -> None:
        if not self.selected or not self.combo_movegroup.get():
            return
        gid = self._group_id_by_name(self.combo_movegroup.get())
        if gid:
            self.selected.group = gid
            if self.runtime is not None:
                self.runtime.rebuild_blocks()
            self._mark_dirty()
            self._refresh_all()

    def clone_array(self) -> None:
        if not self.selected:
            messagebox.showinfo("先选区域", "请先在画面上右键选中一个区域（或用列表选中）")
            return
        try:
            rows = max(1, int(self.var_rows.get()))
            cols = max(1, int(self.var_cols.get()))
        except ValueError:
            messagebox.showerror("参数错误", "行数 / 列数必须是整数")
            return
        dx = float(self.var_dx.get()) if self.var_dx.get().strip() else None
        dy = float(self.var_dy.get()) if self.var_dy.get().strip() else None
        created = self.cfg.clone_array(self.selected, rows, cols, dx, dy)
        self.status.set(f"阵列克隆完成：新增 {len(created)} 个区域（共 {rows * cols} 个）")
        if self.runtime is not None:
            self.runtime.rebuild_blocks()
        self._mark_dirty()
        self._refresh_all()

    def _on_rect_view_changed(self) -> None:
        if self.runtime is not None and self._last_run is not None:
            self.view_auto_fit = True
            self._refresh_view()

    def _zoom_to_selected(self) -> None:
        """把选中区域放大到约占画布 45%，方便调 60x40 这种小焊环框。"""
        if not self.selected:
            return
        if self.runtime is not None and not self._run_paused:
            self._set_paused(True)
        view = self._region_view_points(self.selected)
        x0, y0, x1, y1 = bbox(view)
        bw, bh = max(4.0, x1 - x0), max(4.0, y1 - y0)
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 80:
            cw, ch = 1000, 620
        scale = min(cw / (bw * 2.2), ch / (bh * 2.2))
        self.view_scale = max(0.05, min(MAX_VIEW_SCALE, scale))
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        self.view_offset = [int(cw * 0.5 - cx * self.view_scale),
                            int(ch * 0.5 - cy * self.view_scale)]
        self.view_auto_fit = False
        self._refresh_view()
        self.status.set(f"已放大到 {self.selected.name}（双击空白/点『适应窗口』还原）")

    # ================================================================ 组 / 积木
    def add_group(self) -> None:
        from tkinter import simpledialog
        name = simpledialog.askstring("新增区域组", "组名称（例如：焊环 / 螺丝 / 长边）：",
                                      initialvalue=f"区域组{len(self.cfg.groups) + 1}")
        if name:
            g = self.cfg.add_group(name)
            self.current_group = g.id
            self._refresh_all()

    def del_group(self) -> None:
        gid = self._current_group_id()
        if not gid:
            return
        if self.cfg.regions_of(gid):
            if not messagebox.askyesno("确认", "该组下还有区域，删除后这些区域也会移除，继续？"):
                return
        self.cfg.remove_regions([r.id for r in self.cfg.regions_of(gid)])
        for s in self.cfg.steps:
            s.groups = [g for g in s.groups if g != gid]
        self.cfg.groups.pop(gid, None)
        self.current_group = None
        if self.runtime is not None:
            self.runtime.rebuild_blocks()
        self._mark_dirty()
        self._refresh_all()

    def rename_group(self) -> None:
        gid = self._current_group_id()
        if not gid:
            return
        from tkinter import simpledialog
        v = simpledialog.askstring("重命名", "新的组名称：", initialvalue=self.cfg.groups[gid].name)
        if v:
            self.cfg.groups[gid].name = v
            self._refresh_all()

    def _current_group_id(self):
        sel = self.list_groups.curselection()
        if not sel:
            return None
        ids = list(self.cfg.groups.keys())
        return ids[sel[0]] if sel[0] < len(ids) else None

    def _group_id_by_name(self, label: str):
        for gid, g in self.cfg.groups.items():
            if label.startswith(g.name) or label == gid:
                return gid
        return None

    def _on_group_select(self) -> None:
        gid = self._current_group_id()
        if gid:
            self.current_group = gid
            self._sync_group_widgets()

    def _on_newgroup_change(self, _e=None) -> None:
        gid = self._group_id_by_name(self.combo_newgroup.get())
        if gid:
            self.current_group = gid

    def _on_block_change(self, _e=None) -> None:
        gid = self._current_group_id()
        if not gid:
            return
        txt = self.combo_block.get()
        bid = txt.split("—")[0].strip()
        if bid in BLOCKS:
            self.cfg.groups[gid].block = bid
            self.cfg.groups[gid].params = {}
            self._build_param_form()
            self.status.set(f"组「{self.cfg.groups[gid].name}」检测方式改为 {BLOCKS[bid].name}")

    def _build_param_form(self) -> None:
        for w in self.param_frame.winfo_children():
            w.destroy()
        self.param_vars = {}
        gid = self._current_group_id()
        if not gid:
            return
        g = self.cfg.groups[gid]
        cls = BLOCKS.get(g.block)
        if cls is None:
            return
        self.lbl_block_desc.config(text=cls.desc)
        for i, pa in enumerate(cls.params):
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
            elif pa.kind == "str":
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
                              self._apply_param(_gid, _k, _v, _pa))
            tip = " / ".join(str(c) for c in pa.choices) if pa.kind == "choice" \
                else f"{pa.lo}~{pa.hi}"
            if pa.help:
                tip += f"  {pa.help}"
            tk.Label(self.param_frame, text=tip, fg="#777", anchor=tk.W).grid(
                row=i, column=2, sticky=tk.W, padx=4)
            self.param_vars[pa.key] = var

    def _apply_param_choice(self, gid: str, key: str, var: tk.StringVar) -> None:
        """下拉选择类参数：按字符串写入，并立刻作用到运行中的积木（会重置其统计）。"""
        val = var.get()
        self.cfg.groups[gid].params[key] = val
        if self.runtime:
            blk = self.runtime.blocks.get(gid)
            if blk:
                blk.p = {**blk.p, key: val}
                blk.reset()
        self.status.set(f"参数 {key} 已设为 {val}（积木重置，重新开始统计）")

    def _apply_param(self, gid: str, key: str, var: tk.StringVar, pa) -> None:
        txt = var.get().strip()
        if pa.kind == "str":
            val = txt
        else:
            try:
                val = float(txt) if pa.kind == "float" else int(float(txt))
            except ValueError:
                return
        self.cfg.groups[gid].params[key] = val
        if self.runtime:
            blk = self.runtime.blocks.get(gid)
            if blk:
                blk.p = {**blk.p, key: val}
                blk.reset()

    # ================================================================ 工步
    def add_step(self) -> None:
        n = len(self.cfg.steps) + 1
        self.cfg.steps.append(Step(f"step{n}", f"工步{n}", [], "ratio", 1.0))
        self._refresh_all()

    def del_step(self) -> None:
        sel = self.list_steps.curselection()
        if sel:
            self.cfg.steps.pop(sel[0])
            self._refresh_all()

    def move_step(self, d: int) -> None:
        sel = self.list_steps.curselection()
        if not sel:
            return
        i = sel[0]
        j = max(0, min(len(self.cfg.steps) - 1, i + d))
        if i != j:
            self.cfg.steps[i], self.cfg.steps[j] = self.cfg.steps[j], self.cfg.steps[i]
            self._refresh_all()

    def _on_step_select(self) -> None:
        sel = self.list_steps.curselection()
        if not sel:
            return
        st = self.cfg.steps[sel[0]]
        self.var_stepname.set(st.name)
        self.var_rule.set(st.rule)
        self.var_ruleval.set(str(st.value))
        for gid, var in self.step_group_vars.items():
            var.set(gid in st.groups)

    def _apply_step_edit(self) -> None:
        sel = self.list_steps.curselection()
        if not sel:
            return
        st = self.cfg.steps[sel[0]]
        st.name = self.var_stepname.get()
        st.rule = self.var_rule.get()
        try:
            st.value = float(self.var_ruleval.get())
        except ValueError:
            pass
        st.groups = [gid for gid, var in self.step_group_vars.items() if var.get()]
        idx = sel[0]
        self._refresh_step_list()
        self.list_steps.selection_set(idx)

    # ================================================================ 显示设置
    def _apply_display(self) -> None:
        v = self.cfg.vision
        v.show_work_area = self.var_show_work.get()
        v.show_panel = self.var_show_panel.get()
        v.show_labels = self.var_show_labels.get()
        v.label_mode = self.var_label_mode.get()
        v.overlay_alpha = float(self.var_alpha.get())
        v.step_display = self.var_step_display.get()
        self.lbl_alpha.config(text=f"{v.overlay_alpha:.2f}")
        for gid, (var, colvar) in self.group_disp_vars.items():
            self.cfg.groups[gid].visible = var.get()
        self._refresh_view()

    # ================================================================ 配置存取
    def save_config(self) -> None:
        cfg = self.cfg
        cfg.vision.show_work_area = self.var_show_work.get()
        cfg.vision.show_panel = self.var_show_panel.get()
        cfg.vision.show_labels = self.var_show_labels.get()
        cfg.vision.label_mode = self.var_label_mode.get()
        cfg.vision.overlay_alpha = float(self.var_alpha.get())
        cfg.vision.step_display = self.var_step_display.get()
        if self._autosave_after is not None:
            try:
                self.root.after_cancel(self._autosave_after)
            except Exception:
                pass
            self._autosave_after = None
        try:
            cfg.save(CONFIG_PATH)
            self._dirty = False
            self.status.set(f"已保存到 {CONFIG_PATH}")
        except Exception as exc:                       # noqa: BLE001
            log_exception("SCOPE_Studio", type(exc), exc, exc.__traceback__)
            messagebox.showerror("保存失败", f"{exc}")

    def load_config(self) -> None:
        p = filedialog.askopenfilename(title="载入配置",
                                       initialfile=CONFIG_PATH,
                                       filetypes=[("JSON", "*.json")])
        if p:
            self.cfg = StudioConfig.load(p)
            self.runtime = None
            self._last_run = None
            self._run_paused = False
            self._auto_paused = False
            self.selected = None
            self._history.clear()
            self._redo.clear()
            self._dirty = False
            self.view_mode = "ref"
            self.view_auto_fit = True
            self._ref_base = None
            self._ref_base_key = None
            self.var_ref.set(str(self.cfg.reference_time))
            self._load_reference()
            self._refresh_all()
            self.status.set(f"已载入 {p}")

    def validate_config(self) -> None:
        msgs = self.cfg.validate()
        if not msgs:
            messagebox.showinfo("校验通过", "配置没有问题，可以直接试跑。")
        else:
            messagebox.showwarning("配置提示", "\n".join(f"• {m}" for m in msgs))
        self.status.set(f"校验完成：{len(msgs)} 条提示")

    def export_preview(self) -> None:
        if self.frame is None:
            return
        img = self.cfg.render_overlay(self.frame.copy(), self.states, panel_state={
            "title": "SCOPE 配置预览", "lines": [f"参考帧 {self.cfg.reference_time}s"]})
        os.makedirs("frames/studio", exist_ok=True)
        p = f"frames/studio/preview_{int(self.cfg.reference_time)}s.jpg"
        cv2.imwrite(p, img, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        self.status.set(f"已输出 {p}")

    # ================================================================ 试跑
    def try_run(self) -> None:
        # 重复点『试跑』时先把上一轮的视频句柄释放掉
        if self.runtime is not None:
            try:
                self.runtime.cap.release()
            except Exception:
                pass
            self.runtime = None
        try:
            self.runtime = StudioRuntime(self.cfg)
        except (Exception, SystemExit) as exc:   # 视频打不开时 StudioRuntime 抛 SystemExit
            self.runtime = None
            detail = str(exc) or exc.__class__.__name__
            self.status.set(f"启动失败：{detail}")
            log_exception("SCOPE_Studio", type(exc), exc, exc.__traceback__)
            messagebox.showerror("启动失败", detail)
            return
        self.cfg.reference_time = self.runtime.cfg.reference_time
        self._run_frames = 0
        self._run_limit = int(20 * self.runtime.fps)
        self._run_paused = False
        self._auto_paused = False
        self._last_run = None
        self.view_mode = "raw"
        self.view_auto_fit = True
        self._run_token += 1
        token = self._run_token
        self._set_paused(False)
        self.status.set("试跑中…（画面里可直接拖框；点『暂停』冻结后精细调）")
        self._run_step(token)

    def stop_run(self) -> None:
        self._run_token += 1
        if self.runtime is not None:
            try:
                self.runtime.cap.release()
            except Exception:
                pass
        self.runtime = None
        self._run_paused = False
        self._auto_paused = False
        self._last_run = None
        self.view_mode = "ref"
        self.view_auto_fit = True
        self._refresh_pause_button()
        self._fit_view()
        self._refresh_view()
        self.status.set("已停止试跑")

    def skip_step(self) -> None:
        """调试用：当前工步判不出来（ROI 没标好等）时手动放行，让后续工步开始评估。

        严格工步门控下，一旦某个工步永远完不成，后面的工步既不会被评估也不会显示框，
        看起来就像"程序卡住了"。这个按钮是那个卡死的出口。
        """
        if self.runtime is None:
            messagebox.showinfo("先试跑", "请在试跑过程中点这个按钮")
            return
        name = self.runtime.skip_current_step()
        if name:
            self.status.set(f"已跳过「{name}」，后续工步开始评估（本次试跑有效，配置不保存）")
        else:
            self.status.set("所有工步都已完成，没有可跳过的")

    # ============================================================ 工件顶面四点
    def _toggle_plane(self) -> None:
        self.plane_pts = []
        if self.var_plane.get():
            self.status.set("工件顶面：依次点 左上 → 右上 → 右下 → 左下（点满 4 个自动生效）")
        else:
            self.status.set("已退出顶面绘制")
        self._refresh_view()

    def _add_plane_point(self, x: float, y: float) -> None:
        """按顺序累加顶面四点，满 4 个写入 vision.board_quad 并重建引擎。"""
        self.plane_pts.append([round(float(x), 1), round(float(y), 1)])
        n = len(self.plane_pts)
        if n < 4:
            self.status.set("工件顶面：已点 %d/4（顺序 左上→右上→右下→左下）" % n)
            self._refresh_view()
            return
        self.cfg.vision.board_quad = [list(p) for p in self.plane_pts]
        self.plane_pts = []
        self.var_plane.set(False)
        self.runtime = None      # 平面变了，旧引擎的单应必须重建
        self._last_run = None
        self.view_mode = "ref"
        self.view_auto_fit = True
        self._mark_dirty()
        self._fit_view()
        self.status.set("工件顶面已更新。点『试跑』→ 勾『矫正视图』核对是否贴合实物平面。")
        self._refresh_view()

    def clear_plane(self) -> None:
        self.cfg.vision.board_quad = []
        self.plane_pts = []
        self.var_plane.set(False)
        self.runtime = None
        self._last_run = None
        self.view_mode = "ref"
        self.view_auto_fit = True
        self._mark_dirty()
        self._fit_view()
        self.status.set("已清空顶面四点，回落到 config/roi.json 的 roi_main_board")
        self._refresh_view()

    def _run_step(self, token=None) -> None:
        # 重复点『试跑』时旧 after 链必须退出，否则两条链会同时读帧
        if token is not None and token != self._run_token:
            return
        if self.runtime is None:
            return
        if self._run_paused:
            # 暂停时保持最后一帧不动，但继续排队等待继续/编辑
            self.root.after(30, lambda: self._run_step(token))
            return
        try:
            self._run_one_frame()
        except (Exception, SystemExit) as exc:
            # 以前单帧异常只把 traceback 打到控制台，after 链静默断掉，
            # 界面停在那一帧看起来像"卡死"。现在明确停跑并弹窗。
            self.runtime = None
            self._run_paused = False
            self._auto_paused = False
            self._refresh_pause_button()
            detail = str(exc) or exc.__class__.__name__
            self.status.set(f"试跑出错：{detail}")
            log_exception("SCOPE_Studio", type(exc), exc, exc.__traceback__)
            messagebox.showerror("试跑出错", f"{detail}\n\n已停止试跑，详情见 logs/。")
            return
        self._run_frames += 1
        self.root.after(1, lambda: self._run_step(token))

    def _run_one_frame(self) -> None:
        rt = self.runtime
        if rt is None or self._run_paused:
            return
        ok, frame = rt.cap.read()
        if not ok or self._run_frames >= self._run_limit:
            self.status.set("试跑结束")
            self.runtime = None
            self._run_paused = False
            self._auto_paused = False
            self._refresh_pause_button()
            return
        t = rt.cap.get(cv2.CAP_PROP_POS_FRAMES) / rt.fps
        # 试跑是诊断模式：强制运行所有已启用的目标定位，便于核对定位是否正确
        states = rt.process(frame, t, force_targets=True)
        self.states = states
        only = rt.display_groups()          # 工步分层：只画当前工步涉及的组
        cur = rt.current_step()
        lines = [f"t={t:5.1f}s  当前工步: {cur.name if cur else '全部完成'}",
                 f"平面: {rt.plane_source}"
                 + (f"  矫正图 {rt.roi.rect_size[0]}x{rt.roi.rect_size[1]}" if rt.roi else ""),
                 "目标定位: " + (", ".join(
                     f"{tid}={len(v)}" for tid, v in rt.target_positions_ref.items()) or "无")] + [
                 f"[{'OK' if s['ok'] else ('>>' if s['active'] else '--')}] "
                 f"{s['step'].name}  {s['n_ok']}/{s['n']}" for s in rt.step_status()]
        infos = {tid: tp.last_info for tid, tp in rt.targets.items()}
        self._last_run = {"frame": frame.copy(), "t": t, "states": states,
                          "only": only, "lines": lines, "infos": infos}
        self._render_run_frame()

    def _render_run_frame(self) -> None:
        """把最近一帧按当前视图重绘；暂停拖拽时也走这里。

        与旧实现的区别：不再把 ``self.scale`` 当全局状态（它会被试跑覆盖），
        而是统一用 ``view_scale/view_offset``，并且把选中框从烧录层里排除，
        由界面自己画，拖拽时不会出现“旧框 + 新框”的重影。
        """
        rt = self.runtime
        d = self._last_run
        if rt is None or d is None:
            return
        rect_view = bool(self.var_rect_view.get()) and rt.roi is not None
        frame = d["frame"]
        if rect_view:
            view_frame = rt.prepare(frame)
            ov = rt.rect_points()
            targets = rt.target_positions
            tscale = 1.0
            title = "SCOPE 试跑（工件平面矫正视图）"
        else:
            # 原始帧：区域点必须经稳像矩阵换算到当前帧
            view_frame = frame.copy()
            ov = rt.display_points()
            targets = rt.target_positions_ref
            tscale = 1.0 / max(1e-6, rt.scale)
            title = "SCOPE 试跑"
        sel_id = self.selected.id if self.selected is not None else None
        skip = {sel_id} if sel_id else None
        img = rt.cfg.render_overlay(view_frame.copy(), d["states"], points_override=ov,
                                    only_groups=d["only"], scale=1.0,
                                    panel_state={"title": title, "lines": d["lines"]},
                                    skip_regions=skip)
        rt.cfg.draw_gates(img, rt.blocks, points_override=ov, only_groups=d["only"],
                          skip_regions=skip)
        rt.cfg.draw_targets(img, targets, scale=tscale, infos=d["infos"])
        h, w = img.shape[:2]
        mode = "rect" if rect_view else "raw"
        if self.view_auto_fit or self.view_mode != mode or self.view_image_size != (w, h):
            self._fit_view((w, h))
        self.view_mode = mode
        self.view_image_size = (w, h)
        self._view_frame = view_frame
        small = cv2.resize(img, None, fx=self.view_scale, fy=self.view_scale,
                           interpolation=cv2.INTER_AREA if self.view_scale < 1
                           else cv2.INTER_LINEAR)
        # 正在点的工件顶面四点：在试跑画面里也要看得见
        for i, p in enumerate(self.plane_pts):
            v = self._ref_points_to_view([p])[0]
            px, py = int(round(v[0] * self.view_scale)), int(round(v[1] * self.view_scale))
            cv2.circle(small, (px, py), 5, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(small, str(i + 1), (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 255, 255), 2, cv2.LINE_AA)
        self._show_image(small, self.view_offset)

    # ================================================================ 刷新
    def _refresh_all(self) -> None:
        self._refresh_group_list()
        self._refresh_bindings()
        self._refresh_region_tree()
        self._refresh_target_list()
        self._refresh_step_list()
        self._refresh_display_tab()
        self._refresh_view()

    def _refresh_bindings(self) -> None:
        names = [f"{g.name} ({gid})" for gid, g in self.cfg.groups.items()]
        self.combo_newgroup["values"] = names
        if self.current_group is None and names:
            self.current_group = next(iter(self.cfg.groups))
        for gid, g in self.cfg.groups.items():
            if gid == self.current_group:
                self.combo_newgroup.set(f"{g.name} ({gid})")
        self.combo_movegroup["values"] = names
        # 工步组的勾选框
        for w in self.step_group_frame.winfo_children():
            w.destroy()
        self.step_group_vars = {}
        for gid, g in self.cfg.groups.items():
            var = tk.BooleanVar(value=False)
            ttk.Checkbutton(self.step_group_frame, text=g.name, variable=var,
                            command=self._apply_step_edit).pack(anchor=tk.W)
            self.step_group_vars[gid] = var

    def _refresh_group_list(self) -> None:
        self.list_groups.delete(0, tk.END)
        for gid, g in self.cfg.groups.items():
            self.list_groups.insert(tk.END, f"{g.name}  [{BLOCKS.get(g.block).name if g.block in BLOCKS else g.block}]"
                                             f"  {len(self.cfg.regions_of(gid))} 个区域")

    def _sync_group_widgets(self) -> None:
        gid = self._current_group_id() or self.current_group
        if not gid or gid not in self.cfg.groups:
            return
        g = self.cfg.groups[gid]
        cls = BLOCKS.get(g.block)
        self.combo_block.set(f"{g.block} — {cls.name}" if cls else g.block)
        self._build_param_form()

    def _refresh_region_tree(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self._row_of = {}
        for i, r in enumerate(self.cfg.regions):
            x, y, w, h = r.bbox()
            gname = self.cfg.groups[r.group].name if r.group in self.cfg.groups else r.group
            iid = r.id if r.id not in self._row_of else f"{r.id}#{i}"
            self._row_of[iid] = r.id
            self.tree.insert("", tk.END, iid=iid, values=(r.name, gname,
                                                          f"{x:.0f}", f"{y:.0f}",
                                                          f"{w:.0f}", f"{h:.0f}"))

    def _on_tree_select(self, _e=None) -> None:
        if self._selecting:
            return
        sel = self.tree.selection()
        if sel:
            rid = self._row_of.get(sel[0], sel[0])
            r = self._find_region(rid)
            if r is not None:
                self._select_region(r)

    def _apply_strict(self) -> None:
        self.cfg.vision.strict_eval = bool(self.var_strict.get())
        self.status.set("已启用严格工步门控（只跑当前工步的检测器）"
                        if self.cfg.vision.strict_eval else
                        "已关闭门控（所有检测器全时运行，便于调试）")

    def _refresh_step_list(self) -> None:
        self.list_steps.delete(0, tk.END)
        for i, st in enumerate(self.cfg.steps, 1):
            names = "、".join(self.cfg.groups[g].name for g in st.groups
                              if g in self.cfg.groups) or "未选组"
            self.list_steps.insert(tk.END, f"{i}. {st.name}  [{names}]  {st.rule}={st.value}")

    def _refresh_display_tab(self) -> None:
        for w in self.group_disp_frame.winfo_children():
            w.destroy()
        self.group_disp_vars = {}
        for gid, g in self.cfg.groups.items():
            var = tk.BooleanVar(value=g.visible)
            ttk.Checkbutton(self.group_disp_frame, text=f"显示「{g.name}」",
                            variable=var, command=self._apply_display).pack(anchor=tk.W)
            self.group_disp_vars[gid] = (var, None)
        # 放在最后：trace 会触发 _apply_display，需要 group_disp_vars 已经重建好
        if getattr(self, "var_step_display", None) is not None:
            self.var_step_display.set(self.cfg.vision.step_display)


def main(quit_after: float | None = None) -> None:
    prepare()                              # 切到含 config/、参考视频的工作区根目录
    install_crash_handler("SCOPE_Studio")
    root = tk.Tk()
    try:
        from .icon import icon_path
        _icon = icon_path()
        if _icon:
            root.iconbitmap(default=_icon)
    except Exception:
        pass
    app = StudioApp(root)
    root.report_callback_exception = lambda et, ev, tb: log_exception(
        "SCOPE_Studio", et, ev, tb)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    if quit_after:
        root.after(int(quit_after * 1000), app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
