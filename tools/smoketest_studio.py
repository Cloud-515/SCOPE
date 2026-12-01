"""配置台无头冒烟测试：构建界面、模拟关键操作，验证逻辑正确（不进入主循环）。

覆盖：
1. 原有：画区域 / 阵列克隆 / 校验 / 存取回环 / 参数表单 / 删除
2. 新增：拖框移动、拖手柄缩放、撤销/重做、自动保存
3. 新增：试跑画面里按下自动暂停、拖框、松手恢复、坐标映射正确
"""
import os
import sys
import tkinter as tk

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_Studio"))

import studio.config_studio as cs  # noqa: E402
from scope.region_edit import bbox, translate_points  # noqa: E402
from scope.studio_core import StudioConfig, StudioRuntime  # noqa: E402
from studio.config_studio import StudioApp  # noqa: E402


class Ev:
    """Tk 鼠标事件的最小替身（配置台的处理函数只读 x/y/state）。"""

    def __init__(self, x, y, state=0, delta=0):
        self.x = x
        self.y = y
        self.state = state
        self.delta = delta
        self.widget = None


def screen_of_ref(app: StudioApp, ref_xy):
    """参考帧点 -> 屏幕像素（按当前视图模式）。"""
    view = app._ref_points_to_view([ref_xy])[0]
    return app._view_to_screen(float(view[0]), float(view[1]))


def find_edit_point(app: StudioApp, region):
    """在区域内找一个既不属于更小重叠框、也不靠近手柄的可点位置。"""
    app._select_region(region)
    x0, y0, x1, y1 = bbox(region.points)
    for fy in (0.5, 0.35, 0.65, 0.2, 0.8, 0.1, 0.9):
        for fx in (0.5, 0.3, 0.7, 0.15, 0.85, 0.05, 0.95):
            ref = (x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy)
            if app._hit_region(*ref) is not region:
                continue
            sx, sy = screen_of_ref(app, ref)
            if app._hit_handle(sx, sy) is None:
                return ref, (sx, sy)
    return None


def main() -> None:
    root = tk.Tk()
    root.withdraw()
    app = StudioApp(root)
    print("界面构建成功")
    print(f"  区域组 {len(app.cfg.groups)} 个，区域 {len(app.cfg.regions)} 个，"
          f"工步 {len(app.cfg.steps)} 个")
    print("  当前组:", app.current_group)

    # 1) 模拟"画一个区域"
    gid = next(iter(app.cfg.groups))
    r = app.cfg.add_region(gid, [[100, 100], [200, 100], [200, 160], [100, 160]], name="测试区域")
    app.selected = r
    print(f"\n[1] 画区域: {r.name} bbox={tuple(round(v) for v in r.bbox())}")

    # 2) 阵列克隆
    created = app.cfg.clone_array(r, rows=3, cols=4)
    print(f"[2] 阵列克隆: 新增 {len(created)} 个（应为 11）")

    # 3) 校验
    msgs = app.cfg.validate()
    print(f"[3] 校验提示 {len(msgs)} 条：")
    for m in msgs[:5]:
        print("     -", m)

    # 4) 保存 / 载入
    p = "out/studio_smoketest.json"
    os.makedirs("out", exist_ok=True)
    app.cfg.save(p)
    back = StudioConfig.load(p)
    print(f"[4] 存取回环: 区域 {len(back.regions)} 个（应 {len(app.cfg.regions)}），"
          f"组 {len(back.groups)}，工步 {len(back.steps)}")

    # 5) 参数表单生成（组 → 积木 → 表单）
    app.list_groups.selection_set(0)
    app._on_group_select()
    app._build_param_form()
    print(f"[5] 参数表单: {len(app.param_vars)} 个输入框 "
          f"（积木 {app.cfg.groups[gid].block}）")

    # 6) 删除
    app.selected = created[0]
    app.delete_selected()
    print(f"[6] 删除后区域数 {len(app.cfg.regions)}")

    # ---------------------------------------------------------------- 新增测试
    big = max(app.cfg.regions, key=lambda x: (x.bbox()[2] * x.bbox()[3]))
    picked = find_edit_point(app, big)
    assert picked is not None, "找不到可编辑点（手柄/重叠判定异常）"
    ref0, (sx, sy) = picked
    old = [list(map(float, q)) for q in big.points]
    target = (sx + 24, sy + 16)
    exp_delta = (app._screen_to_ref(*target)[0] - app._screen_to_ref(sx, sy)[0],
                 app._screen_to_ref(*target)[1] - app._screen_to_ref(sx, sy)[1])

    app._on_press(Ev(sx, sy))
    assert app._drag is not None and app._drag["kind"] == "move", "按下没有进入拖框状态"
    app._on_drag(Ev(*target))
    app._on_release(Ev(*target))
    assert app._drag is None, "松手后拖拽状态未清除"
    moved = big.points
    expect = translate_points(old, *exp_delta)
    assert all(abs(a[0] - b[0]) < 0.2 and abs(a[1] - b[1]) < 0.2
               for a, b in zip(moved, expect)), "拖框结果与参考帧位移不一致"
    assert app._dirty and app._history, "拖框后没有记入撤销栈/脏标记"
    print(f"[7] 拖框移动: 屏幕 {target[0]-sx:+.0f},{target[1]-sy:+.0f} -> "
          f"参考帧 {exp_delta[0]:+.2f},{exp_delta[1]:+.2f}  OK")

    # 画布矢量层：选中框/手柄/尺寸必须是 canvas item，拖动时才不用重绘底图
    app._select_region(big)
    app._refresh_view()
    kinds = [app.canvas.type(i) for i in app.canvas.find_withtag("edit")]
    assert "polygon" in kinds and kinds.count("rectangle") >= 4 and "text" in kinds, \
        f"选中框没有画到画布矢量层：{kinds}"
    ring = app.cfg.regions[0]
    app._select_region(ring)
    app._refresh_view()
    kinds = [app.canvas.type(i) for i in app.canvas.find_withtag("edit")]
    assert kinds.count("rectangle") == 4, f"小框应只显示 4 个角手柄，实际 {kinds.count('rectangle')}"

    # 撤销 / 重做
    app.undo()
    assert all(abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6
               for a, b in zip(big.points, old)), "撤销没有恢复原始点"
    app.redo()
    assert all(abs(a[0] - b[0]) < 0.2 and abs(a[1] - b[1]) < 0.2
               for a, b in zip(big.points, expect)), "重做没有回到移动后的点"
    app.undo()
    print("[8] 撤销/重做: OK")

    # 拖手柄缩放
    app._select_region(big)
    handles = app._handle_screen_positions(big)
    key, hx, hy = next(h for h in handles if h[0] == "v0")
    before = bbox(big.points)
    before_pts = [list(map(float, p)) for p in big.points]
    app._on_press(Ev(hx, hy))
    assert app._drag is not None and app._drag["kind"] == "handle", "按手柄没有进入缩放状态"
    app._on_drag(Ev(hx + 12, hy + 10))
    app._on_release(Ev(hx + 12, hy + 10))
    after = bbox(big.points)
    assert [list(map(float, p)) for p in big.points] != before_pts, "拖手柄后点没有变化"
    app.undo()
    print(f"[9] 拖手柄缩放: {before[2]-before[0]:.0f}x{before[3]-before[1]:.0f} -> "
          f"{after[2]-after[0]:.0f}x{after[3]-after[1]:.0f}  OK")

    # 自动保存（写到 out/，不碰真实 config/studio.json）
    old_path = cs.CONFIG_PATH
    cs.CONFIG_PATH = "out/studio_smoketest_autosave.json"
    try:
        app._mark_dirty()
        app._autosave()
        saved = StudioConfig.load(cs.CONFIG_PATH)
        sr = next((x for x in saved.regions if x.id == big.id), None)
        assert sr is not None and all(abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6
                                      for a, b in zip(sr.points, big.points)), "自动保存内容不一致"
        print(f"[10] 自动保存: {cs.CONFIG_PATH}  OK")
    finally:
        cs.CONFIG_PATH = old_path

    # ------------------------------------------------------------ 缩放 / 平移
    app.fit_view()
    base = app.canvas.find_withtag("base")
    assert base, "画布上没有底图"
    z0 = app.view_scale
    app._on_wheel(Ev(500, 300, delta=120))
    assert app.view_scale > z0, "滚轮没有放大"
    base = app.canvas.find_withtag("base")       # 缩放后底图是新建的，ID 会变
    x0, y0 = app.canvas.coords(base[0])[:2]
    app._on_pan_press(Ev(500, 300))
    app._on_pan_drag(Ev(540, 320))
    app._on_pan_release(Ev(540, 320))
    x1, y1 = app.canvas.coords(base[0])[:2]
    assert abs((x1 - x0) - 40) < 1 and abs((y1 - y0) - 20) < 1, \
        f"平移没有移动底图：{(x0, y0)} -> {(x1, y1)}"
    app.fit_view()
    print("[11] 滚轮缩放 / 中键平移: OK")

    # ------------------------------------------------------------ 试跑中编辑
    rt = StudioRuntime(app.cfg)
    app.runtime = rt
    app._run_frames = 0
    app._run_limit = 100000
    app._last_run = None
    app.view_mode = "raw"
    app.view_auto_fit = True
    app._run_one_frame()
    assert app._last_run is not None and app.view_mode == "raw", "试跑首帧渲染失败"
    # raw 视图坐标往返：当前帧像素 -> 参考帧 -> 应回到原区域点
    view = app._region_view_points(big)
    back = np.array([app._view_to_ref(float(v[0]), float(v[1])) for v in view])
    assert np.allclose(back, np.asarray(big.points, dtype=float), atol=0.2), \
        "raw 视图 -> 参考帧逆映射不闭合"
    # 矫正视图往返（参考帧与 roi.json 不一致时 StudioRuntime 没有平面，跳过）
    if app.runtime.roi is None:
        app.var_rect_view.set(False)
        print("[12] 试跑视图坐标往返: raw OK；无透视平面，跳过 rect")
    else:
        app.var_rect_view.set(True)
        assert app.view_mode == "rect", "勾选矫正视图后没有切到 rect 模式"
        view = app._region_view_points(big)
        back = np.array([app._view_to_ref(float(v[0]), float(v[1])) for v in view])
        assert np.allclose(back, np.asarray(big.points, dtype=float), atol=0.2), \
            "rect 视图 -> 参考帧逆映射不闭合"
        app.var_rect_view.set(False)
        assert app.view_mode == "raw", "取消矫正视图后没有回到 raw 模式"
        print("[12] 试跑视图坐标往返: raw / rect  OK")
    picked = find_edit_point(app, big)
    assert picked is not None, "试跑画面里找不到可编辑点"
    ref0, (rx, ry) = picked
    old = [list(map(float, q)) for q in big.points]
    target = (rx + 20, ry + 12)
    exp_delta = (app._screen_to_ref(*target)[0] - app._screen_to_ref(rx, ry)[0],
                 app._screen_to_ref(*target)[1] - app._screen_to_ref(rx, ry)[1])
    app._on_press(Ev(rx, ry))
    assert app._run_paused and app._auto_paused, "试跑中按下鼠标没有自动暂停"
    assert app._drag is not None, "试跑中按下没有进入拖框状态"
    app._on_drag(Ev(*target))
    app._on_release(Ev(*target))
    assert not app._run_paused, "松手后没有继续试跑"
    expect = translate_points(old, *exp_delta)
    assert all(abs(a[0] - b[0]) < 0.5 and abs(a[1] - b[1]) < 0.5
               for a, b in zip(big.points, expect)), "试跑中拖框的参考帧位移不一致"
    app.undo()
    print(f"[13] 试跑中拖框: 自动暂停 -> 移动 ({exp_delta[0]:+.2f},{exp_delta[1]:+.2f}) -> 继续  OK")

    rt.cap.release()
    app.runtime = None
    app._last_run = None
    app.view_mode = "ref"

    # 测试里改的是内存中的配置；取消待执行的自动保存，避免污染 config/studio.json
    if app._autosave_after is not None:
        try:
            app.root.after_cancel(app._autosave_after)
        except Exception:
            pass
        app._autosave_after = None
    app._dirty = False
    root.destroy()
    print("\n冒烟测试通过（界面、拖框、缩放、撤销、自动保存、试跑实时编辑均无异常）")


if __name__ == "__main__":
    main()
