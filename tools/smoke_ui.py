#!/usr/bin/env python
"""界面自检：启动窗口跑一会儿检测，检查画面与状态是否正常产出。

用法::

    python tools/smoke_ui.py                    # 离屏模式（不弹窗），跑 10 秒
    python tools/smoke_ui.py --seconds 20       # 跑久一点
    python tools/smoke_ui.py --show             # 真实弹出窗口观察

自检项：配置能加载、引擎能启动、有画面产出、工步状态在更新、无异常抛错。
适合改完界面代码后快速回归，也可放进流水线。
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "SCOPE_App"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(APP_DIR))


def main() -> int:
    ap = argparse.ArgumentParser(description="SCOPE 界面自检")
    ap.add_argument("--seconds", type=float, default=10.0, help="运行时长（秒）")
    ap.add_argument("--show", action="store_true", help="弹出真实窗口（默认离屏）")
    ap.add_argument("--station", default=None)
    ap.add_argument("--screenshot", default=None,
                    help="结束时把窗口截图保存到该路径（PNG），用于人工核对排版")
    args = ap.parse_args()

    if not args.show:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.chdir(ROOT)

    try:
        from PySide6.QtCore import QTimer
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print("FAIL 未安装 PySide6")
        return 2

    from app import theme
    from app.main_window import MainWindow
    from scope.config import ConfigStore

    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 9))
    app.setStyleSheet(theme.stylesheet())

    store = ConfigStore(ROOT / "config")
    store.ensure_defaults(legacy_roi=ROOT / "config" / "roi.json")
    errors: list[str] = []

    def on_exception(exc_type, exc, tb):
        errors.append("".join(traceback.format_exception(exc_type, exc, tb)))

    sys.excepthook = on_exception

    window = MainWindow(store, store.load_app(), autostart=True)
    if args.station:
        window.apply_config(args.station, None, start=True)
    window.show()

    result = {"snapshots": 0, "max_frames": 0}
    original_tick = window._tick

    def counting_tick():
        original_tick()
        if window._last_snap is not None:
            result["snapshots"] += 1
            result["max_frames"] = max(result["max_frames"], window._last_snap.frame_no)

    window._ui_timer.timeout.disconnect()
    window._ui_timer.timeout.connect(counting_tick)

    def finish():
        snap = window._last_snap
        if args.screenshot:
            path = Path(args.screenshot)
            path.parent.mkdir(parents=True, exist_ok=True)
            ok = window.grab().save(str(path))
            print(f"窗口截图{'已保存' if ok else '保存失败'}：{path}")
        window.close()
        print("\n===== 界面自检结果 =====")
        print(f"窗口尺寸        : {window.width()}×{window.height()}")
        print(f"刷新到快照次数  : {result['snapshots']}")
        if snap is None:
            print("FAIL 没有拿到任何检测结果（引擎可能启动失败）")
            for err in errors:
                print(err)
            app.exit(1)
            return
        canvas_ok = getattr(snap.canvas, "shape", None) is not None
        rect_ok = getattr(snap.rect, "shape", None) is not None
        print(f"最新画面        : canvas={getattr(snap.canvas, 'shape', None)} "
              f"rect={getattr(snap.rect, 'shape', None)}")
        print(f"处理帧率        : {snap.fps:.1f} FPS（测速均值）")
        print(f"节拍时间/进度   : t={snap.t:.1f}s cycle={snap.cycle_time:.1f}s")
        print(f"跟踪            : {'锁定' if snap.track_ok else '丢失'} "
              f"内点 {snap.inliers} 缩放 {snap.track_scale:.3f}")
        print(f"焊环            : {snap.marked}/{snap.rings}")
        for step in snap.steps:
            print(f"   [{step.status:4s}] {step.name}  进度 {step.progress * 100:5.1f}%  "
                  f"{step.detail}")
        print(f"耗时明细        : " + "  ".join(f"{k}={v:.1f}ms" for k, v in snap.timings.items()))
        problems = []
        if not canvas_ok:
            problems.append("画布为空")
        if not rect_ok:
            problems.append("矫正视图为空")
        if result["snapshots"] < 5:
            problems.append(f"刷新次数过少（{result['snapshots']}）")
        if errors:
            problems.append(f"捕获到 {len(errors)} 个异常")
        for err in errors:
            print(err)
        if problems:
            print("FAIL " + "；".join(problems))
            app.exit(1)
        else:
            print("PASS 界面与检测链路正常")
            app.exit(0)

    QTimer.singleShot(int(args.seconds * 1000), finish)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
