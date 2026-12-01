"""主程序配置页离屏集成测试。

覆盖：
1. 页面构建、参考帧加载、区域选择；
2. Qt 画布拖框 -> 编辑信号 -> 自动保存 studio.json；
3. 自动同步到临时 calib/CL01.json -> 主程序 apply_config 被调用；
4. 试跑线程启动、出帧、暂停、继续、停止。
全程只写临时目录，不碰真实 config/ 与 calib/。
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SCOPE_App"))

from PySide6.QtCore import QEventLoop, QPoint, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from scope.config import ConfigStore  # noqa: E402
from app.pages.studio import StudioPage  # noqa: E402


class FakeMain:
    """主窗口替身：只记录 apply_config 调用并重载临时标定。"""

    def __init__(self, store: ConfigStore, station_id="ST01", recipe_id="RP01"):
        self.store = store
        self.station = store.load_station(station_id) or SimpleNamespace(id=station_id)
        self.recipe = store.load_recipe(recipe_id) or SimpleNamespace(id=recipe_id)
        self.calib = store.load_calibration("CL01")
        self.engine = None
        self.applied = []

    def apply_config(self, sid, rid=None, start=False):
        self.applied.append((sid, rid, start))
        self.calib = self.store.load_calibration("CL01")


def wait_loop(ms: int) -> None:
    """用真正的嵌套事件循环等待。

    注意不能用 ``QTest.qWait``：它在等待期间反复 processEvents，会把 GIL
    占住/切得很碎，后台 QThread 里的 cv2.VideoCapture.read() 会长时间不返回
    （实测 12 秒不出帧）。``QEventLoop.exec()`` 阻塞在 C++ 里并释放 GIL，
    与主程序 ``app.exec()`` 的行为一致。
    """
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        temp_root = Path(td)
        cfg_dir = temp_root / "config"
        (cfg_dir / "calib").mkdir(parents=True)
        shutil.copytree(ROOT / "config" / "stations", cfg_dir / "stations")
        shutil.copytree(ROOT / "config" / "recipes", cfg_dir / "recipes")
        studio = json.loads((ROOT / "config" / "studio.json").read_text(encoding="utf-8"))
        studio["video"] = str((ROOT / "参考视频.mp4").resolve())
        (cfg_dir / "studio.json").write_text(json.dumps(studio, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
        shutil.copy2(ROOT / "config" / "calib" / "CL01.json", cfg_dir / "calib" / "CL01.json")
        # 临时标定的参考帧时间对齐到配置台，避免触发“参考帧不一致，拒绝同步”的保护
        calib = json.loads((cfg_dir / "calib" / "CL01.json").read_text(encoding="utf-8"))
        calib["reference_time"] = studio["reference_time"]
        (cfg_dir / "calib" / "CL01.json").write_text(
            json.dumps(calib, ensure_ascii=False, indent=2), encoding="utf-8")

        store = ConfigStore(cfg_dir)
        fake = FakeMain(store)
        qapp = QApplication.instance() or QApplication([])
        page = StudioPage(store, fake)
        page.resize(1200, 820)
        page.chk_auto_sync.setChecked(True)      # 本用例要验证自动同步
        page.show()
        qapp.processEvents()

        assert page._reference_bgr is not None, "参考帧没有加载"
        assert page.canvas.image is not None and page.canvas.image_size == (1920, 1080)
        print("[1] 配置页构建 / 参考帧加载: OK")

        r = page.cfg.regions[0]
        page._select_region(r)
        assert page._selected is r and page.canvas.selected is r
        view = page.canvas._ref_to_view(r.points)
        x0, y0, x1, y1 = (float(view[:, 0].min()), float(view[:, 1].min()),
                          float(view[:, 0].max()), float(view[:, 1].max()))
        sp = page.canvas._to_screen(((x0 + x1) / 2, (y0 + y1) / 2))
        p0 = QPoint(int(sp.x()), int(sp.y()))
        p1 = QPoint(p0.x() + 24, p0.y() + 14)
        old = [list(map(float, q)) for q in r.points]
        QTest.mousePress(page.canvas, Qt.LeftButton, Qt.NoModifier, p0)
        QTest.mouseMove(page.canvas, p1, 20)
        QTest.mouseRelease(page.canvas, Qt.LeftButton, Qt.NoModifier, p1)
        qapp.processEvents()
        assert r.points != old, "Qt 画布拖框没有修改区域点"
        assert page._history, "拖框后没有撤销记录"
        print("[2] Qt 画布拖框: OK")

        # 等自动保存 + 自动同步（600ms / 1200ms）
        wait_loop(1800)
        qapp.processEvents()
        assert (cfg_dir / "studio.json").exists()
        saved = json.loads((cfg_dir / "studio.json").read_text(encoding="utf-8"))
        sv = next(x for x in saved["regions"] if x["id"] == r.id)
        assert all(abs(a[0] - b[0]) < 0.2 and abs(a[1] - b[1]) < 0.2
                   for a, b in zip(sv["points"], r.points)), "自动保存内容与内存不一致"
        assert fake.applied, "自动同步没有调用主程序 apply_config"
        back = store.load_calibration("CL01")
        ring = back.group("weld_rings").rois[0]
        assert all(abs(a[0] - b[0]) < 0.2 and abs(a[1] - b[1]) < 0.2
                   for a, b in zip(ring.quad, r.points)), "标定里的焊环没有同步"
        print("[3] 自动保存 / 自动同步 / 主程序重载: OK")

        # 作业区：8 手柄拖拽 / 撤销 / 重做（作业区与吸尘区 g006 重叠，必须能选中）
        assert page.canvas.select_work_area(), "作业区没有被选中"
        assert page.canvas.selected_kind == "work" and page._selected is None
        assert len(page.canvas._handle_screen_positions()) == 8, "作业区应显示 8 个手柄"
        work0 = [list(map(float, p)) for p in page.cfg.vision.work_area]
        ax, ay = work0[0]
        bx, by = work0[1]
        ref = (ax + (bx - ax) * 0.2, ay + (by - ay) * 0.2)
        sp = page.canvas._to_screen(page.canvas._ref_to_view([ref])[0])
        p0 = QPoint(int(sp.x()), int(sp.y()))
        p1 = QPoint(p0.x() + 20, p0.y() + 10)
        QTest.mousePress(page.canvas, Qt.LeftButton, Qt.NoModifier, p0)
        QTest.mouseMove(page.canvas, p1, 20)
        QTest.mouseRelease(page.canvas, Qt.LeftButton, Qt.NoModifier, p1)
        qapp.processEvents()
        work1 = [list(map(float, p)) for p in page.cfg.vision.work_area]
        assert work1 != work0, "拖作业区没有改变点"
        assert page._history and page._history[-1]["kind"] == "work"
        page._undo()
        assert all(abs(a[0] - b[0]) < 0.2 and abs(a[1] - b[1]) < 0.2
                   for a, b in zip(page.cfg.vision.work_area, work0)), "撤销作业区失败"
        page._redo()
        assert all(abs(a[0] - b[0]) < 0.2 and abs(a[1] - b[1]) < 0.2
                   for a, b in zip(page.cfg.vision.work_area, work1)), "重做作业区失败"
        page._undo()
        # 手柄变形（8 个手柄里的左上角）：拖顶点后作业区应改变
        assert page.canvas.select_work_area()
        handles = page.canvas._handle_screen_positions()
        key, hx, hy = next(h for h in handles if h[0] == "v0")
        p0 = QPoint(int(hx), int(hy))
        p1 = QPoint(p0.x() + 12, p0.y() + 10)
        QTest.mousePress(page.canvas, Qt.LeftButton, Qt.NoModifier, p0)
        QTest.mouseMove(page.canvas, p1, 20)
        QTest.mouseRelease(page.canvas, Qt.LeftButton, Qt.NoModifier, p1)
        qapp.processEvents()
        assert [list(map(float, p)) for p in page.cfg.vision.work_area] != work0, \
            "拖作业区手柄没有改变形状"
        assert page._history and page._history[-1]["kind"] == "work"
        page._undo()
        assert all(abs(a[0] - b[0]) < 0.2 and abs(a[1] - b[1]) < 0.2
                   for a, b in zip(page.cfg.vision.work_area, work0)), "撤销手柄变形失败"
        wait_loop(900)
        saved_wa = json.loads((cfg_dir / "studio.json").read_text(
            encoding="utf-8"))["vision"]["work_area"]
        assert all(abs(a[0] - b[0]) < 0.2 and abs(a[1] - b[1]) < 0.2
                   for a, b in zip(saved_wa, work0)), "作业区没有自动保存"
        print("[4] 作业区 8 手柄变形 / 框体拖动 / 撤销 / 重做 / 自动保存: OK")

        # 试跑线程（StudioRuntime 首次初始化约 2 秒，耐心等出帧）
        page._start_run()
        try:
            deadline = __import__("time").time() + 12
            while __import__("time").time() < deadline:
                wait_loop(200)
                if page.worker is None or page.worker.frames > 0:
                    break
            assert page.worker is not None, "试跑线程启动失败/提前结束"
            assert page.worker.frames > 0, "试跑 12 秒内没有出帧"
            assert page.canvas.tryrun and page.canvas.image is not None
            frames0 = page.worker.frames
            page._pause_run(True)
            wait_loop(500)
            frames1 = page.worker.frames
            assert page.canvas.paused and page.worker.paused
            assert frames1 - frames0 <= 2, f"暂停后仍在大量出帧：{frames0}->{frames1}"
            page._pause_run(False)
            wait_loop(700)
            assert page.worker.frames > frames1, "继续后没有新帧"
            print(f"[5] 试跑线程: 出帧 {page.worker.frames}，暂停/继续 OK")
        finally:
            page._stop_run()
            qapp.processEvents()
        assert page.worker is None and not page.canvas.tryrun
        page.shutdown()
        print("[6] 停止试跑 / 关页清理: OK")

    print("\n主程序配置页集成测试通过（仅使用临时配置目录）")


if __name__ == "__main__":
    main()
