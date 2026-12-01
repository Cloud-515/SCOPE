"""后台任务：诊断页的长任务在这里跑，界面只收进度/结果。

只允许同时跑一个任务，避免两个全片分析同时抢 CPU/摄像头。任务函数统一
接收 ``JobContext``，通过它报进度、写日志、检查取消，不直接碰 Qt 控件。
"""
from __future__ import annotations

import traceback
from typing import Callable

from PySide6.QtCore import QObject, QThread, Signal


class JobContext:
    """任务函数看到的上下文。"""

    def __init__(self, thread: "FunctionJob") -> None:
        self._thread = thread

    def progress(self, percent: float, message: str = "") -> None:
        self._thread.progress.emit(int(max(0, min(100, percent))), str(message))

    def log(self, text: str) -> None:
        self._thread.line.emit(str(text))

    def cancelled(self) -> bool:
        return bool(self._thread.isInterruptionRequested())


class FunctionJob(QThread):
    progress = Signal(int, str)
    line = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable, args: tuple = (), kwargs: dict | None = None,
                 parent=None) -> None:
        super().__init__(parent)
        self.fn = fn
        self.args = args
        self.kwargs = kwargs or {}

    def run(self) -> None:                                  # noqa: D102
        ctx = JobContext(self)
        try:
            result = self.fn(ctx, *self.args, **self.kwargs)
        except (Exception, SystemExit) as exc:               # 任务异常只回到界面
            self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=6)}")
            return
        self.succeeded.emit(result)


class JobRunner(QObject):
    """单个后台任务的启动/取消/收尾。"""

    started = Signal(str)
    progress = Signal(str, int, str)
    log = Signal(str, str)
    finished = Signal(str, object)
    failed = Signal(str, str)
    busyChanged = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.name = ""
        self._job: FunctionJob | None = None

    @property
    def busy(self) -> bool:
        return self._job is not None

    def start(self, name: str, fn: Callable, *args, **kwargs) -> bool:
        if self._job is not None:
            return False
        job = FunctionJob(fn, args, kwargs, parent=self)
        self._job = job
        self.name = str(name)
        job.progress.connect(lambda pct, msg, n=self.name: self.progress.emit(n, pct, msg))
        job.line.connect(lambda line, n=self.name: self.log.emit(n, line))
        job.succeeded.connect(lambda result, n=self.name: self._done(n, result, ""))
        job.failed.connect(lambda message, n=self.name: self._done(n, None, message))
        job.finished.connect(job.deleteLater)
        self.started.emit(self.name)
        self.busyChanged.emit(True)
        job.start()
        return True

    def cancel(self) -> None:
        job = self._job
        if job is not None:
            job.requestInterruption()

    def _done(self, name: str, result, error: str) -> None:
        job = self._job
        self._job = None
        self.name = ""
        self.busyChanged.emit(False)
        if job is not None:
            try:
                job.wait(1500)
            except Exception:
                pass
        if error:
            self.failed.emit(name, error)
        else:
            self.finished.emit(name, result)

    def shutdown(self, timeout_ms: int = 3000) -> None:
        job = self._job
        if job is None:
            return
        job.requestInterruption()
        if job.wait(timeout_ms):
            self._job = None
            return
        # 关窗时任务还没退出：先中断，仍不退出才强制终止。强杀只发生在
        # 进程退出路径上，避免 QThread 在运行中被析构导致 Qt abort。
        try:
            job.terminate()
            job.wait(1000)
        except Exception:
            pass
        if job.isFinished():
            self._job = None
