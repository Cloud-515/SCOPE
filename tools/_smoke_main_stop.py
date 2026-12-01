"""主窗口停止检测后的线程状态：停止按钮是 wait=False，验证不会提前丢引用。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from scope.config.store import ConfigStore
from SCOPE_App.app.main_window import MainWindow


def main():
    app = QApplication([])
    store = ConfigStore("config")
    w = MainWindow(store)
    w.apply_config("ST01", "RP01", start=False)
    w.show()

    def start():
        print("starting engine")
        w.start_engine()

    def stop():
        print("stop clicked, engine now:", type(w.engine).__name__ if w.engine else None)
        w.stop_engine()          # 和停止按钮一样 wait=False
        print("immediately after stop, engine:", type(w.engine).__name__ if w.engine else None)
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.warning = staticmethod(
            lambda *a, **k: print("studio guard:", a[2]) or QMessageBox.Ok)
        w.studio_page._start_run()       # 立即点配置台试跑
        print("studio worker after immediate try:",
              type(w.studio_page.worker).__name__ if w.studio_page.worker else None)

    def check():
        print("after 4s, engine:", type(w.engine).__name__ if w.engine else None)
        w.close()

    QTimer.singleShot(300, start)
    QTimer.singleShot(3000, stop)
    QTimer.singleShot(7000, check)
    app.exec()


if __name__ == "__main__":
    main()
