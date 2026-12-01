"""简化后嵌入式配置台：只剩 ROI 编辑 + 生产试跑。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication

from scope.config.store import ConfigStore
from SCOPE_App.app.main_window import MainWindow


def main():
    app = QApplication([])
    w = MainWindow(ConfigStore("config"))
    w.apply_config("ST01", "RP01", start=False)
    sp = w.studio_page
    print("tabs", sp.tabs.count(), [sp.tabs.tabText(i) for i in range(sp.tabs.count())])
    print("run_mode", sp.lbl_run_mode.text())
    print("has_chk_prod", hasattr(sp, "chk_prod"), "has_chk_rect", hasattr(sp, "chk_rect"))
    print("recipe_combo", w.cb_recipe.count(), [w.cb_recipe.itemData(i) for i in range(w.cb_recipe.count())])
    w.close()


if __name__ == "__main__":
    main()
