"""检查配置台默认为生产配方模式、顶栏配方下拉项数。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication

from scope.config.store import ConfigStore
from SCOPE_App.app.main_window import MainWindow


def main():
    app = QApplication([])
    store = ConfigStore("config")
    w = MainWindow(store)
    w.apply_config("ST01", "RP01", start=False)
    sp = w.studio_page
    print("prod_default", sp.chk_prod.isChecked())
    print("rect_enabled", sp.chk_rect.isEnabled())
    print("recipe_combo_count", w.cb_recipe.count(),
          [w.cb_recipe.itemData(i) for i in range(w.cb_recipe.count())])
    w.close()


if __name__ == "__main__":
    main()
