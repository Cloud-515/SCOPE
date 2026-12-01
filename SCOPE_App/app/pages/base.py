"""页面的统一生命周期钩子。

主窗口只认识这几个方法；页面可以按需覆盖。这样热重载、切换分页、关窗
时不会因为某个页面没实现某个回调而报错。
"""
from __future__ import annotations

from PySide6.QtWidgets import QWidget


class PageBase(QWidget):
    """所有业务页面的基类。"""

    def on_show(self) -> None:
        """页面第一次/再次显示时调用（按需懒加载数据）。"""

    def on_config_changed(self) -> None:
        """配置热重载或顶栏切换工位/配方后调用。"""

    def has_unsaved(self) -> bool:
        return False

    def confirm_discard(self) -> bool:
        """返回 True 表示可以放弃未保存改动；子类可弹确认框。"""
        return True

    def shutdown(self) -> None:
        """关窗/退出前的收尾（停任务、flush 文件）。"""
