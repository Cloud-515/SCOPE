"""SCOPE 图形界面（PySide6 / Qt）。

层次::

    app/
    ├── theme.py            深色工业主题与配色（与画面叠加层同色同义）
    ├── main_window.py      主窗口：顶栏 / 左侧导航 / 页面栈 / 状态条
    ├── pages/              各个页面（当前实现：实时监控）
    │   └── live.py
    ├── widgets/            可复用控件（视频画布、工步清单、状态面板、信号时间轴）
    └── services/
        └── engine.py       检测线程：驱动 scope.pipeline，只把最新一帧交给界面

设计原则：界面只管显示与配置，检测在独立线程按现有流水线跑；
两者之间用容量为 1 的结果槽传递最新结果，界面永不阻塞检测。
"""

__all__ = ["run"]


def run(argv=None) -> int:
    """启动图形界面（延迟导入 Qt，未安装时给出明确提示）。"""
    from .__main__ import main
    return main(argv)
