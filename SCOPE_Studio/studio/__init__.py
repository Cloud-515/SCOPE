"""SCOPE 配置台（tkinter 单窗口）。"""

__all__ = ["main"]


def main(quit_after: float | None = None) -> None:
    """打开配置台；``quit_after`` 仅用于打包后的启动自检。"""
    from .config_studio import main as _main
    return _main(quit_after)
