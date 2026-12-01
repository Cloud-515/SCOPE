#!/usr/bin/env python
"""SCOPE 配置台入口。

源码运行::

    python SCOPE_Studio/studio_main.py
    python -m studio                 # 在 SCOPE_Studio 目录下

打包后同名 exe 的行为一致：通过 ``scope.runtime`` 找到含 ``config/`` 与
``参考视频.mp4`` 的工作区根目录，并切过去，因此配置和视频的相对路径不变。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parent


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="SCOPE_Studio",
        description="SCOPE 图形化配置台（检测区域 / 检测方式 / 工步 / 显示）",
    )
    p.add_argument("--quit-after", type=float, default=None,
                   help="N 秒后自动退出（打包启动自检用）")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not getattr(sys, "frozen", False):
        for path in (PROJECT, ROOT):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
    from studio import main as studio_main
    studio_main(args.quit_after)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
