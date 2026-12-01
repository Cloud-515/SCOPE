"""构建新版主程序但不覆盖正在运行的 SCOPE_App.exe：产物 SCOPE_App_v4.exe。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build  # noqa: E402

build.NAME = "SCOPE_App_v4"
sys.argv = ["build.py", "--no-clean"]
raise SystemExit(build.main())
