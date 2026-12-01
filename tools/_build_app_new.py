"""构建 SCOPE_App_new.exe（主 exe 被占用时的旁路产物）。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT / "SCOPE_App"
ENTRY = PROJECT / "app_main.py"
NAME = "SCOPE_App_new"
sys.path.insert(0, str(ROOT))


def patch_dis():
    import dis
    original = getattr(dis, "_get_const_info", None)
    if original is None or getattr(original, "_scope_safe", False):
        return

    def safe(arg, const_list):
        try:
            return original(arg, const_list)
        except IndexError:
            return None, f"<bad const {arg}>"

    safe._scope_safe = True
    dis._get_const_info = safe


def main():
    patch_dis()
    from PyInstaller.__main__ import run as pyi_run
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    work = PROJECT / "build_new"
    dist = PROJECT / "dist"
    work.mkdir(parents=True, exist_ok=True)
    dist.mkdir(parents=True, exist_ok=True)
    cmd = [
        "--noconfirm", "--clean",
        "--name", NAME,
        "--distpath", str(dist),
        "--workpath", str(work),
        "--specpath", str(work),
        "--paths", str(ROOT),
        "--paths", str(PROJECT),
        "--collect-submodules", "scope",
        "--hidden-import", "scope.runtime",
        "--hidden-import", "PIL.Image",
        "--hidden-import", "PIL.ImageDraw",
        "--hidden-import", "PIL.ImageFont",
        "--log-level", "WARN",
        "--onefile", "--windowed",
        str(ENTRY),
    ]
    pyi_run(pyi_args=cmd)
    exe = dist / f"{NAME}.exe"
    print("OK", exe, exe.stat().st_size if exe.exists() else "missing")


if __name__ == "__main__":
    main()
