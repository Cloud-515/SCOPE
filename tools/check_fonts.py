"""检测 PIL 与中文字体可用性。"""
import os

try:
    import PIL
    print("PIL", PIL.__version__)
except Exception as exc:      # noqa: BLE001
    print("no PIL:", exc)

for p in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc",
          "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc",
          "C:/Windows/Fonts/Deng.ttf"]:
    print(f"{p}  ->  {os.path.exists(p)}")
