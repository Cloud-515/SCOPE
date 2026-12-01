# SCOPE_Studio —— 图形化配置台（tkinter）

配置台只做“画区域、选检测方式、排工步、调显示”，检测算法来自仓库根的共享核心
`scope/`；配置保存在仓库根的 `config/studio.json`，视频默认 `参考视频.mp4`。

## 目录

```
SCOPE_Studio/
├── studio_main.py       入口：源码运行 / exe 打包都用它
├── studio/              配置台源码（config_studio.py）
├── build.py             编译检查 + PyInstaller 打包（默认单文件 exe）
├── build.bat            双击构建
├── 启动.bat             优先启动 dist\SCOPE_Studio.exe，没有就先构建
├── requirements.txt
└── dist/SCOPE_Studio.exe 构建产物
```

## 源码运行

```bat
cd SCOPE_Studio
python studio_main.py
python -m studio              :: 等价写法
```

旧入口 `python tools/config_studio.py` 仍然可用（内部转发到 `SCOPE_Studio/studio/`）。

## 构建 exe

```bat
python build.py               :: 单文件 exe -> dist\SCOPE_Studio.exe
python build.py --onedir      :: 目录版，启动更快
python build.py --console     :: 保留控制台，排查启动问题
```

也可以直接双击 `build.bat`。构建脚本每次都会：

1. 对 `scope/`、`SCOPE_Studio/studio/`、入口做 `compileall` 编译检查；
2. 清理旧的 `build/`、`dist/`；
3. 用 PyInstaller 重新打包（已排除 PySide6，产物只含 tkinter/OpenCV）；
4. 校验 `dist/SCOPE_Studio.exe` 存在并打印大小。

所以每次构建都会自动产出新的 exe。

> 本机 Python 3.10.0 + PyInstaller 6.x 扫描 Pillow 12 的 `PIL/Image.py` 会触发
> `dis` 常量索引越界；`build.py` 内部已打兼容补丁。请用它或 `build.bat`，
> 不要直接运行 `python -m PyInstaller ...`。

## 配置与视频怎么找

入口调用 `scope.runtime.prepare()`：打包后从 exe 同目录逐级向上找含 `config/`
或 `参考视频.mp4` 的目录，找到后 `chdir` 过去；源码运行则从 `scope/runtime.py`
向上找。也可以用环境变量 `SCOPE_HOME` 显式指定工作区根目录。

试跑时单帧异常不会再静默断开 `after` 链：会停止试跑、弹窗提示，并把 traceback
写到 `logs/SCOPE_Studio_crash_*.log`；视频打不开（`SystemExit`）也只弹窗，不再
直接退出进程。

## 依赖

```bat
python -m pip install -r requirements.txt
```
