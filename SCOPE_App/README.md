# SCOPE_App —— 主程序 GUI（PySide6）

主程序只负责显示与配置，检测算法在仓库根目录的共享核心 `scope/` 里，配置、
参考视频、模型仍在仓库根的 `config/`、`参考视频.mp4`、`yolov8n.onnx`。

## 目录

```
SCOPE_App/
├── app_main.py          入口：源码运行 / exe 打包都用它
├── app/                 PySide6 界面包
│   ├── pages/live.py    监控页（只读）
│   ├── pages/studio.py  配置台分页（框编辑 + 试跑 + 同步到标定）
│   ├── widgets/region_canvas.py  可拖拽/缩放的区域画布
│   ├── services/engine.py        主检测线程
│   └── services/studio_run.py    配置页试跑线程
├── build.py             编译检查 + PyInstaller 打包（默认单文件 exe）
├── build.bat            双击构建
├── 启动.bat             优先启动 dist\SCOPE_App.exe，没有就先构建
├── requirements.txt
└── dist/SCOPE_App.exe   构建产物
```

## 源码运行

```bat
cd SCOPE_App
python app_main.py
python -m app                 :: 等价写法
```

## 构建 exe

```bat
python build.py               :: 单文件 exe -> dist\SCOPE_App.exe
python build.py --onedir      :: 目录版，启动更快
python build.py --console     :: 保留控制台，排查启动问题
```

也可以直接双击 `build.bat`。构建脚本每次都会：

1. 对 `scope/`、`SCOPE_App/app/`、入口做 `compileall` 编译检查；
2. 清理旧的 `build/`、`dist/`；
3. 用 PyInstaller 重新打包；
4. 校验 `dist/SCOPE_App.exe` 存在并打印大小。

所以不存在“改了源码但 exe 还是旧的”：构建一次就自动出一次 exe。

> 本机 Python 3.10.0 + PyInstaller 6.x 扫描 Pillow 12 的 `PIL/Image.py` 会触发
> `dis` 常量索引越界；`build.py` 内部已打兼容补丁。请用它或 `build.bat`，
> 不要直接运行 `python -m PyInstaller ...`。

## 配置与视频怎么找

无论源码运行还是 exe 运行，入口都会调用 `scope.runtime.prepare()` 定位工作区
根目录（含 `config/` 或 `参考视频.mp4`）：

- 打包后：先看 exe 同目录，再往上一级、上两级找（`SCOPE_App/dist/` 会自动找到仓库根）；
- 源码运行：从 `scope/runtime.py` 往上找；
- 也可以用环境变量 `SCOPE_HOME` 显式指定。

找到后会把当前目录切过去，因此 `config/app.json`、`config/stations/...`、
`参考视频.mp4`、`yolov8n.onnx` 这些相对路径在源码和 exe 下一致。

## 配置台分页（改框 → 同步 → 识别）

左侧导航 **「配置台」** 是主程序内置的 Qt 配置页：

- 参考帧上拖框体/手柄移动、缩放；滚轮缩放、中键平移、双击放大、Ctrl+Z/Y；
- 黄色作业区可点边框或「选中作业区」后用同一套 8 个手柄变形（只保存在 studio.json）；
- 「试跑」在后台跑 `StudioRuntime`，按下鼠标自动暂停，松手继续；
- 改完自动保存 `../config/studio.json`，并 **自动同步到 `../config/calib/<id>.json`**
  （工件平面 / 四角 / 长边 / 焊环按行列号映射）；主程序会重载标定，检测运行中会按
  新标定自动重启；
- 「完整配置台」打开独立的 `SCOPE_Studio`，保存后本页 2 秒内自动重新载入；
- 监控页保持只读，不提供拖拽。

同步与映射的单元测试：

```bat
python ..\tools\test_studio_sync.py          :: 组名/行列号映射 + .bak
python ..\tools\test_app_studio_page.py      :: 离屏：拖框→自动保存→同步→重载→试跑
```

## 依赖

```bat
python -m pip install -r requirements.txt
```

PyInstaller 打包 PySide6 单文件 exe 体积较大（约 100–200 MB）、首次生成较慢，
属于正常现象；需要快速启动时用 `--onedir`。
