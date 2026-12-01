"""在 README 第 3 章前插入「配置台」章节。"""
import io

p = "README.md"
s = io.open(p, encoding="utf-8").read()
anchor = "### 3.1 环境"
add = """### 3.0 不写代码的配置方式（推荐）

工步、检测区域、检测方式、识别框显示，都可以在**图形配置台**里拖拽和下拉选择完成：

```bash
python tools/config_studio.py          # 打开配置台（tkinter，无需安装新库）
python tools/studio_preview.py         # 不开界面直接看配置效果（输出预览图）
python tools/run_config.py --out out/studio_demo.mp4    # 按配置跑视频
```

详见 [docs/配置台使用说明.md](docs/配置台使用说明.md)。配置存在 `config/studio.json`，
改配置不需要改代码。首次使用可先 `python tools/studio_preview.py --from-roi --save-import`
把已有 ROI 导入成配置。

"""
if "config_studio.py" in s:
    print("README 已含配置台章节，跳过")
elif anchor in s:
    io.open(p, "w", encoding="utf-8").write(s.replace(anchor, add + anchor, 1))
    print("已在 README 第 3 章前插入配置台章节")
else:
    print("未找到锚点，需手动插入")
