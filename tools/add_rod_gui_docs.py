"""给配置台加「只评估当前工步」开关，并追加文档章节。"""
import ast
import io

# ---------------- 1) 配置台：工步页加开关 ----------------
P = "tools/config_studio.py"
s = io.open(P, encoding="utf-8").read()
OLD = """        self.list_steps = tk.Listbox(tab, height=10, exportselection=False)"""
NEW = """        self.var_strict = tk.BooleanVar(value=bool(self.cfg.vision.strict_eval))
        ttk.Checkbutton(tab, text="只评估当前工步（省算力 + 防止前序动作污染后续判据）",
                        variable=self.var_strict,
                        command=self._apply_strict).pack(anchor=tk.W, padx=6, pady=(0, 4))
        self.list_steps = tk.Listbox(tab, height=9, exportselection=False)"""
if OLD in s and "var_strict" not in s:
    s = s.replace(OLD, NEW, 1)
    ANCHOR = "    def _refresh_step_list(self) -> None:"
    METHOD = '''    def _apply_strict(self) -> None:
        self.cfg.vision.strict_eval = bool(self.var_strict.get())
        self.status.set("已启用严格工步门控（只跑当前工步的检测器）"
                        if self.cfg.vision.strict_eval else
                        "已关闭门控（所有检测器全时运行，便于调试）")

'''
    s = s.replace(ANCHOR, METHOD + ANCHOR, 1)
    io.open(P, "w", encoding="utf-8").write(s)
    print("已加「只评估当前工步」开关")
else:
    print("工步页开关：已存在或未找到锚点")

try:
    ast.parse(io.open(P, encoding="utf-8").read())
    print("config_studio.py 语法 OK")
except SyntaxError as exc:
    print(f"语法错误 {exc.lineno}: {exc.text}")

# ---------------- 2) 文档 ----------------
PATH = "docs/配置台使用说明.md"
SECTION = """
---

## 15. 吸尘器定位改用「手持棒状工具」（推荐）

### 15.1 为什么换掉原来的做法

原做法是"在画面里找最大的深色连通域，取最低点当工作端"。实测两个致命问题：

1. 画面右侧**机架暗区面积 8~12 万像素**，比吸头大两个数量级，每次都被它抢走；
2. 吸头本身是**黄黑相间**的，深色掩膜抓不稳。

在 t=64~85s 的 6 帧上测，"手邻域内的暗色细长块"只检出 **1 个**候选——这条路走不通。

### 15.2 新做法：以手为锚点，找"黄黑相间的杆"

手部定位已经很稳，于是把它当锚点：

```
① 手部定位（已可用）
② 手邻域（外扩 2.5~3 倍手框）内构建工具掩膜：
     黄色（H∈[25,40]，实测吸尘器杆 H≈27~32，与工件 FPC 条的 H≈19~24 可分）
     ∪ 深色 ∩ dilate(黄色)     ← 只保留"贴着黄段的暗段"（杆的黑节）
     再剔除手框内像素、剔除工件平面内像素（避免把 FPC 旁的黑色塑料当成杆）
③ 对工具像素做 PCA 求主轴（**不要求完整连通域**——杆常被画面边缘裁断或被手挡住）
④ 取"离手最远的投影点"作为工作端；再按历史杆长做外推兜底
⑤ 时序：EMA 平滑 + 冷启动 α=1 + 跳变/转角保护
```

**参数**（配置台「③ 目标定位」页）：

| 参数 | 含义 | 建议 |
|---|---|---|
| 工具黄段色相 H 上下限 | 25 / 40 | 换工具时用取色模式重取 |
| 暗段与黄段的关联半径 | 25 px | 只保留贴着黄段的暗像素 |
| 闭运算核 | 0=自动（5~11px） | **不要设大**：核太大会把背景连进来 |
| 主轴细长比 λ1/λ2 | 1.4 | 低于此视为团状而非杆状 |
| 排除工件平面内像素 | 开 | 防 FPC 旁的黑色塑料被当成杆 |
| 长度外推兜底 | 开 | 吸头探入缝隙时按历史杆长补上 |
| 时序平滑 α / 最大跳变 / 最大转角 | 0.4 / 120px / 45° | 快速抽插时可把 α 调大 |

### 15.3 实测（参考视频）

| 指标 | 结果 |
|---|---|
| 吸尘阶段定位成功率（t=60~88s） | **68%** |
| 单帧耗时（含手部定位） | 10~13 ms |
| 吸尘区覆盖率（切到 rod_tool 后） | **51%**（原 applicator 方案 39~45%） |
| 长度外推兜底触发 | 63 次（吸头探入工件边缘时按历史杆长补上） |
| 边界安全 | 手在画面 6 个边缘位置均无崩溃 |

> 非吸尘阶段（画线）也有较高"检出率"——那**不是误检**：工人手里确实握着笔，也是手持棒状物。
> 它不会污染吸尘热力图，因为下面的**工步门控**保证吸尘积木只在步骤5 运行。

### 15.4 工步门控（新增，强烈建议保持开启）

「④ 工步流程」页新增 **「只评估当前工步」** 开关（默认开）：

* 任一时刻只运行当前工步的检测器，前序动作不会污染后续判据；
* 目标定位也**按需执行**：只有当前工步的积木真正需要的定位器才跑
  （rod_tool 只在吸尘工步运行，前面几步省下约 10 ms/帧）。

实测对比（t=30~58s 画线阶段）：

| 设置 | 吸尘区覆盖率 | FPS |
|---|---|---|
| **开启门控** | **0%** ✓ | 19.4 |
| 关闭门控 | 60% ✗（把画线动作算成了吸尘） | 15.9 |

工步切换时会**自动重置**该工步的积木，基线从本工步开始时刻建立——这也是"从工序前开始跑"
这条注意事项的自动化版本。
"""

if "## 15. 吸尘器定位改用" in io.open(PATH, encoding="utf-8").read():
    print("文档已含该章节")
else:
    src = io.open(PATH, encoding="utf-8").read()
    io.open(PATH, "w", encoding="utf-8").write(src.rstrip() + "\n" + SECTION)
    print("已追加第 15 节")
