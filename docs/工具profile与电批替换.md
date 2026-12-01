# 工具 profile 与电批替换

> 目标：把“物件识别 + 方位 + 接触点”做成工具无关的一层。吸尘器是第一个
> profile，电批是第二个；换工具只换 JSON + 模板，不改 HUD/追溯/动作判定。

## 1. 代码与配置

| 文件 | 作用 |
|---|---|
| `scope/tool_profile.py` | `ToolProfile` / `PartSpec`：工具差异集中到 JSON |
| `scope/tool_target.py` | `ToolHeadDetector` + `ToolState`：统一输出 |
| `config/tools/vacuum.json` | 吸尘器 profile（已可用） |
| `config/tools/vacuum_body_profile/profile.json` | 吸尘器多姿态模板（8 个，运行时用 4 个） |
| `tools/_test_tool_target.py` | profile 与现有检测器的一致性测试 |

当前 `ToolHeadDetector` 的后端是 `VacuumHeadDetector`。电批需要新增一个
`DriverHeadDetector`，实现同样的 `candidates()/detect()` 和 `ToolState` 字段，
再按 `profile.kind` 分派；调用方不改。

## 2. ToolState 字段

| 字段 | 含义 |
|---|---|
| `parts` | 部件框：`band/tube/head`（吸尘器）或 `body/chuck/bit`（电批） |
| `axis` | 单位轴线，统一指向工作端 |
| `angle_deg` | 2D 轴向角（图像坐标，-180…180） |
| `direction` | `down/up/left/right`，工具朝向 |
| `tip` | 接触点（图像/参考视图坐标） |
| `tip_source` | `visible / template / axis / band / predicted / none` |
| `tip_conf` | 尖端置信度（模板匹配置信度或候选分） |
| `uncertainty_px` | 尖端不确定度（可见 ~20px，模板 ~8-15px，滑行 60px） |
| `visibility` | `tip_visible / tip_inferred / body_only / band_only / predicted / lost` |
| `contact` | 尖端在工作面内，且不是滑行预测 |
| `contact_dist_px` | 到最近工作点的距离（profile 配了 `work_points` 时） |
| `locked` | 时序锁定状态 |
| `in_work_area` | 尖端是否在工件平面多边形内 |
| `conf` | 整体置信度 |

## 3. 工具 profile 字段

```json
{
  "schema": 1,
  "id": "vacuum_01",
  "name": "吸尘器（黄胶带+灰管+灰嘴）",
  "kind": "vacuum",
  "chain": ["band", "tube", "head"],
  "tip_part": "head",
  "axis_part": "tube",
  "template_profile": "config/tools/vacuum_body_profile/profile.json",
  "params": {
    "hand_gate_px": 240,
    "head_band_area_min": 450,
    "head_tube_len_max": 140,
    "head_tube_width_min": 25,
    "tip_require_head": 1,
    "template_max": 6,
    "contact_radius_px": 0
  },
  "parts": [
    {"name": "band", "role": "anchor", "color_mode": "band"},
    {"name": "tube", "role": "shaft", "color_mode": "grey"},
    {"name": "head", "role": "head", "color_mode": "grey"},
    {"name": "tip", "role": "tip", "color_mode": "none"}
  ],
  "work_points": [],
  "note": "第一个工具 profile"
}
```

- `params` 直接覆盖后端检测器参数；`template_profile` 指向多姿态模板。
- 吸尘器 profile 用 `template_max=6` 做工具层/离线评测（尖端 P90 约 34 px）；
  `head_shadow` 运行时仍用 4 个代表模板（约 36 FPS），避免跌破 30 FPS。
- `work_points` 是可选的工作点列表（`[{"id":"B1-03","x":..,"y":..}, ...]`），
  用于 `contact_dist_px` 和 `contact_radius_px`。
- `parts` 目前是文档/后续通用后端的契约；吸尘器后端仍用自己的部件检测。

## 4. 电批 `driver.json` 需要填什么

```json
{
  "schema": 1,
  "id": "driver_01",
  "name": "电批（机体+夹头+批头）",
  "kind": "driver",
  "chain": ["body", "chuck", "bit"],
  "tip_part": "bit",
  "axis_part": "bit",
  "template_profile": "config/tools/driver_body_profile/profile.json",
  "params": {
    "hand_gate_px": 260,
    "body_color_mode": "profile",
    "body_hsv": [],
    "bit_polarity": "both",
    "bit_width_px": [3, 18],
    "bit_len_px": [40, 220],
    "chuck_offset_px": [0, 0],
    "tip_require_bit": 1,
    "contact_radius_px": 0
  },
  "parts": [
    {"name": "body", "role": "anchor", "color_mode": "profile"},
    {"name": "chuck", "role": "joint", "color_mode": "grey"},
    {"name": "bit", "role": "shaft", "color_mode": "metal"},
    {"name": "tip", "role": "tip", "color_mode": "none"}
  ],
  "work_points": [],
  "note": "待采集电批样本后填色/尺寸/模板"
}
```

需要采集/测量：

1. 电批机体主色（或深色机体范围）、批头极性/宽度/露出长度、夹头到批头尖偏移；
2. 3 段 60 秒视频：正常锁付、手/臂遮批头、垂直姿态机体自遮批头；
3. 每段标：候选 OK/NG、机体蒙版、批头接触点（`t`）；
4. 用 `tools/build_vacuum_templates.py` 的同款逻辑生成
   `driver_body_profile/profile.json`（把 labels 目录换成电批标注目录）。

## 5. 电批后端的实现要点

`DriverHeadDetector` 复用 `ToolState`，内部流程：

```text
手锚点
  → 机体/握把候选（profile 色或深色 + 面积/长宽比 + 运动）
  → 枪管/机身 PCA → 夹头 nose
  → 批头 ROI（沿 nose→工件方向）：
       金属/深色细线 top-hat/black-hat + RANSAC 直线
       宽度剖面 + 锥度端点
  → 尖端：可见端点 / 轴向+已知长度 / 模板 / 工作点吸附
  → ToolState（axis/angle/direction/tip/tip_source/visibility/contact）
```

与吸尘器的差异只在“部件检测”和“尖端几何”；锁定、时序、模板匹配、
接触判定、HUD/追溯都复用。

## 6. 验收（吸尘器和电批共用）

| 项 | 目标 |
|---|---|
| 物件召回 | 有工具的帧 ≥95% |
| top-1 身份 | ≥90%，假 head/假机体 <5% |
| 轴向角误差 | 中位 ≤10°，无 180° 翻转 |
| 尖端误差 | 可见/部分遮挡中位 ≤20px，P95 ≤40px |
| 接触判定 | 精度 ≥95%，滑行 tip 不算接触 |
| 遮挡分级 | body_only/predicted 必须降置信度，不能输出假 OK |
| 性能 | ≥30 FPS |

## 7. 当前状态

- 吸尘器 profile 已可用；`ToolHeadDetector` 与 `VacuumHeadDetector` 候选
  5/5 一致，`ToolState` 已输出方位/接触/可见性/不确定度；
- 电批后端尚未实现，`driver.json` 只是字段模板；不要把 `kind=driver`
  直接喂给当前吸尘器后端；
- `head_gate` 仍是实验模式，默认 `off`；生产吸尘判据继续走音频+环探针。
