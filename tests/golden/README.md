# 黄金集（C 阶段）

用途：给“改参数、换标定、升级版本”提供一个可重复的**逐帧对拍**基线。
只读生产 `EnginePipeline`，不修改任何判据。

## 目录

```
tests/golden/<case>/
├─ manifest.json      # 视频哈希、fps/帧数、工位/配方/标定、环境指纹
├─ baseline.jsonl     # 基线逐帧输出（入库）
└─ reports/           # 每次对拍生成的 report.json / report.md（不入库）
```

视频本身**不入库**（`*.mp4` 已在 `.gitignore`）。manifest 里记录的是本机绝对路径
和 sha256；换机器时改 manifest 的 `video.path` 或重新录制。

## 当前 case

| case | 帧区间 | 用途 |
|---|---|---|
| `ref_full` | 0–2656 | 完整循环；s1–s5 全流程 |
| `ref_0_300` | 0–299 | 快速冒烟/确定性检查（约 10s） |
| `ref_0_900` | 0–899 | 前段（s1/s2/s3 解锁） |
| `ref_600_1200` | 600–1199 | 中段（s3 进行中） |
| `ref_1200_1800` | 1200–1799 | 中后段（s4 画线） |
| `ref_1800_end` | 1800–2656 | 后段（s4 收尾 + s5 吸尘） |

> `ref_full` 是完整循环；分段 case 是**回归 case**，不是验收 case：从中间开始
> 时检测器状态是新起的，不代表现场整件行为。

## 命令

```bash
# 单个 case 重录（会覆盖该 case 的 baseline，需加 --overwrite）
python tools/golden_record.py --case ref_0_300 --video 参考视频.mp4 --limit 300 --overwrite

# 单个 case 对拍（默认读 case-dir/baseline.jsonl）
python tools/golden_compare.py --case-dir tests/golden/ref_0_300 \
    --candidate tests/golden/ref_0_300/baseline.jsonl

# 全套件
python tools/golden_suite.py

# 确定性检查：同一 case 连跑 10 次，全部与 baseline 一致
python tools/golden_suite.py --case ref_0_300 --repeat 10
```

退出码：`0` 通过，`1` 有差异，`2` 参数/环境错误。

## 判定口径

- **硬字段**：`current`、`finished`、每个工步的 `status/done/late/tolerated/forced/manual`、
  角位/长边/贴纸完成位、52 个焊环标记位、吸尘环计数——必须完全一致。
- **软字段**：工步 `progress`、吸尘覆盖率——默认容差 0.02。
- **迁移**：工步首次 `done/ok/ng` 的帧号允许 ±1 帧（`--tol-frames`）。
- 任一硬字段不一致、软字段超差或迁移超差 → `FAIL`。

对拍报告里的“基线值/候选值”是**基线**，不是人工真值。真值对拍后续用
`truth.jsonl`（迁移时刻 + 点结论）另行标注，不要把 baseline 当正确。

## 两个必须保留的工程约束

1. **每一帧先 `track()` 再 `detect()`**。`EnginePipeline` 构造时会先 seek 到标定
   参考帧（默认 15s）；录制器在开始前**无条件** `seek(start)`，否则会把参考帧
   之后的内容标成 0 帧，整份基线时间轴错位。`golden_record.py` 内置了
   “运动明显但 `frame_to_ref` 仍是单位阵”的自检。
2. **基线更新要成对提交**：`manifest.json` + `baseline.jsonl` 同一次提交；
   换 CL/配方/OpenCV/Python 版本必须新建 case 或明确记录新基线，不要静默覆盖。

## 已验证

- 2026-12-01：`ref_0_300` 连跑 10 次，10/10 与 baseline 一致。
- 2026-12-01：`ref_full` 完整跑两次，2657 帧逐字段一致。
- 2026-12-01：6 个 case 全套件 214.5s，全部 PASS。
