#!/usr/bin/env python
"""SCOPE —— 电池包装配工序实时识别 Demo（纯 CPU / OpenCV）。

用法示例
--------
# 处理全片并导出带叠加层的演示视频
python main.py --video 参考视频.mp4 --out out/demo.mp4

# 快速预览（每 3 帧处理一次，只看 20~60 秒）
python main.py --start 20 --limit 40 --stride 3 --show

# 显示“工件平面矫正视图”（便于核对 ROI 与检测效果）
python main.py --view stable --limit 50 --out out/rectified.mp4

注意
----
本文件**不使用** ``from __future__ import annotations``，
以便在低版本解释器上运行时能先给出明确的版本提示，而不是抛难以理解的语法错误。
其余模块需要 Python 3.7+（推荐 3.10）。
"""
import argparse
import os
import sys

# ---- 解释器版本检查（必须放在任何 scope.* 导入之前）----
if sys.version_info < (3, 7):
    sys.stderr.write(
        "\n[SCOPE] 需要 Python 3.7 及以上（推荐 3.10），当前为 "
        f"{sys.version.split()[0]}\n"
        f"        当前解释器：{sys.executable}\n"
        "        请在 IDE 里切换解释器（PyCharm：File → Settings → "
        "Project → Python Interpreter），\n"
        "        或在命令行改用： py -3.10 main.py --out out/demo.mp4\n\n"
    )
    raise SystemExit(2)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scope.pipeline import PipelineConfig, ScopePipeline  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SCOPE：固定工位电池包装配工序识别（纯 CPU / OpenCV，无深度学习模型）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ui", action="store_true",
                   help="启动图形界面（窗口化的实时监控台，需要 PySide6）")
    p.add_argument("--station", default=None, help="--ui 模式下使用的工位 id")
    p.add_argument("--video", default="参考视频.mp4", help="输入视频")
    p.add_argument("--roi", default="config/roi.json", help="ROI 配置文件")
    p.add_argument("--out", default=None, help="输出视频路径（不填则不写文件）")
    p.add_argument("--out-scale", type=float, default=1.0,
                   help="输出视频缩放（1.0=原分辨率，0.667≈1280x720，可显著减小体积）")
    p.add_argument("--show", action="store_true", help="实时显示窗口（Esc 退出）")
    p.add_argument("--view", choices=["raw", "stable"], default="raw",
                   help="raw=原帧加叠加层；stable=工件平面矫正视图")
    p.add_argument("--scale", type=float, default=0.5, help="稳像跟踪降采样倍率")
    p.add_argument("--start", type=float, default=None, help="起始时间（秒）")
    p.add_argument("--limit", type=float, default=None, help="处理时长（秒）")
    p.add_argument("--stride", type=int, default=1, help="每 N 帧处理一次")
    p.add_argument("--strict", action="store_true", help="工序严格顺序模式")
    p.add_argument("--no-extra-track", action="store_true",
                   help="不为参考帧之前的片段做反向跟踪（更快）")
    p.add_argument("--log-csv", default=None, help="把逐帧信号写入 CSV（调参用）")
    p.add_argument("--warmup", type=int, default=12, help="预热帧数（角位基线）")
    p.add_argument("--mono", action="store_true",
                   help="黑白/灰度识别（实验）：读帧后转灰度，走各检测器的 mono 分支")
    p.add_argument("--marker-json", default=None,
                   help="标记定位配置 JSON（相机配置里的 marker 块），默认关闭")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.ui:
        # 图形界面：配置来自 config/stations|recipes|calib，不再走下面的命令行参数
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "SCOPE_App"))
        from app import run
        raise SystemExit(run([] if args.station is None
                             else ["--station", args.station]))
    marker_cfg = {}
    if args.marker_json:
        import json
        with open(args.marker_json, "r", encoding="utf-8-sig") as f:
            marker_cfg = json.load(f)
        if isinstance(marker_cfg.get("marker"), dict):
            marker_cfg = dict(marker_cfg["marker"])
        marker_cfg.setdefault("enable", True)
    cfg = PipelineConfig(
        video=args.video,
        roi_path=args.roi,
        scale=args.scale,
        start=args.start,
        limit=args.limit,
        stride=max(1, args.stride),
        strict=args.strict,
        show=args.show,
        view=args.view,
        track_extra=not args.no_extra_track,
        log_csv=args.log_csv,
        warmup_frames=args.warmup,
        out_scale=args.out_scale,
        mono=bool(args.mono),
        marker=marker_cfg,
    )
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    pipe = ScopePipeline(cfg)
    results = pipe.run(output=args.out)
    if args.out:
        print(f"演示视频已写入 {args.out}")

    print("\n=== 工序结果 ===")
    final = results.get("final_state")
    if final is None:
        print("  没有处理任何帧，无法给出工序结果（见上方警告）。")
        return
    for step, s in final.steps.items():
        print(f"  [{'OK' if s.done else '--'}] {step.name:8s} 进度 {s.progress * 100:5.1f}%  {s.detail}")


if __name__ == "__main__":
    main()
