"""P0 验证：用 CL01 标定 + 旧路径跑参考视频，检查焊环误标与吸尘开闸时刻。

输出 out/p0_signals.csv 与 frames/_diag/p0_timeline.png。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.config.store import ConfigStore
from scope.pipeline import PipelineConfig, ScopePipeline

VIDEO = "参考视频.mp4"
CSV = os.path.join("out", "p0_signals.csv")
PLOT = os.path.join("frames", "_diag", "p0_timeline.png")


def run():
    store = ConfigStore("config")
    calib = store.load_calibration("CL01")
    recipe = store.load_recipe("RP01")
    cfg = PipelineConfig(
        video=VIDEO,
        roi_data=calib.to_roi_dict(),
        detector_params=recipe.detector_params(),
        step_plan=[],                 # 旧路径：便于看 weld 自身的误标
        strict=False,
        warmup_frames=int(recipe.runtime.warmup_frames),
        weld_unlock_fallback_s=0.0,
        vac_start_ratio=0.9,
        stride=2,
        tracking={"model": "homography"},
        view="stable",
        log_csv=CSV,
        out_scale=1.0,
    )
    pipe = ScopePipeline(cfg)
    print(pipe.roi.info())
    pipe.run(output=None, show=False, progress_every=400)


def plot():
    import csv

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts, marked, vac, active = [], [], [], []
    with open(CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ts.append(float(row["t"]))
            marked.append(int(row["marked"]))
            vac.append(float(row["vacuum_cov"]))
            active.append(int(row["vac_active"]))
    ts = np.array(ts)
    marked = np.array(marked)
    vac = np.array(vac)
    active = np.array(active)

    fig, ax1 = plt.subplots(figsize=(11, 4.5))
    ax1.plot(ts, marked, color="#d62728", label="marked rings")
    ax1.set_xlabel("time (s)")
    ax1.set_ylabel("marked rings", color="#d62728")
    ax1.set_ylim(0, 53)
    ax1.axvline(34, color="gray", ls="--", lw=1, label="manual marking starts ~34s")
    ax2 = ax1.twinx()
    ax2.plot(ts, vac * 100, color="#1f77b4", label="vacuum heat coverage")
    ax2.set_ylabel("heat coverage (%)", color="#1f77b4")
    ax2.set_ylim(0, 100)
    first_active = ts[active > 0][0] if (active > 0).any() else None
    if first_active is not None:
        ax1.axvline(first_active, color="#2ca02c", ls=":", lw=1.5,
                    label="heat counting starts %.1fs" % first_active)
    ax1.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOT, dpi=120)
    print("plot ->", PLOT)
    print("marked@34s =", int(marked[ts >= 34][0]) if (ts >= 34).any() else "n/a")
    print("final marked =", int(marked[-1]), "/ 52")
    print("first vac_active =", first_active)
    print("max heat =", float(vac.max()) * 100, "%")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run()
    plot()
