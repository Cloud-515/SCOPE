#!/usr/bin/env python
"""验证 ToolProfile/ToolHeadDetector：不回归 + 输出方位/接触点字段。"""
from __future__ import annotations

import os
import sys
import json

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.roi import RoiConfig  # noqa: E402
from scope.tool_profile import ToolProfile  # noqa: E402
from scope.tool_target import ToolHeadDetector  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402
from scope.vacuum_head import VacuumHeadDetector  # noqa: E402

PROFILE = os.path.join(ROOT, "config", "tools", "vacuum.json")
VIDEO = os.path.join(ROOT, "参考视频.mp4")


def main() -> None:
    prof = ToolProfile.load(PROFILE)
    print(f"profile id={prof.id} kind={prof.kind} chain={prof.chain} "
          f"template={prof.template_profile}")
    td = ToolHeadDetector(prof)
    direct = VacuumHeadDetector(prof.params)
    roi = RoiConfig.load(os.path.join(ROOT, "config", "roi.json"))
    cap = cv2.VideoCapture(VIDEO)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    # 先做候选级一致性对比（同一帧、refine=True）
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(72 * fps))
    ok, frame = cap.read()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    a = td.candidates(frame, hsv, gray, t=72.0, frame_idx=int(72 * fps),
                      include_rejects=True, refine=True)
    b = direct.candidates(frame, hsv, gray, t=72.0, frame_idx=int(72 * fps),
                          include_rejects=True, refine=True)
    same = (len(a) == len(b) and all(
        (c1.stage == c2.stage and
         np.allclose(np.array(c1.bbox, float), np.array(c2.bbox, float)) and
         (c1.tip is None and c2.tip is None or
          np.allclose(np.array(c1.tip, float), np.array(c2.tip, float))))
        for c1, c2 in zip(a, b)))
    print(f"candidate parity: {same} ({len(a)} vs {len(b)})")

    # 再跑连续帧：在稳像参考视图里定位（3D 工具不能在矫正图/当前帧硬套）
    with open(os.path.join(ROOT, "config", "roi.json"), "r",
              encoding="utf-8") as f:
        roi_json = json.load(f)
    ref_time = float(roi_json.get("reference_time", 15.0) or 15.0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(ref_time * fps))
    ok, ref_frame = cap.read()
    tracker = SceneTracker(ref_frame, scale=0.5)
    td_ref = ToolHeadDetector(prof, input_scale=0.5)
    board_ref = roi.board_quad * 0.5
    print("\nframe  profile  parts  angle dir tip_source visibility "
          "unc contact conf locked inArea")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(70 * fps))
    start = int(70 * fps)
    for idx in range(start, min(int(82 * fps),
                                int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))):
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        ref = tracker.warp_to_reference(frame)
        hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        t = idx / fps
        st = td_ref.detect(ref, hsv, gray, t=t, board_poly=board_ref,
                           frame_idx=idx)
        if (idx - start) % 45 != 0:
            continue
        parts = ",".join(sorted(st.parts.keys())) or "-"
        print(f"f={idx} {st.profile_id} {parts:12s} "
              f"{st.angle_deg:6.1f} {st.direction:5s} "
              f"{st.tip_source:8s} {st.visibility:12s} "
              f"{st.uncertainty_px:5.1f} {int(st.contact)} "
              f"{st.conf:.2f} {int(st.locked)} {int(st.in_work_area)} "
              f"tip={st.tip}")
    cap.release()


if __name__ == "__main__":
    main()
