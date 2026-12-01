"""edge_checkpoint 单元验证：顺序扫过应完成；跳关/乱序不应完成。"""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.detectors import EdgeCheckpointDetector
from scope.roi import QuadRoi


def fake_roi():
    quad = np.float32([[0, 0], [1000, 0], [1000, 100], [0, 100]])
    edge = QuadRoi("远长边", quad)
    return SimpleNamespace(long_edges=[edge], H_board=np.eye(3, dtype=np.float32),
                           rect_size=(200, 100))


def run(order, ref_scale=0.5):
    det = EdgeCheckpointDetector(fake_roi(), source="hand", gates=10,
                                 confirm=2, require_order=1)
    dummy = np.zeros((100, 200, 3), np.uint8)
    # 每个目标点停留 3 帧，确保 hit>=confirm
    for k in order:
        x = (k + 0.5) * 50.0          # ref view: gate width = 1000*0.5/10 = 50
        for _ in range(3):
            det.update(dummy, hands=[(x, 25.0)], ref_scale=ref_scale, active=True)
    return det


def main():
    det = run(range(10))
    print("in-order:", [round(s.progress, 3) for s in det.states],
          "done", [s.done for s in det.states], "order", [s.order_ok for s in det.states])
    det2 = run([0, 2, 4, 6, 8])
    print("skip:", [round(s.progress, 3) for s in det2.states],
          "done", [s.done for s in det2.states], "order", [s.order_ok for s in det2.states])
    assert det.states[0].done and det.states[0].order_ok
    assert not det2.states[0].done or not det2.states[0].order_ok
    print("OK")


if __name__ == "__main__":
    main()
