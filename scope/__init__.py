"""SCOPE —— 电池包装配工位工序识别 Demo（纯 CPU / OpenCV）。

模块划分：
    roi         ROI 数据结构与配置读写
    tracking    整幅画面运动跟踪（把镜头漂移下的 ROI 钉在工件上）
    detectors   四个工序的轻量化检测器
    fsm         工序状态机
    hud         叠加层与信息面板绘制
    pipeline    主处理流水线
"""
from .version import __version__  # noqa: F401
