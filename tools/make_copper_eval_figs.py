# -*- coding: utf-8 -*-
"""生成《视觉检测铜排锁付评估文档》所需的示意图与定量图。

输出目录：out/copper_eval/figs
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, FancyArrowPatch
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "copper_eval" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

CJK = "Microsoft YaHei"
plt.rcParams["font.sans-serif"] = [CJK, "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

INK = "#1F2933"
MUTED = "#5B6770"
GRID = "#D7DEE5"
ACCENT = "#C8A06A"
BLUE = "#3B6E8F"
GREEN = "#4F7A5A"
RED = "#A5483F"
PALE = "#F2F5F7"


def save(fig, name: str) -> Path:
    path = OUT / name
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)
    return path


# ---------------------------------------------------------------------------
# 图：斜视几何（已贴合 vs 浮锁）
# ---------------------------------------------------------------------------
def fig_geometry() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), gridspec_kw={"wspace": 0.18})

    def panel(ax, gap_mm: float, title: str, note: str):
        ax.set_xlim(-1.1, 10.6)
        ax.set_ylim(-1.4, 7.4)
        ax.set_aspect("equal")
        ax.axis("off")
        # 端子/铜排
        ax.add_patch(Rectangle((0, 0), 9.4, 2.0, facecolor="#CBD5DC",
                               edgecolor="#7C8B96", lw=1.2))
        ax.text(0.18, 0.34, "端子块 / 铜排", fontsize=10.0, color=INK)
        # 垫片
        ax.add_patch(Rectangle((2.45, 2.0), 4.5, 0.55, facecolor="#E4E9ED",
                               edgecolor="#7C8B96", lw=1.1))
        ax.text(2.55, 2.14, "垫片", fontsize=9.5, color=MUTED)
        # 螺丝头
        ax.add_patch(FancyBboxPatch((2.9, 2.55 + gap_mm), 3.6, 1.45,
                                    boxstyle="round,pad=0.02,rounding_size=0.18",
                                    facecolor="#9FB6C6", edgecolor="#39576B", lw=1.2))
        # 内六角
        ax.add_patch(Rectangle((4.25, 3.02 + gap_mm), 0.9, 0.5,
                               facecolor="#33424C", edgecolor="none"))
        ax.text(4.32, 3.08 + gap_mm, "内六角", fontsize=8.2, color="white")
        # 螺杆
        ax.add_patch(Rectangle((4.42, 2.0 - 1.2), 0.56, 1.2 + gap_mm,
                               facecolor="#8EA6B6", edgecolor="#39576B", lw=0.8))
        # 间隙
        if gap_mm > 0.01:
            ax.add_patch(Rectangle((2.9, 2.55), 3.6, gap_mm, facecolor="#E8B4A6",
                                   edgecolor=RED, lw=0.8, hatch="///"))
            ax.annotate("", xy=(6.85, 2.55), xytext=(6.85, 2.55 + gap_mm),
                        arrowprops=dict(arrowstyle="<->", color=RED, lw=1.0))
            ax.text(7.0, 2.55 + gap_mm / 2 - 0.12, "g", fontsize=11.5, color=RED)
        else:
            ax.plot([2.9, 6.5], [2.56, 2.56], color=GREEN, lw=2.0)
            ax.text(6.6, 2.44, "贴合", fontsize=10.5, color=GREEN)
        # 相机视线（与法线夹角 30°）
        theta = np.deg2rad(30)
        for x0 in (3.55, 5.9):
            dx, dy = 5.2 * np.sin(theta), 5.2 * np.cos(theta)
            ax.annotate("", xy=(x0 + 0.45 * dx, 2.55 + gap_mm + 0.45 * dy),
                        xytext=(x0 + dx, 2.55 + gap_mm + dy),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.0,
                                        linestyle=(0, (3, 2))))
        ax.text(7.5, 6.45, "相机视线\n（倾角 θ）", fontsize=10.0, color=BLUE,
                ha="left", va="top")
        ax.text(0.0, 6.9, title, fontsize=13.0, color=INK, fontweight="bold")
        ax.text(0.0, -1.05, note, fontsize=9.5, color=MUTED)

    panel(axes[0], 0.0, "（a）已贴合：头部/垫片/端子连续",
          "可见侧无暗缝；间隙 g≈0，视线可直达接触面。")
    panel(axes[1], 0.9, "（b）浮锁：头部抬起形成间隙",
          "可见侧出现厚度 g、投影 g·cosθ 的暗缝；远侧常被结构遮挡。")
    return save(fig, "fig_geometry.png")


# ---------------------------------------------------------------------------
# 图：间隙像素 / 遮挡位移随倾角变化
# ---------------------------------------------------------------------------
def fig_budget() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), gridspec_kw={"wspace": 0.28})
    th = np.linspace(0, 60, 241)
    cos = np.cos(np.deg2rad(th))

    ax = axes[0]
    for ppm, color, ls in ((3, "#A5483F", "--"), (5, "#C8A06A", "-"), (8, "#3B6E8F", "-.")):
        ax.plot(th, 0.5 * ppm * cos, color=color, lw=1.8, ls=ls,
                label=f"{ppm} px/mm")
    ax.axhline(2.0, color=MUTED, lw=1.0, ls=":")
    ax.text(1.0, 2.15, "2 px 可分辨下限", fontsize=9.5, color=MUTED,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax.axvspan(0, 30, color=GREEN, alpha=0.07)
    ax.text(14.5, 3.20, "推荐 ≤30°", fontsize=9.5, color=GREEN, ha="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel("相机光轴与锁付面法线夹角 θ（°）", fontsize=10.5)
    ax.set_ylabel("0.5 mm 浮起的投影间隙（px）", fontsize=10.5)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 4.4)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("（a）间隙可见性", fontsize=11.2, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[1]
    for h, color, ls in ((3, "#4F7A5A", "--"), (5, "#C8A06A", "-"), (8, "#A5483F", "-.")):
        ax.plot(th, h * np.tan(np.deg2rad(th)), color=color, lw=1.8, ls=ls,
                label=f"高度 {h} mm")
    ax.axhline(5.0, color=MUTED, lw=1.0, ls=":")
    ax.text(1.0, 5.25, "5 mm 遮挡风险线", fontsize=9.5, color=MUTED)
    ax.axvspan(0, 30, color=GREEN, alpha=0.07)
    ax.set_xlabel("相机光轴与锁付面法线夹角 θ（°）", fontsize=10.5)
    ax.set_ylabel("投影位移 h·tanθ（mm）", fontsize=10.5)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 15)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("（b）遮挡位移", fontsize=11.2, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return save(fig, "fig_budget.png")


# ---------------------------------------------------------------------------
# 图：单槽评价窗口与特征（示意图）
# ---------------------------------------------------------------------------
def fig_features() -> Path:
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.set_xlim(-0.2, 10.9)
    ax.set_ylim(-0.35, 7.05)
    ax.set_aspect("equal")
    ax.axis("off")

    # 端子块背景
    ax.add_patch(Rectangle((0, 0), 5.4, 5.4, facecolor="#CBD5DC",
                           edgecolor="#84939E", lw=1.0))
    ax.text(0.12, 0.12, "端子块（银白色）", fontsize=9.2, color=MUTED)
    # 垫片
    ax.add_patch(Circle((2.7, 2.7), 1.75, facecolor="#E8EDF0",
                        edgecolor="#7C8B96", lw=1.0))
    # 头部外圆
    ax.add_patch(Circle((2.7, 2.7), 1.22, facecolor="#A9BECB",
                        edgecolor="#39576B", lw=1.2))
    # 高光环
    ax.add_patch(Polygon([[2.7 + 1.05 * np.cos(a), 2.7 + 1.05 * np.sin(a)]
                          for a in np.linspace(np.deg2rad(35), np.deg2rad(135), 40)],
                         closed=True, facecolor="none", edgecolor="#FFFFFF", lw=2.0, alpha=0.85))
    # 内六角暗核
    ang = np.deg2rad(np.arange(0, 360, 60) + 15)
    hexpts = np.c_[2.7 + 0.42 * np.cos(ang), 2.7 + 0.42 * np.sin(ang)]
    ax.add_patch(Polygon(hexpts, closed=True, facecolor="#33424C",
                         edgecolor="#1F2933", lw=0.8))

    # 贴合间隙带（下侧弧带）
    theta = np.linspace(np.deg2rad(205), np.deg2rad(335), 60)
    r0, r1 = 1.24, 1.52
    band = np.r_[np.c_[2.7 + r1 * np.cos(theta), 2.7 + r1 * np.sin(theta)],
                 np.c_[2.7 + r0 * np.cos(theta[::-1]), 2.7 + r0 * np.sin(theta[::-1])]]
    ax.add_patch(Polygon(band, closed=True, facecolor="#E8B4A6",
                         edgecolor=RED, lw=0.9, hatch="///", alpha=0.95))

    # 编号标记（避免引线穿过文字）
    def badge(x, y, label, color=INK):
        ax.add_patch(Circle((x, y), 0.23, facecolor="white", edgecolor=color, lw=1.2, zorder=10))
        ax.text(x, y - 0.01, label, ha="center", va="center", fontsize=8.0,
                color=color, fontweight="bold", zorder=11)

    badge(3.02, 2.92, "1")
    badge(3.98, 3.55, "2")
    badge(3.55, 1.52, "3")
    badge(2.28, 1.18, "4")
    badge(1.56, 2.86, "5")

    # 右侧特征说明
    items = [
        ("F1", "中心暗核（内六角）\n面积、圆度、对比度"),
        ("F2", "头部圆环梯度\n径向边缘强度"),
        ("F3", "贴合间隙带\n厚度、暗度"),
        ("F4", "间隙不对称\n左右厚度差"),
        ("F5", "头部椭圆 / 倾角\n长短轴与方向"),
    ]
    for i, (tag, text) in enumerate(items):
        y = 6.35 - i * 1.10
        ax.text(6.20, y, tag, fontsize=10.2, color=INK, fontweight="bold",
                ha="left", va="top")
        ax.text(6.75, y, text, fontsize=9.6, color=INK, ha="left", va="top",
                linespacing=1.25)

    # 相机方向
    ax.annotate("", xy=(2.7, 5.25), xytext=(4.0, 6.35),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.2,
                                linestyle=(0, (3, 2))))
    ax.text(0.55, 5.55, "可见侧（间隙朝相机）", fontsize=9.2, color=BLUE)
    # 边界
    ax.add_patch(Rectangle((0.95, 0.95), 3.5, 3.5, facecolor="none",
                           edgecolor=ACCENT, lw=1.2, ls="--"))
    ax.text(0.98, 4.58, "单槽 patch", fontsize=9.2, color=ACCENT)
    return save(fig, "fig_features.png")


# ---------------------------------------------------------------------------
# 图：状态机
# ---------------------------------------------------------------------------
def fig_state() -> Path:
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.set_xlim(0, 8.6)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    def box(x, y, w, h, title, sub, color, text_color="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                                    facecolor=color, edgecolor=INK, lw=1.0))
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="center",
                fontsize=11.2, color=text_color, fontweight="bold")
        ax.text(x + w / 2, y + 0.27, sub, ha="center", va="center",
                fontsize=8.6, color=text_color)

    box(0.20, 3.55, 1.70, 1.00, "遮挡", "OCCLUDED / 运动", BLUE)
    box(0.20, 2.00, 1.70, 1.00, "未定", "证据不足", "#E7EBEE", INK)
    box(2.55, 3.55, 1.70, 1.00, "未锁", "MISSING 连续 k 帧", "#8A6D3B")
    box(2.55, 2.00, 1.70, 1.00, "浮锁 / 歪锁", "FLOAT 连续 k 帧", RED)
    box(2.55, 0.40, 1.70, 1.00, "已锁", "SEATED 连续 k 帧", GREEN)
    box(5.35, 2.00, 1.95, 1.00, "锁存输出", "仅正向证据锁定", "#E7EBEE", INK)

    def arrow(p0, p1, text="", rad=0.0, color=INK, tx=None, ty=None, ha="center", style="-|>"):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=12,
                                     color=color, lw=1.1,
                                     connectionstyle=f"arc3,rad={rad}"))
        if text:
            ax.text(tx if tx is not None else (p0[0] + p1[0]) / 2,
                    ty if ty is not None else (p0[1] + p1[1]) / 2 + 0.10,
                    text, fontsize=8.5, color=color, ha=ha, va="center")

    # 遮挡 <-> 未定（左侧竖向，双向）
    arrow((1.05, 3.55), (1.05, 3.00), "遮挡 / 恢复", tx=1.15, ty=3.28,
          color=BLUE, ha="left", style="<|-|>")
    # 未定 -> 三态（方向由颜色区分，条件写在状态框内）
    arrow((1.90, 2.72), (2.55, 3.82), color="#8A6D3B")
    arrow((1.90, 2.50), (2.55, 2.50), color=RED)
    arrow((1.90, 2.28), (2.55, 1.05), color=GREEN)
    # 浮锁 -> 已锁
    arrow((3.40, 2.00), (3.40, 1.40), "返修后重算", tx=3.52, ty=1.70, color=GREEN, ha="left")
    # 三态 -> 输出
    arrow((4.25, 3.80), (5.35, 2.62), "NG 上报", tx=4.68, ty=3.32, color=RED)
    arrow((4.25, 2.55), (5.35, 2.55), "NG 上报", tx=4.80, ty=2.76, color=RED)
    arrow((4.25, 0.95), (5.35, 2.05), "正向锁定", tx=4.72, ty=1.32, color=GREEN)
    ax.text(0.20, 4.72, "图例：绿色=正向通过；红色=缺陷；蓝色=不可判；灰色=过程态",
            fontsize=9.2, color=MUTED)
    return save(fig, "fig_state.png")


# ---------------------------------------------------------------------------
# 图：集成数据流
# ---------------------------------------------------------------------------
def fig_flow() -> Path:
    fig, ax = plt.subplots(figsize=(7.8, 2.2))
    ax.set_xlim(0, 11.0)
    ax.set_ylim(0, 2.5)
    ax.axis("off")
    labels = [
        ("标定/参考帧", "四点 + 槽位"),
        ("跟踪/配准", "单应 + 搜索"),
        ("单槽测量", "F1–F7"),
        ("状态机", "投票 / 锁定"),
        ("工步判定", "全槽通过"),
        ("HUD / 证据", "逐槽 + 截图"),
    ]
    widths = [1.50, 1.50, 1.50, 1.70, 1.90, 1.70]
    gap = 0.16
    x = 0.15
    for i, ((title, sub), w) in enumerate(zip(labels, widths)):
        color = PALE if i < 5 else "#F3E9DA"
        ax.add_patch(FancyBboxPatch((x, 0.55), w, 1.35,
                                    boxstyle="round,pad=0.03,rounding_size=0.10",
                                    facecolor=color, edgecolor=INK, lw=0.9))
        ax.text(x + w / 2, 1.42, title, ha="center", va="center",
                fontsize=10.5, color=INK, fontweight="bold")
        ax.text(x + w / 2, 0.93, sub, ha="center", va="center",
                fontsize=8.8, color=MUTED, wrap=True)
        if i < len(labels) - 1:
            ax.annotate("", xy=(x + w + gap - 0.01, 1.22), xytext=(x + w + 0.01, 1.22),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0))
        x += w + gap
    ax.set_xlim(0, x + 0.05)
    ax.text(0.15, 2.15, "铜排锁付工步的数据流（复用现有 pipeline 的跟踪与配方机制）",
            fontsize=11.5, color=INK, fontweight="bold")
    return save(fig, "fig_flow.png")


# ---------------------------------------------------------------------------
# 图：现场照片局部 + 评价窗口标注
# ---------------------------------------------------------------------------
def fig_photo_annot() -> Path:
    src = ROOT / "out" / "docx_media" / "image2.jpeg"
    im = Image.open(src).convert("RGB")
    # 裁切右侧端子块（原图坐标）
    x0, y0, x1, y1 = 540, 245, 680, 340
    crop = im.crop((x0, y0, x1, y1))
    scale = 5
    crop = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
    margin = 360
    canvas = Image.new("RGB", (crop.width + margin, crop.height), "white")
    canvas.paste(crop, (0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    font_path = "C:/Windows/Fonts/msyh.ttc"
    f_big = ImageFont.truetype(font_path, 24)
    f_mid = ImageFont.truetype(font_path, 18)
    f_small = ImageFont.truetype(font_path, 15)

    def xy(px, py):
        return ((px - x0) * scale, (py - y0) * scale)

    # 两个螺丝头位置（原图坐标，按网格目测）
    heads = [(603, 283, 7.0), (623, 283, 7.0)]
    for cx, cy, r in heads:
        x, y = xy(cx - r, cy - r)
        draw.rectangle([x, y, x + 2 * r * scale, y + 2 * r * scale],
                       outline=(79, 122, 90, 255), width=3)
    # 遮挡边
    ex0, ey = xy(575, 290)
    ex1, _ = xy(650, 290)
    draw.line([ex0, ey, ex1, ey], fill=(200, 160, 90, 255), width=3)

    # 右侧标签
    labels = [
        ("① 螺丝头仅约 10–14 px", 60, (79, 122, 90), (603, 283)),
        ("② 下缘被电池表面遮挡\n   间隙侧不可见", 170, (170, 120, 40), (620, 290)),
        ("③ 单槽 patch（示意）", 285, (31, 41, 51), (603, 276)),
    ]
    for text, ty, color, (px, py) in labels:
        draw.multiline_text((crop.width + 22, ty), text, font=f_mid, fill=color + (255,),
                            spacing=6)
        hx, hy = xy(px, py)
        ly = ty + 12
        draw.line([crop.width + 14, ly, hx + 8, hy], fill=color + (220,), width=2)
        draw.ellipse([hx - 3, hy - 3, hx + 3, hy + 3], fill=color + (255,))

    draw.text((crop.width + 22, 12), "现场局部放大（5×）", font=f_big, fill=(31, 41, 51, 255))
    path = OUT / "fig_photo_annot.png"
    canvas.save(path)
    print("saved", path)
    return path


if __name__ == "__main__":
    fig_geometry()
    fig_budget()
    fig_features()
    fig_state()
    fig_flow()
    fig_photo_annot()
