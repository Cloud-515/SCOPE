# -*- coding: utf-8 -*-
"""生成《视觉检测铜排锁付评估文档（简版）》3–4 页。"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_ROW_HEIGHT_RULE, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "视觉检测铜排锁付评估文档_简版.docx"

INK = RGBColor(0x1F, 0x29, 0x33)
MUTED = RGBColor(0x5B, 0x67, 0x70)
ACCENT = RGBColor(0xC8, 0xA0, 0x6A)
HEADER_FILL = "E8EDF2"
BORDER = "BFC9D2"
CN_BODY = "宋体"
CN_HEAD = "黑体"


def set_run(run, name=CN_BODY, size=10.5, bold=False, color=INK):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), "Times New Roman" if name == CN_BODY else name)
    rfonts.set(qn("w:hAnsi"), "Times New Roman" if name == CN_BODY else name)
    rfonts.set(qn("w:eastAsia"), name)


def cell_margins(cell, top=35, bottom=35, left=75, right=75):
    tc_pr = cell._tc.get_or_add_tcPr()
    mar = tc_pr.find(qn("w:tcMar"))
    if mar is None:
        mar = OxmlElement("w:tcMar")
        tc_pr.append(mar)
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = mar.find(qn(f"w:{side}"))
        if el is None:
            el = OxmlElement(f"w:{side}")
            mar.append(el)
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)


def borders(table):
    tbl_pr = table._tbl.tblPr
    bs = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), BORDER)
        bs.append(el)
    tbl_pr.append(bs)


def row_flags(row, header=False):
    tr_pr = row._tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    cant.set(qn("w:val"), "true")
    tr_pr.append(cant)
    if header:
        th = OxmlElement("w:tblHeader")
        th.set(qn("w:val"), "true")
        tr_pr.append(th)


def p_border(paragraph, edge="bottom", color="D7DEE5", size=4, space=4):
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = p_pr.find(qn("w:pBdr"))
    if p_bdr is None:
        p_bdr = OxmlElement("w:pBdr")
        p_pr.append(p_bdr)
    el = p_bdr.find(qn(f"w:{edge}"))
    if el is None:
        el = OxmlElement(f"w:{edge}")
        p_bdr.append(el)
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(size))
    el.set(qn("w:space"), str(space))
    el.set(qn("w:color"), color)


def page_field(paragraph):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE  \\* arabic \\* MERGEFORMAT "
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t")
    txt.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for el in (begin, instr, sep, txt, end):
        run._r.append(el)


doc = Document()
sec = doc.sections[0]
sec.page_width = Cm(21)
sec.page_height = Cm(29.7)
sec.top_margin = Cm(2.2)
sec.bottom_margin = Cm(2.0)
sec.left_margin = Cm(2.4)
sec.right_margin = Cm(2.0)

normal = doc.styles["Normal"]
normal.font.name = CN_BODY
normal.font.size = Pt(10.5)
normal.font.color.rgb = INK
normal.element.rPr.rFonts.set(qn("w:eastAsia"), CN_BODY)
normal.paragraph_format.line_spacing = 1.35
normal.paragraph_format.space_before = Pt(0)
normal.paragraph_format.space_after = Pt(0)

footer_p = sec.footer.paragraphs[0]
footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
page_field(footer_p)
for r in footer_p.runs:
    r.font.size = Pt(9)
    r.font.color.rgb = MUTED
    r.font.name = CN_BODY


def title_block():
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("视觉检测铜排锁付评估文档（简版）")
    set_run(r, CN_HEAD, 20, True, INK)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("版本 V1.0   ｜   2026-11-03   ｜   适用工位：【待填：线体 / 工位名称】")
    set_run(r, "微软雅黑", 9.5, False, MUTED)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p_border(p, "bottom", "C8A06A", 8, 6)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("说明：本简版用于快速决策；完整论证、参数表、试验设计与实施计划见《视觉检测铜排锁付评估文档》V1.0。")
    set_run(r, CN_BODY, 9, False, MUTED)


def h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    p_border(p, "bottom", "D7DEE5", 4, 4)
    r = p.add_run(text)
    set_run(r, CN_HEAD, 13, True, INK)


def para(text, indent=True, size=10.5, after=3, keep_next=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = keep_next
    if indent:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    r = p.add_run(text)
    set_run(r, CN_BODY, size, False, INK)
    return p


def bullet(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.left_indent = Cm(0.55)
    p.paragraph_format.first_line_indent = Cm(-0.55)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("• ")
    set_run(r, CN_BODY, 10.5, True, INK)
    r = p.add_run(text)
    set_run(r, CN_BODY, 10.5, False, INK)


def figure(path, caption, width=12.5, source=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(1)
    r = cap.add_run(caption)
    set_run(r, CN_BODY, 9.5, False, INK)
    if source:
        src = doc.add_paragraph()
        src.alignment = WD_ALIGN_PARAGRAPH.CENTER
        src.paragraph_format.space_after = Pt(6)
        r = src.add_run(source)
        set_run(r, CN_BODY, 8.5, False, MUTED)


def table(caption, headers, rows, widths, font=8.4):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(caption)
    set_run(r, CN_BODY, 9.5, False, INK)

    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    borders(t)
    tbl_pr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)

    hdr = t.rows[0]
    row_flags(hdr, header=True)
    for i, text in enumerate(headers):
        c = hdr.cells[i]
        c.width = Cm(widths[i])
        shade(c, HEADER_FILL)
        cell_margins(c)
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        c.text = ""
        pp = c.paragraphs[0]
        pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pp.paragraph_format.line_spacing = 1.05
        pp.paragraph_format.space_after = Pt(0)
        r = pp.add_run(text)
        set_run(r, CN_HEAD, font, True, INK)

    for row in rows:
        tr = t.add_row()
        row_flags(tr)
        for i, text in enumerate(row):
            c = tr.cells[i]
            c.width = Cm(widths[i])
            cell_margins(c)
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            c.text = ""
            pp = c.paragraphs[0]
            pp.paragraph_format.line_spacing = 1.05
            pp.paragraph_format.space_after = Pt(0)
            r = pp.add_run(text)
            set_run(r, CN_BODY, font, False, INK)

    for i, w in enumerate(widths):
        t.columns[i].width = Cm(w)
    if len(rows) <= 8:
        for row in t.rows[:-1]:
            for c in row.cells:
                for pp in c.paragraphs:
                    pp.paragraph_format.keep_with_next = True
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = Pt(4)


title_block()

# ------------------------------------------------------------------ 1
h1("1 评估结论")
para("铜排锁付的视觉检测有条件可行，但必须按检测层级分别承诺，不能用一个“锁付检测”概括。")
table("表 1  分级结论", ["层级", "检测内容", "结论", "关键前提"], [
    ["P0", "螺丝有无、数量齐全", "可行", "头部短边≥18 px；槽位可见；复用四角绝对判据"],
    ["P1", "浮锁 / 未贴合、歪锁、漏垫片", "有条件可行", "头部≥40 px（5–6 px/mm）；视角≤30°；间隙侧可见；漫射光/偏振"],
    ["P2", "扭矩到位、螺纹啮合", "视觉不可判", "电批扭矩/转角信号，或扭矩见证标记"],
    ["P3", "被结构遮挡的槽位", "不可判", "改视角、双相机或镜像；逐槽可见性矩阵"],
], [1.2, 4.6, 2.6, 7.8])
para("按现有照片的成像条件（螺丝头约 10–14 px、端子下缘间隙被电池表面遮挡），当前只能承诺 P0；P1 必须先做光学整改；P2 必须与设备/工艺联动。把三者混在一个工步里，验收标准无法收敛。")

# ------------------------------------------------------------------ 2
h1("2 现有四角工步与铜排差异")
para("现有四角工步（corner_shim）采用绝对判据：参考帧四边形内取小块，用低饱和像素 35 分位估计垫片灰度，提取亮金属核；亮核够大或有下方投影判“有螺丝”，只剩细刮痕判“已拆”，遮挡帧不判；连续帧确认与窗口投票后锁定。内部验证 4/4 通过、首判约 14.4 s。可复用的是“绝对状态 + 单槽证据 + 时序锁定”的框架，不是具体阈值。")
table("表 2  四角工步与铜排锁付的差异", ["维度", "四角工步", "铜排锁付"], [
    ["背景", "灰色垫片 / 深色支架，亮核对比明显", "银白端子 / 镀锡铜排，螺丝头与背景亮度接近"],
    ["目标状态", "拆：有螺丝 → 已拆", "装：无螺丝 → 已锁，且需贴合"],
    ["数量", "4 颗", "约 10–40 颗，按端子排分组"],
    ["视角", "近正视，遮挡少", "斜视，端子下缘常被电池表面遮挡"],
    ["高度平面", "单一平面", "铜排 / 端子 / 电池表面多平面，3–8 mm 高差"],
    ["缺陷", "有无、遮挡", "漏锁、浮锁、歪锁、漏垫片、扭矩不足"],
], [2.0, 6.6, 7.6])
para("铜排不能照搬四角参数，原因有三点：其一，银白背景使“亮区占比”失效，需改用中心暗核（内六角）、头部圆环梯度、贴合间隙带；其二，斜视与遮挡使间隙侧不可见，0.5 mm 浮起在 5 px/mm、30° 下仅约 2.2 px 投影；其三，多高度平面使全局单应偏 9–23 px，需按平面分组或每槽局部搜索。")

# ------------------------------------------------------------------ 3
h1("3 可检测性与推荐方案")
table("表 3  可检测性矩阵", ["检测项", "结论", "前提 / 说明"], [
    ["螺丝有无、数量", "可做（P0）", "头部短边≥18 px；槽位可见"],
    ["浮锁 / 未贴合", "有条件（P1）", "头部≥40 px；视角≤30°；间隙侧可见"],
    ["歪锁 / 斜牙", "有条件（P1）", "5° 需标定；10° 以上更稳"],
    ["漏垫片", "可选（P1）", "垫片外缘可见；否则改为工装防错"],
    ["扭矩不足 / 滑牙", "不可做", "需电批扭矩/转角信号或破坏性抽检"],
    ["被遮挡槽位", "不可判", "改视角 / 双相机 / 镜像"],
], [4.2, 3.2, 8.8])
figure(ROOT / "out" / "copper_eval" / "figs" / "fig_photo_annot.png",
       "图 1  现场局部：螺丝头约 10–14 px，下缘间隙被电池表面遮挡",
       width=12.6,
       source="来源：委托方现场照片，5 倍放大；绿框为单槽窗口示意。")
para("推荐方案：2D 绝对判据 + 单槽贴合特征 + 多帧锁定 + 扭矩联锁。单槽用五个特征：F1 中心暗核（内六角）；F2 头部圆环梯度；F3 贴合间隙带（沿 seat_dir 测头部到垫片的暗带厚度）；F4 间隙不对称；F5 头部椭圆 / 倾角。")
para("判定规则：F1 + F2 成立，且 F3≤g_max、F4≤a_max、F5≤t_max → SEATED；F3/F4/F5 任一超限 → FLOAT；间隙侧不可见 → OCCLUDED/UNK，不得判通过；SEATED 连续 k 帧锁定；全部启用槽位 SEATED 且无 FLOAT，工步才完成。")
para("若 P1 仍达不到，按优先级考虑：双相机 / 镜像解决遮挡；3D 激光或结构光直接测高度；工艺防错（定位工装、扭矩工具、防漏锁顺序）把视觉降为抽检 / 复核。")

# ------------------------------------------------------------------ 4
h1("4 与现有程序的集成")
para("建议新增 busbar_screw 检测器，与 corner_shim 并列，不修改四角判据；新增槽位 ROI 组，复用现有跟踪、配方、HUD 与证据链。主要改动点如下。", keep_next=True)
table("表 4  工步集成改动点", ["对象", "改动", "说明"], [
    ["scope/config/schema.py", "新增 busbar_screw 参数与映射", "参数、界面标签、校验"],
    ["scope/roi.py", "新增槽位 ROI 组", "四边形 + plane + seat_dir"],
    ["scope/detector_blocks.py", "新增 BusbarScrewBlock", "单槽特征、状态机、投票锁定"],
    ["scope/pipeline.py", "实例化并按配方门控", "只在本工步激活时计算"],
    ["config/recipes/RP01.json", "新增铜排锁付工步", "gate / complete / timeout"],
], [4.8, 6.4, 5.0])

# ------------------------------------------------------------------ 5
h1("5 实施与验收")
para("建议分四步推进（约 6–8 周，不含采购与产线停机）：① 光学与可见性核查 1 周；② 数据与离线标定 1.5 周；③ 工步集成 1 周；④ 产线试点 2 周 + 验收 1 周。关键是把像素当量和视角做对，而不是先堆算法。")
table("表 5  验收目标", ["指标", "目标值", "验证方法"], [
    ["漏锁 / 浮锁≥1 mm", "0 / 500，95% 置信上限≤0.6%", "缺陷注入"],
    ["浮锁 0.5 mm", "检出率≥90%", "塞尺样件"],
    ["良品误报", "≤1%", "良品循环"],
    ["重复性", "≥99.5%", "同一样本 30 次"],
    ["首判时延", "≤1.0 s", "时间戳 / PLC 信号"],
    ["单帧增量", "≤15 ms", "工位实测，30 槽 / 1080p"],
    ["连续运行", "8 h / 1000 轮无漂移", "稳定性试验"],
], [3.6, 6.4, 6.2])
para("主要风险提示：")
bullet("斜视遮挡：间隙侧不可见时只能输出“未定”，不能判通过；优先改视角或加第二相机。")
bullet("银白反光：同轴强光会把间隙填亮，建议大面积漫射光 + 偏振片，并锁定曝光。")
bullet("多平面配准：全局单应会偏 9–23 px，需按高度平面分组，或每槽做 ±12–16 px 局部搜索。")
bullet("扭矩不可见：视觉只能证明“贴合”，不能证明“扭矩”；必须接电批信号或增加扭矩见证标记。")
para("下一步先确认：相机安装角与视场、螺丝头实测直径、单工位数量 / 节拍、电批扭矩接口、缺陷允收值。若视角或像素无法满足 P1，建议把目标降为 P0，并同步启动工装 / 扭矩防错，而不是继续在算法上投入。")

doc.core_properties.title = "视觉检测铜排锁付评估文档（简版）"
doc.core_properties.subject = "铜排锁付视觉可行性评估（简版）"
doc.core_properties.author = "SCOPE 视觉检测"
doc.core_properties.keywords = "铜排锁付, 螺丝检测, 视觉评估, 简版"
doc.save(OUT)
print("saved", OUT)
