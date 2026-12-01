# -*- coding: utf-8 -*-
"""生成《视觉检测铜排锁付评估文档》。

用法：
    python tools/build_copper_eval_doc.py
    python tools/build_copper_eval_doc.py --toc out/copper_eval/toc_pages.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_ROW_HEIGHT_RULE, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "out" / "copper_eval" / "figs"
MEDIA = ROOT / "out" / "docx_media"
DEFAULT_OUT = ROOT / "视觉检测铜排锁付评估文档_v1.0.docx"

INK = RGBColor(0x1F, 0x29, 0x33)
MUTED = RGBColor(0x5B, 0x67, 0x70)
ACCENT = RGBColor(0xC8, 0xA0, 0x6A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = RGBColor(0xB8, 0xC2, 0xCC)
HEADER_FILL = "E8EDF2"
BORDER = "BFC9D2"

CN_BODY = "宋体"
CN_HEAD = "黑体"
EN_BODY = "Times New Roman"


# ---------------------------------------------------------------------------
# 低层工具
# ---------------------------------------------------------------------------
def set_run_font(run, name: str = CN_BODY, size: float = 12, bold: bool = False,
                 color: RGBColor = INK, italic: bool = False):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), EN_BODY if name == CN_BODY else name)
    rfonts.set(qn("w:hAnsi"), EN_BODY if name == CN_BODY else name)
    rfonts.set(qn("w:eastAsia"), name)


def set_cell_margins(cell, top=45, bottom=45, left=90, right=90):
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


def shade_cell(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)


def set_table_borders(table, color: str = BORDER, size: int = 4):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            borders.append(el)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)


def no_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            borders.append(el)
        el.set(qn("w:val"), "nil")


def set_repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


def set_cant_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


def para_border(paragraph, edge="bottom", color="C8A06A", size=6, space=6):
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


def add_page_field(paragraph, fmt: str):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" PAGE  \\* {fmt} \\* MERGEFORMAT "
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t")
    txt.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for el in (begin, instr, sep, txt, end):
        run._r.append(el)


def add_toc_field_begin(paragraph):
    """在段落开头插入 TOC 域开始标记；静态条目作为域的缓存结果。"""
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-2" \\h \\z \\u '
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    for el in (begin, instr, sep):
        run._r.append(el)
    paragraph._p.insert(0, run._r)


def add_toc_field_end(paragraph):
    run = paragraph.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(end)


def set_page_numbering(section, fmt: str, start: int = 1):
    sect_pr = section._sectPr
    pg = sect_pr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sect_pr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))


def clear_page_numbering(section):
    sect_pr = section._sectPr
    pg = sect_pr.find(qn("w:pgNumType"))
    if pg is not None:
        sect_pr.remove(pg)


# ---------------------------------------------------------------------------
# 目录条目
# ---------------------------------------------------------------------------
TOC_ENTRIES = [
    ("摘要", 0),
    ("1 评估范围与结论", 0),
    ("1.1 评估背景", 1),
    ("1.3 评估结论", 1),
    ("2 检测对象与工艺要求", 0),
    ("2.2 现场布局与螺丝特征", 1),
    ("2.3 缺陷模式", 1),
    ("3 现有四角螺丝工步基线", 0),
    ("3.2 判别原理", 1),
    ("3.4 可复用能力", 1),
    ("4 铜排锁付场景分析", 0),
    ("4.2 斜视几何与遮挡", 1),
    ("4.3 分辨率与像素预算", 1),
    ("4.4 多高度平面与配准", 1),
    ("5 可检测性评估", 0),
    ("5.3 浮锁与未贴合", 1),
    ("5.6 扭矩与螺纹啮合", 1),
    ("5.8 可检测性矩阵", 1),
    ("6 方案设计", 0),
    ("6.3 单槽特征设计", 1),
    ("6.4 状态机与判定规则", 1),
    ("6.7 方案对比与选型", 1),
    ("7 工步集成与配置", 0),
    ("7.1 新增检测器", 1),
    ("7.3 配方工步示例", 1),
    ("7.5 性能预算", 1),
    ("8 验收指标与试验方案", 0),
    ("8.2 验收目标", 1),
    ("8.3 样本设计", 1),
    ("8.6 Go/No-Go准则", 1),
    ("9 风险与对策", 0),
    ("9.1 技术风险", 1),
    ("10 实施计划与资源", 0),
    ("10.1 阶段计划", 1),
    ("10.4 现场确认清单", 1),
    ("11 结论与建议", 0),
    ("11.1 结论", 1),
    ("11.2 建议", 1),
    ("附录A 参数表", 0),
    ("附录B 判定伪代码", 0),
    ("附录C 术语表", 0),
]


class Builder:
    def __init__(self, out_path: Path, toc_pages: dict[str, int] | None = None):
        self.out = out_path
        self.toc_pages = toc_pages or {}
        self.doc = Document()
        self.tbl_no = 0
        self.fig_no = 0
        self._setup_styles()

    # ---------------------------------------------------------------- 样式
    def _setup_styles(self):
        styles = self.doc.styles
        normal = styles["Normal"]
        normal.font.name = CN_BODY
        normal.font.size = Pt(11.5)
        normal.font.color.rgb = INK
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), CN_BODY)
        normal.paragraph_format.line_spacing = 1.28
        normal.paragraph_format.space_before = Pt(0)
        normal.paragraph_format.space_after = Pt(0)

        specs = {
            "Heading 1": (16, 12, 8),
            "Heading 2": (14, 10, 4),
            "Heading 3": (12, 8, 3),
        }
        for name, (size, before, after) in specs.items():
            st = styles[name]
            st.font.name = CN_HEAD
            st.font.size = Pt(size)
            st.font.bold = True
            st.font.color.rgb = INK
            st.element.rPr.rFonts.set(qn("w:eastAsia"), CN_HEAD)
            st.paragraph_format.space_before = Pt(before)
            st.paragraph_format.space_after = Pt(after)
            st.paragraph_format.keep_with_next = True
            st.paragraph_format.line_spacing = 1.2

    # ---------------------------------------------------------------- 文本
    def h1(self, text: str, page_break: bool = False):
        p = self.doc.add_heading(text, level=1)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if page_break:
            p.paragraph_format.page_break_before = True
        return p

    def h2(self, text: str):
        return self.doc.add_heading(text, level=2)

    def h3(self, text: str):
        return self.doc.add_heading(text, level=3)

    def p(self, text: str, lead: str | None = None, indent: bool = True,
          size: float = 11.5, color: RGBColor = INK, space_after: float = 4,
          keep_next: bool = False):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.line_spacing = 1.28
        pf.space_before = Pt(0)
        pf.space_after = Pt(space_after)
        pf.keep_with_next = keep_next
        if indent:
            pf.first_line_indent = Pt(size * 2)
        if lead:
            r = p.add_run(lead)
            set_run_font(r, CN_BODY, size, True, color)
        r = p.add_run(text)
        set_run_font(r, CN_BODY, size, False, color)
        return p

    def item(self, text: str, lead: str | None = None):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.line_spacing = 1.28
        pf.left_indent = Cm(0.74)
        pf.first_line_indent = Cm(-0.0)
        pf.space_before = Pt(0)
        pf.space_after = Pt(2)
        if lead:
            r = p.add_run(lead)
            set_run_font(r, CN_BODY, 11.5, True, INK)
        r = p.add_run(text)
        set_run_font(r, CN_BODY, 11.5, False, INK)
        return p

    def note(self, text: str):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = p.paragraph_format
        pf.line_spacing = 1.15
        pf.space_before = Pt(2)
        pf.space_after = Pt(8)
        r = p.add_run(text)
        set_run_font(r, CN_BODY, 9, False, MUTED)

    # ---------------------------------------------------------------- 图
    def fig(self, path: Path, caption: str, width: float, source: str | None = None):
        self.fig_no += 1
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        r = p.add_run()
        r.add_picture(str(path), width=Cm(width))
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_before = Pt(0)
        cap.paragraph_format.space_after = Pt(2)
        cr = cap.add_run(f"图 {self.fig_no}  {caption}")
        set_run_font(cr, CN_BODY, 10.5, False, INK)
        if source:
            src = self.doc.add_paragraph()
            src.alignment = WD_ALIGN_PARAGRAPH.CENTER
            src.paragraph_format.space_before = Pt(0)
            src.paragraph_format.space_after = Pt(8)
            sr = src.add_run(source)
            set_run_font(sr, CN_BODY, 9, False, MUTED)

    # ---------------------------------------------------------------- 表
    def table(self, caption: str, headers: list[str], rows: list[list[str]],
              widths: list[float], note: str | None = None, font: float = 8.8,
              header_font: float = 8.8, align_center: bool = False,
              keep_together: bool = True):
        self.tbl_no += 1
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_before = Pt(6)
        cap.paragraph_format.space_after = Pt(2)
        cap.paragraph_format.keep_with_next = True
        cr = cap.add_run(f"表 {self.tbl_no}  {caption}")
        set_run_font(cr, CN_BODY, 10.5, False, INK)

        table = self.doc.add_table(rows=1, cols=len(headers))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        set_table_borders(table)
        tbl_pr = table._tbl.tblPr
        layout = OxmlElement("w:tblLayout")
        layout.set(qn("w:type"), "fixed")
        tbl_pr.append(layout)

        hdr = table.rows[0]
        set_repeat_header(hdr)
        set_cant_split(hdr)
        for i, text in enumerate(headers):
            cell = hdr.cells[i]
            cell.width = Cm(widths[i])
            shade_cell(cell, HEADER_FILL)
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            self._cell_text(cell, text, bold=True, size=header_font,
                            align=WD_ALIGN_PARAGRAPH.CENTER)

        for row_data in rows:
            row = table.add_row()
            set_cant_split(row)
            for i, text in enumerate(row_data):
                cell = row.cells[i]
                cell.width = Cm(widths[i])
                set_cell_margins(cell)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                al = WD_ALIGN_PARAGRAPH.CENTER if (align_center and i > 0) else WD_ALIGN_PARAGRAPH.LEFT
                self._cell_text(cell, text, bold=False, size=font, align=al)

        for i, w in enumerate(widths):
            table.columns[i].width = Cm(w)

        # 小表尽量不跨页，避免页首出现单行表尾
        if keep_together and len(rows) <= 8:
            for row in table.rows[:-1]:
                for cell in row.cells:
                    for pp in cell.paragraphs:
                        pp.paragraph_format.keep_with_next = True

        if note:
            self.note(note)
        else:
            sp = self.doc.add_paragraph()
            sp.paragraph_format.space_before = Pt(0)
            sp.paragraph_format.space_after = Pt(0)
            sp.paragraph_format.line_spacing = Pt(6)

    def _cell_text(self, cell, text: str, bold: bool, size: float, align):
        cell.text = ""
        lines = str(text).split("\n")
        for j, line in enumerate(lines):
            p = cell.paragraphs[0] if j == 0 else cell.add_paragraph()
            p.alignment = align
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(line)
            set_run_font(r, CN_HEAD if bold else CN_BODY, size, bold, INK)

    # ---------------------------------------------------------------- 封面
    def cover(self):
        sec = self.doc.sections[0]
        sec.page_width = Cm(21)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(0)
        sec.bottom_margin = Cm(0)
        sec.left_margin = Cm(0)
        sec.right_margin = Cm(0)
        clear_page_numbering(sec)

        table = self.doc.add_table(rows=1, cols=1)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        no_table_borders(table)
        tbl_pr = table._tbl.tblPr
        tbl_w = OxmlElement("w:tblW")
        tbl_w.set(qn("w:type"), "dxa")
        tbl_w.set(qn("w:w"), "11906")
        tbl_pr.append(tbl_w)
        for grid_col in table._tbl.tblGrid.gridCol_lst:
            grid_col.set(qn("w:w"), "11906")
        row = table.rows[0]
        row.height = Cm(29.42)
        row.height_rule = WD_ROW_HEIGHT_RULE.EXACTLY
        cell = row.cells[0]
        cell.width = Cm(21)
        shade_cell(cell, "101820")
        set_cell_margins(cell, 0, 0, 0, 0)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP

        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(118)
        p.paragraph_format.line_spacing = Pt(1)

        p = cell.add_paragraph()
        p.paragraph_format.left_indent = Cm(2.45)
        p.paragraph_format.space_after = Pt(14)
        para_border(p, "bottom", "C8A06A", 6, 8)
        r = p.add_run("COPPER BUSBAR FASTENING  ·  VISION ASSESSMENT")
        set_run_font(r, "Arial", 9, False, ACCENT)
        r._element.get_or_add_rPr()
        spacing = OxmlElement("w:spacing")
        spacing.set(qn("w:val"), "24")
        r._element.rPr.append(spacing)

        lines = ["视觉检测铜排锁付", "评估文档"]
        for i, line in enumerate(lines):
            p = cell.add_paragraph()
            p.paragraph_format.left_indent = Cm(2.45)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2 if i == 0 else 10)
            p.paragraph_format.line_spacing = Pt(40)
            r = p.add_run(line)
            set_run_font(r, CN_HEAD, 28, True, WHITE)

        p = cell.add_paragraph()
        p.paragraph_format.left_indent = Cm(2.45)
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(46)
        r = p.add_run("基于大电池面板四角螺丝工步的复用与扩展")
        set_run_font(r, "微软雅黑", 12.5, False, PALE)

        meta = [
            "文档版本：V1.0",
            "评估日期：2026-11-03",
            "文档状态：评估稿",
            "适用工位：【待填：线体 / 工位名称】",
        ]
        for text in meta:
            p = cell.add_paragraph()
            p.paragraph_format.left_indent = Cm(2.65)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(5)
            para_border(p, "left", "C8A06A", 12, 10)
            r = p.add_run(text)
            set_run_font(r, "微软雅黑", 10.5, False, PALE)

        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(168)
        p.paragraph_format.line_spacing = Pt(1)

        p = cell.add_paragraph()
        p.paragraph_format.left_indent = Cm(2.45)
        p.paragraph_format.right_indent = Cm(1.4)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16.3), WD_TAB_ALIGNMENT.RIGHT)
        p.paragraph_format.space_before = Pt(6)
        para_border(p, "top", "C8A06A", 4, 8)
        r = p.add_run("SCOPE 视觉检测系统\t内部技术文件")
        set_run_font(r, "微软雅黑", 8.5, False, RGBColor(0x7C, 0x8B, 0x96))

        # 封面后分节；压缩分节段落高度，避免空白页
        self.doc.add_section(WD_SECTION.NEW_PAGE)
        prev = self.doc.paragraphs[-1]
        prev.paragraph_format.space_before = Pt(0)
        prev.paragraph_format.space_after = Pt(0)
        prev.paragraph_format.line_spacing = Pt(1)
        for r in prev.runs:
            r.font.size = Pt(1)

    # ---------------------------------------------------------------- 前置页
    def front_matter(self):
        sec = self.doc.sections[-1]
        sec.top_margin = Cm(2.54)
        sec.bottom_margin = Cm(2.54)
        sec.left_margin = Cm(3.0)
        sec.right_margin = Cm(2.5)
        set_page_numbering(sec, "lowerRoman", 1)
        self._header_footer(sec, "roman")

        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(14)
        r = p.add_run("文档控制")
        set_run_font(r, CN_HEAD, 18, True, INK)

        rows = [
            ["文档名称", "视觉检测铜排锁付评估文档"],
            ["文档编号", "【SCOPE-EVAL-CU-001】"],
            ["版本 / 状态", "V1.0 / 评估稿"],
            ["编制 / 审核 / 批准", "【编制人】 / 【审核人】 / 【批准人】"],
            ["日期", "2026-11-03"],
            ["适用范围", "铜排 / 端子块螺丝锁付工位的视觉可行性评估"],
        ]
        t = self.doc.add_table(rows=0, cols=2)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        set_table_borders(t)
        for k, v in rows:
            row = t.add_row()
            set_cant_split(row)
            row.cells[0].width = Cm(4.2)
            row.cells[1].width = Cm(11.2)
            shade_cell(row.cells[0], "F5F7F9")
            for idx, text in enumerate((k, v)):
                cell = row.cells[idx]
                set_cell_margins(cell, 70, 70, 100, 100)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                self._cell_text(cell, text, bold=(idx == 0), size=10.5,
                                align=WD_ALIGN_PARAGRAPH.LEFT)
        for i, w in enumerate((4.2, 11.2)):
            t.columns[i].width = Cm(w)

        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(20)
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run("修订记录")
        set_run_font(r, CN_HEAD, 14, True, INK)

        rev_headers = ["版本", "日期", "修订内容", "编制"]
        rev_rows = [
            ["V0.1", "2026-11-03", "基于现有照片与四角工步整理问题、边界与初步结论", "【】"],
            ["V1.0", "2026-11-03", "补充可检测性分析、方案设计、验收指标、试验与实施计划", "【】"],
        ]
        self.table("修订记录", rev_headers, rev_rows, [2.1, 2.8, 8.5, 1.9],
                   font=9.5, header_font=9.5)

        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.page_break_before = True
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run("目录")
        set_run_font(r, CN_HEAD, 18, True, INK)

        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(10)
        r = p.add_run("页码为正文页码；目录为静态缓存，右键“更新域”可刷新。")
        set_run_font(r, CN_BODY, 9, False, MUTED)

        for idx, (title, level) in enumerate(TOC_ENTRIES):
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.line_spacing = 0.95
            pf.space_before = Pt(0)
            pf.space_after = Pt(1.2)
            pf.left_indent = Cm(0.0 if level == 0 else 0.72)
            pf.tab_stops.add_tab_stop(Cm(15.2), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
            if idx == 0:
                add_toc_field_begin(p)
            r = p.add_run(title)
            set_run_font(r, CN_HEAD if level == 0 else CN_BODY, 10 if level == 0 else 9.5,
                         level == 0, INK)
            page_no = self.toc_pages.get(title)
            r = p.add_run("\t" + (str(page_no) if page_no else "—"))
            set_run_font(r, CN_BODY, 10 if level == 0 else 9.5, level == 0, INK)

        end_p = self.doc.add_paragraph()
        end_p.paragraph_format.space_before = Pt(0)
        end_p.paragraph_format.space_after = Pt(0)
        end_p.paragraph_format.line_spacing = Pt(1)
        add_toc_field_end(end_p)

    # ---------------------------------------------------------------- 页眉页脚
    def _header_footer(self, sec, page_fmt: str):
        sec.header.is_linked_to_previous = False
        sec.footer.is_linked_to_previous = False
        hp = sec.header.paragraphs[0]
        hp.text = ""
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hp.paragraph_format.space_after = Pt(2)
        para_border(hp, "bottom", "D7DEE5", 4, 4)
        r = hp.add_run("视觉检测铜排锁付评估文档    V1.0")
        set_run_font(r, CN_BODY, 9, False, MUTED)

        fp = sec.footer.paragraphs[0]
        fp.text = ""
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_page_field(fp, page_fmt)
        for r in fp.runs:
            r.font.size = Pt(9)
            r.font.color.rgb = MUTED
            r.font.name = CN_BODY

    # ---------------------------------------------------------------- 正文
    def body(self):
        sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
        sec.top_margin = Cm(2.54)
        sec.bottom_margin = Cm(2.54)
        sec.left_margin = Cm(3.0)
        sec.right_margin = Cm(2.5)
        set_page_numbering(sec, "decimal", 1)
        self._header_footer(sec, "arabic")

        self._summary()
        self._sec1()
        self._sec2()
        self._sec3()
        self._sec4()
        self._sec5()
        self._sec6()
        self._sec7()
        self._sec8()
        self._sec9()
        self._sec10()
        self._sec11()
        self._appendix()

    # ---------------------------------------------------------------- 摘要
    def _summary(self):
        self.h1("摘要", page_break=True)
        self.p("本评估针对铜排锁付工位，目标是判断铜排 / 端子块上的螺丝是否完成锁付，包括螺丝是否存在、数量是否齐全、头部与端子是否贴合、是否存在明显浮起或歪斜。评估以现有大电池面板四角螺丝工步为基线，结合委托方提供的两份现场照片和现有程序实现，从成像、几何、算法、节拍和可维护性五个方面给出结论。")
        self.p("现有四角工步采用绝对判据：在参考帧四边形内取小块，用低饱和像素亮度分位估计垫片灰度，提取亮金属核，结合头部下方投影判断“有螺丝 / 已拆 / 遮挡”，并用连续帧确认和窗口投票锁定。该思路不依赖拆前基线，进场即已拆的角也能直接判出，内部验证记录为 4/4 通过、首判约 14.4 s。可复用的是“绝对状态 + 单槽证据 + 时序锁定”的框架，而不是具体阈值。")
        self.p("铜排场景与四角有三点本质差异。第一，端子块为银白色，螺丝头也是银白色，基于“亮金属核”的亮度判据会失效，需要改用中心暗核（内六角）、头部圆环梯度、贴合间隙带等几何与阴影特征。第二，现场为斜视角，照片中螺丝头仅约 10–14 px，且端子下缘被电池表面遮挡，间隙侧不可见；按几何估算，0.5 mm 浮起在 5 px/mm、30° 视角下只有约 2.2 px 投影，已接近可分辨下限。第三，铜排与端子存在多个高度平面，全局单应会产生像素级配准漂移，需要按平面分组或每槽局部搜索。")
        self.p("据此给出分级结论。P0“螺丝有无与数量”：可行，复用现有绝对判据与锁定机制，在头部短边不小于 18 px 时即可稳定判别。P1“浮锁 / 歪锁 / 漏垫片”：有条件可行，前提是单颗头部不小于 40 px（约 5 px/mm）、相机光轴与锁付面法线夹角不大于 30°、间隙侧可见、采用漫射光与偏振片，并以每槽黄金样件标定间隙带阈值；0.5 mm 浮起处于可测边界，需试验确认。P2“扭矩到位”：2D 视觉不可判，必须接入电批扭矩 / 转角信号，或在工艺上增加扭矩见证标记后由视觉检查标记连续性。")
        self.p("建议按“先光学整改、再离线验证、后工步集成”的顺序推进：先确认相机安装角、像素当量和逐槽可见性；再用缺陷注入样本标定 F1–F5 特征；最后开发 busbar_screw 工步并接入配方。若光学条件无法满足，视觉只能承诺 P0，不能对外宣称“锁付到位”。")

    # ---------------------------------------------------------------- 1
    def _sec1(self):
        self.h1("1 评估范围与结论", page_break=True)
        self.h2("1.1 评估背景")
        self.p("现有程序已实现大电池面板的四角螺丝垫片拆装工步（corner_shim），在参考视频上可以稳定判出四个角的螺丝留存 / 已拆状态。铜排锁付是新增工位：螺丝数量更多、排布更密、视角更斜，且工艺要求从“有没有螺丝”提升为“是否锁付到位”。本评估回答三个问题：能否复用四角工步；能判到什么程度；需要哪些前置条件。")
        self.p("评估不替代工艺定义。铜排锁付的扭矩、螺纹啮合质量、电批选型属于设备与工艺范畴，本文只在“视觉可提供什么证据、不能提供什么证据”的边界内给出结论。")

        self.h2("1.2 评估对象与边界")
        self.p("评估对象为铜排 / 端子块上的螺丝锁付，典型规格为 M4–M6 内六角或十字槽螺钉，带平垫或弹垫；成像方式为固定安装的可见光 2D 相机，不使用结构光、激光轮廓仪或深度学习模型。评估假设如下表。")
        self.table("评估假设", ["项目", "假设值 / 说明"], [
            ["螺丝规格", "M4–M6，头部直径约 8–10 mm；以内六角为主，现场可能混有十字槽"],
            ["单工位数量", "约 10–40 颗，按铜排 / 端子排分组；以现场 BOM 为准"],
            ["安装方式", "固定相机、固定光源；相机光轴与锁付面法线夹角待现场实测"],
            ["成像分辨率", "参考现有工位 1920×1080；铜排工位可能沿用或升级"],
            ["背景材质", "端子块为银白色铝 / 镀锡铜；螺丝为镀锌或不锈钢，亮度接近"],
            ["缺陷定义", "漏锁、浮锁（间隙不小于 0.5 mm）、歪锁（不小于 5°）、漏垫片"],
            ["扭矩保证", "由电批扭矩 / 转角控制，或增加扭矩见证标记；视觉不直接测扭矩"],
            ["节拍", "单工位不大于 60 s；视觉判定需在最后一道锁付后 1 s 内给出"],
        ], [3.4, 11.9], font=9.2)
        self.p("上述假设中，螺丝规格、数量、节拍、相机安装角和缺陷允收值必须由现场确认；未确认前，本文的像素预算和阈值只能作为方案设计输入，不能作为验收依据。")

        self.h2("1.3 评估结论")
        self.h3("1.3.1 分级结论")
        self.p("铜排锁付不是一个单一的“有 / 无”问题，而是由多个可检测性不同的子项组成。按证据强度分为 P0–P3 四级，结论如下表。", keep_next=True)
        self.table("铜排锁付分级结论", ["层级", "检测内容", "结论", "关键前提"], [
            ["P0", "螺丝有无、数量齐全", "可行", "头部短边不小于 18 px；槽位可见；复用绝对判据"],
            ["P1", "浮锁 / 未贴合、歪锁、漏垫片", "有条件可行", "头部不小于 40 px；视角不大于 30°；间隙侧可见；漫射光 / 偏振"],
            ["P2", "扭矩到位、螺纹啮合质量", "视觉不可判", "电批扭矩 / 转角信号，或扭矩见证标记"],
            ["P3", "被结构遮挡的槽位", "不可判", "改视角、双相机或镜像；逐槽可见性矩阵"],
        ], [1.6, 5.2, 3.0, 5.5], font=9.2, align_center=False)
        self.p("P0 是底线能力：只要螺丝头在图像中足够大且不被遮挡，现有绝对判据经过颜色与背景适配后即可工作。P1 是本次评估的重点，也是“锁付到位”与“仅有无”的分水岭；它依赖光学条件，不能只靠算法弥补。P2 不属于 2D 视觉问题，必须由设备信号或工艺标记承担。P3 是现场布置问题，不能通过调阈值解决。")

        self.h3("1.3.2 关键前提")
        for text in [
            "像素当量：单颗螺丝头部在图像中不少于 40 px（约 5 px/mm），否则 0.5 mm 浮起的投影间隙不足 2 px，无法稳定区分。",
            "视角：相机光轴与锁付面法线夹角不大于 30°；超过 45° 时，头部椭圆化和结构遮挡会同时恶化。",
            "可见性：每颗螺丝的“间隙侧”必须至少在一个视角中可见；被端子、铜排或电池表面遮住的槽位不能计入 P1。",
            "光照：漫射光为主，避免同轴强反光把间隙填亮；银白端子建议加偏振片，锁定曝光。",
            "标定：每槽用黄金样件建立垫片灰度、头部尺寸、椭圆度和间隙带阈值，不能全工位共用一套阈值。",
            "时序：允许遮挡帧不计票，但只对正向证据锁定；不允许因遮挡消失而自动判通过。",
        ]:
            self.item(text, lead="• ")

        self.h3("1.3.3 不建议的做法")
        for text in [
            "直接把四角工步的“亮区占比”阈值套到银白端子：螺丝头与端子亮度接近，亮区占比无法区分“有螺丝”和“平坦端子”。",
            "用整轮基线差分判断有无：铜排工位可能进场即已锁付，基线里没有“无螺丝”状态；搬运动作也会污染基线。",
            "用全局阈值或整幅自适应阈值：端子反光、油污、光照不均会让阈值漂移；应按槽位建立局部模型。",
            "用单帧结论或“看到一次就算过”：手、电批、线束扫过会产生瞬时高亮或遮挡，必须多帧投票并锁定。",
            "用降低分辨率或抽帧换速度：会直接损失 0.5 mm 间隙的像素证据；应通过只算激活工步、已锁槽位跳过、两阶段测量控制开销。",
            "在没有扭矩信号时对外宣称“拧紧到位”：视觉只能证明“贴合、无浮起、无歪斜”，不能证明扭矩值。",
        ]:
            self.item(text, lead="• ")

    # ---------------------------------------------------------------- 2
    def _sec2(self):
        self.h1("2 检测对象与工艺要求")
        self.h2("2.1 锁付到位的定义")
        self.p("工艺上的“锁付到位”至少包含五个要素：螺丝规格正确、数量齐全、垫片到位、头部与端子 / 铜排贴合、扭矩在设定范围内。前四项是几何与外观状态，第五项是力与转角的过程量。2D 视觉可以覆盖前四项中可见的部分；扭矩必须由电批控制器或扭矩标记承担。")
        self.p("因此，本文把“锁付到位”拆成两个可验收的子状态：其一是“装配到位”，即螺丝存在、垫片存在、头部贴合、无明显浮起或歪斜；其二是“扭矩合格”，由设备信号或见证标记确认。视觉工步的输出应明确标注它证明了哪一层，避免把“贴合”误读为“扭矩合格”。")

        self.h2("2.2 现场布局与螺丝特征")
        self.p("委托方提供的两张现场照片如下图所示。图 1 为铜排与端子排的整体视角，图 2 为端子块锁付细节。两张照片均为斜视角，能够看到螺丝头、垫片和端子块，但端子下缘被电池表面遮住。")
        self.fig(MEDIA / "image1.jpeg", "铜排与端子排布（视角一）", 11.8,
                 "来源：委托方提供的现场照片。")
        self.p("从图 1 可以观察到：铜排为橙色绝缘排，端子块为银白色，螺丝为银白色内六角或十字槽，带平垫；同一端子块常见 2 颗螺丝，多排 / 多列布置。图 2 的视角更近，能看到螺丝头与端子的亮度非常接近，主要靠内六角暗孔、头部圆环边缘和下方阴影区分。")
        self.fig(MEDIA / "image2.jpeg", "端子块锁付细节（视角二）", 11.8,
                 "来源：委托方提供的现场照片。")
        self.p("对图 2 右侧端子块做 5 倍放大后可见：原图分辨率 711×533，螺丝头直径仅约 10–14 px；端子块下缘与电池表面之间形成一条遮挡边，螺丝头下部的间隙侧不可见。这一现象直接决定了：当前照片的成像条件只能支持 P0，不能支持 P1。")
        self.fig(FIG / "fig_photo_annot.png", "现场局部放大与可见性标注", 13.8,
                 "说明：绿框为单槽评价窗口示意；黄线为遮挡边；照片为 5 倍放大。")

        self.h2("2.3 缺陷模式")
        self.p("为使验收可执行，需要把“锁没锁好”拆成可观察的缺陷模式。下表给出本项目建议的缺陷分类、定义与视觉可判性。")
        self.table("缺陷模式与视觉可判性", ["代号", "缺陷", "定义", "视觉可判性"], [
            ["D1", "漏锁", "孔位无螺丝，或螺丝未装入", "高：头部特征缺失即可判"],
            ["D2", "浮锁 / 未贴合", "头部与垫片 / 端子之间存在可见间隙，建议以不小于 0.5 mm 为缺陷", "中：需间隙侧可见且像素足够"],
            ["D3", "歪锁 / 斜牙", "螺丝轴线相对端面倾斜，建议以不小于 5° 为缺陷", "中：依赖头部椭圆与间隙不对称"],
            ["D4", "漏垫片", "螺丝下缺少平垫或弹垫", "中：垫片可见时可判；压紧后难度上升"],
            ["D5", "扭矩不足", "已贴合，但扭矩低于工艺下限", "低：2D 无信息，需电批信号"],
            ["D6", "滑牙 / 乱牙", "螺纹啮合异常，可能已贴合", "低：2D 无信息，需扭矩 / 转角曲线"],
            ["D7", "遮挡", "关键区域被手、工具、线束或结构挡住", "不可判：应输出“未定”，不得判通过"],
        ], [1.2, 3.2, 7.2, 3.7], font=9.0)
        self.p("需要强调：D5 与 D6 可能在头部完全贴合的情况下发生，任何基于“看起来平不平”的视觉判据都无法区分。把 D5 / D6 纳入视觉验收目标，是范围定义错误，不是算法难度问题。")

        self.h2("2.4 判定标准建议")
        self.p("建议工艺与质量部门把允收标准写成可测量的子项，并与视觉能力对齐。下表是建议值，实际值需按产品公差和工艺文件确认。")
        self.table("锁付允收标准建议", ["子项", "建议允收值", "视觉承担", "说明"], [
            ["数量", "100% 到位，无漏锁", "是", "按槽位清单逐颗计数"],
            ["贴合间隙", "不大于 0.5 mm（或按工艺）", "是（有条件）", "0.5 mm 为可测边界；更严需提高像素当量"],
            ["倾斜", "不大于 5°（或按工艺）", "是（有条件）", "5° 需头部不小于 40 px；10° 更稳健"],
            ["垫片", "100% 在位", "是（若可见）", "压紧后垫片边缘可能被头部遮住"],
            ["扭矩", "按工艺扭矩窗口", "否", "由电批扭矩 / 转角信号或见证标记保证"],
        ], [2.4, 4.4, 2.6, 5.9], font=9.2)
        self.p("若工艺文件目前只写“锁付到位”而没有量化间隙和倾斜，建议在立项前补充这两项；否则视觉验收没有可对照的真值，试点阶段会出现“看起来都差不多”的争议。")

    # ---------------------------------------------------------------- 3
    def _sec3(self):
        self.h1("3 现有四角螺丝工步基线")
        self.h2("3.1 工步与代码位置")
        self.p("现有四角工步是本次方案最直接的参考。它已经在产线参考视频上跑通，具备绝对判据、遮挡保护和时序锁定等关键机制。相关代码与配置位置如下表。")
        self.table("四角工步的代码与配置位置", ["对象", "位置", "作用"], [
            ["检测器", "scope/detectors.py · CornerShimDetector", "四角螺丝 / 垫片的绝对状态判别"],
            ["积木实现", "scope/detector_blocks.py · ScrewStateBlock", "可配置的螺丝三态积木（有 / 已拆 / 遮挡）"],
            ["参数规格", "scope/config/schema.py · DETECTOR_SPECS", "参数默认值、范围、界面标签"],
            ["ROI", "config/roi.json · roi_corners", "四个角的参考帧四边形"],
            ["配方", "config/recipes/RP01.json · s1", "工步顺序、完成判据、超时与容差"],
            ["管线", "scope/pipeline.py", "按配方实例化检测器、注入参数、逐帧调用"],
        ], [2.8, 7.2, 5.5], font=9.2)

        self.h2("3.2 判别原理")
        self.p("四角工步的核心不是“和第一帧比亮度”，而是“看当前帧是否具备螺丝的绝对外观”。具体分为四步。")
        for text in [
            "取块：以参考帧四边形为准，按 1.25 倍外扩取小块，缩放到 80×80；外扩是为了让垫片占满小块，同时保留头部下方的投影带。",
            "估计垫片灰度：取小块内低饱和像素的 35 分位亮度，作为垫片 / 背景的灰度基准；阈值取“垫片灰度 + 30”与绝对下限 150 的较大值。",
            "提取亮核：对亮金属像素做 3×3 腐蚀，去掉 1–2 px 的细线（刮痕、毛刺），再取离块中心最近、且不贴边界的连通域，量面积、短边、长边、填充率、对比度和下方投影。",
            "三态判别：亮核够大够紧凑，或亮核下方有明确深色投影，判“有螺丝”；只剩细小刮痕且无投影，判“已拆”；垫片灰度异常或局部帧差过大，判“遮挡”，本帧不下结论。",
        ]:
            self.item(text, lead="• ")
        self.p("时序上，检测器先记录“见过哪种状态”。见过“有螺丝”后再连续 confirm 帧判为“已拆”，才确认拆除；如果进场时就已经是“已拆”（从未见过螺丝），则要求最近 settle_frames 帧中至少 80% 都是目标状态且没有相反状态，避免画面剧烈变化时早期误锁。确认后本周期内锁定，直到 reset。")

        self.h2("3.3 关键参数与验证结果")
        self.p("下表列出四角工步的关键参数。它们不是铜排工步的推荐值，而是说明现有框架的可调维度。")
        self.table("四角工步关键参数（默认值）", ["参数", "默认值", "作用"], [
            ["bright_delta", "30", "亮核阈值 = 垫片灰度 + 30；防止暗场景整体误判"],
            ["screw_side_frac", "0.20", "亮核短边 / 小块边长；大于该值视为螺丝头"],
            ["screw_shadow_frac", "0.22", "亮核正下方明显暗于垫片的像素占比；立体件才有投影"],
            ["screw_area_frac", "0.020", "亮核面积 / 小块面积；过滤小刮痕"],
            ["patch_size", "80", "单角采样边长（px）"],
            ["search_expand", "1.25", "角块外扩倍数；过大易把金属支架算进来"],
            ["settle_frames", "36", "进场即目标状态时的确认窗口"],
            ["confirm", "12", "见过相反状态后的连续确认帧数"],
            ["motion_max", "0.18", "角块局部帧差占比超过该值视为手 / 工具经过"],
        ], [3.4, 2.2, 9.7], font=9.2)
        self.p("内部验证记录显示：四角工步在产线参考视频上 4/4 通过，首判约 14.4 s；早期版本依赖“拆前基线”，同一段视频 59 s 仅 2/4。这个对比说明，绝对判据对“进场即已拆 / 已装”的场景是必要的。铜排工步同样可能进场即部分锁付，因此必须沿用绝对判据，而不是相对基线。")

        self.h2("3.4 可复用能力")
        self.p("把四角工步拆开看，可复用的是框架和能力，不是具体阈值。下表列出可直接迁移的部分。")
        self.table("四角工步可复用能力", ["能力", "对铜排工步的价值"], [
            ["绝对状态判据", "不依赖“锁前 / 锁后”基线；进场即已锁的槽位也能直接判"],
            ["单槽 patch + 几何特征", "天然适合按颗建模；每颗螺丝独立参数、独立证据"],
            ["遮挡保护 + 运动门控", "斜视场景中手、电批、线束频繁扫过，必须避免遮挡帧污染结论"],
            ["连续帧确认 + 窗口投票 + 锁定", "防止单帧反光或瞬时遮挡造成误判；只对正向证据锁定"],
            ["配方 / ROI / 工步框架", "新增检测器与 ROI 组即可接入现有顺序、容差、HUD 和证据链"],
        ], [5.2, 10.1], font=9.2)

        self.h2("3.5 不能直接复用的原因")
        self.p("铜排场景不能把四角参数照搬，原因不是“参数没调好”，而是成像与目标变了。")
        for text in [
            "银白背景：四角判据依赖“亮金属核 vs 灰色垫片”的亮度差；铜排的端子块本身是银白色，螺丝头与背景亮度接近，亮区占比无法区分“有螺丝”和“平坦端子”。",
            "多高度平面：四角工步假设一个工件平面；铜排、端子块、电池表面存在 3–8 mm 的高度差，全局单应会把远处槽位投偏，斜视下尤其明显。",
            "斜视与遮挡：四角是近正视；铜排照片中螺丝头仅 10–14 px，且下缘间隙被电池表面遮住。四角工步没有“间隙侧可见性”这一概念，无法表达“看不到就不能判”。",
            "目标从“拆”变“装”：四角工步的典型期望是 removed；铜排是 installed，而且不仅要“装上了”，还要“贴合了”。现有三态里的“有螺丝”只能回答第一层。",
            "数量与节拍：四角只有 4 颗，铜排可能 10–40 颗；逐颗做 80×80 的完整分类，单帧开销会线性上升，需要两阶段或跳过已锁槽位。",
        ]:
            self.item(text, lead="• ")

    # ---------------------------------------------------------------- 4
    def _sec4(self):
        self.h1("4 铜排锁付场景分析")
        self.h2("4.1 与四角工况的差异")
        self.p("把铜排与四角放在同一张表里对比，可以更清楚地看出哪些是“调参能解决”，哪些是“必须改光学或改方案”。")
        self.table("铜排与四角工况差异", ["维度", "四角螺丝工步", "铜排锁付"], [
            ["背景", "灰色垫片 / 深色支架，亮核对比明显", "银白端子 / 镀锡铜排，螺丝头与背景亮度接近"],
            ["目标状态", "拆：有螺丝 → 已拆", "装：无螺丝 → 已锁，且需贴合"],
            ["数量", "4 颗", "约 10–40 颗，按端子排分组"],
            ["视角", "近正视，遮挡少", "斜视，端子下缘常被电池表面遮挡"],
            ["高度平面", "单一平面", "铜排 / 端子 / 电池表面多平面，存在 3–8 mm 高差"],
            ["缺陷", "有无、遮挡", "漏锁、浮锁、歪锁、漏垫片、扭矩不足"],
            ["节拍", "整轮工序的一部分", "工位节拍内完成，需快速给出逐颗结果"],
            ["标定", "四角共用一套阈值", "每槽独立阈值；不同规格需分组"],
        ], [2.4, 5.6, 7.3], font=9.2)
        self.p("表中前三项决定了算法必须改，后三项决定了工程实现必须改。特别是“背景”和“高度平面”，不是通过调低阈值能解决的；调低阈值只会把平坦端子误判成螺丝。")

        self.h2("4.2 斜视几何与遮挡")
        self.p("设相机光轴与锁付面法线夹角为 θ，螺丝头相对端面的浮起高度为 g，结构高度为 h。则：浮起间隙在图像中的投影约为 g·cosθ；结构相对槽位的投影位移约为 h·tanθ。前者决定“能不能看见间隙”，后者决定“会不会被挡住”。")
        self.p("以 g=0.5 mm、θ=30° 为例，投影间隙为 0.43 mm；在 5 px/mm 下约 2.2 px，在 3 px/mm 下约 1.3 px。以 h=5 mm、θ=30° 为例，投影位移为 2.9 mm；在 5 px/mm 下约 14.5 px，足以让端子下缘挡住螺丝头的间隙侧。角度越大，两个效应同时恶化。")
        self.fig(FIG / "fig_geometry.png", "斜视下“已贴合”与“浮锁”的可见性差异（示意）", 15.0,
                 "说明：θ 为相机光轴与锁付面法线夹角；g 为浮起间隙；实际比例与现场相机参数有关。")
        self.p("这张图解释了为什么“人眼看起来有螺丝”不等于“视觉能判贴合”：人眼可以借助双眼视差和动态观察，单相机只能看到投影后的暗缝；一旦暗缝被结构遮住，算法就没有证据。")

        self.h2("4.3 分辨率与像素预算")
        self.p("像素预算的核心不是“相机多少万像素”，而是“每颗螺丝占多少像素”。头部直径 D 与像素当量 r（px/mm）的关系为 D_px = D·r；0.5 mm 间隙的投影为 0.5·r·cosθ。若要求间隙至少占 2 px，则在 θ=30° 时 r 至少为 4.6 px/mm；考虑边缘模糊、反光和亚像素拟合误差，建议 r 不小于 5–6 px/mm。")
        self.fig(FIG / "fig_budget.png", "间隙像素与遮挡位移随视角的变化", 15.0,
                 "说明：左图按 0.5 mm 浮起计算；右图按结构高度 3 / 5 / 8 mm 计算；阴影区为推荐视角。")
        self.p("按现有工位 1920×1080 估算，若铜排视场宽度为 500 mm，像素当量只有 3.8 px/mm，0.5 mm 间隙约 1.7 px，不足以稳定判定；若把视场缩到 300 mm，像素当量约 6.4 px/mm，间隙约 2.8 px，才进入可测区。若视场必须覆盖 500 mm，则需要 5 MP（2592×1944）或更高分辨率。下表给出示例。")
        self.table("像素预算示例（0.5 mm 浮起，θ=30°）", ["相机 / 视场", "像素当量", "头部 8–10 mm", "间隙投影", "结论"], [
            ["1920×1080 / 500 mm", "3.8 px/mm", "31–38 px", "1.7 px", "不足：只能做 P0"],
            ["1920×1080 / 300 mm", "6.4 px/mm", "51–64 px", "2.8 px", "可用：P1 下限"],
            ["2592×1944 / 500 mm", "5.2 px/mm", "41–52 px", "2.2 px", "边界：需实测"],
            ["2592×1944 / 400 mm", "6.5 px/mm", "52–65 px", "2.8 px", "推荐：P1 较稳"],
            ["711×533 现场照片", "—", "10–14 px", "<1 px", "仅示意：不能用于验收"],
        ], [4.2, 2.6, 3.0, 2.6, 3.1], font=9.0)
        self.p("表中“头部 8–10 mm”按 M4–M6 常见头径估算；“间隙投影”按 0.5 mm 浮起计算。实际选型时，应以现场螺丝头实测直径和相机视场重新核算，不能直接套用。")

        self.h2("4.4 多高度平面与配准")
        self.p("现有四角工步用一张工件平面单应，把参考帧四边形映射到矫正图。铜排场景中，铜排顶面、端子块顶面、电池表面不在同一高度；当工件在视野中平移或相机有微小振动时，不同高度的槽位会产生不同的视差。按 3–8 mm 高差、30° 视角、5 px/mm 估算，配准误差可达 9–23 px，足以让 80×80 的小块偏出目标。")
        self.p("解决方式有三种，按成本从低到高：其一，按高度平面分组，每组一张单应；其二，在每槽参考块上做局部模板搜索（以垫片 / 端子纹理为模板，不用螺丝头），搜索范围 ±12–16 px；其三，增加一个侧视相机或结构光，直接获得高度。首期建议“按平面分组 + 每槽局部搜索”，并在 20 个循环内验证配准误差不大于 1.5 px。")

        self.h2("4.5 光照与反光")
        self.p("银白端子与螺丝头都是高反射表面。同轴光或强环形光会在头部形成大面积高光，把间隙暗缝填亮；点光源则会在不同槽位产生方向不一致的阴影，让“间隙不对称”特征失真。建议使用大面积漫射光（穹顶或双条形灯），加偏振片，锁定曝光与白平衡，避免自动增益。")
        self.p("如果现场只能保留现有光源，必须在试点前做三组光照对比：正常照明、强反光、局部阴影。三组条件下 F3 / F4 特征的分布若重叠严重，说明光照不满足 P1，应先改光源，而不是继续调阈值。")

        self.h2("4.6 场景分析结论")
        self.p("铜排场景的难点不是“螺丝太小”一项，而是“银白背景 + 斜视遮挡 + 多平面配准”三项叠加。当前照片的成像条件只能支持 P0；要进入 P1，必须先完成三件事：把像素当量提到 5–6 px/mm、把视角压到 30° 以内、确认每颗螺丝的间隙侧可见。任何一项不满足，P1 都不应写入验收承诺。")

    # ---------------------------------------------------------------- 5
    def _sec5(self):
        self.h1("5 可检测性评估")
        self.h2("5.1 评价维度")
        self.p("对每个检测子项，从五个维度评价：可见性（关键证据是否在图像中）、对比度（目标与背景是否可分）、尺度（目标占多少像素）、稳定性（光照 / 姿态变化下是否稳定）、节拍（单帧计算是否可接受）。只有五项都过，才把该子项列入可验收范围。")
        self.table("可检测性评价维度", ["维度", "问题", "不满足的后果"], [
            ["可见性", "间隙侧、垫片、头部边缘是否被遮挡", "算法只能输出“未定”，不能判通过"],
            ["对比度", "银白螺丝 vs 银白端子是否有足够边缘 / 阴影差异", "亮区阈值失效，误判为无螺丝或平坦"],
            ["尺度", "头部、间隙各占多少像素", "0.5 mm 间隙不可分，浮锁漏检"],
            ["稳定性", "反光、油污、姿态变化下特征是否漂移", "误报率升高，产线停线"],
            ["节拍", "逐颗计算是否超过帧预算", "掉帧或降分辨率，反过来损害尺度"],
        ], [2.4, 7.4, 5.5], font=9.2)

        self.h2("5.2 螺丝有无与数量")
        self.p("这是证据最强的一项。螺丝头具有两个稳定特征：中心的内六角暗核，以及头部外缘的圆环梯度。二者组合可以区分“有螺丝”“空孔”“平坦端子”：空孔也有暗中心，但没有完整的头部圆环；平坦端子没有暗核，也没有圆环。即使端子与螺丝同为银白色，这两个几何特征仍然成立。")
        self.p("在头部短边不小于 18 px 时，中心暗核与圆环梯度可以稳定提取；数量统计按槽位清单逐颗进行，不依赖整幅检测。风险在于“螺丝头完全沉入沉孔”或“头部被厚垫片遮住”，此时圆环可能不完整，需要按现场样件确认。")

        self.h2("5.3 浮锁与未贴合")
        self.p("浮锁的视觉证据是头部与垫片 / 端子之间的暗缝。判据不是“暗缝有没有”，而是“暗缝的厚度、暗度和不对称度是否超过阈值”。在间隙侧可见、头部不小于 40 px、视角不大于 30° 的条件下，0.5 mm 浮起约产生 2–3 px 投影，配合亚像素边缘拟合可以分辨；但这是边界能力，不是宽松条件。")
        self.p("关键工程约束：如果间隙侧不可见，算法必须输出“未定”，不能因为“头部看起来很大”就判贴合。现有四角工步没有“证据可见性”状态，铜排工步必须新增。")

        self.h2("5.4 歪锁与斜牙")
        self.p("歪锁的视觉证据有三类：头部椭圆的短长轴比偏离正常视角下的 cosθ、头部中心相对端子中心的偏移、以及间隙带左右不对称。5° 倾斜在 40 px 头部上约产生 3–4 px 的边缘位移，属于可测但吃精度的范围；10° 以上更稳健。斜牙（螺纹咬合不正）通常伴随头部倾斜和间隙不对称，但“已贴合且轻微斜牙”可能无法与正常件区分。")
        self.p("因此，歪锁建议按“不小于 5° 报警、不小于 10° 判 NG”的双阈值处理：5–10° 作为趋势 / 复检提示，10° 以上进入缺陷。具体阈值需用倾斜样件标定，不能凭经验写死。")

        self.h2("5.5 漏垫片")
        self.p("垫片在头部外圈形成一圈亮环或台阶。若垫片完全可见，可以通过环带面积、外径和对比度判断；若垫片被头部压紧、外缘与端子齐平，视觉区分会明显下降。铜排照片中垫片与端子同为银白色，且部分被头部遮住，属于“有条件可判”。")
        self.p("建议把漏垫片列为 P1 的可选子项：先用黄金样件确认垫片外缘是否可见；若不可见，不要把它写入视觉验收，改为来料 / 工装防错。")

        self.h2("5.6 扭矩与螺纹啮合")
        self.p("扭矩是力与转角的函数，不是外观状态。一个头部完全贴合、间隙为零的螺丝，可能扭矩不足；一个扭矩合格的螺丝，也可能因为反光看起来“有点浮”。2D 视觉没有深度、没有力矩、没有螺纹啮合信息，无法判断 D5 / D6。")
        self.p("可选的工程闭环有两个：其一是电批扭矩 / 转角曲线接入 PLC，视觉工步只在“扭矩合格 + 视觉贴合”同时满足时通过；其二是增加扭矩见证标记（marker line），在锁付后由工具或人工画一条跨头部与端子的标记线，视觉检查标记是否连续、是否错位。前者不改工艺，但需要接口；后者改工艺，但把“不可见”的扭矩变成了“可见”的标记。")

        self.h2("5.7 遮挡与可见性")
        self.p("遮挡有两个层次：一是槽位被结构永久遮住，二是操作过程中被手 / 工具临时遮住。永久遮挡不能靠算法解决，只能改视角、加第二相机或加镜像；临时遮挡可以用运动门控和投票窗口跳过，但不能把遮挡帧当成通过证据。")
        self.p("建议在方案设计前先做“逐槽可见性矩阵”：每个槽位在视角 A / B 下是否可见、间隙侧是否可见、是否需要镜像。矩阵中任一槽位在两视角下都看不到间隙侧，就不能纳入 P1；如果这样的槽位超过总量的 2%，应优先改光学，而不是加算法。")

        self.h2("5.8 可检测性矩阵")
        self.p("把上述分析汇总为下表。该表是后续方案选型和验收范围划分的依据。")
        self.table("铜排锁付可检测性矩阵", ["检测项", "可见性", "结论", "前提 / 说明"], [
            ["螺丝有无、数量", "高", "可做（P0）", "头部短边不小于 18 px；槽位可见"],
            ["浮锁 / 未贴合", "中", "有条件可做（P1）", "头部不小于 40 px；视角不大于 30°；间隙侧可见"],
            ["歪锁 / 斜牙", "中", "有条件可做（P1）", "5° 需标定；10° 以上更稳"],
            ["漏垫片", "中", "可选（P1）", "垫片外缘可见；否则改为工装防错"],
            ["扭矩不足", "低", "不可做", "需电批扭矩 / 转角信号"],
            ["滑牙 / 乱牙", "低", "不可做", "需扭矩 / 转角曲线或破坏性抽检"],
            ["被遮挡槽位", "低", "不可判（P3）", "改视角 / 双相机 / 镜像"],
        ], [3.6, 2.4, 3.8, 5.5], font=9.2)
        self.p("这张表也回答了原文档中的那句话：“只能识别是否存在螺丝，视觉上无法判断螺丝是否拧紧到位。”更准确的说法是：在当前斜视、低像素、银白背景下，视觉只能稳定判有无；即使改善光学，视觉也只能判“贴合到位”，不能判“扭矩到位”。")

        self.h2("5.9 当前视角下的边界")
        self.p("按现有照片的成像条件，本文的结论是：P0 可做，P1 不可承诺，P2 不在视觉范围。P0 可以在不改光学的条件下先上线，用于防漏锁；P1 必须先把相机角度、像素当量和光源改到位，再用缺陷注入样本验证；P2 必须与设备 / 工艺联动。把三者混在一个“锁付检测”工步里，会导致验收标准无法收敛。")

    # ---------------------------------------------------------------- 6
    def _sec6(self):
        self.h1("6 方案设计", page_break=True)
        self.h2("6.1 总体思路")
        self.p("推荐方案是“2D 绝对判据 + 单槽贴合特征 + 多帧锁定 + 扭矩联锁”。它不是另起一套算法，而是在现有四角框架上增加“贴合”这一层证据，并把“不可见”显式建模为状态。数据流如下图所示。")
        self.fig(FIG / "fig_flow.png", "铜排锁付工步的数据流", 15.0,
                 "说明：跟踪、配方、HUD 复用现有 pipeline；新增的是槽位级测量与贴合状态机。")
        self.p("选择这条路线的原因有三点：第一，绝对判据已经在四角工步上验证过，工程风险低；第二，逐槽几何特征可解释、可标定，不依赖训练样本；第三，状态机可以把“看不到”与“看到了但不合格”分开，避免把遮挡误判为通过。")

        self.h2("6.2 坐标系与ROI")
        self.p("沿用现有“参考帧四边形 + 单应”的坐标体系，但把 ROI 从“角”扩展为“槽位”。每个槽位是一条记录，包含槽位编号、所属铜排 / 端子组、参考帧四边形、所在高度平面、贴合方向（间隙朝向）、螺丝规格、是否有垫片、是否启用。")
        self.table("槽位配置字段", ["字段", "含义", "示例", "用途"], [
            ["id", "槽位唯一编号", "B1-03", "结果、证据、NG 列表"],
            ["group", "所属铜排 / 端子组", "B1", "分组统计、整组判定"],
            ["quad", "参考帧四边形（4×2）", "[[x,y],…]", "定位与透视变换"],
            ["plane", "高度平面编号", "top / term", "按平面分组做单应"],
            ["seat_dir", "间隙朝向（图像角度）", "90°", "确定间隙带采样方向"],
            ["size", "螺丝规格 / 头径类别", "M5", "选择头径、面积阈值"],
            ["washer", "是否要求垫片", "1", "可选子项"],
            ["enabled", "是否纳入判定", "1", "临时屏蔽不可见槽位"],
        ], [2.2, 5.0, 3.6, 4.5], font=9.0)
        self.p("槽位不应逐颗手画。建议在配置台里先画铜排 / 端子组的外框，再输入行数、列数、间距和边距，自动生成槽位；生成后允许单槽微调。这样换型时只改组参数，不用重画几十个框。")

        self.h2("6.3 单槽特征设计")
        self.p("银白背景要求特征从“亮度”转向“几何 + 阴影”。下表给出建议的 F1–F7 特征。它们都以单槽 patch 为输入，计算量小，且不依赖螺丝头的旋转角度。")
        self.table("单槽特征定义", ["编号", "特征", "计算要点", "作用"], [
            ["F1", "中心暗核", "头部中心暗区面积、圆度、与垫片灰度差", "区分螺丝头与平坦端子；空孔需结合 F2"],
            ["F2", "头部圆环梯度", "沿 36–72 条径向射线积分边缘梯度", "确认头部外缘；旋转不变"],
            ["F3", "贴合间隙带", "沿 seat_dir 从头部边缘到垫片的暗带厚度 / 暗度", "判浮锁的核心证据"],
            ["F4", "间隙不对称", "间隙带左 / 右三分之一的厚度差", "判歪锁、斜牙"],
            ["F5", "头部椭圆 / 倾角", "头部掩膜椭圆长短轴比、方向", "辅助判倾斜；需按视角标定"],
            ["F6", "垫片局部模型", "低饱和像素 35 分位 + 环带纹理", "光照补偿；不用整轮自适应"],
            ["F7", "高光 / 偏振响应", "头部高光弧位置、强度（可选）", "辅助确认头部；不能单独作为判据"],
        ], [1.2, 3.0, 6.6, 4.5], font=9.0)
        self.fig(FIG / "fig_features.png", "单槽评价窗口与 F1–F5 特征（示意）", 14.6,
                 "说明：patch 以头部中心为基准；间隙带位于可见侧；实际尺寸按螺丝规格配置。")
        self.p("F3 的计算要特别小心：先在 patch 内用 F6 建立垫片灰度，再沿 seat_dir 做灰度剖面，找到头部边缘与垫片边缘两个梯度峰，二者之间的距离就是间隙厚度；若第二个峰不存在或被截断，说明间隙侧不可见，应输出“未定”，而不是“贴合”。")

        self.h2("6.4 状态机与判定规则")
        self.p("单槽状态分为五类：未定、未锁、浮锁 / 歪锁、已锁、遮挡。判定规则如下表。")
        self.table("单槽状态判据", ["状态", "判据", "处理"], [
            ["已锁 SEATED", "F1、F2 成立；F3 厚度不大于 g_max；F4 不对称不大于 a_max；F5 倾角不大于 t_max", "正向证据，计入投票"],
            ["浮锁 / 歪锁 FLOAT", "F1、F2 成立；F3、F4、F5 任一超限", "缺陷证据，不锁定；返修后可重新计票"],
            ["未锁 MISSING", "F1、F2 均不成立；patch 内无头部结构", "缺陷证据；连续 k 帧确认"],
            ["遮挡 OCCLUDED", "垫片模型失效、局部运动超限、间隙侧不可见、头部边缘被截断", "本帧不判；不累计证据"],
            ["未定 UNKNOWN", "上述均不满足，或证据矛盾", "不判；等待后续帧"],
        ], [3.0, 8.0, 4.3], font=9.0)
        self.p("状态机采用“只对正向证据锁定”的原则：SEATED 连续 k 帧后锁定；FLOAT 连续 k 帧只上报 NG，不锁定，允许返修后转为 SEATED；OCCLUDED 不累计票数；MISSING 连续 k 帧确认漏锁。工步完成的充分条件是“所有启用槽位均已锁定 SEATED，且当前没有 FLOAT”；不是“SEATED 比例达到某个值”就放行。")
        self.fig(FIG / "fig_state.png", "单槽判定状态机", 14.4,
                 "说明：k 为确认帧数；实际实现可按时长和帧率换算。")

        self.h2("6.5 时序与防误判")
        self.p("铜排锁付过程中，手、电批、线束会反复扫过槽位，单帧结论不可靠。建议沿用四角工步的窗口投票，并增加三条约束。")
        for text in [
            "投票窗口：在 vote_window_s（建议 1.5 s）内累计看到 SEATED 的次数达到 vote_need（建议 5 次）才锁定；不要求连续，短暂遮挡不清零。",
            "运动门控：局部帧差超过 motion_max 时，本帧判 OCCLUDED，不累计证据；避免电批经过时的高亮 / 阴影被当成间隙。",
            "遮挡保护：垫片灰度低于下限或高于上限、头部边缘被 patch 边界截断、间隙侧梯度峰缺失，均判 OCCLUDED；不允许用“剩余像素”硬判。",
            "锁定不可逆：SEATED 锁定后，本周期内不再翻回；返修 / 重试必须 reset。防止锁完后手再扫过导致状态抖动。",
            "全槽门控：工步完成要求全部启用槽位 SEATED，且没有 FLOAT；不能因为“大部分已锁”就提前放行。",
        ]:
            self.item(text, lead="• ")

        self.h2("6.6 标定与参数")
        self.p("铜排工步的参数不能全工位共用。建议用黄金样件逐槽标定：在“已锁、0.5 mm 浮起、1 mm 浮起、2 mm 浮起、5° 倾斜、10° 倾斜、漏垫片、漏锁”八种状态下各采 30 帧，统计 F1–F5 的分布，取类间间隔最大的阈值作为该槽初值。")
        self.p("标定结果写入配方 / ROI 配置，随产品型号版本化；换型时复制一份配方再改，不要在同一份上覆盖。标定文件应记录：样件编号、相机参数、光源参数、镜头焦距、工作距离、标定日期、标定人。")

        self.h2("6.7 方案对比与选型")
        self.p("下表比较五种可选路线。符号含义：● 强 / 可行；◐ 有条件；○ 弱 / 不可行。")
        self.table("方案对比", ["方案", "有无", "浮锁", "扭矩", "改造成本", "可解释性", "结论"], [
            ["A 仅有无（复用四角）", "●", "○", "○", "低", "●", "兜底：先防漏锁"],
            ["B 有无 + 贴合特征", "●", "◐", "○", "中", "●", "主方案：本次推荐"],
            ["C B + 电批扭矩联锁", "●", "●", "●", "中高", "●", "目标方案：量产推荐"],
            ["D 3D 激光 / 结构光", "●", "●", "○", "高", "◐", "备选：B 无法满足时"],
            ["E 深度学习外观分类", "●", "◐", "○", "中", "○", "不推荐：样本少、无 GPU、不可解释"],
        ], [4.5, 1.5, 1.5, 1.5, 2.3, 2.2, 3.3], font=9.0, align_center=True)
        self.p("推荐 B 作为首期方案，C 作为量产目标。A 可以作为 B 的降级模式：当光学条件不满足 P1 时，至少保留 P0，不让工位“什么都不做”。D 只在 B 的 0.5 mm 指标反复达不到、且预算允许时考虑；E 不建议，因为缺陷样本少、现场不允许 GPU、且无法向质量部门解释判据。")

        self.h2("6.8 扭矩信号联锁")
        self.p("若电批支持扭矩 / 转角输出，建议把每一颗螺丝的扭矩结果按槽位号与视觉结果对齐：视觉 SEATED 且扭矩在窗口内，才判 OK；视觉 SEATED 但扭矩超限，判 NG；视觉 FLOAT 但扭矩合格，判 NG（说明装配异常）。这需要 PLC 或电批控制器提供逐颗结果与时间戳，视觉侧按“锁付顺序 + 时间窗”匹配。")
        self.p("若无法接信号，可增加扭矩见证标记：锁付后由工具或人工在头部与端子之间画一条标记线；视觉检查标记线是否连续、是否跨过头部与端子。标记线能把“扭矩”转换成“可见的防松证据”，但它只证明“锁后没有被转动”，不证明扭矩值；这一点必须在工艺文件里写清楚。")

        self.h2("6.9 备选方案")
        self.p("如果 0.5 mm 浮锁在 B 方案下反复达不到，按优先级考虑三种备选。第一，双相机 / 镜像：解决遮挡，不解决像素；成本中等，适合槽位多、结构复杂的工位。第二，3D 激光轮廓或结构光：直接测头部高度和间隙，不受银白背景影响；成本高、节拍和标定复杂，适合高节拍、高精度场景。第三，工艺防错：用定位工装、扭矩工具、防漏锁顺序控制，把视觉从“判结果”降为“抽检 / 复核”。")
        self.p("备选方案不改变本文的核心结论：视觉能承担的是“可见几何状态”，扭矩和螺纹啮合必须由设备或工艺承担。")

    # ---------------------------------------------------------------- 7
    def _sec7(self):
        self.h1("7 工步集成与配置")
        self.h2("7.1 新增检测器")
        self.p("建议新增检测器 busbar_screw，作为与 corner_shim 并列的积木，不修改四角检测器的判据。这样既保持四角工步的稳定性，又让铜排工步可以独立演进。需要改动的代码点如下表。", keep_next=True)
        self.table("工步集成改动点", ["文件", "改动", "说明"], [
            ["scope/config/schema.py", "新增 DETECTOR_SPECS['busbar_screw']、STEP_KEY、ROI_KIND、默认阶段", "参数、界面标签、校验"],
            ["scope/roi.py", "新增槽位 ROI 组（四边 + 元数据）", "参考帧四边形、平面、seat_dir"],
            ["scope/detector_blocks.py", "新增 BusbarScrewBlock", "单槽特征、状态机、投票锁定"],
            ["scope/pipeline.py", "实例化并按配方门控", "只在本工步激活时计算"],
            ["scope/hud.py", "逐槽绘制状态与计数", "绿 / 黄 / 红 / 灰"],
            ["scope/studio_core.py", "配置台新增槽位组", "画框、自动生成、试跑"],
            ["config/recipes/RP01.json", "新增铜排锁付工步", "gate / complete / timeout"],
        ], [4.6, 6.6, 4.1], font=9.0)

        self.h2("7.2 ROI与槽位配置")
        self.p("槽位 ROI 建议以独立组写入 roi.json，避免和四角 / 长边 / 焊环混在一起。每条记录至少包含 id、group、quad、plane、seat_dir、size、washer、enabled。下面是一个示例片段。")
        code = (
            '"roi_busbar_slots": [\n'
            '  {"id": "B1-01", "group": "B1",\n'
            '   "quad": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]],\n'
            '   "plane": "term", "seat_dir": 90,\n'
            '   "size": "M5", "washer": 1, "enabled": 1}\n'
            ']'
        )
        p = self.doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.line_spacing = 1.1
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(code)
        set_run_font(r, "Courier New", 9.0, False, INK)
        self.p("配置台应支持“画组框 → 输入行列 / 间距 → 自动生成 → 单槽微调”的流程。自动生成时，seat_dir 默认取图像下方（90°），允许按槽位单独调整；同一组内若高度平面不同，应拆成两个组，不要用一套单应硬套。")

        self.h2("7.3 配方工步示例")
        self.p("铜排锁付工步建议放在铜排装配完成之后、总检之前，作为独立工步。完成判据使用 ratio=1.0（全部启用槽位通过），超时后不自动放行。示例配置如下。")
        code = (
            '{\n'
            '  "id": "s6",\n'
            '  "action": "铜排锁付",\n'
            '  "detector": "busbar_screw",\n'
            '  "roi": "busbar",\n'
            '  "gate": {"mode": "after_step", "after": "s5"},\n'
            '  "complete": {"mode": "ratio", "need": 1.0},\n'
            '  "timeout_s": 60,\n'
            '  "tolerance": {"enabled": false}\n'
            '}'
        )
        p = self.doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(1.2)
        p.paragraph_format.line_spacing = 1.1
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(code)
        set_run_font(r, "Courier New", 9.5, False, INK)
        self.p("如果工位存在返修 / 补锁，容差可以开启，但应设置 on_expire=block，让未完成的螺丝继续阻塞，而不是自动放行；补做窗口用 keep_until 指向返修工步。对于安全件，建议默认关闭容差，宁停勿放。")

        self.h2("7.4 HUD与证据链")
        self.p("画面叠加应至少包含：逐槽状态色块（绿 = 已锁、黄 = 浮锁 / 歪锁、红 = 未锁、灰 = 未定 / 遮挡）、当前计数（已锁 / 总数、浮锁数、未锁数）、当前工步状态。NG 时应保存：单槽 patch、特征 JSON、整帧截图、时间戳、配方版本、相机参数。")
        self.p("证据链的目的不是“留图”，而是让质量部门能复盘：为什么这颗判 NG、当时 F3 是多少、间隙侧是否可见、是否被遮挡。建议证据保留不少于 30 天，NG 样本单独归档用于后续阈值复核。")

        self.h2("7.5 性能预算")
        self.p("按 30 个槽位、单槽 64×64 patch 估算：单槽特征约 0.4–0.6 ms，30 槽约 12–18 ms；若每帧都全量计算，在 30 fps（33 ms / 帧）下会占用较大余量。优化顺序是：只在本工步激活时计算；已锁槽位跳过；先用 48×48 做有无预筛，只对候选槽位做 96×96 的贴合测量；必要时把同组槽位合并成批量矩阵运算。")
        self.p("不建议用降分辨率或抽帧换速度。降分辨率会直接损失间隙像素；抽帧会拉长判定时延。性能目标应设为“单帧增量不大于 15 ms（30 槽、1080p）”，并在试点时用实际工位 CPU 测量。")

        self.h2("7.6 顺序与容差")
        self.p("铜排锁付应作为独立工步接入现有顺序执行器：gate 指向前序装配工步，complete 使用 ratio=1.0，超时后默认阻塞。未解锁时检测器只做影子评估（更新垫片模型），不累计完成证据；解锁后才开始计票。这样既不会提前通过，也不会因为前序未完成而丢失基线。")
        self.p("容差只用于返修场景，不用于“自动放行”。如果现场确实需要放行，应使用 manual 模式并记录放行人 / 原因，而不是把 on_expire 设为 continue。安全件的原则是：宁可停线，不可漏放。")

        self.h2("7.7 配置台操作流程")
        self.p("建议配置台按以下顺序操作：载入参考帧 → 画铜排 / 端子组外框 → 输入行列 / 间距生成槽位 → 逐槽确认 seat_dir 和规格 → 采集黄金样件 → 预览 F1–F5 分布 → 调整阈值 → 保存配方 → 试跑。试跑时应支持“只显示不判定”的影子模式，便于先看特征再定阈值。")
        self.p("配置台需要显示每个槽位的“证据可见性”：间隙侧是否被遮挡、头部是否贴边、垫片模型是否有效。不可见槽位应标灰并禁止纳入 P1，而不是让用户调低阈值把它“调过”。")

    # ---------------------------------------------------------------- 8
    def _sec8(self):
        self.h1("8 验收指标与试验方案")
        self.h2("8.1 指标定义")
        self.p("验收指标必须可复现、可追溯。建议使用下表定义，避免“准确率”这类口径不清的指标。")
        self.table("验收指标定义", ["指标", "定义", "统计口径"], [
            ["漏检率", "缺陷样本被判 OK 的比例", "按缺陷类型、槽位、样本分别统计"],
            ["误报率", "良品被判 NG 的比例", "按整轮和单槽两个口径统计"],
            ["重复性", "同一样本重复判定结果一致的比例", "同一样本 30 次，间隔上料"],
            ["首判时延", "最后一颗螺丝锁付完成到给出整步结果的时间", "视频时间戳 / PLC 信号"],
            ["单帧增量", "本工步相对空跑的每帧耗时增量", "工位 CPU 实测，30 槽、1080p"],
            ["配准误差", "槽位四边形与目标实际位置的最大偏差", "20 个循环，逐槽测量"],
            ["证据完整率", "NG 时证据文件齐全的比例", "patch、特征、整帧、时间戳"],
        ], [2.6, 7.6, 5.1], font=9.0)

        self.h2("8.2 验收目标")
        self.p("目标值按“先严后宽”的原则设定：缺陷注入样本要求零漏检，良品循环允许少量误报；0.5 mm 浮锁单独列出，因为它是边界能力。")
        self.table("验收目标", ["指标", "目标值", "验证方法", "备注"], [
            ["漏锁 / 浮锁不小于 1 mm", "0 / 500，95% 置信上限不大于 0.6%", "缺陷注入", "按 rule of three 估算"],
            ["浮锁 0.5 mm", "检出率不小于 90%", "塞尺样件", "边界能力；达不到则降级为不小于 1 mm"],
            ["歪锁不小于 10°", "检出率不小于 95%", "倾斜样件", "5–10° 作为复检提示"],
            ["漏垫片", "检出率不小于 90%", "拆垫片样件", "仅在垫片可见时统计"],
            ["良品误报", "整轮不大于 1%", "良品循环", "按班次统计"],
            ["重复性", "不小于 99.5%", "同一样本 30 次", "含上料 / 光照波动"],
            ["首判时延", "不大于 1.0 s", "时间戳", "最后一颗锁付后"],
            ["单帧增量", "不大于 15 ms", "工位实测", "30 槽、1080p"],
            ["配准误差", "不大于 1.5 px", "逐槽测量", "20 个循环"],
            ["连续运行", "8 h / 1000 轮无漂移", "稳定性试验", "误报不大于 1 次 / 班"],
        ], [4.2, 4.4, 3.4, 3.3], font=8.8)
        self.p("“0 / 500”不是“数学上证明零漏检”，而是在 500 个缺陷样本中未出现漏检时，95% 置信上限约 0.6%。验收报告应同时给出样本量和置信区间，不能只写“零漏检”。")

        self.h2("8.3 样本设计")
        self.p("样本应覆盖缺陷类型、槽位位置、光照条件和操作者。建议至少按下表准备；样本不足时，先做离线回放，再补产线循环。")
        self.table("试验样本设计", ["类别", "样本量", "构造方式", "目的"], [
            ["良品", "30 件 × 3 光照 × 2 重复", "正常锁付", "误报、重复性"],
            ["漏锁", "3 位置 × 5 件", "拆掉 1 颗", "漏检、遮挡干扰"],
            ["浮锁", "0.2 / 0.5 / 1 / 2 mm × 3 位置 × 5 件", "头部下垫塞尺 / 垫片", "间隙灵敏度"],
            ["歪锁", "5 / 10 / 15° × 3 位置 × 5 件", "倾斜装入", "倾角灵敏度"],
            ["漏垫片", "3 位置 × 5 件", "去掉垫片", "环带特征"],
            ["遮挡", "20 段", "手 / 电批 / 线束经过", "遮挡保护"],
            ["反光", "10 段", "改变光源角度 / 亮度", "稳定性"],
            ["换型", "10 件", "另一铜排布局", "配置复用"],
        ], [2.6, 5.4, 4.4, 3.0], font=8.9)
        self.p("缺陷样本必须逐颗记录真值：哪一颗、什么缺陷、间隙多少、倾角多少、是否可见。没有真值的样本不能用于调阈值，只能用于观察。")

        self.h2("8.4 试验步骤")
        for text in [
            "基线采集：在产线相机位、正常光照下采集良品 30 件，记录每槽 F1–F5 分布、配准误差、单帧耗时。",
            "光学核查：改变光源角度 / 亮度，重复采集，确认 F3 / F4 分布不重叠；若重叠，先改光源。",
            "缺陷注入：按样本表逐类采集，确保每类至少 3 个槽位位置，覆盖近端 / 远端 / 遮挡位。",
            "离线回放：用录制视频回放，调阈值，输出每类 ROC / 混淆矩阵；不得在回放中反复挑选有利帧。",
            "在线试跑：接入配方，按真实节拍运行 200–500 轮，统计误报、漏检、首判时延、证据完整率。",
            "稳定性：连续 8 h / 1000 轮，记录漂移、误报、停机次数；期间不调阈值。",
            "验收评审：按 8.2 指标出报告，明确 P0 / P1 / P2 各自是否达标。",
        ]:
            self.item(text, lead="• ")

        self.h2("8.5 数据记录")
        self.p("每轮记录：时间戳、配方版本、相机参数、光源参数、逐槽状态、F1–F5 特征、判定结果、真值、操作者。离线回放与在线试跑使用同一套字段，便于对比。建议输出两份表：逐槽明细表和整轮汇总表；前者用于调参，后者用于验收。")

        self.h2("8.6 Go/No-Go准则")
        self.p("试点结束按以下准则决策，避免“再调一调”无限延长。")
        self.table("Go / No-Go 准则", ["条件", "结论", "后续动作"], [
            ["0.5 mm 检出不小于 90%，误报不大于 1%", "P1 通过", "固化参数，进入量产"],
            ["0.5 mm 检出小于 90%，但不小于 1 mm 零漏检", "P1 降级", "只承诺不小于 1 mm；继续改光学或加 3D"],
            ["遮挡槽位大于 2%，或配准误差大于 2 px", "光学不通过", "改视角 / 双相机 / 重新标定，暂停算法调参"],
            ["无扭矩信号且无见证标记", "P2 不通过", "接入电批信号或增加标记；不得宣称拧紧到位"],
            ["连续 8 h 误报大于 1 次 / 班", "稳定性不通过", "排查光源 / 反光 / 配准，限期整改"],
        ], [6.8, 3.4, 5.1], font=9.0)

    # ---------------------------------------------------------------- 9
    def _sec9(self):
        self.h1("9 风险与对策")
        self.h2("9.1 技术风险")
        self.p("下表列出技术风险。概率 / 影响为定性判断，实施前应在现场核实。", keep_next=True)
        self.table("技术风险与对策", ["风险", "影响", "概率", "对策", "残余风险"], [
            ["斜视遮挡间隙侧", "P1 无法判，漏检浮锁", "高", "改视角 / 双相机 / 镜像；逐槽可见性矩阵", "仍有个别槽位不可见"],
            ["银白背景低对比", "亮区判据失效，误判", "高", "F1 暗核 + F2 圆环 + F3 间隙带；偏振光", "强反光下仍需复检"],
            ["像素不足", "0.5 mm 间隙不可分", "高", "5 MP / 窄视场；头部不小于 40 px", "成本与节拍上升"],
            ["多平面配准漂移", "槽位偏移，误判", "中", "按平面分组单应 + 每槽局部搜索", "极端姿态仍需重标"],
            ["螺丝规格混线", "阈值不匹配", "中", "按规格分组参数；配方版本化", "换型需停机调参"],
            ["油污 / 指纹", "局部对比度下降", "中", "漫射光；垫片局部模型；定期清洁", "严重污染仍需人工"],
            ["手 / 工具遮挡", "瞬时误判", "高", "运动门控 + 投票 + 遮挡状态", "长时遮挡会拖长判定"],
            ["节拍压力", "掉帧 / 降分辨率", "中", "只算激活工步；已锁跳过；两阶段", "槽位过多时需升级 CPU"],
        ], [3.5, 3.4, 1.3, 4.6, 2.5], font=8.6, keep_together=False)

        self.h2("9.2 实施风险")
        self.p("实施风险主要来自现场条件与协作，不是算法本身。常见问题包括：相机支架刚性不足导致振动、光源被产线改造遮挡、电批信号接口不开放、换型时无人维护槽位配置、验收样本不足导致指标不可信。建议在项目启动时明确责任人、停机窗口和样本提供方。")

        self.h2("9.3 剩余风险")
        self.p("即使 P1 通过，仍有三类剩余风险必须在文件中写明：其一，扭矩不足但已贴合的螺丝无法被视觉发现；其二，滑牙 / 乱牙但头部贴合的情况无法被视觉发现；其三，长时遮挡或强反光下的“未定”槽位需要人工复检。视觉工步的输出应包含“未定”数量，质量部门应把它当作待复检，而不是合格。")

    # ---------------------------------------------------------------- 10
    def _sec10(self):
        self.h1("10 实施计划与资源")
        self.h2("10.1 阶段计划")
        self.p("建议按 6–8 周推进，不含采购与产线停机。每阶段设置退出条件，避免“边做边改需求”。", keep_next=True)
        self.table("实施阶段计划", ["阶段", "周期", "主要工作", "交付物", "退出条件"], [
            ["P0 光学与可见性", "1 周", "相机位、镜头、光源、角度实测；逐槽可见性矩阵", "成像评估报告、可见性矩阵", "像素当量不小于 5 px/mm，视角不大于 30°，可见槽位不小于 98%"],
            ["P1 数据与离线算法", "1.5 周", "样本采集、F1–F5 标定、离线回放", "数据集、ROC / 混淆矩阵、参数初值", "1 mm 零漏检；0.5 mm 达到 90% 或明确降级"],
            ["P2 工步集成", "1 周", "busbar_screw、ROI、HUD、配方、证据链", "可试跑版本", "单帧增量不大于 15 ms；配方校验通过"],
            ["P3 产线试点", "2 周", "200–500 轮试跑、误报 / 漏检统计", "试点报告", "误报不大于 1%；无安全漏放"],
            ["P4 验收与固化", "1 周", "按指标验收、参数固化、培训", "验收报告、作业指导书", "P0 / P1 / P2 范围书面确认"],
        ], [2.8, 1.4, 5.3, 3.8, 3.0], font=8.7)

        self.h2("10.2 资源需求")
        self.p("硬件以“够用”为原则，不追求高配。关键是把像素当量和视角做对，而不是堆算法。")
        self.table("资源需求", ["类别", "建议配置", "用途", "备注"], [
            ["相机", "500 万像素工业相机，全局快门，GigE / USB3", "满足 5 px/mm", "沿用现有 1080p 时需缩窄视场"],
            ["镜头", "8–12 mm 低畸变定焦", "匹配工作距离与视场", "避免广角边缘畸变"],
            ["光源", "大面积漫射光 / 穹顶 + 偏振片", "压制银白反光", "锁定曝光与白平衡"],
            ["支架", "刚性相机支架，可锁角度", "稳定视角", "避免产线振动"],
            ["计算", "现有工控机（i5 / i7，4 核以上）", "30 槽实时", "无需 GPU"],
            ["软件", "OpenCV + 现有 pipeline", "检测与集成", "不引入训练模型"],
        ], [2.2, 6.4, 3.6, 3.1], font=8.9)
        self.p("采购预算、品牌和型号需按现场接口与采购流程确认，本文不给出价格假设。若现有相机分辨率不足，优先申请 5 MP 相机与镜头，而不是先加算法人力。")

        self.h2("10.3 交付物")
        for text in [
            "《铜排锁付成像与可见性评估报告》：相机位、视场、像素当量、逐槽可见性矩阵。",
            "《铜排锁付算法离线验证报告》：样本清单、F1–F5 分布、ROC / 混淆矩阵、阈值初值。",
            "busbar_screw 检测器、槽位 ROI 配置、配方工步、HUD 与证据链。",
            "《产线试点报告》：误报、漏检、首判时延、稳定性、剩余风险。",
            "《验收报告与作业指导书》：验收范围（P0 / P1 / P2）、参数固化、培训材料。",
        ]:
            self.item(text, lead="• ")

        self.h2("10.4 现场确认清单")
        self.p("启动前请现场确认下表。未确认项会直接影响像素预算和方案选型，不能用“先做起来再说”代替。")
        self.table("现场确认清单", ["项目", "需确认内容", "确认结果"], [
            ["工位 / 线体", "工位名称、节拍、上下料方式", "【待填】"],
            ["相机", "型号、分辨率、接口、帧率、安装高度", "【待填】"],
            ["镜头 / 视场", "焦距、工作距离、视场宽度、畸变", "【待填】"],
            ["安装角", "光轴与锁付面法线夹角、是否可调", "【待填】"],
            ["光源", "类型、位置、是否可加偏振 / 漫射", "【待填】"],
            ["螺丝", "规格、头径、数量、排布、扭矩窗口", "【待填】"],
            ["电批 / PLC", "品牌、协议、是否输出逐颗扭矩 / 转角", "【待填】"],
            ["缺陷标准", "浮锁间隙、倾斜角、垫片要求的允收值", "【待填】"],
            ["样本", "良品 / 缺陷样本数量、提供方、时间", "【待填】"],
            ["现有配置", "ROI、标定、配方版本、接口人", "【待填】"],
        ], [3.2, 8.6, 3.5], font=8.9)

    # ---------------------------------------------------------------- 11
    def _sec11(self):
        self.h1("11 结论与建议")
        self.h2("11.1 结论")
        self.p("铜排锁付的视觉检测“有条件可行”，但不能用一个工步、一个指标概括。P0（有无 / 数量）可以复用现有四角工步的绝对判据，在头部不小于 18 px、槽位可见时稳定工作；P1（浮锁 / 歪锁 / 漏垫片）需要光学整改和逐槽标定，0.5 mm 浮锁处于可测边界；P2（扭矩 / 螺纹啮合）不属于 2D 视觉能力，必须由电批信号或扭矩见证标记承担。")
        self.p("当前现场照片的成像条件只能支持 P0。斜视遮挡、银白背景、像素不足三项同时存在，直接套用四角参数不会得到可用结果。建议先把光学与可见性做对，再谈算法指标。")

        self.h2("11.2 建议")
        for text in [
            "优先级 1：完成相机位、镜头、光源和逐槽可见性矩阵；以 5–6 px/mm、视角不大于 30° 为门槛。",
            "优先级 2：用黄金样件和塞尺 / 倾斜样件标定 F1–F5，先验证 1 mm 浮锁零漏检，再评估 0.5 mm。",
            "优先级 3：开发 busbar_screw 工步，复用投票、锁定、遮挡保护和配方框架；默认不容差放行。",
            "优先级 4：接入电批扭矩 / 转角信号，或增加扭矩见证标记；在工艺文件中明确视觉只证明“贴合到位”。",
            "优先级 5：按 200–500 轮试点和 8 h 稳定性试验验收，按 P0 / P1 / P2 分级签署结论。",
        ]:
            self.item(text, lead="• ")

        self.h2("11.3 下一步")
        self.p("建议先确认第 10.4 节现场清单，特别是相机安装角、视场宽度、螺丝头实测直径和电批接口。确认后 1 周内可完成成像与可见性评估，再决定是否进入 P1 开发。若现场无法调整视角或像素当量，建议把项目目标降为 P0，并同步启动工装 / 扭矩防错，而不是继续在算法上投入。")

    # ---------------------------------------------------------------- 附录
    def _appendix(self):
        self.h1("附录A 参数表", page_break=True)
        self.p("下表给出 busbar_screw 的建议参数。默认值是方案初值，实际值必须用黄金样件标定；范围用于配置台校验。")
        rows = [
            ["want", "installed", "期望状态；铜排为装配", "choice"],
            ["patch_size", "96", "单槽采样边长（px）", "48–160"],
            ["search_px", "12", "局部配准搜索范围（px）", "4–24"],
            ["bright_delta", "30", "亮核高于垫片灰度的差值", "8–90"],
            ["metal_s_max", "95", "金属像素饱和度上限", "20–160"],
            ["head_area_frac", "0.020", "头部面积 / patch 面积", "0.004–0.08"],
            ["head_side_frac", "0.20", "头部短边 / patch 边长", "0.08–0.5"],
            ["head_max_side_frac", "0.60", "头部最长边 / patch 边长", "0.3–0.8"],
            ["head_fill_min", "0.40", "头部填充率下限", "0.1–0.95"],
            ["head_contrast_min", "18", "头部与垫片对比度下限", "4–80"],
            ["socket_dark_delta", "40", "内六角暗核低于垫片的灰度差", "10–100"],
            ["socket_area_frac", "0.003", "暗核面积 / patch 面积", "0.0005–0.02"],
            ["gap_max_frac", "0.10", "间隙厚度 / 头径上限", "0.03–0.25"],
            ["gap_dark_delta", "35", "间隙带暗于垫片的灰度差", "10–80"],
            ["gap_asym_max", "0.35", "左右间隙厚度差 / 较大值", "0.1–0.8"],
            ["tilt_max_deg", "5", "允许倾斜角（°）", "2–15"],
            ["ellipse_tol", "0.15", "椭圆短长轴比容差", "0.05–0.3"],
            ["washer_need", "1", "是否要求垫片", "0 / 1"],
            ["vote_window_s", "1.5", "投票窗口（s）", "0.3–5"],
            ["vote_need", "5", "窗口内 SEATED 次数", "2–20"],
            ["confirm", "8", "状态翻转确认帧", "2–30"],
            ["settle_frames", "30", "进场即已锁的确认窗口", "10–120"],
            ["motion_max", "0.18", "局部运动门控", "0–1"],
            ["occlusion_ratio", "0.65", "垫片灰度低于基线的比例", "0.2–0.95"],
        ]
        self.table("busbar_screw 建议参数", ["参数", "默认值", "作用", "范围"], rows,
                   [3.6, 2.1, 6.6, 3.0], font=8.5)

        self.h1("附录B 判定伪代码")
        self.p("下面的伪代码用于说明判定顺序，不是最终实现。关键点是“先判可见性，再判状态；只对正向证据锁定”。")
        code = (
            "for slot in enabled_slots:\n"
            "    patch = warp_and_align(frame, slot.quad, slot.golden)\n"
            "    if not pad_model_valid(patch, slot) or motion(patch) > motion_max:\n"
            "        fsm.update(slot, 'OCCLUDED', t); continue\n"
            "    f = measure_features(patch, slot)   # F1..F5\n"
            "    if not f.head_present:\n"
            "        obs = 'MISSING'\n"
            "    elif not f.gap_visible:\n"
            "        obs = 'OCCLUDED'               # 看不到间隙，绝不判 SEATED\n"
            "    elif f.gap <= slot.gap_max and f.asym <= slot.asym_max and f.tilt <= slot.tilt_max:\n"
            "        obs = 'SEATED'\n"
            "    elif f.head_present:\n"
            "        obs = 'FLOAT'\n"
            "    else:\n"
            "        obs = 'UNKNOWN'\n"
            "    fsm.update(slot, obs, t)\n"
            "step_ok = all(s.latched_seated for s in enabled_slots) and not any(s.float for s in enabled_slots)\n"
        )
        p = self.doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.line_spacing = 1.08
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(8)
        r = p.add_run(code)
        set_run_font(r, "Courier New", 8.8, False, INK)

        self.h1("附录C 术语表")
        self.table("术语表", ["术语", "含义"], [
            ["锁付", "把螺丝按规定扭矩装入并压紧到端子的过程"],
            ["浮锁", "螺丝已装入，但头部与垫片 / 端子之间存在间隙，未压紧"],
            ["歪锁 / 斜牙", "螺丝轴线相对端面倾斜，或螺纹啮合不正"],
            ["贴合到位", "头部与垫片 / 端子接触，间隙在允收范围内"],
            ["扭矩见证标记", "锁付后跨头部与端子画的标记线，用于目视 / 视觉防松"],
            ["单应", "平面到平面的透视变换矩阵"],
            ["参考帧", "用于定义 ROI 的基准图像"],
            ["像素当量", "每毫米对应的像素数（px/mm）"],
            ["SEATED", "本方案中的“已贴合”状态"],
            ["FLOAT", "本方案中的“浮锁 / 歪锁”状态"],
        ], [5.0, 10.0], font=9.0)

    # ---------------------------------------------------------------- 保存
    def save(self):
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.doc.core_properties.title = "视觉检测铜排锁付评估文档"
        self.doc.core_properties.subject = "铜排锁付视觉可行性评估"
        self.doc.core_properties.author = "SCOPE 视觉检测"
        self.doc.core_properties.keywords = "铜排锁付, 螺丝检测, 视觉评估, 四角螺丝工步"
        settings = self.doc.settings.element
        update = settings.find(qn("w:updateFields"))
        if update is None:
            update = OxmlElement("w:updateFields")
            settings.append(update)
        update.set(qn("w:val"), "true")
        self.doc.save(self.out)
        print("saved", self.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--toc", type=str, default=str(ROOT / "out" / "copper_eval" / "toc_pages.json"))
    args = ap.parse_args()
    toc_pages = {}
    toc_path = Path(args.toc)
    if toc_path.exists():
        try:
            toc_pages = {k: int(v) for k, v in json.loads(toc_path.read_text(encoding="utf-8")).items()}
        except Exception:
            toc_pages = {}
    b = Builder(Path(args.out), toc_pages)
    b.cover()
    b.front_matter()
    b.body()
    b.save()


if __name__ == "__main__":
    main()
