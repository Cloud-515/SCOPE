# -*- coding: utf-8 -*-
"""渲染 PDF 页面并导出正文，供视觉验收使用。"""
from __future__ import annotations

import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "out" / "copper_eval" / "视觉检测铜排锁付评估文档_v1.0.pdf"
PAGES = ROOT / "out" / "copper_eval" / "pages"
PAGES.mkdir(parents=True, exist_ok=True)

doc = pymupdf.open(PDF)
print("pages", doc.page_count)
text = []
for i, page in enumerate(doc):
    text.append(f"\n\n===== PAGE {i + 1} =====\n" + page.get_text("text"))
    pix = page.get_pixmap(dpi=100)
    pix.save(PAGES / f"page_{i + 1:02d}.png")
(ROOT / "out" / "copper_eval" / "pdf_text.txt").write_text("".join(text), encoding="utf-8")
toc = [{"level": l, "title": t, "page": p} for l, t, p in doc.get_toc()]
(ROOT / "out" / "copper_eval" / "pdf_toc.json").write_text(
    json.dumps(toc, ensure_ascii=False, indent=2), encoding="utf-8")
print("toc entries", len(toc))
for item in toc[:8]:
    print(item)
