#!/usr/bin/env python3
"""Build the ~65-page Chinese executive-overview PDF of the LLM knowledge database.

Sources: llm-knowledge-db-zh-CN/executive-overview/chNN_*.md (one H1 per file = one chapter,
H2 = sections listed in the table of contents). Reuses the full-book pipeline in build_pdf.py:
Markdown -> pandoc (HTML5 + MathML) -> Chromium (render_pdf.js) -> PDF, with a two-pass render
so the table of contents carries real page numbers, a separately rendered cover, and clean
two-level PDF bookmarks.

Usage (from repository root):
    python3 llm-knowledge-db-zh-CN/_build/build_overview.py
"""
from __future__ import annotations

import argparse
import html
import re
import sys
import tempfile
from pathlib import Path

from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_pdf import (FENCE_RE, match_outline, outline_pages, page_shell,  # noqa: E402
                      pandoc_html, run)

ROOT = HERE.parent  # llm-knowledge-db-zh-CN/
SRC = ROOT / "executive-overview"
H1_RE = re.compile(r"^#\s+(.+?)\s*$")
H2_RE = re.compile(r"^##\s+(.+?)\s*$")


def transform_chapter(md: str, cid: str) -> tuple[str, str, list[tuple[str, str]]]:
    """Give the H1/H2 headings ids and classes; return (markdown, h1 title, [(h2 title, id)])."""
    out, title, sections, in_fence = [], None, [], False
    for line in md.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            m1 = H1_RE.match(line)
            if m1 and title is None:
                title = m1.group(1)
                out.append(f"# {title} {{#{cid} .ovch}}")
                continue
            m2 = H2_RE.match(line)
            if m2:
                sid = f"{cid}-s{len(sections) + 1}"
                sections.append((m2.group(1), sid))
                out.append(f"## {m2.group(1)} {{#{sid}}}")
                continue
        out.append(line)
    if title is None:
        raise SystemExit(f"chapter without an H1 heading: {cid}")
    return "\n".join(out), title, sections


SEGMENT_RE = re.compile(r"(`[^`\n]*`|\$\$.*?\$\$|\$[^$\n]*\$)", re.S)


def cjk_quotes(md: str) -> str:
    """Turn ASCII "..." pairs in prose into Chinese curly quotes (pandoc's smart quotes pick the
    wrong direction next to CJK characters). Code spans, math, fenced and raw blocks are left alone."""
    out, in_fence = [], False
    for line in md.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence or line.lstrip().startswith("<"):
            out.append(line)
            continue
        parts = SEGMENT_RE.split(line)
        for i in range(0, len(parts), 2):
            parts[i] = re.sub(r'"([^"]{1,80}?)"', "\u201c\\1\u201d", parts[i])
        out.append("".join(parts))
    return "\n".join(out)


def build(args):
    css = (HERE / "print.css").read_text(encoding="utf-8") + "\n" + \
        (HERE / "overview.css").read_text(encoding="utf-8")
    files = sorted(Path(args.src).glob("ch[0-9][0-9]_*.md"))
    if not files:
        raise SystemExit(f"no chapter files in {args.src}")

    toc_entries, parts = [], []
    for f in files:
        cid = "ov-" + f.stem.split("_")[0]
        body, title, sections = transform_chapter(cjk_quotes(f.read_text(encoding="utf-8")), cid)
        toc_entries.append(("chapter", title, cid))
        toc_entries.extend(("topic", t, sid) for t, sid in sections)
        parts.append(body)
    combined = re.sub(r"(?<!!)\[([^\]]+)\]\((?!https?:|#)[^)]*\)", r"\1", "\n\n".join(parts))
    content_html = pandoc_html(combined)
    # Figures: inline each referenced SVG (ids are unique per picture) and style caption/source lines.
    def inline_svg(m: re.Match) -> str:
        svg = (Path(args.src) / m.group(1)).read_text(encoding="utf-8")
        svg = re.sub(r"^<\?xml[^>]*>\s*", "", svg)
        return f'<div class="ov-figure ov-drawing">{svg}</div>'
    content_html = re.sub(r'<p><img src="(figures/[^"]+\.svg)"[^>]*/?>\s*</p>', inline_svg, content_html)
    content_html = re.sub(r"<p><strong>(图 \d+-\d+)", r'<p class="ov-figcap"><strong>\1', content_html)
    content_html = content_html.replace("<p><em>依据：</em>", '<p class="ov-figsrc"><em>依据：</em>')
    # "深入阅读" pointer lines: left-aligned, smaller (justification stretches long file paths).
    content_html = content_html.replace("<p><strong>深入阅读：</strong>",
                                        '<p class="ov-more"><strong>深入阅读：</strong>')

    def toc_html(pages: dict[str, str]) -> str:
        rows = []
        for kind, text, anchor in toc_entries:
            pg = pages.get(anchor, "00")
            rows.append(f'<a class="toc-{kind}" href="#{anchor}"><span class="t">'
                        f"{html.escape(text)}</span><span class=\"dots\"></span>"
                        f'<span class="p">{pg}</span></a>')
        return (f'<nav class="toc ov-toc"><div class="toc-title">{html.escape(args.toc_title)}</div>'
                + "".join(rows) + "</nav>")

    cover_html = page_shell(
        f'<section class="cover ov-cover"><div class="cover-top">{html.escape(args.cover_kicker)}</div>'
        f'<h1 class="cover-title">{html.escape(args.title).replace(" · ", "<br>")}</h1>'
        f'<div class="cover-sub">{html.escape(args.subtitle)}</div>'
        f'<div class="cover-rule"></div>'
        f'<div class="cover-note">{html.escape(args.cover_note)}</div>'
        f'<div class="cover-date">{html.escape(args.date_line)}</div></section>',
        css, "zh-CN", args.title)

    out_pdf = Path(args.out).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(args.debug_dir or tmp)
        td.mkdir(parents=True, exist_ok=True)
        (td / "cover.html").write_text(cover_html, encoding="utf-8")
        run(["node", str(HERE / "render_pdf.js"), str(td / "cover.html"), str(td / "cover.pdf"), "--plain"])

        pages: dict[str, str] = {}
        for _ in range(3):
            body_html = page_shell(toc_html(pages) + content_html, css, "zh-CN", args.title)
            (td / "body.html").write_text(body_html, encoding="utf-8")
            run(["node", str(HERE / "render_pdf.js"), str(td / "body.html"), str(td / "body.pdf"), args.header])
            new_pages = match_outline(toc_entries, outline_pages(td / "body.pdf", max_depth=6))
            if new_pages == pages:
                break
            pages = new_pages

        writer = PdfWriter()
        writer.append(str(td / "cover.pdf"))
        writer.append(str(td / "body.pdf"), import_outline=False)
        offset = len(PdfReader(str(td / "cover.pdf")).pages) - 1
        parent = None
        for kind, text, anchor in toc_entries:
            page_index = offset + int(pages[anchor])
            if kind == "topic" and parent is not None:
                writer.add_outline_item(text, page_index, parent=parent)
            else:
                parent = writer.add_outline_item(text, page_index)
        writer.add_metadata({"/Title": args.title, "/Subject": args.subtitle,
                             "/Creator": "pandoc + Chromium (Playwright)"})
        writer.page_mode = "/UseOutlines"
        with open(out_pdf, "wb") as fh:
            writer.write(fh)
    n = len(PdfReader(str(out_pdf)).pages)
    print(f"wrote {out_pdf} ({n} pages)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(ROOT / "LLM训练知识库_执行概览.pdf"))
    ap.add_argument("--title", default="大语言模型训练知识库 · 执行概览")
    ap.add_argument("--subtitle", default="LLM Training Knowledge Database · Executive Overview · 简体中文")
    ap.add_argument("--header", default="大语言模型训练知识库 · 执行概览")
    ap.add_argument("--cover-kicker", default="快速掌握 · 研究参考 · 面试准备")
    ap.add_argument("--cover-note", default="本概览浓缩自完整知识库（llm-knowledge-db/ 与其简体中文译本），"
                                            "用于快速建立全局认知；细节、推导与参考文献请查阅各章末尾列出的完整文件。"
                                            "如有歧义，以英文原版为准。")
    ap.add_argument("--date-line", default="内容截至 2026 年 12 月")
    ap.add_argument("--toc-title", default="目　录")
    ap.add_argument("--debug-dir", default=None, help="keep intermediate files in this directory")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
