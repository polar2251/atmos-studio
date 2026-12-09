"""Build ACS JCIM Application Note .docx from paper/manuscript.md and Figures 1-5."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parents[1]

# Forbidden characters in prose, abstract, captions, and tables (Word.md §2)
FORBIDDEN_CHARS = (";", "\u2014", "\u00b7")  # ';', '—', '·'

FIGURE_FILES = {
    1: "fig1_architecture.png",
    2: "fig2_gl_cycles_parity.png",
    3: "fig3_showcase.png",
    4: "fig4_benchmarks.png",
    5: "fig5_agent_visual_loop.png",
}

# Chemical/mathematical sub/superscript tokens rendered nicely in Word runs
_RICH_CHEM_TOKENS: list[tuple[str, list[tuple[str, str]]]] = [
    ("Li2MnO3", [("Li", ""), ("2", "sub"), ("MnO", ""), ("3", "sub")]),
    ("Li_4h", [("Li", ""), ("4h", "sub")]),
    ("Li_2c", [("Li", ""), ("2c", "sub")]),
    ("Li_2b", [("Li", ""), ("2b", "sub")]),
    ("MnO6", [("MnO", ""), ("6", "sub")]),
    ("Co-N4", [("Co\u2013N", ""), ("4", "sub")]),
    ("Li2S", [("Li", ""), ("2", "sub"), ("S", "")]),
    ("PxSy", [("P", ""), ("x", "sub"), ("S", ""), ("y", "sub")]),
    ("BaTiO3", [("BaTiO", ""), ("3", "sub")]),
    ("V_cell", [("V", "italic"), ("cell", "sub")]),
    ("bohr^-3", [("bohr", ""), ("\u22123", "sup")]),
    ("\u00c5^-3", [("\u00c5", ""), ("\u22123", "sup")]),
    ("A^-3", [("\u00c5", ""), ("\u22123", "sup")]),
    ("10^5", [("10", ""), ("5", "sup")]),
    ("150^3", [("150", ""), ("3", "sup")]),
    ("240^3", [("240", ""), ("3", "sup")]),
    ("N^1.05", [("N", "italic"), ("1.05", "sup")]),
    ("N_g^3", [("N", "italic"), ("g", "sub"), ("3", "sup")]),
]


def _set_run_font(
    run: Any,
    *,
    name: str,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
    color_rgb: tuple[int, int, int] = (0, 0, 0),
    east_asia: str | None = None,
) -> None:
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(*color_rgb)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:cs"), name)
    if east_asia:
        rfonts.set(qn("w:eastAsia"), east_asia)


def _set_section_columns(section: Any, num_cols: int, space_in: float = 0.5) -> None:
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(num_cols))
    cols.set(qn("w:equalWidth"), "1")
    if num_cols > 1:
        cols.set(qn("w:space"), str(int(round(space_in * 1440))))
    else:
        if qn("w:space") in cols.attrib:
            del cols.attrib[qn("w:space")]


def _configure_page(section: Any) -> None:
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)


def _set_table_acs_borders(table: Any) -> None:
    """Horizontal rules only: top, below header row, bottom. Zero vertical borders."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="single" w:sz="8" w:space="0" w:color="111111"/>'
        '  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="111111"/>'
        '  <w:left w:val="none"/>'
        '  <w:right w:val="none"/>'
        '  <w:insideH w:val="none"/>'
        '  <w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    existing = tblPr.find(qn("w:tblBorders"))
    if existing is not None:
        tblPr.remove(existing)
    tblPr.append(borders)

    # Header bottom rule (row 0)
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="111111"/>'
            "</w:tcBorders>"
        )
        old = tcPr.find(qn("w:tcBorders"))
        if old is not None:
            tcPr.remove(old)
        tcPr.append(tcBorders)


def _add_formatted_runs(
    p: Any,
    text: str,
    *,
    font_name: str = "Times New Roman",
    size_pt: float = 10.0,
    base_bold: bool = False,
    base_italic: bool = False,
    expand_chem: bool = True,
    east_asia: str | None = None,
) -> None:
    """Parse ^[sup], `code` (cleaned), **bold**, *italic*, and rich chemical tokens."""
    # First split by superscript citations ^[1,2] or ^[19–21]
    parts = re.split(r"(\^\[[^\]]+\])", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("^[") and part.endswith("]"):
            sup_txt = part[2:-1]
            r = p.add_run(sup_txt)
            _set_run_font(r, name=font_name, size_pt=size_pt, bold=base_bold, italic=base_italic, east_asia=east_asia)
            r.font.superscript = True
            continue

        # Strip backticks cleanly while keeping content
        cleaned = part.replace("`", "")
        # Handle **bold** and *italic*
        subparts = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", cleaned)
        for sp in subparts:
            if not sp:
                continue
            bold = base_bold
            italic = base_italic
            content = sp
            if sp.startswith("**") and sp.endswith("**") and len(sp) > 4:
                bold = True
                content = sp[2:-2]
            elif sp.startswith("*") and sp.endswith("*") and len(sp) > 2:
                italic = True
                content = sp[1:-1]

            if not expand_chem:
                r = p.add_run(content)
                _set_run_font(r, name=font_name, size_pt=size_pt, bold=bold, italic=italic, east_asia=east_asia)
                continue

            # Expand rich chemical/math tokens
            pattern = "(" + "|".join(re.escape(tok) for tok, _ in _RICH_CHEM_TOKENS) + ")"
            tok_map = dict(_RICH_CHEM_TOKENS)
            chunks = re.split(pattern, content)
            for ch in chunks:
                if not ch:
                    continue
                if ch in tok_map:
                    for sub_s, kind in tok_map[ch]:
                        r = p.add_run(sub_s)
                        it = italic or (kind == "italic")
                        _set_run_font(r, name=font_name, size_pt=size_pt, bold=bold, italic=it, east_asia=east_asia)
                        if kind == "sub":
                            r.font.subscript = True
                        elif kind == "sup":
                            r.font.superscript = True
                else:
                    r = p.add_run(ch)
                    _set_run_font(r, name=font_name, size_pt=size_pt, bold=bold, italic=italic, east_asia=east_asia)


def _check_forbidden(label: str, text: str) -> None:
    for ch in FORBIDDEN_CHARS:
        if ch in text:
            raise ValueError(f"Forbidden character {ch!r} found in {label}: {text!r}")


def _parse_markdown(md_text: str) -> dict[str, Any]:
    lines = [ln.rstrip() for ln in md_text.splitlines()]
    i = 0
    title = ""
    authors = ""
    affiliation = ""
    email = ""
    abstract = ""

    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("# "):
            title = ln[2:].strip()
            i += 1
            break
        i += 1

    header_lines: list[str] = []
    while i < len(lines):
        ln = lines[i].strip()
        if ln == "---":
            i += 1
            break
        if ln:
            header_lines.append(ln)
        i += 1

    abstract_label = "ABSTRACT: "
    for hl in header_lines:
        if hl.startswith("**ABSTRACT:**"):
            abstract_label = "ABSTRACT: "
            abstract = hl[len("**ABSTRACT:**"):].strip()
        elif hl.startswith("**초록:**"):
            abstract_label = "초록: "
            abstract = hl[len("**초록:**"):].strip()
        elif hl.startswith("*E-mail:") or hl.startswith("E-mail:"):
            email = hl.strip("*").strip()
        elif hl.startswith("*") and hl.endswith("*"):
            affiliation = hl.strip("*").strip()
        elif not authors:
            authors = hl

    blocks: list[dict[str, Any]] = []
    while i < len(lines):
        ln = lines[i].strip()
        if not ln:
            i += 1
            continue
        if ln.startswith("## "):
            blocks.append({"type": "h1", "text": ln[3:].strip()})
            i += 1
        elif ln.startswith("### "):
            blocks.append({"type": "h2", "text": ln[4:].strip()})
            i += 1
        elif (ln.startswith("**Figure ") or ln.startswith("**그림 ")) and ".**" in ln:
            idx_dot = ln.index(".**")
            fig_hdr = ln[2:idx_dot + 1]  # Figure N. / 그림 N.
            fig_num = int(re.search(r"(?:Figure|그림)\s+(\d+)", fig_hdr).group(1))
            cap = ln[idx_dot + 3:].strip()
            blocks.append({"type": "figure", "num": fig_num, "label": fig_hdr, "caption": cap})
            i += 1
        elif (ln.startswith("**Table ") or ln.startswith("**표 ")) and "**" in ln[2:]:
            cap_full = ln.strip("*").strip()
            i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                raw_row = lines[i].strip().strip("|")
                cells = [c.strip() for c in raw_row.split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            blocks.append({"type": "table", "caption": cap_full, "rows": rows})
        elif ln.startswith("`rho(r) = data(r) / V_cell`"):
            blocks.append({"type": "equation", "num": "1"})
            i += 1
        elif re.match(r"^\(\d+\)\s+", ln):
            blocks.append({"type": "ref", "text": ln})
            i += 1
        else:
            blocks.append({"type": "para", "text": ln})
            i += 1

    return {
        "title": title,
        "authors": authors,
        "affiliation": affiliation,
        "email": email,
        "abstract_label": abstract_label,
        "abstract": abstract,
        "blocks": blocks,
    }


def _add_p_spacing(p: Any, *, before_pt: float = 0.0, after_pt: float = 0.0, indent_in: float = 0.0, line_spacing: float = 1.0, align: Any = WD_ALIGN_PARAGRAPH.LEFT, keep_with_next: bool = False) -> None:
    pf = p.paragraph_format
    pf.space_before = Pt(before_pt)
    pf.space_after = Pt(after_pt)
    pf.first_line_indent = Inches(indent_in)
    pf.line_spacing = line_spacing
    pf.keep_with_next = keep_with_next
    p.alignment = align


def build_docx(md_path: Path, fig_dir: Path, out_docx: Path, *, east_asia_font: str | None = None) -> None:
    md_text = md_path.read_text(encoding="utf-8")
    parsed = _parse_markdown(md_text)
    is_korean = parsed.get("abstract_label") == "초록: "
    ea_font = east_asia_font or ("Malgun Gothic" if is_korean else None)
    body_pt = 9.0 if is_korean else 10.0
    cap_pt = 8.5 if is_korean else 9.0

    # Strict punctuation check (Word.md §2) on everything except REFERENCES
    _check_forbidden("title", parsed["title"])
    _check_forbidden("authors", parsed["authors"])
    _check_forbidden("affiliation", parsed["affiliation"])
    _check_forbidden("email", parsed["email"])
    _check_forbidden("abstract", parsed["abstract"])
    for b in parsed["blocks"]:
        if b["type"] == "ref":
            continue
        if b["type"] == "table":
            _check_forbidden("table caption", b["caption"])
            for row in b["rows"]:
                for cell in row:
                    _check_forbidden("table cell", cell)
        elif b["type"] == "figure":
            _check_forbidden("figure caption", b["caption"])
        elif "text" in b:
            _check_forbidden(b["type"], b["text"])

    doc = Document()
    sec0 = doc.sections[0]
    _configure_page(sec0)
    _set_section_columns(sec0, 1)

    # 1-column Title / Authors / Affiliation / Abstract
    p_title = doc.add_paragraph()
    _add_p_spacing(p_title, after_pt=4.0)
    _add_formatted_runs(p_title, parsed["title"], font_name="Arial", size_pt=15.0 if is_korean else 16.0, base_bold=True, expand_chem=False, east_asia=ea_font)

    p_auth = doc.add_paragraph()
    _add_p_spacing(p_auth, after_pt=2.0)
    _add_formatted_runs(p_auth, parsed["authors"], font_name="Arial", size_pt=10.0, expand_chem=False, east_asia=ea_font)

    p_aff = doc.add_paragraph()
    _add_p_spacing(p_aff, after_pt=1.0)
    _add_formatted_runs(p_aff, parsed["affiliation"], font_name="Times New Roman", size_pt=8.0, base_italic=not is_korean, expand_chem=False, east_asia=ea_font)

    p_mail = doc.add_paragraph()
    _add_p_spacing(p_mail, after_pt=6.0)
    _add_formatted_runs(p_mail, parsed["email"], font_name="Times New Roman", size_pt=8.0, base_italic=True, expand_chem=False, east_asia=ea_font)

    p_abs = doc.add_paragraph()
    _add_p_spacing(p_abs, after_pt=8.0, line_spacing=1.08 if is_korean else 1.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    r_abs_lbl = p_abs.add_run(parsed.get("abstract_label", "ABSTRACT: "))
    _set_run_font(r_abs_lbl, name="Times New Roman", size_pt=cap_pt, bold=True, east_asia=ea_font)
    _add_formatted_runs(p_abs, parsed["abstract"], font_name="Times New Roman", size_pt=cap_pt, east_asia=ea_font)

    # Start 2-column body section
    sec_body = doc.add_section(WD_SECTION.CONTINUOUS)
    _configure_page(sec_body)
    _set_section_columns(sec_body, 2, space_in=0.5)
    in_two_col = True
    in_refs = False

    def _ensure_cols(n_cols: int) -> None:
        nonlocal in_two_col
        if n_cols == 2 and not in_two_col:
            s = doc.add_section(WD_SECTION.CONTINUOUS)
            _configure_page(s)
            _set_section_columns(s, 2, space_in=0.5)
            in_two_col = True
        elif n_cols == 1 and in_two_col:
            s = doc.add_section(WD_SECTION.CONTINUOUS)
            _configure_page(s)
            _set_section_columns(s, 1)
            in_two_col = False

    for b in parsed["blocks"]:
        btype = b["type"]
        if btype == "h1":
            _ensure_cols(2)
            in_refs = b["text"].upper() in ("REFERENCES", "참고문헌")
            p = doc.add_paragraph()
            _add_p_spacing(p, before_pt=8.0, after_pt=2.0, keep_with_next=True)
            _add_formatted_runs(p, b["text"].upper(), font_name="Arial", size_pt=10.0, base_bold=True, expand_chem=False, east_asia=ea_font)
        elif btype == "h2":
            _ensure_cols(2)
            p = doc.add_paragraph()
            _add_p_spacing(p, before_pt=6.0, after_pt=1.0, keep_with_next=True)
            _add_formatted_runs(p, b["text"], font_name="Arial", size_pt=9.5 if is_korean else 10.0, base_bold=True, expand_chem=False, east_asia=ea_font)
        elif btype == "equation":
            _ensure_cols(2)
            p = doc.add_paragraph()
            _add_p_spacing(p, before_pt=4.0, after_pt=4.0)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(1.625), WD_TAB_ALIGNMENT.CENTER)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(3.25), WD_TAB_ALIGNMENT.RIGHT)
            p.add_run("\t")
            for s_txt, is_it, is_sub in [
                ("\u03c1", True, False),
                ("(", False, False),
                ("r", True, False),
                (") = ", False, False),
                ("data", True, False),
                ("(", False, False),
                ("r", True, False),
                (") / ", False, False),
                ("V", True, False),
                ("cell", False, True),
            ]:
                r = p.add_run(s_txt)
                _set_run_font(r, name="Times New Roman", size_pt=10.0, italic=is_it)
                if is_sub:
                    r.font.subscript = True
            r_num = p.add_run(f"\t({b['num']})")
            _set_run_font(r_num, name="Times New Roman", size_pt=10.0)
        elif btype == "figure":
            _ensure_cols(1)
            fig_path = fig_dir / FIGURE_FILES[b["num"]]
            p_img = doc.add_paragraph()
            _add_p_spacing(p_img, before_pt=6.0, after_pt=3.0, align=WD_ALIGN_PARAGRAPH.CENTER, keep_with_next=True)
            p_img.add_run().add_picture(str(fig_path), width=Inches(7.0))

            p_cap = doc.add_paragraph()
            _add_p_spacing(p_cap, before_pt=0.0, after_pt=8.0, line_spacing=1.08 if is_korean else 1.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            p_cap.paragraph_format.keep_together = True
            r_lbl = p_cap.add_run(b["label"] + " ")
            _set_run_font(r_lbl, name="Times New Roman", size_pt=cap_pt, bold=True, east_asia=ea_font)
            _add_formatted_runs(p_cap, b["caption"], font_name="Times New Roman", size_pt=cap_pt, east_asia=ea_font)
            _ensure_cols(2)
        elif btype == "table":
            _ensure_cols(1)
            cap_str = b["caption"]
            m_tbl = re.match(r"^((?:Table|표)\s+\d+\.)\s*(.*)$", cap_str)
            p_tcap = doc.add_paragraph()
            _add_p_spacing(p_tcap, before_pt=6.0, after_pt=3.0, line_spacing=1.08 if is_korean else 1.0, keep_with_next=True)
            if m_tbl:
                r_tl = p_tcap.add_run(m_tbl.group(1) + " ")
                _set_run_font(r_tl, name="Times New Roman", size_pt=cap_pt, bold=True, east_asia=ea_font)
                _add_formatted_runs(p_tcap, m_tbl.group(2), font_name="Times New Roman", size_pt=cap_pt, east_asia=ea_font)
            else:
                _add_formatted_runs(p_tcap, cap_str, font_name="Times New Roman", size_pt=cap_pt, base_bold=True, east_asia=ea_font)

            rows = b["rows"]
            ncols = len(rows[0])
            table = doc.add_table(rows=len(rows), cols=ncols)
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = False
            # Custom tailored column widths per table column count for zero mid-word wrapping
            if ncols == 11:
                widths_in = [0.80, 0.50, 0.62, 0.64, 0.68, 0.54, 0.54, 0.62, 0.56, 0.68, 0.82]
                col_widths = [Inches(w) for w in widths_in]
            elif ncols == 10:
                widths_in = [0.92, 0.54, 0.70, 0.72, 0.78, 0.60, 0.64, 0.74, 0.62, 0.74]
                col_widths = [Inches(w) for w in widths_in]
            elif ncols == 7:
                widths_in = [1.08, 1.24, 0.84, 0.94, 0.88, 0.96, 1.06]
                col_widths = [Inches(w) for w in widths_in]
            elif ncols == 6:
                widths_in = [1.55, 1.45, 1.05, 1.05, 0.75, 1.15]
                col_widths = [Inches(w) for w in widths_in]
            elif ncols == 5:
                widths_in = [2.50, 0.90, 1.15, 1.15, 1.30]
                col_widths = [Inches(w) for w in widths_in]
            elif ncols == 4:
                w0 = 2.35
                w_rest = (7.0 - w0) / (ncols - 1)
                col_widths = [Inches(w0)] + [Inches(w_rest)] * (ncols - 1)
            else:
                col_widths = [Inches(7.0 / ncols)] * ncols

            for r_i, row_vals in enumerate(rows):
                trPr = table.rows[r_i]._tr.get_or_add_trPr()
                trPr.append(OxmlElement("w:cantSplit"))
                keep_next = r_i < len(rows) - 1
                for c_i, cell_val in enumerate(row_vals):
                    cell = table.cell(r_i, c_i)
                    cell.width = col_widths[c_i]
                    tcPr = cell._tc.get_or_add_tcPr()
                    tcMar = parse_xml(
                        f'<w:tcMar {nsdecls("w")}>'
                        '  <w:top w:w="32" w:type="dxa"/>'
                        '  <w:bottom w:w="32" w:type="dxa"/>'
                        '  <w:left w:w="50" w:type="dxa"/>'
                        '  <w:right w:w="50" w:type="dxa"/>'
                        "</w:tcMar>"
                    )
                    old_m = tcPr.find(qn("w:tcMar"))
                    if old_m is not None:
                        tcPr.remove(old_m)
                    tcPr.append(tcMar)

                    p_c = cell.paragraphs[0]
                    _add_p_spacing(p_c, before_pt=0.0, after_pt=0.0, line_spacing=1.04 if is_korean else 1.0, keep_with_next=keep_next)
                    tbl_pt = (6.4 if ncols >= 11 else (7.0 if ncols >= 10 else (7.3 if ncols >= 7 else 7.6))) if is_korean else (6.8 if ncols >= 11 else (7.3 if ncols >= 10 else (7.8 if ncols >= 7 else 8.0)))
                    _add_formatted_runs(p_c, cell_val, font_name="Times New Roman", size_pt=tbl_pt, base_bold=(r_i == 0), east_asia=ea_font)
            _set_table_acs_borders(table)

            # Optional table footnote lines immediately following table starting with `Note:` or `*`
            p_sp = doc.add_paragraph()
            _add_p_spacing(p_sp, before_pt=0.0, after_pt=6.0)
            _ensure_cols(2)
        elif btype == "ref":
            _ensure_cols(2)
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_before = Pt(0.0)
            pf.space_after = Pt(2.0)
            pf.left_indent = Inches(0.22)
            pf.first_line_indent = Inches(-0.22)
            pf.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            _add_formatted_runs(p, b["text"], font_name="Times New Roman", size_pt=8.5, expand_chem=False, east_asia=ea_font)
        elif btype == "para":
            _ensure_cols(2)
            p = doc.add_paragraph()
            is_author_info_line = (
                b["text"].startswith("**Corresponding Author**")
                or b["text"].startswith("**Author**")
                or b["text"].startswith("**Notes**")
                or b["text"].startswith("**교신 저자**")
                or b["text"].startswith("**저자**")
                or b["text"].startswith("**이해충돌 선언**")
                or b["text"].startswith("Joonhee Kang,")
                or b["text"].startswith("Huiyeol Lee,")
                or b["text"].startswith("The authors declare")
                or b["text"].startswith("강준희,")
                or b["text"].startswith("이휘열,")
                or b["text"].startswith("저자들은")
            )
            indent = 0.0 if (in_refs or is_author_info_line) else 0.2
            _add_p_spacing(p, before_pt=0.0, after_pt=2.0 if is_korean else 0.0, indent_in=indent, line_spacing=1.10 if is_korean else 1.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            _add_formatted_runs(p, b["text"], font_name="Times New Roman", size_pt=body_pt, east_asia=ea_font)

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    print(f"Built ACS JCIM manuscript -> {out_docx}")


def export_docx_to_pdf(docx_path: Path, pdf_path: Path) -> bool:
    """Export a .docx file to PDF via Microsoft Word COM on Windows (returns True on success)."""
    if sys.platform != "win32":
        print(f"Skipping Word COM PDF export on non-Windows platform ({sys.platform}).")
        return False
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    src = str(docx_path.resolve()).replace("'", "''")
    dst = str(pdf_path.resolve()).replace("'", "''")
    ps_cmd = (
        "$ErrorActionPreference = 'Stop'; "
        "$word = New-Object -ComObject Word.Application; "
        "$word.Visible = $false; "
        "try { "
        f"  $doc = $word.Documents.Open('{src}', $false, $true); "
        f"  $doc.ExportAsFixedFormat('{dst}', 17); "
        "  $doc.Close($false); "
        "} finally { $word.Quit() }"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0:
        print(f"Word COM PDF export failed: {proc.stderr.strip()}", file=sys.stderr)
        return False
    print(f"Exported PDF -> {pdf_path}")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build ACS JCIM Application Note .docx (and optional Korean PDF).")
    parser.add_argument("--md", type=Path, default=REPO_ROOT / "paper" / "manuscript.md")
    parser.add_argument("--md-ko", type=Path, default=REPO_ROOT / "paper" / "manuscript_ko.md")
    parser.add_argument("--figures", type=Path, default=REPO_ROOT / "paper" / "figures")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "paper" / "2026.12.09_ATMOS_JCIM_Manuscript.docx")
    parser.add_argument("--out-kr-pdf", type=Path, default=None, help="Output Korean PDF path (default: <out stem>_KR.pdf)")
    parser.add_argument("--no-kr-pdf", action="store_true", help="Skip Korean PDF generation")
    args = parser.parse_args(argv)
    build_docx(args.md, args.figures, args.out)
    if not args.no_kr_pdf and args.md_ko.is_file():
        kr_pdf = args.out_kr_pdf or args.out.with_name(args.out.stem + "_KR.pdf")
        with tempfile.TemporaryDirectory(prefix="atmos_kr_docx_") as td:
            tmp_docx = Path(td) / (args.out.stem + "_KR.docx")
            build_docx(args.md_ko, args.figures, tmp_docx)
            export_docx_to_pdf(tmp_docx, kr_pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
