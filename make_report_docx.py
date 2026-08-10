"""Convert docs/Research_Report.md into the formatted Word deliverable.

Run from the repo root after editing the report or refreshing figures:

    .venv/bin/python make_report_docx.py
"""
import re
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

SRC = "docs/Research_Report.md"  # run from the repo root
DST = "docs/Research_Report.docx"

MATH_MAP = [
    (r"\lfloor", "⌊"), (r"\rfloor", "⌋"), (r"\alpha", "α"), (r"\Delta", "Δ"),
    (r"\le", "≤"), (r"\ge", "≥"), (r"\prod", "∏"), (r"\sum", "∑"),
    (r"\dots", "…"), (r"\times", "×"), (r"\mathbb{1}", "1"), (r"\mid", "|"),
    (r"\rho", "ρ"), (r"\pi", "π"), (r"\approx", "≈"), (r"\rightarrow", "→"),
    (r"\text", ""), (r"\mathbf", ""), (r"\{", "\x00"), (r"\}", "\x01"),
    (r"\operatorname{sign}", "sign"), (r"\operatorname", ""), (r"\ln", "ln"),
    (r"\%", "%"), (r"\,", " "), (r"\in", "∈"),
]

def clean_math(s: str) -> str:
    def repl(m):
        t = m.group(1)
        for a, b in MATH_MAP:
            t = t.replace(a, b)
        t = t.replace("{=}", "=").replace("{+}", "+").replace("{-}", "−")
        t = re.sub(r"_\{([^}]*)\}", r"_\1", t)
        t = re.sub(r"\^\{([^}]*)\}", r"^\1", t)
        t = t.replace("{", "").replace("}", "")
        t = t.replace("\x00", "{").replace("\x01", "}")
        return t
    return re.sub(r"\$([^$]+)\$", repl, s)

def add_runs(par, text):
    # bold / italic inline markup
    pos = 0
    for m in re.finditer(r"(\*\*.+?\*\*|\*[^*]+\*|`[^`]+`)", text):
        if m.start() > pos:
            par.add_run(text[pos:m.start()])
        tok = m.group(0)
        if tok.startswith("**"):
            r = par.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("`"):
            r = par.add_run(tok[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(10)
        else:
            inner = tok[1:-1]
            ipos = 0
            for cm in re.finditer(r"`([^`]+)`", inner):
                if cm.start() > ipos:
                    r = par.add_run(inner[ipos:cm.start()]); r.italic = True
                cr = par.add_run(cm.group(1))
                cr.font.name = "Consolas"; cr.font.size = Pt(10); cr.italic = True
                ipos = cm.end()
            if ipos < len(inner):
                r = par.add_run(inner[ipos:]); r.italic = True
        pos = m.end()
    if pos < len(text):
        par.add_run(text[pos:])

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(12)
st.paragraph_format.line_spacing = 1.5
st.paragraph_format.space_after = Pt(6)
for name, size in [("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 12)]:
    h = doc.styles[name]
    h.font.name = "Times New Roman"
    h.font.size = Pt(size)
    h.font.color.rgb = RGBColor(0, 0, 0)
    h.font.bold = True
lb = doc.styles["List Bullet"]
lb.font.name = "Times New Roman"
lb.font.size = Pt(12)
lb.paragraph_format.line_spacing = 1.5

lines = open(SRC).read().split("\n")
i, n = 0, len(lines)
first_h1 = True
while i < n:
    line = lines[i]
    if line.startswith("$$"):
        # display-math split diagram -> plain centred text
        stripped = line.strip()
        if stripped.endswith("$$") and len(stripped) > 4:
            i += 1  # single-line $$...$$ block
        else:
            i += 1
            while i < n and not lines[i].startswith("$$"):
                i += 1
            i += 1
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = par.add_run("train core 1999–2009  →  calibration 2010–2011  →  validation 2012–2014  →  test 2015–2018")
        r.bold = True
        continue
    if line.strip() == "---":
        i += 1; continue
    img = re.match(r"!\[(.*)\]\((.*)\)", line.strip())
    if img:
        caption, relpath = img.group(1), img.group(2)
        img_path = str((__import__("pathlib").Path(SRC).parent / relpath))
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.add_run().add_picture(img_path, width=Inches(6.1))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(clean_math(re.sub(r"\*\*([^*]+)\*\*", r"\1", caption)))
        r.italic = True; r.font.size = Pt(10)
        i += 1; continue
    if line.startswith("|"):
        rows = []
        while i < n and lines[i].startswith("|"):
            cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c or "-") for c in cells):
                rows.append(cells)
            i += 1
        if rows:
            width = max(len(r) for r in rows)
            table = doc.add_table(rows=len(rows), cols=width)
            table.style = "Table Grid"
            for ri, row in enumerate(rows):
                for ci in range(width):
                    cell = table.cell(ri, ci)
                    cell.paragraphs[0].text = ""
                    txt = clean_math(row[ci]) if ci < len(row) else ""
                    p = cell.paragraphs[0]
                    add_runs(p, txt)
                    for r_ in p.runs:
                        r_.font.size = Pt(10)
                        if ri == 0:
                            r_.bold = True
            doc.add_paragraph()
        continue
    if line.startswith("#"):
        level = len(line) - len(line.lstrip("#"))
        text = clean_math(line.lstrip("#").strip())
        text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
        if level == 1 and first_h1:
            par = doc.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = par.add_run(text); r.bold = True; r.font.size = Pt(18)
            first_h1 = False
        else:
            doc.add_heading(text, level=min(level - 1, 3) if level > 1 else 1)
        i += 1; continue
    if line.strip() == "":
        i += 1; continue
    if line.lstrip().startswith("- "):
        while i < n and lines[i].lstrip().startswith("- "):
            par = doc.add_paragraph(style="List Bullet")
            add_runs(par, clean_math(lines[i].lstrip()[2:].strip()))
            i += 1
        continue
    # merge consecutive non-empty, non-structural lines into one paragraph
    par_lines = []
    while i < n and lines[i].strip() != "" and not lines[i].startswith(("#", "|", "$$")) and lines[i].strip() != "---":
        par_lines.append(lines[i].strip()); i += 1
    text = clean_math(" ".join(par_lines))
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_runs(par, text)

doc.save(DST)
print(f"Saved {DST}")
d = Document(DST)
print(f"paragraphs: {len(d.paragraphs)}, tables: {len(d.tables)}")
