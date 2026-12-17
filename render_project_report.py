import base64
import html
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "PROJECT_REPORT.md"
OUTPUT = ROOT / "PROJECT_REPORT.pdf"
HTML_OUTPUT = ROOT / "PROJECT_REPORT_preview.html"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def inline(text):
    token_re = re.compile(
        r"(`[^`]+`|\[[^\]]+\]\([^)]+\)|\*\*.*?\*\*|__.*?__|~~.*?~~|\*[^*]+\*)"
    )
    result = []
    cursor = 0
    for match in token_re.finditer(text):
        result.append(html.escape(text[cursor:match.start()]))
        value = match.group(0)
        if value.startswith("`"):
            result.append("<code>" + html.escape(value[1:-1]) + "</code>")
        elif value.startswith("["):
            link = re.match(r"\[([^\]]+)\]\(([^)]+)\)", value)
            result.append(
                '<a href="' + html.escape(link.group(2), quote=True) + '">'
                + inline(link.group(1)) + "</a>"
            )
        elif value.startswith(("**", "__")):
            result.append("<strong>" + inline(value[2:-2]) + "</strong>")
        elif value.startswith("~~"):
            result.append("<del>" + inline(value[2:-2]) + "</del>")
        else:
            result.append("<em>" + inline(value[1:-1]) + "</em>")
        cursor = match.end()
    result.append(html.escape(text[cursor:]))
    return "".join(result)


def cells(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def architecture_svg():
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">',
        '<defs><marker id="arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#42627f"/></marker></defs>',
        '<rect width="1200" height="630" rx="18" fill="#f7fafc"/>',
        '<rect x="18" y="18" width="1164" height="188" rx="14" fill="#edf4fa" stroke="#9bb5ca" stroke-width="2"/>',
        '<text x="40" y="49" font-family="Arial,sans-serif" font-size="21" font-weight="700" fill="#16324b">Offline or CLI Training (train_model.py)</text>',
        '<rect x="18" y="222" width="1164" height="390" rx="14" fill="#f0f7f4" stroke="#9ab9aa" stroke-width="2"/>',
        '<text x="40" y="254" font-family="Arial,sans-serif" font-size="21" font-weight="700" fill="#163b2b">Streamlit Web Runtime (app.py &amp; pages/1..5)</text>',
    ]

    def node(x, y, w, h, title, lines, fill):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="#7892a7" stroke-width="1.5"/>')
        parts.append(f'<text x="{x + w / 2}" y="{y + 27}" text-anchor="middle" font-family="Arial,sans-serif" font-size="15" font-weight="700" fill="#17344d">{html.escape(title)}</text>')
        for index, line in enumerate(lines):
            parts.append(f'<text x="{x + w / 2}" y="{y + 50 + index * 18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12.5" fill="#28465f">{html.escape(line)}</text>')

    def arrow(x1, y1, x2, y2, label=None, label_x=None, label_y=None):
        parts.append(f'<path d="M{x1} {y1} L{x2} {y2}" fill="none" stroke="#42627f" stroke-width="2" marker-end="url(#arrow)"/>')
        if label:
            parts.append(f'<text x="{label_x or (x1 + x2) / 2}" y="{label_y or (y1 + y2) / 2 - 7}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10.5" fill="#36556f">{html.escape(label)}</text>')

    top = [
        (38, "UCI Archive ZIP", ["archive.ics.uci.edu"]),
        (272, "Dataset CSV", ["dataset/ai4i2020.csv"]),
        (506, "Canonical training data", ["canonicalize_columns()", "training_frame()"]),
        (740, "sklearn Pipeline", ["ColumnTransformer", "RandomForestClassifier"]),
        (974, "Saved model", ["models/failure_model.joblib"]),
    ]
    for x, title, lines in top:
        node(x, 74, 188, 88, title, lines, "#ffffff")
    for x1, x2, label in [(226, 272, "download"), (460, 506, "read"), (694, 740, "80/20 split"), (928, 974, "joblib.dump")]:
        arrow(x1, 118, x2, 118, label, (x1 + x2) / 2, 104)

    node(40, 294, 190, 84, "User Browser", ["localhost:8501"], "#ffffff")
    node(278, 294, 190, 84, "Streamlit Server", ["HTTP / WebSocket"], "#ffffff")
    node(520, 294, 265, 84, "Application Views", ["Dashboard · Analysis · Prediction", "Monitoring · Reports"], "#ffffff")
    node(838, 294, 155, 84, "Session State", ["prediction_records", "sim_history"], "#ffffff")
    node(40, 468, 190, 84, "Sidebar Upload", ["uploaded CSV or local data"], "#ffffff")
    node(278, 468, 190, 84, "Validate & Canonicalize", ["canonicalize_columns()", "validate_dataset()"], "#ffffff")
    node(520, 468, 265, 84, "In-Memory Model Bundle", ["_load_model_cached"], "#ffffff")
    node(838, 468, 155, 84, "Browser Downloads", ["CSV / TXT"], "#ffffff")
    arrow(230, 336, 278, 336, "HTTP / WS", 254, 324)
    arrow(468, 336, 520, 336)
    arrow(785, 336, 838, 336, "session data", 812, 324)
    arrow(230, 510, 278, 510)
    arrow(468, 510, 520, 510)
    arrow(650, 468, 650, 378, "inference", 687, 426)
    arrow(785, 336, 838, 510, "download_button", 842, 421)
    arrow(1068, 162, 900, 468, "load cached", 1030, 330)
    parts.append("</svg>")
    return "".join(parts)


def markdown_to_html(markdown):
    lines = markdown.splitlines()
    headings = []
    body = []
    counters = {}
    i = 0
    list_type = None

    def close_list():
        nonlocal list_type
        if list_type:
            body.append("</" + list_type + ">")
            list_type = None

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            close_list()
            i += 1
            continue
        if stripped.startswith("```"):
            close_list()
            language = stripped[3:].strip().lower()
            i += 1
            code = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            if language == "mermaid":
                diagram = base64.b64encode(architecture_svg().encode("utf-8")).decode("ascii")
                body.append('<figure class="diagram"><img alt="Rendered architecture and data-flow diagram" src="data:image/svg+xml;base64,' + diagram + '"><figcaption>Application architecture and data flow</figcaption></figure>')
            else:
                body.append('<pre><code>' + html.escape("\n".join(code)) + "</code></pre>")
            i += 1
            continue
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:|-]+\|?\s*$", lines[i + 1]):
            close_list()
            headers = cells(line)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(cells(lines[i]))
                i += 1
            body.append('<div class="table-wrap"><table><thead><tr>')
            body.extend("<th>" + inline(cell) + "</th>" for cell in headers)
            body.append("</tr></thead><tbody>")
            for row in rows:
                body.append("<tr>")
                for index in range(len(headers)):
                    body.append("<td>" + inline(row[index] if index < len(row) else "") + "</td>")
                body.append("</tr>")
            body.append("</tbody></table></div>")
            continue
        heading = re.match(r"^(#{2,6})\s+(.+?)\s*#*\s*$", stripped)
        if heading:
            close_list()
            level = len(heading.group(1))
            title = heading.group(2)
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
            counters[slug] = counters.get(slug, 0) + 1
            anchor = slug + (("-" + str(counters[slug])) if counters[slug] > 1 else "")
            body.append(f'<h{level} id="{anchor}">' + inline(title) + f"</h{level}>")
            if level == 2:
                headings.append((title, anchor))
            i += 1
            continue
        if stripped.startswith(">"):
            close_list()
            quote = stripped[1:].strip()
            body.append('<blockquote><p>' + inline(quote) + "</p></blockquote>")
            i += 1
            continue
        if re.match(r"^\s*(---+|\*\*\*+|___+)\s*$", stripped):
            close_list()
            body.append("<hr>")
            i += 1
            continue
        item = re.match(r"^(\s*)([-*+]|\d+\.)\s+(.+)$", line)
        if item:
            kind = "ol" if item.group(2).endswith(".") else "ul"
            if list_type != kind:
                close_list()
                body.append("<" + kind + ">")
                list_type = kind
            depth = len(item.group(1).expandtabs(4)) // 2
            body.append(f'<li style="margin-left:{depth * 1.25}em">' + inline(item.group(3)) + "</li>")
            i += 1
            continue
        close_list()
        body.append("<p>" + inline(stripped) + "</p>")
        i += 1

    close_list()
    toc = '<nav class="toc"><h1>Contents</h1><ol>'
    toc += "".join(f'<li><a href="#{anchor}">{inline(title)}</a></li>' for title, anchor in headings)
    toc += "</ol></nav>"
    return toc + '<main class="report">' + "\n".join(body) + "</main>"


def main():
    markdown = SOURCE.read_text(encoding="utf-8")
    title_match = re.search(r"^#\s+(.+)$", markdown, re.MULTILINE)
    title = title_match.group(1) if title_match else "Project Report"
    body = re.sub(r"^#\s+.+\n+", "", markdown, count=1)
    rendered = markdown_to_html(body)
    document = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>""" + html.escape(title) + """</title><style>
@page { size: A4; margin: 17mm 16mm 19mm; @bottom-center { content: counter(page); font: 9pt Arial, sans-serif; color: #64748b; } }
@page :first { @bottom-center { content: none; } }
* { box-sizing: border-box; }
html { font-family: Arial, "Segoe UI", sans-serif; color: #1d2939; font-size: 9pt; line-height: 1.42; }
body { margin: 0; }
.cover { height: 258mm; page-break-after: always; display: flex; flex-direction: column; justify-content: center; padding: 18mm; color: #f8fafc; background: linear-gradient(145deg,#102438,#184e70 65%,#16849b); }
.cover .eyebrow { text-transform: uppercase; letter-spacing: 2.2px; color: #9de3e5; font-size: 10pt; font-weight: bold; }
.cover h1 { font-size: 32pt; line-height: 1.12; margin: 16mm 0 7mm; color: white; }
.cover .subtitle { font-size: 15pt; line-height: 1.4; max-width: 145mm; color: #d7e8f4; }
.cover .rule { width: 35mm; height: 2px; background: #64d5d4; margin: 8mm 0; }
.cover .meta { font-size: 10pt; color: #d7e8f4; }
.toc { page-break-after: always; }
.toc h1 { color: #123954; font-size: 22pt; border-bottom: 2px solid #21a6aa; padding-bottom: 5px; }
.toc ol { padding-left: 1.5em; columns: 1; }
.toc li { margin: 0 0 6px; padding-left: 3px; break-inside: avoid; }
a { color: #12668a; text-decoration: none; }
.report { overflow-wrap: anywhere; }
.report h2 { font-size: 16pt; line-height: 1.2; color: #123954; margin: 17pt 0 8pt; padding-bottom: 4pt; border-bottom: 1.4px solid #30a8ad; break-after: avoid; }
.report h3 { font-size: 11.5pt; color: #1c5975; margin: 12pt 0 5pt; break-after: avoid; }
.report h4,.report h5,.report h6 { color: #1c5975; break-after: avoid; }
.report p { margin: 4pt 0 7pt; widows: 2; orphans: 2; }
.report ul,.report ol { margin: 3pt 0 8pt; padding-left: 1.5em; }
.report li { margin: 2pt 0; padding-left: 1pt; }
.report li p { margin: 0; }
blockquote { margin: 6pt 0 10pt; padding: 5pt 9pt; border-left: 3px solid #239da5; background: #f1f7fa; color: #31475b; }
.table-wrap { width: 100%; margin: 7pt 0 10pt; }
table { border-collapse: collapse; table-layout: fixed; width: 100%; font-size: 7.1pt; line-height: 1.25; }
th,td { border: 0.6px solid #cbd5df; padding: 4px 4.5px; vertical-align: top; overflow-wrap: anywhere; word-break: normal; }
th { background: #e8f1f6; color: #163d56; font-weight: bold; }
tr { break-inside: avoid; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word; background: #f3f6f9; border: 0.6px solid #d5dee7; border-radius: 4px; padding: 7pt; font: 7.4pt/1.32 Consolas, "Courier New", monospace; margin: 6pt 0 10pt; }
code { font: 0.9em Consolas, "Courier New", monospace; background: #f1f4f7; padding: 0 2px; overflow-wrap: anywhere; }
pre code { padding: 0; background: transparent; }
strong { color: #152f43; }
hr { border: 0; border-top: 1px solid #cbd5df; margin: 10pt 0; }
.diagram { margin: 8pt 0 12pt; text-align: center; break-inside: avoid; }
.diagram img { width: 100%; height: auto; max-height: 145mm; object-fit: contain; }
.diagram figcaption { color: #596c7a; font-size: 8pt; font-style: italic; margin-top: 4px; }
@media screen { body { max-width: 210mm; margin: auto; padding: 18mm; } .cover { min-height: 258mm; } }
</style></head><body>
<section class="cover"><div class="eyebrow">Industrial Machine Intelligence</div><h1>""" + html.escape(title) + """</h1><div class="rule"></div><div class="subtitle">Technical project report</div><p class="meta">Architecture · Data · Machine Learning · Verification</p></section>
""" + rendered + """</body></html>"""
    HTML_OUTPUT.write_text(document, encoding="utf-8")
    profile = ROOT / ".pdf-render-profile"
    subprocess.run(
        [str(EDGE), "--headless", "--disable-gpu", "--no-first-run",
         "--no-default-browser-check", "--disable-extensions",
         "--user-data-dir=" + str(profile), "--print-to-pdf=" + str(OUTPUT),
         "--no-pdf-header-footer", HTML_OUTPUT.as_uri()],
        check=True, timeout=180, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    print(f"PDF created: {OUTPUT}")
    print(f"Preview HTML: {HTML_OUTPUT}")
    print(f"Contents entries: {len(re.findall(r'<li><a href=', rendered))}")
    print(f"PDF bytes: {OUTPUT.stat().st_size}")


if __name__ == "__main__":
    main()
