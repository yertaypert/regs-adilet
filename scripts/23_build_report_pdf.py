#!/usr/bin/env python3
"""Render REPORT.md to REPORT.pdf via HTML and LibreOffice."""
from __future__ import annotations

import base64
import mimetypes
import re
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "REPORT.md"
HTML = ROOT / "REPORT.html"
PDF = ROOT / "REPORT.pdf"

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10.5pt;
       line-height: 1.42; color: #111827; max-width: 100%; }
h1 { font-size: 20pt; margin: 0 0 6pt 0; }
h2 { font-size: 15pt; margin: 18pt 0 6pt 0; border-bottom: 1px solid #cbd5e1;
     padding-bottom: 3pt; }
h3 { font-size: 12pt; margin: 13pt 0 4pt 0; }
p { margin: 4pt 0 7pt 0; text-align: justify; orphans: 2; widows: 2; }
h2, h3 { page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 7pt 0 10pt 0;
        font-size: 8.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #94a3b8; padding: 2pt 3pt; vertical-align: top; }
td:first-child, th:first-child { white-space: nowrap; }
table.main-results { table-layout: fixed; font-size: 7.5pt; }
table.main-results th, table.main-results td { padding: 1.5pt 2pt; }
table.main-results th:nth-child(1), table.main-results td:nth-child(1) { width: 23%; }
table.main-results th:nth-child(2), table.main-results td:nth-child(2) { width: 10%; white-space: nowrap; }
table.main-results th:nth-child(3), table.main-results td:nth-child(3) { width: 35%; }
table.main-results th:nth-child(4), table.main-results td:nth-child(4) { width: 12%; }
table.main-results th:nth-child(5), table.main-results td:nth-child(5) { width: 20%; }
th { background: #e2e8f0; text-align: left; }
img { max-width: 92%; height: auto; display: block; margin: 8pt auto; }
code { background: #f1f5f9; padding: 1pt 3pt; border-radius: 2pt;
       font-family: "DejaVu Sans Mono", monospace; font-size: 9pt; }
pre { background: #f1f5f9; padding: 7pt; border-radius: 3pt; overflow-x: auto;
      font-size: 8.5pt; }
blockquote { border-left: 3px solid #94a3b8; margin-left: 0; padding-left: 9pt;
             color: #334155; }
a { color: #1d4ed8; text-decoration: none; }
ul, ol { margin: 4pt 0 7pt 18pt; }
"""


def embed_images(html: str) -> str:
    """Inline local images so LibreOffice does not need a base URL."""
    def replace(match: re.Match[str]) -> str:
        source = match.group(1)
        if source.startswith(("http://", "https://", "data:")):
            return match.group(0)
        path = (ROOT / source).resolve()
        if not path.is_file():
            print(f"WARNING: image not found: {source}", file=sys.stderr)
            return match.group(0)
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'src="data:{mime};base64,{encoded}"'

    return re.sub(r'src="([^"]+)"', replace, html)


def main() -> int:
    if not MD.is_file():
        print(f"ERROR: {MD} not found", file=sys.stderr)
        return 2
    body = markdown.markdown(
        MD.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code", "sane_lists", "toc"],
    )
    body = re.sub(
        r"<table>(?:(?!</table>).)*?Macro-F1 \(95% CI\).*?</table>",
        lambda match: match.group(0).replace("<table>", '<table class="main-results">', 1),
        body,
        flags=re.S,
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Adilet NLP report</title>
<style>{CSS}</style></head><body>{body}</body></html>"""
    html = embed_images(html)
    HTML.write_text(html, encoding="utf-8")

    profile = "file:///tmp/opencode/lo_profile"
    command = [
        "soffice", "--headless", f"-env:UserInstallation={profile}",
        "--convert-to", "pdf", "--outdir", str(ROOT), str(HTML),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        return result.returncode
    if not PDF.is_file():
        print("ERROR: PDF was not produced", file=sys.stderr)
        return 1
    print(f"Saved {PDF} ({PDF.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
