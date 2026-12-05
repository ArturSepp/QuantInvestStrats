"""Render the portable QIS guide from its handbook source. Requires Python-Markdown."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/signal_report_statistics.md"
PACKAGED = ROOT / "src/qis/plots/derived/signal_report_statistics.html"


def render():
    """Use the handbook headings as fragment IDs and add offline navigation."""
    from markdown import Markdown

    source = SOURCE.read_text(encoding="utf-8").split("---\n", 2)[-1]
    md = Markdown(extensions=["toc", "tables", "fenced_code"])
    body = md.convert(source).replace(
        'href="signal_diagnostics.md"',
        'href="https://quantinveststrats.readthedocs.io/en/stable/signal_diagnostics.html"',
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Signal report statistics | QIS</title>
<style>
body{{max-width:55rem;margin:auto;padding:1.5rem;font:17px/1.6 Inter,"Segoe UI",sans-serif;
color:#192e3a}}h1,h2{{line-height:1.25}}h2{{margin-top:2rem;border-top:1px solid #cedade;
padding-top:.6rem}}a{{color:#005d77}}summary{{cursor:pointer}}nav{{background:#f0f5f5;
padding:.6rem 1rem}}code{{overflow-wrap:anywhere}}
</style></head><body>
<nav><details><summary>Statistics by topic</summary>{md.toc}</details></nav>
<main>{body}</main></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = render()
    if args.check:
        if PACKAGED.read_text(encoding="utf-8") != content:
            raise SystemExit("Rebuild the offline guide with tools/build_signal_guide.py")
    else:
        PACKAGED.write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
