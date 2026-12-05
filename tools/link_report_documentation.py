r"""Add page-specific links to a local HTML guide in a copy of a report PDF.

Requires pypdf and reportlab. For example, with the HTML guide beside the output::

    python tools/link_report_documentation.py original.pdf linked/report.pdf \
        --guide linked/signal_report_statistics.html \
        --pages 1=pooled-futures-predictability --pages 2=futures-return-quintiles

Ranges are inclusive and one-based. Supply exactly one section for every page.
"""

import argparse
import os
from functools import lru_cache
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote


class AnchorParser(HTMLParser):
    """Collect the actual element IDs in the rendered guide."""

    def __init__(self):
        super().__init__()
        self.anchors = set()

    def handle_starttag(self, tag, attrs):
        anchor = dict(attrs).get("id")
        if anchor:
            self.anchors.add(anchor)


def page_sections(specifications, page_count, anchors):
    """Resolve inclusive page ranges against the PDF and rendered HTML."""
    sections = {}
    for spec in specifications:
        interval, _, anchor = spec.partition("=")
        if anchor not in anchors:
            raise ValueError(f"Missing HTML section in {spec!r}")
        first, separator, last = interval.partition("-")
        start = int(first)
        stop = int(last) if separator else start
        if not 1 <= start <= stop <= page_count:
            raise ValueError(f"Page range outside 1–{page_count}: {interval}")
        for number in range(start, stop + 1):
            if number in sections:
                raise ValueError(f"Page {number} has two documentation targets")
            sections[number] = anchor
    missing = sorted(set(range(1, page_count + 1)) - sections.keys())
    if missing:
        raise ValueError(f"Missing documentation for pages {missing}")
    return sections


FOOTER_HEIGHT = 21
LABEL = "QIS documentation  |  Statistics on this page"


@lru_cache(maxsize=32)
def footer(width):
    """Draw an external link caption in its own strip, below the original figure."""
    from pypdf import PdfReader
    from reportlab.pdfgen.canvas import Canvas

    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(width, FOOTER_HEIGHT))
    canvas.setFillColorRGB(1, 1, 1)
    canvas.rect(0, 0, width, FOOTER_HEIGHT, stroke=0, fill=1)
    canvas.setStrokeColorRGB(.8, .84, .85)
    canvas.line(0, FOOTER_HEIGHT - 1.5, width, FOOTER_HEIGHT - 1.5)
    canvas.setFont("Helvetica", 9)
    canvas.setFillColorRGB(.04, .29, .40)
    canvas.drawString(10, 6, LABEL)
    end = 10 + canvas.stringWidth(LABEL, "Helvetica", 9)
    canvas.setStrokeColorRGB(.04, .29, .40)
    canvas.setLineWidth(.4)
    canvas.line(10, 4.5, end, 4.5)
    canvas.save()
    return PdfReader(stream).pages[0], end


def link_report(source, output, guide, specifications):
    """Write a linked copy after validating all page ranges and HTML fragments."""
    from pypdf import PdfWriter
    from pypdf.annotations import Link
    from pypdf.generic import RectangleObject

    if source.resolve() == output.resolve():
        raise ValueError("Choose an output distinct from the original PDF")
    parser = AnchorParser()
    parser.feed(guide.read_text(encoding="utf-8"))
    parser.close()
    relative = Path(os.path.relpath(guide.resolve(), output.parent.resolve())).as_posix()
    writer = PdfWriter(clone_from=source)
    try:
        sections = page_sections(specifications, len(writer.pages), parser.anchors)
        for number, page in enumerate(writer.pages, 1):
            if page.rotation:
                raise ValueError(f"Page {number} has a rotated coordinate system")
            left, bottom, right, top = map(float, page.cropbox)
            strip, end = footer(right - left)
            y = bottom - FOOTER_HEIGHT
            media = page.mediabox
            page.mediabox = RectangleObject((media.left, min(float(media.bottom), y),
                                             media.right, media.top))
            page.cropbox = RectangleObject((left, y, right, top))
            page.merge_translated_page(strip, left, y)
            url = f"{quote(relative)}#{quote(sections[number])}"
            writer.add_annotation(number - 1, Link(rect=(left + 7, y + 1, left + end + 3,
                                                        bottom - 2), url=url))
        with NamedTemporaryFile(dir=output.parent, delete=False, suffix=".pdf") as handle:
            temporary = Path(handle.name)
        try:
            writer.write(temporary)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    finally:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--guide", type=Path, required=True)
    parser.add_argument("--pages", action="append", required=True, metavar="FIRST[-LAST]=ID")
    args = parser.parse_args()
    link_report(args.source, args.output, args.guide, args.pages)


if __name__ == "__main__":
    main()
