"""Portable, page-specific HTML links for signal reports written by Matplotlib."""
from functools import lru_cache
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.transforms import Bbox


GUIDE = "signal_report_statistics.html"
STABLE_DOCS = "https://quantinveststrats.readthedocs.io/en/stable"
ONLINE_GUIDE = f"{STABLE_DOCS}/{GUIDE}"
_ONLINE_TOPICS = {
    "net-rank-sleeve": (
        f"{STABLE_DOCS}/portfolio_backtesting.html#rebalancing-and-costs",
        "Online: rebalancing and costs",
    ),
}


def signal_page(fig, topic):
    """Identify the statistics shown by a complete figure, independent of page order."""
    fig.set_url(f"{GUIDE}#{topic}")
    return fig


class _Sections(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        if tag == "h2":
            self.ids.add(dict(attrs)["id"])


@lru_cache(maxsize=1)
def _guide():
    html = Path(__file__).with_name(GUIDE).read_bytes()
    parser = _Sections()
    parser.feed(html.decode("utf-8"))
    # Separate editions can coexist without changing links in older reports.
    name = f"signal_report_statistics-{sha256(html).hexdigest()[:12]}.html"
    return name, html, parser.ids


def _install_guide(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Unexpected statistics guide at {path}")
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _companion_name(html):
    """Derive a safe, relative target from the exact guide bytes embedded by a report."""
    return f"qis-methods-{sha256(html).hexdigest()[:12]}.html"


class SignalPdfPages(PdfPages):
    """Link each figure to Read the Docs and to a shared HTML file beside the PDF."""

    def __init__(self, filename, *, allow_untagged=False, **kwargs):
        super().__init__(filename, **kwargs)
        self._allow_untagged = allow_untagged
        self._directory = Path(filename).parent
        self._guide_written = False

    def savefig(self, figure, *, topic=None, bbox_inches=None, **kwargs):
        """Write a topic supplied by the report writer or by the figure producer."""
        if topic is None:
            url = figure.get_url() if hasattr(figure, "get_url") else None
            if not url or not url.startswith(GUIDE + "#"):
                if self._allow_untagged:
                    # Reports that lay out their own links travel with their HTML content.
                    # Resolve the destination only once the caller chooses a PDF path.
                    html = getattr(figure, "_qis_offline_guide", None)
                    if isinstance(html, bytes):
                        _install_guide(self._directory / _companion_name(html), html)
                    return super().savefig(figure, bbox_inches=bbox_inches, **kwargs)
                raise ValueError("Signal report page has no documentation topic")
            topic = url.partition("#")[2]
        name, html, sections = _guide()
        if topic not in sections:
            raise ValueError(f"Unknown signal documentation topic: {topic}")
        if not self._guide_written:
            _install_guide(self._directory / name, html)
            self._guide_written = True

        width, height = figure.get_size_inches()
        box = bbox_inches if bbox_inches is not None else figure.bbox_inches
        expanded = Bbox.from_extents(box.x0, box.y0 - 21 / 72, box.x1, box.y1)
        points = 72 * box.width
        wide = points >= 235
        offline = "QIS statistics on this page  |  Offline" if wide else "Offline"
        online_url, online_label = _ONLINE_TOPICS.get(topic, (f"{ONLINE_GUIDE}#{topic}", "Online"))
        links = [(10, offline, f"{name}#{topic}"),
                 (188 if wide else 57, online_label, online_url)]
        scale = min(1, points / 100)
        captions = []
        try:
            for offset, label, url in links:
                captions.append(figure.text(
                    (box.x0 + scale * offset / 72) / width, (box.y0 - 11 / 72) / height,
                    label, fontsize=9 * scale, fontfamily="DejaVu Sans", color="#095571",
                    va="center", ha="left", in_layout=False, url=url,
                ))
            super().savefig(figure, bbox_inches=expanded, **kwargs)
        finally:
            for caption in captions:
                caption.remove()
