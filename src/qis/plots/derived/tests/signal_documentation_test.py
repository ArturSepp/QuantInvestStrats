"""Check the actual annotations produced by the standard and signal PDF writers."""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from qis.file_utils import save_figs_to_pdf
from qis.plots.derived.signal_documentation import SignalPdfPages, signal_page


def test_signal_links_follow_the_figures_and_preserve_plain_pages(tmp_path):
    first = signal_page(plt.figure(), "per-asset-ic-and-beta")
    second = signal_page(plt.figure(), "minimum-history-sensitivity")
    payoff = signal_page(plt.figure(), "dated-signal-payoff")
    plain = plt.figure()
    try:
        path = save_figs_to_pdf(
            {"plain": plain, "second": second, "missing": None, "first": first,
             "payoff": payoff, "again": first},
            "report", local_path=str(tmp_path), add_current_date=False,
        )
        assert not first.texts and not second.texts
        guide, = tmp_path.glob("*.html")
        html = guide.read_text(encoding="utf-8")
        # Matplotlib writes the /URI actions outside the compressed drawing streams.
        urls = re.findall(rb"/URI\s*\(([^)]*)\)", Path(path).read_bytes())
        expected = ["minimum-history-sensitivity", "per-asset-ic-and-beta",
                    "dated-signal-payoff", "per-asset-ic-and-beta"]
        online = "https://quantinveststrats.readthedocs.io/en/stable/signal_report_statistics.html"
        assert [url.decode() for url in urls] == [
            f"{base}#{part}" for part in expected for base in (guide.name, online)
        ]
        for part in set(expected):
            assert f'id="{part}"' in html
    finally:
        for fig in (first, second, payoff, plain):
            plt.close(fig)


def test_signal_writer_requires_a_defined_topic(tmp_path):
    fig = plt.figure()
    try:
        with SignalPdfPages(tmp_path / "report.pdf") as pdf:
            with pytest.raises(ValueError, match="no documentation topic"):
                pdf.savefig(fig)
            with pytest.raises(ValueError, match="Unknown signal"):
                pdf.savefig(fig, topic="absent")
            pdf.savefig(fig, topic="rank-attribution")
            assert pdf.get_pagecount() == 1
    finally:
        plt.close(fig)


def test_net_rank_sleeve_links_to_its_offline_definition_and_stable_cost_method(tmp_path):
    path = tmp_path / "sleeve.pdf"
    fig = plt.figure()
    try:
        with SignalPdfPages(path) as pdf:
            pdf.savefig(fig, topic="net-rank-sleeve")
    finally:
        plt.close(fig)
    guide, = tmp_path.glob("*.html")
    assert 'id="net-rank-sleeve"' in guide.read_text(encoding="utf-8")
    urls = re.findall(rb"/URI\s*\(([^)]*)\)", path.read_bytes())
    assert [url.decode() for url in urls] == [
        f"{guide.name}#net-rank-sleeve",
        "https://quantinveststrats.readthedocs.io/en/stable/"
        "portfolio_backtesting.html#rebalancing-and-costs",
    ]
