"""Standalone factor report publication and error handling."""

from dataclasses import replace
import hashlib
import json

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import qis
from qis.portfolio.stress.tests.factor_exposure_figures_test import _history
from qis.portfolio.stress.tests.factor_exposure_test import _snapshot, _spec


def test_standalone_bundle(market, tmp_path):
    """Verify the complete publication and protect the original input snapshot."""
    result = _snapshot(market, n=23)
    result = replace(result, metadata={**result.metadata, "source_provenance": "private-data"})
    x = qis.compute_factor_exposure(result, _spec())
    source = x.holdings.copy()
    history = _history(source.index)
    config = qis.FactorExposureReportConfig(history=history, write_previews=True,
                                             estimation_start="2020-01-31",
                                             estimation_end="2026-08-31")
    path = tmp_path / "brief"
    before = plt.get_fignums()
    files = qis.generate_factor_exposure_report(x, path, config)
    assert before == plt.get_fignums()
    assert files.pdf_path.read_bytes().startswith(b"%PDF-")
    assert len(files.preview_paths) == 3
    assert files.workbook_path is None
    content = files.manifest_path.read_text(encoding="utf-8")
    assert "private-data" not in content
    manifest = json.loads(content)
    assert manifest["page_count"] == 3
    assert manifest["metadata"]["reporting_denominator"] == 1000.
    assert manifest["factor"] == "Theme"
    assert manifest["shocks"] == dict(_spec().shocks)
    assert len(manifest["hashes"]) == 1 + 3 + len(files.table_paths)
    for name, digest in manifest["hashes"].items():
        assert hashlib.sha256((path / name).read_bytes()).hexdigest() == digest
    # Preserve exact CSV round trips across pandas versions with different parser defaults.
    converters = {key: float for key in source.select_dtypes(include="number")}
    read = pd.read_csv(files.table_paths["holdings"], index_col=0, converters=converters)
    pd.testing.assert_frame_equal(read[source.columns], source, check_exact=True)
    pd.testing.assert_frame_equal(x.holdings, source)
    assert read.periods.tolist() == history.periods.tolist()
    with pytest.raises(FileExistsError):
        qis.generate_factor_exposure_report(x, path)


def test_failed_publication(market, tmp_path, monkeypatch):
    """An invalid input or failed save cannot yield a successful manifest."""
    from matplotlib.backends.backend_pdf import PdfPages

    x = qis.compute_factor_exposure(_snapshot(market), _spec())
    target = tmp_path / "bad"
    bad = qis.FactorExposureReportConfig(history=_history(["unknown"]))
    with pytest.raises(ValueError):
        qis.generate_factor_exposure_report(x, target, bad)
    assert not target.exists()

    def fail(*args, **kwargs):
        """Simulate a PDF write failure."""
        raise OSError("cannot save")

    before = plt.get_fignums()
    monkeypatch.setattr(PdfPages, "savefig", fail)
    with pytest.raises(OSError, match="cannot save"):
        qis.generate_factor_exposure_report(x, target)
    assert before == plt.get_fignums()
    assert not (target / "factor_exposure_report.pdf").exists()
    assert not (target / "manifest.json").exists()
