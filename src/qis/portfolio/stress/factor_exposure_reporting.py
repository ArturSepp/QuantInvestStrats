"""Configuration and tabular inputs for a standalone factor exposure report."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pandas as pd

from qis.portfolio.stress.factor_exposure import FactorExposureResult, _error
from qis.portfolio.stress.reporting import StressReportArtifacts


@dataclass(frozen=True)
class FactorExposureReportConfig:
    """Optional presentation inputs. The selected factor and model data stay authoritative.

    Attributes:
        portfolio_name: Display caption for the supplied portfolio.
        factor_label: Display name for the selected factor.
        channel_label: Display name for the optional comparison factor.
        estimation_start: First factor return date, excluding an opening price.
        estimation_end: Last factor return date. Supply both dates or neither.
        span_months: Optional covariance decay span in months.
        loading_spans: Optional reporting frequency to loading span in native periods.
        history: Holding-indexed frame with frequency (ME or QE), periods, last_return,
            observed and fitted. Missing slopes are displayed as unavailable.
        coverage: Full source index with name, signed weight and status (modelled,
            fixed_cash or excluded). Provide reason for each excluded row.
        note: Optional short disclosure shown on the report.
        write_previews: Save page PNGs beside the standalone PDF.
    """

    portfolio_name: str = "Portfolio"
    factor_label: str | None = None
    channel_label: str | None = None
    estimation_start: pd.Timestamp | None = None
    estimation_end: pd.Timestamp | None = None
    span_months: float | None = None
    loading_spans: Mapping[str, float] | None = None
    history: pd.DataFrame | None = None
    coverage: pd.DataFrame | None = None
    note: str = ""
    write_previews: bool = False

    def __post_init__(self):
        """Capture only the fields used for reporting."""
        for name in ("portfolio_name", "factor_label", "channel_label"):
            value = getattr(self, name)
            if value is None and name != "portfolio_name":
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid {name}")
        if (self.estimation_start is None) != (self.estimation_end is None):
            raise ValueError("Supply both estimation dates")
        if self.estimation_start is not None:
            start, end = pd.Timestamp(self.estimation_start), pd.Timestamp(self.estimation_end)
            if pd.isna(start) or pd.isna(end) or start > end:
                raise ValueError("Invalid estimation dates")
            object.__setattr__(self, "estimation_start", start)
            object.__setattr__(self, "estimation_end", end)
        spans = dict(self.loading_spans or {})
        if set(spans) - {"ME", "QE"} or any(
            not np.isfinite(x) or x <= 0 for x in spans.values()
        ) or (self.span_months is not None and (
            not np.isfinite(self.span_months) or self.span_months <= 0
        )):
            raise ValueError("Invalid estimation span")
        object.__setattr__(self, "loading_spans", MappingProxyType(spans))
        for name, columns in (
            ("history", ["frequency", "periods", "last_return", "observed", "fitted"]),
            ("coverage", ["name", "weight", "status"]),
        ):
            frame = getattr(self, name)
            if frame is None:
                continue
            if (not frame.index.is_unique or frame.index.hasnans or not frame.columns.is_unique
                    or set(columns) - set(frame)):
                raise ValueError(f"Invalid {name} columns or holding IDs")
            if name == "coverage" and "reason" in frame:
                columns.append("reason")
            object.__setattr__(self, name, frame[columns].copy())


def _checked_history(config, ids, cutoff):
    """Validate native-period data without computing or pooling slopes."""
    h = config.history
    if h is None:
        return None
    if not h.index.isin(ids).all() or not h.frequency.isin(["ME", "QE"]).all():
        raise ValueError("Invalid history holding or frequency")
    h = h.copy()
    h["last_return"] = pd.to_datetime(h.last_return)
    if (h.last_return.isna().any() or (h.last_return > cutoff).any()
            or not np.isfinite(h.periods).all() or (h.periods < 1).any()
            or (h.periods % 1 != 0).any()):
        raise ValueError("Invalid native return date or observation count")
    for col in ("observed", "fitted"):
        h[col] = pd.to_numeric(h[col], errors="raise")
        if not np.isfinite(h[col].dropna()).all():
            raise ValueError("Nonfinite observed or fitted beta")
    return h


def _tables(exposure: FactorExposureResult, config: FactorExposureReportConfig):
    """Build the allowlisted numerical sources shared by the PDF and CSV writer."""
    end = pd.Timestamp(exposure.metadata["risk_date"])
    if config.estimation_end is not None:
        if config.estimation_end > end:
            raise ValueError("Factor returns extend beyond the model date")
        end = config.estimation_end
    if config.channel_label and exposure.channel is None:
        raise ValueError("A channel label requires a selected channel")
    held = exposure.holdings
    history = _checked_history(config, held.index, end)
    coverage = config.coverage
    if coverage is None:
        coverage = held[["name", "weight"]].assign(status="modelled")
    else:
        coverage = coverage.copy()
        included = coverage.index[coverage.status == "modelled"]
        excluded = coverage.status == "excluded"
        if (not coverage.status.isin(["modelled", "excluded", "fixed_cash"]).all()
                or not np.isfinite(coverage.weight).all() or coverage.name.isna().any()
                or set(included) != set(held.index)):
            raise ValueError("Inconsistent source coverage")
        if excluded.any():
            if ("reason" not in coverage
                    or coverage.loc[excluded, "reason"].fillna("").str.strip().eq("").any()):
                raise ValueError("An exclusion requires a reason")
        _error(coverage.loc[held.index, "weight"], held.weight, "coverage weight")
    coverage.index = coverage.index.rename("holding_id")
    rows = held.join(history) if history is not None else held.copy()
    if history is not None:
        rows["periods"] = rows.periods.astype("Int64")
    headline = exposure.portfolio.to_frame().T
    if exposure.channel is not None:
        headline = pd.concat([headline, exposure.channel.to_frame().T])
    return {
        "headline": headline, "holdings": rows, "coverage": coverage,
        "comoves": exposure.comoves, "scenarios": exposure.scenarios,
        "holding_scenarios": exposure.holding_scenarios, "grid": exposure.grid,
    }


def iter_factor_exposure_pages(
    exposure: FactorExposureResult, config: FactorExposureReportConfig | None = None,
    *, start_page: int = 1,
):
    """Yield (title, figure) pairs for embedding, starting with the summary.

    Args:
        exposure: Unrounded result returned by compute_factor_exposure.
        config: Optional labels, observed slopes and coverage.
        start_page: Positive physical page number of the summary.

    Yields:
        A title and an open Matplotlib figure. The caller closes each figure.
    """
    from qis.portfolio.stress._factor_exposure_figures import _pages

    if isinstance(start_page, bool) or not isinstance(start_page, int) or start_page < 1:
        raise ValueError("start_page must be a positive integer")
    config = config or FactorExposureReportConfig()
    yield from _pages(exposure, config, _tables(exposure, config), start_page)


def generate_factor_exposure_report(
    exposure: FactorExposureResult,
    output_dir: str | Path,
    config: FactorExposureReportConfig | None = None,
) -> StressReportArtifacts:
    """Render a standalone selected-factor PDF and its full numerical audit trail.

    Args:
        exposure: Completed, unmodified factor exposure analysis.
        output_dir: Fresh directory. An existing destination is never overwritten.
        config: Optional labels, native-frequency history, coverage and preview settings.

    Returns:
        PDF, CSVs, optional previews and the final manifest. No workbook is written.
    """
    import matplotlib as mpl
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.pyplot as plt

    config = config or FactorExposureReportConfig()
    tables = _tables(exposure, config)
    folder = Path(output_dir).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=False)
    pdf_path = folder / "factor_exposure_report.pdf"
    table_dir = folder / "tables"
    table_dir.mkdir()
    paths, previews, titles = {}, [], []
    records = []
    for name, frame in tables.items():
        path = table_dir / f"{name}.csv"
        frame.to_csv(path)
        paths[name] = path
        records.append({"name": name, "csv": path.relative_to(folder).as_posix(),
                        "index": list(frame.index.names), "columns": list(frame.columns),
                        "rows": len(frame)})
    # Matplotlib 3.8 and 3.9 warn on close if the first save fails. In 3.10+
    # empty PDFs are already discarded and passing keep_empty is deprecated.
    pdf_options = {"keep_empty": False} if mpl.__version_info__[:2] < (3, 10) else {}
    with PdfPages(pdf_path, metadata={"Title": config.portfolio_name}, **pdf_options) as pdf:
        for title, fig in iter_factor_exposure_pages(exposure, config):
            try:
                pdf.savefig(fig)
                titles.append(title)
                if config.write_previews:
                    path = folder / f"page_{len(titles):02d}.png"
                    fig.savefig(path, dpi=120)
                    previews.append(path)
            finally:
                plt.close(fig)
    spec = exposure.spec
    manifest = {
        "schema_version": 1, "factor": spec.factor, "channel_factor": spec.channel_factor,
        "grid_key": spec.grid_key, "shocks": dict(spec.shocks), "headline": spec.headline,
        "shock_units": "decimal simple returns", "covariance": "annual log returns",
        "metadata": dict(exposure.metadata), "page_count": len(titles), "page_titles": titles,
        "portfolio_name": config.portfolio_name, "factor_label": config.factor_label,
        "channel_label": config.channel_label, "note": config.note,
        "estimation_start": str(config.estimation_start) if config.estimation_start else None,
        "estimation_end": str(config.estimation_end) if config.estimation_end else None,
        "span_months": config.span_months, "loading_spans": dict(config.loading_spans),
        "tables": records, "checks": dict(exposure.checks),
        "hashes": {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (pdf_path, *paths.values(), *previews)},
    }
    manifest_path = folder / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False),
                             encoding="utf-8")
    return StressReportArtifacts(pdf_path, MappingProxyType(paths), None,
                                 manifest_path, tuple(previews))
