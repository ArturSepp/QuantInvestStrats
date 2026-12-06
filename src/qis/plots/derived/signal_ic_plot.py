"""Draw matched IC reports from the tables of a ``SignalICReport``.

The functions draw the ``summary`` and ``dated`` tables returned by
``qis.perfstats.signal_ic.compute_signal_ic_summary``. The optional asset page displays
the distribution of the supplied per-asset estimates. IC estimation belongs in
``qis.perfstats.signal_ic``, and the caller writes the figures to PDF.

Marker rule. A grid cell prints its estimate followed by ``*`` when both bounds are finite and
the interval excludes zero strictly, that is ``lower > 0`` or ``upper < 0``. A finite estimate
with a missing bound is followed by ``NO_INTERVAL``. A missing estimate prints ``UNAVAILABLE``.
Line panels draw an interval segment wherever both bounds are finite.

Key rule. Each function requires at most one row per drawn key and horizon, and raises
otherwise. The caller filters the tables to one sample, one weighting policy and one group.
A ``labels`` mapping sets the order and display names of the keys, and a key keeps its colour
and horizontal offset in every panel.

Entry points:

    plot_signal_ic_by_horizon: one line per key across horizons, with interval segments.
    plot_signal_ic_grid: a heatmap of the estimates by key and horizon.
    plot_signal_ic_page: one signal on a 2 by 2 page with the history and stability panels.
    plot_signal_quantile_returns: mean forward return by score bucket, one line per row.
    plot_signal_return_page: slopes and bucket returns of one signal on a 2 by 2 page.
    generate_signal_ic_factsheet: an overview grid page and the pages of each signal.

The slope and bucket-return metrics are in return units and are drawn in basis points.

Import the functions from this module path; they are not exported at the package root.
"""
from enum import Enum
from typing import Any, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import qis.plots.utils as put
from qis.perfstats.signal_ic import SignalICReport
from qis.plots.heatmap import plot_heatmap
from qis.plots.derived.signal_documentation import signal_page
from qis.plots.table import plot_df_table

UNAVAILABLE = '\u2014'  # printed for a missing estimate
NO_INTERVAL = '\u2020'  # appended to an estimate without an interval


class SignalICMetric(str, Enum):
    """Summary estimate drawn by a panel, read with its two bound columns.

    Attributes:
        IC: Mean IC, bounded by ic_lower and ic_upper.
        DIFFERENCE: Mean paired change from the reference target, bounded by
            difference_lower and difference_upper.
        SLOPE: Mean single-score slope in return units per score point, bounded by
            slope_lower and slope_upper. Drawn in basis points.
        JOINT_SLOPE: Mean slope from the regression on all scores, bounded by
            joint_slope_lower and joint_slope_upper. Drawn in basis points.
        QUANTILE_SPREAD: Mean top-minus-bottom bucket return, bounded by
            quantile_spread_lower and quantile_spread_upper. Drawn in basis points.
        PAYOFF: Mean signal portfolio return across dates, in basis points. On each date
            it is the matched mean of score times forward return.
        PAYOFF_TIMING: Timing leg, the product of mean score and mean return, averaged across dates.
        PAYOFF_SELECTION: Selection leg, the cross-sectional score-return covariance averaged
            across dates.
    """

    IC = 'mean_ic'
    DIFFERENCE = 'mean_ic_minus_reference'
    SLOPE = 'mean_slope'
    JOINT_SLOPE = 'mean_joint_slope'
    QUANTILE_SPREAD = 'mean_quantile_spread'
    PAYOFF = 'mean_payoff'
    PAYOFF_TIMING = 'mean_payoff_timing'
    PAYOFF_SELECTION = 'mean_payoff_selection'


class _MetricSpec(NamedTuple):
    lower: str
    upper: str
    ylabel: str
    scale: float  # display units per summary unit
    cell_format: str
    limit_floor: Optional[float]  # smallest default colour limit, in summary units


_BP = 1e4  # basis points per unit of return
_SPECS = {
    SignalICMetric.PAYOFF: _MetricSpec('payoff_lower', 'payoff_upper',
                                      'Mean signal portfolio return (bp)', _BP, '+.1f', None),
    SignalICMetric.PAYOFF_TIMING: _MetricSpec('payoff_timing_lower', 'payoff_timing_upper',
                                             'Timing leg (bp)', _BP, '+.1f', None),
    SignalICMetric.PAYOFF_SELECTION: _MetricSpec('payoff_selection_lower', 'payoff_selection_upper',
                                                 'Selection leg (bp)', _BP, '+.1f', None),
    SignalICMetric.IC: _MetricSpec('ic_lower', 'ic_upper', 'Mean IC', 1.0, '+.3f', 0.10),
    SignalICMetric.DIFFERENCE: _MetricSpec('difference_lower', 'difference_upper',
                                           'Mean IC minus reference', 1.0, '+.3f', 0.10),
    SignalICMetric.SLOPE: _MetricSpec('slope_lower', 'slope_upper',
                                      'Mean slope (bp per score point)', _BP, '+.1f', None),
    SignalICMetric.JOINT_SLOPE: _MetricSpec('joint_slope_lower', 'joint_slope_upper',
                                            'Mean joint slope (bp per score point)', _BP,
                                            '+.1f', None),
    SignalICMetric.QUANTILE_SPREAD: _MetricSpec('quantile_spread_lower', 'quantile_spread_upper',
                                                'Top minus bottom return (bp)', _BP, '+.1f',
                                                None),
}
_TITLE_FONTSIZE = 12
_CELL_FONTSIZE = 10
_OFFSET = 0.06  # horizontal offset between neighbouring lines, in units of the horizon gap
_STABILITY_COLUMNS = (('Horizon', 'horizon', 'g'), ('Used dates', 'n_selected', 'g'),
                      ('Eff. dates', 'effective_n', '.1f'), ('Assets', 'mean_n_assets', '.1f'),
                      ('IC-IR', 'ic_ir', '.2f'), ('Hit rate', 'hit_rate', '.0%'))
_DATED_COLUMNS = ('horizon', 'target', 'realisation_date', 'ic', 'reference_target')


def _require_frame(frame: Any, name: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f'{name} must be a DataFrame, got {type(frame).__name__}')


def _require_columns(frame: pd.DataFrame, name: str, columns: Sequence[str]) -> None:
    missing = [column for column in dict.fromkeys(columns) if column not in frame.columns]
    if missing:
        raise ValueError(f'{name} lacks the required columns {missing}')
    if frame.empty:
        raise ValueError(f'{name} has no rows')


def _require_unique(frame: pd.DataFrame, name: str, keys: Sequence[str]) -> None:
    duplicated = frame.duplicated(list(keys), keep=False)
    if duplicated.any():
        examples = list(frame.loc[duplicated, list(keys)].drop_duplicates().head(3)
                        .itertuples(index=False, name=None))
        raise ValueError(f'{name} has several rows for the {", ".join(keys)} keys {examples}; '
                         f'filter it to one sample, one weighting policy and one group')


def _coerce_metric(metric: Any) -> SignalICMetric:
    try:
        return SignalICMetric(metric)
    except ValueError:
        raise ValueError(f'metric must be a SignalICMetric value, got {metric!r}') from None


def _ordered_entities(values: pd.Series, labels: Optional[Mapping[Any, str]],
                      column: str) -> List[Tuple[Any, str]]:
    """Return (key, display name) pairs in drawing order."""
    present = values.drop_duplicates().tolist()
    if labels is None:
        return [(key, str(key)) for key in present]
    if not isinstance(labels, Mapping):
        raise TypeError(f'labels must be a mapping, got {type(labels).__name__}')
    unknown = [key for key in present if key not in labels]
    if unknown:
        raise ValueError(f'{column} values without an entry in labels: {unknown}')
    present = set(present)
    return [(key, str(name)) for key, name in labels.items() if key in present]


def _entity_colors(n: int, colors: Optional[Sequence[str]]) -> List[str]:
    if colors is None:
        return list(put.get_n_colors(n=n))
    colors = list(colors)
    if len(colors) < n:
        raise ValueError(f'{len(colors)} colors supplied for {n} entities')
    return colors


def _values(frame: pd.DataFrame, column: str) -> np.ndarray:
    return frame[column].to_numpy(dtype=float, na_value=np.nan)


def _validate_color_limit(color_limit: Any) -> float:
    try:
        limit = float(color_limit)
    except (TypeError, ValueError):
        limit = np.nan
    if isinstance(color_limit, (bool, np.bool_)) or not np.isfinite(limit) or limit <= 0.0:
        raise ValueError(f'color_limit must be a positive finite number, got {color_limit!r}')
    return limit


def _default_color_limit(estimates: np.ndarray, spec: _MetricSpec) -> float:
    finite = np.abs(estimates[np.isfinite(estimates)])
    largest = float(finite.max()) if finite.size else 0.0
    if spec.limit_floor is not None:
        return max(spec.limit_floor, largest)
    return largest if largest > 0.0 else 1.0


def _cell_text(value: float, lower: float, upper: float, spec: _MetricSpec) -> str:
    if not np.isfinite(value):
        return UNAVAILABLE
    text = format(spec.scale * value, spec.cell_format)
    if not (np.isfinite(lower) and np.isfinite(upper)):
        return text + NO_INTERVAL
    return text + '*' if (lower > 0.0 or upper < 0.0) else text


def _new_axes(ax: Optional[plt.Subplot]) -> Tuple[Optional[plt.Figure], plt.Subplot]:
    if ax is None:
        return plt.subplots()
    return None, ax


def _legend_above_data(ax: plt.Subplot, n_lines: int) -> None:
    """Raise the upper y limit so that the legend rows sit in a band free of markers."""
    ncol = min(n_lines, 3)
    band = 0.12 * -(-n_lines // ncol) + 0.02  # fraction of the axis height kept free
    lower, upper = ax.get_ylim()
    ax.set_ylim(lower, upper + (upper - lower) * band / (1.0 - band))
    ax.legend(loc='upper center', ncol=ncol, frameon=False, borderaxespad=0.3)


def plot_signal_ic_by_horizon(
        summary: pd.DataFrame,  # one row per line and horizon
        *,
        metric: SignalICMetric = SignalICMetric.IC,
        line_by: str = 'target',  # column that identifies a line
        labels: Optional[Mapping[str, str]] = None,  # line value to display name, in drawing order
        colors: Optional[Sequence[str]] = None,  # one per line, in the same order
        horizon_unit: str = 'periods',  # unit named on the x-axis
        show_legend: bool = True,
        title: Optional[str] = None,
        ax: Optional[plt.Subplot] = None,
) -> Optional[plt.Figure]:
    """Draw one line per key through its estimates by horizon, with interval segments.

    A key without a finite estimate is not drawn, as the reference target under
    ``SignalICMetric.DIFFERENCE``, and keeps its colour and offset index. Key ``i`` of ``n`` is
    drawn at ``horizon + (i - (n - 1) / 2) * 0.06 * g``, with ``g`` the smallest gap between
    distinct horizons, or 1 for a single horizon. The slope and spread metrics are in return
    units and are drawn in basis points, their estimates and bounds times 10,000.

    Args:
        summary: Summary rows with horizon, the line_by column, the metric column and its
            two bounds. Extra columns are ignored.
        metric: Estimate to draw. Values are coerced with ``SignalICMetric(metric)``.
        line_by: Column whose values identify the lines.
        labels: Line value to display name. The mapping order is the drawing order, keys
            absent from the frame are skipped, and a frame value absent from it raises.
            Without it, lines follow first appearance and are named by ``str(value)``.
        colors: One colour per line in drawing order. Defaults to
            ``qis.plots.utils.get_n_colors``.
        horizon_unit: Unit named in the x label ``Forward horizon ({horizon_unit})``.
        show_legend: Draw a legend when at least two lines are drawn.
        title: Optional panel title.
        ax: Axis to draw on. A new figure is created when omitted.

    Returns:
        The created figure, or None when ``ax`` was supplied.

    Raises:
        TypeError: If summary is not a DataFrame.
        ValueError: For an unknown metric, missing columns, an empty frame, several rows per
            key and horizon, a value without a label or fewer colours than lines.
    """
    _require_frame(summary, 'summary')
    metric = _coerce_metric(metric)
    spec = _SPECS[metric]
    _require_columns(summary, 'summary', ['horizon', line_by, metric.value, spec.lower, spec.upper])
    _require_unique(summary, 'summary', [line_by, 'horizon'])
    entities = _ordered_entities(summary[line_by], labels, line_by)
    palette = _entity_colors(len(entities), colors)
    horizons = np.sort(summary['horizon'].drop_duplicates().to_numpy(dtype=float))
    gap = float(np.diff(horizons).min()) if len(horizons) > 1 else 1.0

    fig, ax = _new_axes(ax)
    n, drawn = len(entities), 0
    for i, (key, name) in enumerate(entities):
        rows = summary.loc[summary[line_by] == key].sort_values('horizon', kind='stable')
        estimate = spec.scale * _values(rows, metric.value)
        if not np.isfinite(estimate).any():
            continue
        x = _values(rows, 'horizon') + (i - (n - 1) / 2) * _OFFSET * gap
        ax.plot(x, estimate, marker='o', markersize=5, linewidth=1.4, color=palette[i],
                label=name)
        lower = spec.scale * _values(rows, spec.lower)
        upper = spec.scale * _values(rows, spec.upper)
        bounded = np.isfinite(lower) & np.isfinite(upper)
        if bounded.any():
            ax.vlines(x[bounded], lower[bounded], upper[bounded], color=palette[i], linewidth=1.6)
        drawn += 1
    ax.axhline(0.0, color='0.5', linewidth=0.8)
    ax.grid(axis='y', alpha=0.25)
    ax.set_xticks(horizons, [format(h, 'g') for h in horizons])
    ax.set_xlabel(f'Forward horizon ({horizon_unit})')
    ax.set_ylabel(spec.ylabel)
    if show_legend and drawn >= 2:
        _legend_above_data(ax, drawn)
    if title is not None:
        put.set_title(ax=ax, title=title, fontsize=_TITLE_FONTSIZE)
    return fig


def plot_dated_payoff_table(summary: pd.DataFrame, *, row: str, column: str,
                            title: str, unit: str, scale: float = 1.0,
                            footnote: str = '') -> plt.Figure:
    """Draw the mean signal portfolio return and pointwise HAC interval for each supplied cell.

    Args:
        summary: Selected signal portfolio return rows from compute_signal_ic_summary.
        row: Display label column for table rows.
        column: Display label column for table columns.
        title: Report heading naming the forecast or comparison.
        unit: Units after converting the supplied target.
        scale: Multiplier for display, e.g. 10,000 for decimal returns in basis points.
        footnote: Caller-specific clock, eligibility or inference details.

    Returns:
        A figure linked to the signal portfolio return section of the statistics guide.
    """
    def cell(values):
        mean, lo, hi = values
        if not np.isfinite(mean):
            return UNAVAILABLE
        label = f'{scale * mean:+.3g}'
        if np.isfinite(lo) and np.isfinite(hi):
            return f'{label}\n[{scale * lo:+.3g}, {scale * hi:+.3g}]'
        return label + NO_INTERVAL

    values = summary[['mean_payoff', 'payoff_lower', 'payoff_upper']]
    confidence, = summary['confidence_level'].unique()
    display = summary[[row, column]].assign(value=[cell(v) for v in values.to_numpy()])
    table = display.pivot(index=row, columns=column, values='value').reindex(
        index=summary[row].unique(), columns=summary[column].unique()).fillna(UNAVAILABLE)
    label_width = max(1.35, .095 * max(len(str(label)) for label in [row, *table.index]) + .4)
    width = max(10, label_width + 1.62 * len(table.columns) + .8)
    fig, ax = plt.subplots(figsize=(width, max(5, 1.9 + .43 * len(table))))
    fig.subplots_adjust(left=.035, right=.98, top=.89, bottom=.15)
    ax.axis('off')
    label_share = label_width / (width * .945)
    data_shares = [(1 - label_share) / len(table.columns)] * len(table.columns)
    cells = ax.table(cellText=table.reset_index().values, colLabels=[row, *table.columns],
                     colWidths=[label_share, *data_shares], cellLoc='center', bbox=(0, 0, 1, 1))
    cells.auto_set_font_size(False)
    cells.set_fontsize(9)
    for (i, j), item in cells.get_celld().items():
        item.set_edgecolor('0.8')
        if i == 0:
            item.set_facecolor('#e9edf2')
            item.get_text().set_weight('bold')
        if j == 0:
            item.get_text().set_ha('left')
    fig.suptitle(title)
    fig.text(.035, .04, f'{unit} · Mean and pointwise {100 * confidence:g}% HAC interval · '
             f'{NO_INTERVAL} interval unavailable\n{footnote}', fontsize=9)
    return signal_page(fig, 'signal-portfolio-return')


def plot_signal_ic_grid(
        summary: pd.DataFrame,  # one row per grid row and horizon
        *,
        rows: str = 'signal',  # column that identifies a grid row
        metric: SignalICMetric = SignalICMetric.IC,
        labels: Optional[Mapping[str, str]] = None,  # row value to display name, in drawing order
        color_limit: Optional[float] = None,  # symmetric colour range, in summary units
        horizon_unit: str = 'periods',  # unit named on the x-axis
        title: Optional[str] = None,
        ax: Optional[plt.Subplot] = None,
) -> Optional[plt.Figure]:
    """Draw the estimates as a heatmap of keys by horizon, with the marker strings.

    Columns are the sorted distinct horizons of the frame, and a key without a row at a
    horizon is unavailable. Colours map the estimate on ``[-L, L]`` with the diverging map
    ``RdBu``. Panels are comparable only when they share one ``color_limit``.

    Args:
        summary: Summary rows with horizon, the rows column, the metric column and its two
            bounds. Extra columns are ignored.
        rows: Column whose values identify the grid rows.
        metric: Estimate to print. Values are coerced with ``SignalICMetric(metric)``.
        labels: Row value to display name, in drawing order, under the rules of
            ``plot_signal_ic_by_horizon``.
        color_limit: Half-width ``L`` of the colour range in the units of the summary column.
            Defaults to ``max(0.10, largest absolute finite estimate)`` for the two IC
            metrics and to the largest absolute finite estimate for the return metrics,
            whose cells print ``format(1e4 * value, '+.1f')`` in basis points.
        horizon_unit: Unit named in the x label ``Forward horizon ({horizon_unit})``.
        title: Optional panel title.
        ax: Axis to draw on. A new figure is created when omitted.

    Returns:
        The created figure, or None when ``ax`` was supplied.

    Raises:
        TypeError: If summary is not a DataFrame.
        ValueError: For an unknown metric, missing columns, an empty frame, several rows per
            key and horizon, a value without a label or an invalid color_limit.
    """
    _require_frame(summary, 'summary')
    metric = _coerce_metric(metric)
    spec = _SPECS[metric]
    _require_columns(summary, 'summary', ['horizon', rows, metric.value, spec.lower, spec.upper])
    _require_unique(summary, 'summary', [rows, 'horizon'])
    entities = _ordered_entities(summary[rows], labels, rows)
    limit = None if color_limit is None else _validate_color_limit(color_limit)

    horizons = summary['horizon'].drop_duplicates().sort_values().tolist()
    row_of = {key: i for i, (key, _) in enumerate(entities)}
    column_of = {horizon: j for j, horizon in enumerate(horizons)}
    estimates = np.full((len(entities), len(horizons)), np.nan)
    cells = np.full(estimates.shape, UNAVAILABLE, dtype=object)
    for key, horizon, value, lower, upper in zip(
            summary[rows].tolist(), summary['horizon'].tolist(), _values(summary, metric.value),
            _values(summary, spec.lower), _values(summary, spec.upper)):
        if key not in row_of:
            continue
        i, j = row_of[key], column_of[horizon]
        estimates[i, j] = value
        cells[i, j] = _cell_text(value, lower, upper, spec)
    if limit is None:
        limit = _default_color_limit(estimates, spec)

    fig, ax = _new_axes(ax)
    grid = pd.DataFrame(estimates, index=[name for _, name in entities],
                        columns=[format(horizon, 'g') for horizon in horizons])
    plot_heatmap(grid, annot=cells, var_format=None, cmap='RdBu', vmin=-limit, vmax=limit,
                 date_format=None, top_x_label=False, fontsize=_CELL_FONTSIZE, ax=ax)
    ax.tick_params(axis='both', labelrotation=0)
    # Seaborn writes no annotation on a cell with a missing value.
    for i, j in zip(*np.nonzero(~np.isfinite(estimates))):
        ax.text(j + 0.5, i + 0.5, UNAVAILABLE, ha='center', va='center',
                fontsize=_CELL_FONTSIZE, color='0.3')
    ax.set_xlabel(f'Forward horizon ({horizon_unit})')
    if title is not None:
        put.set_title(ax=ax, title=title, fontsize=_TITLE_FONTSIZE)
    return fig


def _bucket_columns(summary: pd.DataFrame) -> List[Tuple[str, str, str]]:
    """Return (mean, lower, upper) columns of the consecutive score buckets, at least one."""
    count = 0
    while f'mean_quantile_{count + 1}' in summary.columns:
        count += 1
    return [(f'mean_quantile_{k}', f'quantile_{k}_lower', f'quantile_{k}_upper')
            for k in range(1, max(count, 1) + 1)]


def plot_signal_quantile_returns(
        summary: pd.DataFrame,  # one signal and one target: one row per line
        *,
        line_by: str = 'horizon',  # column that identifies a line
        labels: Optional[Mapping[Any, str]] = None,  # line value to display name, drawing order
        colors: Optional[Sequence[str]] = None,  # one per line, in the same order
        show_legend: bool = True,
        title: Optional[str] = None,
        ax: Optional[plt.Subplot] = None,
) -> Optional[plt.Figure]:
    """Draw the mean forward return of each score bucket, one line per row, in basis points.

    The buckets are the consecutive columns ``mean_quantile_1``, ``mean_quantile_2`` and so on,
    bucket 1 holding the lowest scores. A segment is drawn where both ``quantile_k_lower`` and
    ``quantile_k_upper`` are finite. Line ``i`` of ``n`` is drawn at
    ``k + (i - (n - 1) / 2) * 0.06``.

    Args:
        summary: Summary rows of one signal and one target, one per line, with the bucket
            means and their bounds. Extra columns are ignored.
        line_by: Column whose values identify the lines.
        labels: Line value to display name, in drawing order, under the rules of
            ``plot_signal_ic_by_horizon``.
        colors: One colour per line in drawing order.
        show_legend: Draw a legend when at least two lines are drawn.
        title: Optional panel title.
        ax: Axis to draw on. A new figure is created when omitted.

    Returns:
        The created figure, or None when ``ax`` was supplied.

    Raises:
        TypeError: If summary is not a DataFrame.
        ValueError: For missing columns, an empty frame, several rows per line, a value
            without a label or fewer colours than lines.
    """
    _require_frame(summary, 'summary')
    buckets = _bucket_columns(summary)
    _require_columns(summary, 'summary', [line_by, *[c for columns in buckets for c in columns]])
    _require_unique(summary, 'summary', [line_by])
    entities = _ordered_entities(summary[line_by], labels, line_by)
    palette = _entity_colors(len(entities), colors)
    mean_columns = [mean for mean, _, _ in buckets]
    positions = np.arange(1, len(buckets) + 1, dtype=float)

    fig, ax = _new_axes(ax)
    n, drawn = len(entities), 0
    for i, (key, name) in enumerate(entities):
        row = summary.loc[summary[line_by] == key]
        means = _BP * row[mean_columns].to_numpy(dtype=float, na_value=np.nan)[0]
        if not np.isfinite(means).any():
            continue
        x = positions + (i - (n - 1) / 2) * _OFFSET
        ax.plot(x, means, marker='o', markersize=5, linewidth=1.4, color=palette[i], label=name)
        lower = _BP * row[[c for _, c, _ in buckets]].to_numpy(dtype=float, na_value=np.nan)[0]
        upper = _BP * row[[c for _, _, c in buckets]].to_numpy(dtype=float, na_value=np.nan)[0]
        bounded = np.isfinite(lower) & np.isfinite(upper)
        if bounded.any():
            ax.vlines(x[bounded], lower[bounded], upper[bounded], color=palette[i], linewidth=1.6)
        drawn += 1
    ax.axhline(0.0, color='0.5', linewidth=0.8)
    ax.grid(axis='y', alpha=0.25)
    ax.set_xticks(positions, [format(k, 'g') for k in positions])
    ax.set_xlabel('Score bucket, 1 lowest')
    ax.set_ylabel('Mean forward return (bp)')
    if show_legend and drawn >= 2:
        _legend_above_data(ax, drawn)
    if title is not None:
        put.set_title(ax=ax, title=title, fontsize=_TITLE_FONTSIZE)
    return fig


def plot_signal_return_page(
        summary: pd.DataFrame,  # one signal: one row per target and horizon, Stage 6 columns
        *,
        decision_target: str,  # target of the bucket panel
        target_labels: Optional[Mapping[str, str]] = None,  # target to display name, drawing order
        colors: Optional[Sequence[str]] = None,  # one per target, in the same order
        horizon_unit: str = 'periods',  # unit named on the x-axes
        title: Optional[str] = None,
        subtitle: Optional[str] = None,
        footnote: Optional[str] = None,  # may span several lines
        figsize: Tuple[float, float] = (12.0, 8.0),  # inches
) -> plt.Figure:
    """Draw the slopes and bucket returns of one signal on a 2 by 2 page, in basis points.

    The panels are the single-score slope by horizon with the legend, the joint slope by
    horizon, the bucket returns of ``decision_target`` with one line per horizon, and the
    top-minus-bottom return by horizon. Title, subtitle and footnote follow
    ``plot_signal_ic_page``.

    Args:
        summary: Summary rows of one signal with the columns that ``compute_signal_ic_summary``
            adds for the extra values slope, joint_slope, quantile_1 to quantile_n and
            quantile_spread.
        decision_target: Target of the bucket panel.
        target_labels: Target to display name, in drawing order, under the rules of
            ``plot_signal_ic_by_horizon``.
        colors: One colour per target in drawing order.
        horizon_unit: Unit named in the horizon axis labels.
        title: Figure title.
        subtitle: Centred line under the title.
        footnote: Left-aligned block at the bottom. The layout leaves room for four lines.
        figsize: Figure size in inches.

    Returns:
        The figure, neither saved nor closed.

    Raises:
        TypeError: If summary is not a DataFrame.
        ValueError: For missing slope or bucket columns, an empty frame, several rows per
            target and horizon, a target without a label, too few colours or an unknown
            decision_target.
    """
    _require_frame(summary, 'summary')
    metrics = (SignalICMetric.SLOPE, SignalICMetric.JOINT_SLOPE, SignalICMetric.QUANTILE_SPREAD)
    _require_columns(summary, 'summary', [
        'horizon', 'target',
        *[c for metric in metrics for c in (metric.value, _SPECS[metric].lower,
                                            _SPECS[metric].upper)],
        *[c for columns in _bucket_columns(summary) for c in columns]])
    _require_unique(summary, 'summary', ['target', 'horizon'])
    entities = _ordered_entities(summary['target'], target_labels, 'target')
    palette = _entity_colors(len(entities), colors)
    if decision_target not in summary['target'].tolist():
        raise ValueError(f'decision_target {decision_target!r} is not a target of summary')
    name = dict(entities).get(decision_target, str(decision_target))
    buckets = summary.loc[summary['target'].eq(decision_target)].sort_values('horizon',
                                                                             kind='stable')

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    try:
        options = dict(line_by='target', labels=target_labels, colors=palette,
                       horizon_unit=horizon_unit)
        plot_signal_ic_by_horizon(summary, metric=SignalICMetric.SLOPE, show_legend=True,
                                  title='Slope by horizon', ax=axes[0, 0], **options)
        plot_signal_ic_by_horizon(summary, metric=SignalICMetric.JOINT_SLOPE, show_legend=False,
                                  title='Joint slope by horizon', ax=axes[0, 1], **options)
        # Horizons take an ordered palette distinct from the target colours of the page.
        shades = plt.get_cmap('plasma')(np.linspace(0.1, 0.7, len(buckets)))
        plot_signal_quantile_returns(
            buckets, line_by='horizon',
            labels={h: f'Horizon {format(h, "g")}' for h in buckets['horizon'].tolist()},
            colors=[mcolors.to_hex(shade) for shade in shades],
            title=f'Returns by score bucket, {name}', ax=axes[1, 0])
        plot_signal_ic_by_horizon(summary, metric=SignalICMetric.QUANTILE_SPREAD,
                                  show_legend=False, title='Top minus bottom by horizon',
                                  ax=axes[1, 1], **options)
        _decorate_page(fig, title, subtitle, footnote)
    except BaseException:
        plt.close(fig)
        raise
    return signal_page(fig, 'cross-sectional-slopes-and-bucket-returns')


def _format_stat(value: Any, spec: str) -> str:
    if pd.isna(value) or not np.isfinite(float(value)):
        return UNAVAILABLE
    return format(float(value), spec)


def _plot_history(ax: plt.Subplot, history: pd.DataFrame, color: str, title: str) -> None:
    if not history.empty:
        ax.plot(pd.to_datetime(history['realisation_date']), _values(history, 'ic'),
                color=color, linewidth=1.2)
        locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.axhline(0.0, color='0.5', linewidth=0.8)
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel('IC')
    ax.grid(axis='y', alpha=0.25)
    put.set_title(ax=ax, title=title, fontsize=_TITLE_FONTSIZE)


def _plot_stability_table(ax: plt.Subplot, rows: pd.DataFrame, title: str) -> None:
    headers, columns, formats = zip(*_STABILITY_COLUMNS)
    values = rows.sort_values('horizon', kind='stable')[list(columns)]
    table = pd.DataFrame([[_format_stat(value, spec) for value, spec in zip(row, formats)]
                          for row in values.itertuples(index=False, name=None)],
                         columns=list(headers))
    height = min(1.0, 0.13 * (len(table) + 1))
    plot_df_table(table, add_index_as_column=False, fontsize=_CELL_FONTSIZE,
                  col_widths=[0.75, 1.0, 1.0, 0.8, 0.8, 0.8],
                  bbox=(0.0, 1.0 - height, 1.0, height), ax=ax)
    put.set_title(ax=ax, title=title, fontsize=_TITLE_FONTSIZE)


def _decorate_page(fig: plt.Figure, title: Optional[str], subtitle: Optional[str],
                   footnote: Optional[str], footnote_lines: int = 4, left: float = 0.8,
                   wspace: float = 0.22) -> None:
    """Place the panels and the page texts with margins fixed in inches."""
    width, height = fig.get_size_inches()
    bottom = 0.75 + 0.16 * footnote_lines
    fig.subplots_adjust(left=left / width, right=1.0 - 0.3 / width, top=1.0 - 1.05 / height,
                        bottom=bottom / height, hspace=0.5, wspace=wspace)
    if title is not None:
        fig.suptitle(title, y=1.0 - 0.2 / height, va='top', fontsize=15, fontweight='bold')
    if subtitle is not None:
        fig.text(0.5, 1.0 - 0.62 / height, subtitle, ha='center', va='top', fontsize=11)
    if footnote is not None:
        fig.text(0.6 / width, 0.15 / height, footnote, ha='left', va='bottom', fontsize=9,
                 linespacing=1.4)


def plot_signal_ic_page(
        summary: pd.DataFrame,  # one signal: one row per target and horizon
        dated: pd.DataFrame,  # dated ICs of the same signal and sample
        *,
        decision_target: str,  # target of the history and stability panels
        target_labels: Optional[Mapping[str, str]] = None,  # target to display name, drawing order
        colors: Optional[Sequence[str]] = None,  # one per target, in the same order
        horizon_unit: str = 'periods',  # unit named on the x-axes
        title: Optional[str] = None,
        subtitle: Optional[str] = None,
        footnote: Optional[str] = None,  # may span several lines
        figsize: Tuple[float, float] = (12.0, 8.0),  # inches
) -> plt.Figure:
    """Draw one signal on a 2 by 2 page.

    The top row holds the mean IC and the paired change from the reference target by
    horizon, one line per target. The bottom row holds the dated IC of ``decision_target`` at
    the shortest horizon of ``summary`` and its stability and coverage table, one row per
    horizon. A missing table value prints ``UNAVAILABLE``.

    Args:
        summary: Summary rows of one signal, with horizon, target, both metrics and their
            bounds, n_selected, effective_n, mean_n_assets, ic_ir and hit_rate.
        dated: Dated rows of the same signal and sample, with horizon, target,
            realisation_date, ic and one reference_target.
        decision_target: Target of the history and stability panels.
        target_labels: Target to display name, in drawing order, under the rules of
            ``plot_signal_ic_by_horizon``.
        colors: One colour per target in drawing order.
        horizon_unit: Unit named in the horizon axis labels.
        title: Figure title.
        subtitle: Centred line under the title.
        footnote: Left-aligned block at the bottom. The layout leaves room for four lines.
        figsize: Figure size in inches.

    Returns:
        The figure, neither saved nor closed.

    Raises:
        TypeError: If summary or dated is not a DataFrame.
        ValueError: For missing columns, empty frames, several rows per target and horizon,
            a target without a label, too few colours, an unknown decision_target, several
            reference targets or several dated rows per realisation date in the history.
    """
    _require_frame(summary, 'summary')
    _require_frame(dated, 'dated')
    ic_spec, difference_spec = _SPECS[SignalICMetric.IC], _SPECS[SignalICMetric.DIFFERENCE]
    _require_columns(summary, 'summary', [
        'horizon', 'target', SignalICMetric.IC.value, ic_spec.lower, ic_spec.upper,
        SignalICMetric.DIFFERENCE.value, difference_spec.lower, difference_spec.upper,
        *[column for _, column, _ in _STABILITY_COLUMNS]])
    _require_columns(dated, 'dated', _DATED_COLUMNS)
    _require_unique(summary, 'summary', ['target', 'horizon'])
    entities = _ordered_entities(summary['target'], target_labels, 'target')
    palette = _entity_colors(len(entities), colors)
    position = {key: i for i, (key, _) in enumerate(entities)}
    names = dict(entities)
    if decision_target not in summary['target'].tolist():
        raise ValueError(f'decision_target {decision_target!r} is not a target of summary')
    references = dated['reference_target'].drop_duplicates().tolist()
    if len(references) != 1:
        raise ValueError(f'dated must name one reference target, got {references}')
    reference = references[0]
    shortest = summary['horizon'].min()
    history = dated.loc[dated['target'].eq(decision_target) & dated['horizon'].eq(shortest)]
    if history['realisation_date'].duplicated().any():
        raise ValueError(f'dated has several rows per realisation date for {decision_target!r} '
                         f'at horizon {shortest}; filter it to one signal, sample and group')
    history = history.sort_values('realisation_date', kind='stable')
    name = names.get(decision_target, str(decision_target))

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    try:
        options = dict(line_by='target', labels=target_labels, colors=palette,
                       horizon_unit=horizon_unit)
        plot_signal_ic_by_horizon(summary, metric=SignalICMetric.IC, show_legend=True,
                                  title='Mean IC by horizon', ax=axes[0, 0], **options)
        plot_signal_ic_by_horizon(
            summary, metric=SignalICMetric.DIFFERENCE, show_legend=False,
            title=f'Paired change from {names.get(reference, str(reference))}', ax=axes[0, 1],
            **options)
        _plot_history(axes[1, 0], history, palette[position[decision_target]],
                      f'Dated IC, {name}, horizon {format(shortest, "g")}')
        _plot_stability_table(axes[1, 1], summary.loc[summary['target'].eq(decision_target)],
                              f'Stability and coverage, {name}')
        _decorate_page(fig, title, subtitle, footnote)
    except BaseException:
        plt.close(fig)
        raise
    return signal_page(fig, 'matched-return-adjustments')


def _policy_text(summary: pd.DataFrame) -> str:
    weightings = summary['weighting'].drop_duplicates().tolist()
    if len(weightings) != 1:
        raise ValueError(f'report.summary must hold one weighting policy, got {weightings}')
    weighting, row = weightings[0], summary.iloc[0]
    if weighting == 'equal':
        return 'Full history'
    if weighting == 'rolling':
        return f'Rolling {float(row["rolling_span"]):g}'
    if weighting == 'ewma':
        return f'EWMA span {float(row["ewma_span"]):g}'
    return str(weighting)


def _subtitle(summary: pd.DataFrame, sample: str) -> str:
    as_of = pd.to_datetime(summary['as_of']).max()
    text = str(sample).replace('_', ' ')
    return f'{text[:1].upper()}{text[1:]} sample | {_policy_text(summary)} | through {as_of:%B %Y}'


def _asset_ic_rows(table: pd.DataFrame, summary: pd.DataFrame, sample: str) -> pd.DataFrame:
    _require_frame(table, 'per_asset_ic')
    keys = ['signal', 'target', 'horizon']
    identity = ['ic_scope_id', 'ic_panel_id']
    if not all(set(identity).issubset(frame) for frame in (table, summary)):
        raise ValueError('missing panel identity; recompute dated and per_asset_ic from '
                         'the same observations before combining them')
    metadata = ['as_of', 'method', 'reference_target']
    _require_columns(table, 'per_asset_ic', [*keys, *metadata, 'sample', 'asset', 'ic',
                                             'min_dates'])
    rows = table.loc[table['sample'].eq(sample)].copy()
    rows['as_of'] = pd.to_datetime(rows['as_of'], errors='raise')
    _require_unique(rows, 'per_asset_ic', [*keys, 'asset'])
    shared = [*keys, *identity, *(c for c in metadata if c in summary)]
    report_keys = summary[shared].assign(as_of=pd.to_datetime(summary['as_of'], errors='raise'))
    expected = pd.MultiIndex.from_frame(report_keys.drop_duplicates())
    actual = pd.MultiIndex.from_frame(rows[shared].drop_duplicates())
    if (not expected.difference(actual).empty or not actual.difference(expected).empty
            or rows['min_dates'].nunique(dropna=False) != 1
            or rows['method'].nunique(dropna=False) != 1):
        raise ValueError('per_asset_ic must match the panel identity, report cells, cutoff, '
                         'method and reference and use one min_dates threshold')
    return rows


def _draw_asset_ic_boxes(ax, rows, color, title, horizon_unit):
    if rows.empty:
        ax.set_axis_off()
        return
    labels = []
    for position, (horizon, group) in enumerate(rows.groupby('horizon', observed=True), start=1):
        values = _values(group, 'ic')
        finite = values[np.isfinite(values)]
        labels.append(f'{horizon}\nn={len(finite)}')
        if len(finite):
            ax.boxplot(finite, positions=[position], widths=.55, patch_artist=True,
                       boxprops={'facecolor': color, 'alpha': .5},
                       medianprops={'color': 'black'}, manage_ticks=False)
    ax.set_xticks(np.arange(1, len(labels) + 1), labels)
    ax.set_xlim(.5, len(labels) + .5)
    ax.axhline(0., color='grey', lw=.7, ls='--')
    ax.set_xlabel(f'Horizon ({horizon_unit})')
    ax.set_title(title)


def generate_signal_ic_factsheet(
        report: SignalICReport,  # one weighting policy, no group keys
        *,
        decision_target: str,  # target of the history and stability panels
        sample: str = 'common',  # value of the sample column to report
        signal_labels: Optional[Mapping[str, str]] = None,  # signal to display name, in page order
        target_labels: Optional[Mapping[str, str]] = None,  # target to display name, drawing order
        colors: Optional[Sequence[str]] = None,  # one per target, in the same order
        horizon_unit: str = 'periods',  # unit named on the x-axes
        title: str = 'Signal validation',
        footnote: Optional[str] = None,  # may span several lines
        figsize: Tuple[float, float] = (12.0, 8.0),  # inches
        per_asset_ic: Optional[pd.DataFrame] = None,
) -> List[plt.Figure]:
    """Draw the overview grid page and one page per signal of one sample of a report.

    Page 1 holds one ``plot_signal_ic_grid`` panel of mean IC per target, sharing one colour
    limit, and a note on the markers that quotes the confidence level of the summary. Each
    signal then has its ``plot_signal_ic_page`` and, when the summary has the column
    mean_slope, its ``plot_signal_return_page``. Supplying per_asset_ic adds a boxplot page
    for each signal with its own full-history weighting label.

    Args:
        report: Report for one weighting policy and scope. If estimation used group_by,
            select a single group from both dated and summary before rendering.
        decision_target: Target of the history and stability panels.
        sample: Value of the sample column to report.
        signal_labels: Signal to display name, in page order.
        target_labels: Target to display name, in drawing order.
        colors: One colour per target in drawing order.
        horizon_unit: Unit named in the horizon axis labels.
        title: Leading part of every figure title.
        footnote: Text drawn at the bottom of every page, under the marker note on page 1.
        figsize: Figure size in inches of every page.
        per_asset_ic: Optional compute_per_asset_ic output from the same realised windows,
            cutoff, cells and group. Recompute older tables to attach the panel identity
            when combining axes. Each box shows the distribution of defined ICs across assets.

    Returns:
        The figures in page order, neither saved nor closed.

    Raises:
        TypeError: If report is not a SignalICReport or its tables are not DataFrames.
        ValueError: If the report has no rows for sample, several rows per signal, target and
            horizon, several weighting policies, or decision_target is not one of its targets,
            and for the errors of the panel and page functions.
    """
    if not isinstance(report, SignalICReport):
        raise TypeError(f'report must be a SignalICReport, got {type(report).__name__}')
    _require_frame(report.summary, 'report.summary')
    _require_frame(report.dated, 'report.dated')
    _require_columns(report.summary, 'report.summary', [
        'sample', 'signal', 'target', 'horizon', SignalICMetric.IC.value, 'as_of', 'weighting',
        'ewma_span', 'rolling_span', 'confidence_level'])
    _require_columns(report.dated, 'report.dated', ['sample', 'signal'])
    summary = report.summary.loc[report.summary['sample'].eq(sample)]
    dated = report.dated.loc[report.dated['sample'].eq(sample)]
    if summary.empty:
        raise ValueError(f'report has no summary rows for sample {sample!r}')
    _require_unique(summary, 'report.summary', ['signal', 'target', 'horizon'])
    if 'ic_panel_id' in summary or 'ic_panel_id' in dated:
        keys = ['signal', 'target', 'horizon', 'ic_scope_id', 'ic_panel_id']
        for rows in (summary, dated):
            if (not set(keys).issubset(rows) or rows['ic_scope_id'].nunique(dropna=False) != 1
                    or rows['ic_panel_id'].isna().any()):
                raise ValueError('select one identified report scope in dated and summary')
        if set(summary[keys].itertuples(index=False, name=None)) != set(
                dated[keys].drop_duplicates().itertuples(index=False, name=None)):
            raise ValueError('dated and summary panel identity must match for every cell')
    subtitle = _subtitle(summary, sample)
    if decision_target not in summary['target'].tolist():
        raise ValueError(f'decision_target {decision_target!r} is not a target of the report')
    signals = _ordered_entities(summary['signal'], signal_labels, 'signal')
    targets = _ordered_entities(summary['target'], target_labels, 'target')
    palette = _entity_colors(len(targets), colors)
    asset_rows = None if per_asset_ic is None else _asset_ic_rows(per_asset_ic, summary, sample)
    limit = _default_color_limit(_values(summary, SignalICMetric.IC.value),
                                 _SPECS[SignalICMetric.IC])
    levels = summary['confidence_level'].drop_duplicates().tolist()
    level = ' and '.join(f'{100.0 * float(value):g}%' for value in levels)
    note = (f'* marks an estimate whose pointwise {level} HAC interval excludes zero. '
            f'{NO_INTERVAL} marks an estimate without an interval. '
            f'{UNAVAILABLE} marks a missing estimate.')

    figures = []
    try:
        fig, axes = plt.subplots(1, len(targets), figsize=figsize, squeeze=False)
        figures.append(signal_page(fig, 'cross-sectional-rank-ic'))
        for ax, (target, name) in zip(axes[0], targets):
            plot_signal_ic_grid(summary.loc[summary['target'].eq(target)], rows='signal',
                                metric=SignalICMetric.IC, labels=dict(signals),
                                color_limit=limit, horizon_unit=horizon_unit, title=name, ax=ax)
        _decorate_page(fig, f'{title} | Mean IC', subtitle,
                       note if footnote is None else f'{note}\n{footnote}', footnote_lines=5,
                       left=1.5, wspace=0.35)
        page_options = dict(decision_target=decision_target, target_labels=dict(targets),
                            colors=palette, horizon_unit=horizon_unit, subtitle=subtitle,
                            footnote=footnote, figsize=figsize)
        for signal, name in signals:
            rows = summary.loc[summary['signal'].eq(signal)]
            figures.append(plot_signal_ic_page(rows, dated.loc[dated['signal'].eq(signal)],
                                               title=f'{title} | {name}', **page_options))
            if SignalICMetric.SLOPE.value in summary.columns:
                figures.append(plot_signal_return_page(
                    rows, title=f'{title} | {name} | Slopes and bucket returns',
                    **page_options))
            payoff_metrics = [m for m in (SignalICMetric.PAYOFF, SignalICMetric.PAYOFF_TIMING,
                                          SignalICMetric.PAYOFF_SELECTION) if m.value in rows]
            if payoff_metrics:
                fig, axes = plt.subplots(1, len(payoff_metrics), figsize=figsize, squeeze=False)
                figures.append(signal_page(fig, 'signal-portfolio-return'))
                for ax, metric in zip(axes[0], payoff_metrics):
                    plot_signal_ic_by_horizon(rows, metric=metric, labels=dict(targets),
                                              colors=palette, horizon_unit=horizon_unit, ax=ax)
                _decorate_page(fig, f'{title} | {name} | Signal portfolio return',
                               subtitle, footnote)
            if asset_rows is not None:
                block = asset_rows.loc[asset_rows['signal'].eq(signal)]
                fig, axes = plt.subplots(1, len(targets), figsize=figsize, sharey=True,
                                         squeeze=False)
                figures.append(signal_page(fig, 'per-asset-ic-and-beta'))
                for ax, (target, label), color in zip(axes[0], targets, palette):
                    _draw_asset_ic_boxes(ax, block.loc[block['target'].eq(target)], color,
                                         label, horizon_unit)
                axes[0, 0].set_ylabel('Per-asset time-series IC')
                first = block.iloc[0]
                caption = (f'{sample} sample | {first.method.capitalize()} | equally weighted '
                           f'dates through {first.as_of:%d %b %Y} | '
                           f'minimum {first.min_dates} dates')
                note = ('Boxes show the median and quartiles across assets. Whiskers reach the '
                        'last observation within 1.5 IQR. Points show outliers.\n'
                        'n counts assets with a defined IC. Centred momentum IC can be '
                        'negative under zero predictability.')
                if footnote:
                    note = f'{note}\n{footnote}'
                _decorate_page(fig, f'{title} | {name} | Per-asset time-series IC', caption,
                               note, footnote_lines=5 + note.count('\n'))
    except BaseException:
        for fig in figures:
            plt.close(fig)
        raise
    return figures
