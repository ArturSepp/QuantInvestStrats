"""Printable summaries of paired time-series forecast inference."""

import matplotlib.pyplot as plt
import numpy as np

from qis.plots.derived.signal_documentation import signal_page


def paired_signal_figures(report, *, title, candidate, reference, target_labels, target_unit):
    """Yield pages of paired Pearson IC and standardized-beta effects with adjusted inference.

    Args:
        report: Result of compute_paired_signal_report for a single forecast comparison.
        title: Study or fund name.
        candidate: Display name of the candidate score.
        reference: Display name of the comparison score.
        target_labels: Mapping of target keys to display names.
        target_unit: Units of forward return per signal standard deviation.
    """
    def value(x, fmt):
        return format(x, fmt) if np.isfinite(x) else "—"

    def interval(row):
        if np.isinf(row.ci95_low):
            return "Unbounded"
        if np.isnan(row.ci95_low):
            return "—"
        return f"[{row.ci95_low:+.4f}, {row.ci95_high:+.4f}]"

    for target, frame in report.tests.groupby("target", sort=False):
        ic = frame[frame.metric.eq("ic")].set_index(["group", "lag"])
        beta = frame[frame.metric.eq("beta_per_signal_sd")].set_index(["group", "lag"])
        keys = [(g, h) for g in ic.index.get_level_values(0).unique()
                for h in ic.loc[g].index]
        for first in range(0, len(keys), 22):
            fig = plt.figure(figsize=(12, 8.3))
            fig.text(.065, .925, f"{title} | Paired time-series tests", size=19, weight="bold")
            fig.text(.065, .866, f"{candidate} minus {reference}   /   {target_labels[target]}",
                     size=13)
            rows = []
            for key in keys[first:first + 22]:
                a, b = ic.loc[key], beta.loc[key]
                rows.append([key[0], key[1], f"{a.n_assets}/{b.n_assets}",
                             value(a.effect, "+.4f"), interval(a), value(a.p_holm_family, ".4f"),
                             value(b.effect, "+.4f"), interval(b), value(b.p_holm_family, ".4f")])
            height = min(.57, .026 * (len(rows) + 1))
            ax = fig.add_axes([.065, .81 - height, .87, height])
            ax.axis("off")
            table = ax.table(
                cellText=rows, colLabels=["Group", "Lag", "N (IC/β)", "Δ IC", "95% CI",
                                          "Holm p", "Δ beta", "95% CI", "Holm p"],
                colWidths=[.15, .045, .085, .08, .18, .075, .085, .195, .105],
                bbox=[0, 0, 1, 1], cellLoc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8.5)
            for (i, _), cell in table.get_celld().items():
                cell.set_edgecolor("white")
                cell.set_facecolor("#dce9ee" if i == 0 else "#eef4f6" if i % 2 else "#fafbfc")
                cell.set_text_props(color="#19364b", weight="bold" if i == 0 else "normal")
            fig.text(.065, .155, f"Median within-asset difference. Beta is in {target_unit} "
                     "per within-instrument signal SD, re-estimated in each draw.", size=9)
            fig.text(.065, .117, f"{int(frame.requested_draws.iloc[0]):,} shared date-block draws. "
                     f"Pointwise 95% intervals. One-sided Holm p across {len(keys)} comparisons "
                     "for each metric and target.", size=9)
            fig.text(.065, .079, "Lag is in decision periods. A dash indicates insufficient "
                     "coverage; an unbounded interval indicates too many undefined draws.", size=9)
            yield signal_page(fig, "paired-ic-and-standardised-beta")


def _history_table(ax, values, headers, widths):
    ax.axis("off")
    table = ax.table(
        cellText=values,
        colLabels=headers,
        colWidths=widths,
        cellLoc="right",
        loc="center",
        bbox=[0, 0.02, 1, 0.96],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor("#24495c")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2:
            cell.set_facecolor("#eff3f4")
        if col == 0:
            cell.set_text_props(ha="left")


def paired_history_sensitivity_figures(sensitivity, *, comparison, primary_min_dates,
                                       target_labels, beta_unit, beta_scale=1., beta_header="Δβ",
                                       beta_fmt="+.4f", group_label="Group", asset_label="Assets"):
    """Yield side-by-side IC and standardized beta tables for each target and holding horizon.

    beta_scale converts the reported target units for display only. Counts are shown separately
    when IC and beta qualify different assets or have different numbers of undefined draws.
    """
    for (target, lag), subset in sensitivity.groupby(["target", "lag"], sort=False):
        yield from _history_pages(
            subset, comparison, primary_min_dates, target_labels.get(target, str(target)), lag,
            beta_unit, beta_scale, beta_header, beta_fmt, group_label, asset_label,
        )


def _history_pages(sensitivity, comparison, primary_min_dates, target_label, lag, beta_unit,
                   beta_scale, beta_header, beta_fmt, group_label, asset_label):
    def number(value, scale=1, fmt=".4f"):
        return format(scale * value, fmt) if np.isfinite(value) else "—"

    def interval(row, scale, fmt):
        if np.isnan(row.ci95_low):
            return "—"
        if row.ci95_low == -float("inf") or row.ci95_high == float("inf"):
            return "Unbounded"
        return f"[{row.ci95_low * scale:{fmt}}, {row.ci95_high * scale:{fmt}}]"

    def counts(a, b):
        return str(a) if a == b else f"{a} / {b}"

    groups = sensitivity.group.unique().tolist()
    cutoffs = sorted(sensitivity.min_dates.unique())
    values = sensitivity.set_index(["group", "min_dates", "metric"], verify_integrity=True)
    draw_count = int(sensitivity.requested_draws.iloc[0])
    max_rows = 16
    for start in range(0, len(cutoffs), max_rows):
        visible = cutoffs[start:start + max_rows]
        per_page = max_rows // len(visible)
        for pos in range(0, len(groups), per_page):
            rows = []
            for group in groups[pos:pos + per_page]:
                for i, cutoff in enumerate(visible):
                    ic = values.loc[(group, cutoff, "ic")]
                    beta = values.loc[(group, cutoff, "beta_per_signal_sd")]
                    undefined = counts(ic.undefined_draws if ic.draws else "—",
                                       beta.undefined_draws if beta.draws else "—")
                    rows.append([
                        group if i == 0 else "", cutoff, counts(ic.n_assets, beta.n_assets),
                        undefined, number(ic.effect, fmt="+.4f"), interval(ic, 1, "+.4f"),
                        number(ic.p_holm_family), number(beta.effect, beta_scale, beta_fmt),
                        interval(beta, beta_scale, beta_fmt), number(beta.p_holm_family),
                    ])
            fig = plt.figure(figsize=(12, 8.3))
            fig.text(.055, .925, f"{target_label} | Paired IC and beta by minimum history",
                     fontsize=19, weight="bold")
            fig.text(.055, .87, f"{comparison}   /   Lag {lag}   /   "
                     f"Primary minimum {primary_min_dates} dates", fontsize=12)
            h = .031 * (len(rows) + 1)
            ax = fig.add_axes([.055, .825 - h, .89, h])
            _history_table(
                ax, rows, [group_label, "Min dates", asset_label, "Undefined", "Δ IC",
                           "95% IC CI", "Holm p", beta_header, "95% beta CI", "Holm p"],
                [.17, .068, .056, .085, .072, .172, .072, .074, .159, .072],
            )
            fig.text(.055, .165, "Effects are median within-instrument differences. IC is "
                     f"centred Pearson correlation. Beta is in {beta_unit} per signal SD.",
                     fontsize=9)
            fig.text(.055, .125, f"{draw_count:,} shared calendar-block draws. Intervals are "
                     "pointwise. One-sided Holm p-values cover all groups and lags "
                     "within each metric, target and cutoff.", fontsize=9)
            fig.text(.055, .085, "Counts are shared when equal and shown as IC / beta when they "
                     "differ. A dash means unavailable. Unbounded beta intervals reflect "
                     "undefined draws.", fontsize=9)
            yield signal_page(fig, "minimum-history-sensitivity")
