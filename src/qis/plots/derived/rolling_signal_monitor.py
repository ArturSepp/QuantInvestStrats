"""Distribution over dates and dated trajectories for the rolling signal monitor."""
import math

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from qis.perfstats.rolling_signal_monitor import RollingMonitorMode
from qis.plots.derived.signal_documentation import signal_page


def plot_rolling_signal_monitor(monitor, *, strategy, signal_field, history_lag="Q"):
    """Draw one distribution page and one dated history page from the same estimates.

    Args:
        monitor: Computed RollingSignalMonitor with exported box and dated tables.
        strategy: Display name of the calling strategy.
        signal_field: Formation score selected by the caller.
        history_lag: Lag label for the dated trajectories.

    Returns:
        Two matplotlib figures owned by the caller.
    """
    if history_lag not in monitor.assets:
        raise ValueError(f"unknown history lag {history_lag}")
    historical = monitor.mode == RollingMonitorMode.HISTORICAL
    name = "Historical uncentred EW signal statistic" if historical else "Centred EW Pearson IC"
    method = ("Same-day, lag-specific EW volatility. Full-sample variance seeds. "
              "Descriptive reconstruction." if historical else
              "Prior-row EW volatility (0.94 decay). Formation membership. "
              "At least one span of valid pairs.")
    groups = monitor.boxes.group.unique()
    dates = monitor.dated.realisation_date
    color = "#985c36" if historical else "#276782"
    topic = "historical-rolling-statistic" if historical else "centred-rolling-pearson-ic"
    figures = []
    for draw_boxes in (True, False):
        cols = min(4, len(groups))
        fig, axes = plt.subplots(math.ceil(len(groups) / cols), cols, squeeze=False,
                                 figsize=(14, 8.5), sharey=True)
        figures.append(signal_page(fig, topic))
        h = monitor.boxes.loc[monitor.boxes.lag.eq(history_lag), "lag_rows"].iloc[0]
        subtitle = ("Distribution of daily group medians" if draw_boxes else
                    f"Daily group medians at {history_lag} ({h} input rows)")
        fig.suptitle(f"{name}  |  {subtitle}", x=0.055, y=0.96, ha="left", fontsize=19)
        fig.text(0.055, 0.885, f"{strategy}   /   {signal_field}   /   "
                 f"{dates.min():%d %b %Y} to {dates.max():%d %b %Y}", fontsize=11)
        for ax, group in zip(axes.flat, groups):
            ax.set_title(str(group), loc="left", fontweight="bold", fontsize=12)
            ax.axhline(0, color="#526066", lw=0.8, zorder=0)
            ax.grid(axis="y", color="#e3e6e7", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(-1.05, 1.05)
            ax.tick_params(labelsize=8)
            if draw_boxes:
                table = monitor.boxes.loc[monitor.boxes.group.eq(group)]
                stats = [dict(med=row.median, q1=row.q1, q3=row.q3,
                              whislo=row.whisker_low, whishi=row.whisker_high)
                         for row in table.itertuples()]
                ax.bxp(stats, showfliers=False, patch_artist=True, widths=0.6,
                       boxprops=dict(facecolor=color, alpha=0.55),
                       medianprops=dict(color="black", linewidth=1.2))
                ax.set_xticks(np.arange(1, len(stats) + 1),
                              [f"{label}\n{rows}" for label, rows in zip(table.lag,
                                                                        table.lag_rows)])
            else:
                data = monitor.dated.loc[monitor.dated.group.eq(group)
                                         & monitor.dated.lag.eq(history_lag)]
                ax.plot(data.realisation_date, data["median"], color=color, lw=0.7)
                locator = mdates.AutoDateLocator(minticks=2, maxticks=5)
                ax.xaxis.set_major_locator(locator)
                ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        for ax in list(axes.flat)[len(groups):]:
            ax.set_visible(False)
        note = ("Lag label and input rows on the x-axis. Boxes span the middle 50% of dates. "
                "Whiskers use 1.5 IQR. Outliers are omitted." if draw_boxes else
                "Each observation is the median across instruments with a defined estimate. "
                "Adjacent dates share overlapping return windows.")
        fig.text(0.055, 0.074, method, fontsize=10)
        fig.text(0.055, 0.046, note, fontsize=9)
        fig.subplots_adjust(left=0.055, right=0.985, top=0.81, bottom=0.17,
                            wspace=0.19, hspace=0.46)
    return figures
