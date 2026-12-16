"""Page layouts for the detached selected-factor report."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from qis.plots.table import plot_df_table
from qis.portfolio.stress._figures import BLUE, INK, RED, _bars


TEAL = "#00766F"
_TITLES = {"ME": "Monthly returns", "QE": "Quarterly returns", "": "Current exposures"}


def _short(value, size):
    """Clip long display names without dropping the source identifiers from the data."""
    label = " ".join(str(value).split())
    return label if len(label) <= size else label[:size - 1] + "…"


def _count(frame, noun):
    """Label a count of positions or holdings."""
    return f"{len(frame)} {noun}{'' if len(frame) == 1 else 's'}"


def _number(value, percent=False):
    """Display missing estimates and suppress minus signs on rounded zero."""
    if pd.isna(value):
        return "—"
    return f"{value:+z.2%}" if percent else f"{value:+z.2f}"


def _table(fig, box, frame, first, widths, size=10):
    """Lay out a QIS table in a fixed area with left-aligned source identifiers."""
    ax = fig.add_axes(box)
    plot_df_table(frame, ax=ax, index_column_name=first, fontsize=size, col_widths=widths,
                  header_color=INK, header_text_color="white", left_aligned_first_col=True,
                  row_colors=["#EAF2F5", "white"], linewidth=.5, edge_color="white")
    for table in ax.tables:
        for (row, col), cell in table.get_celld().items():
            cell.PAD = .035
            if row and col:
                cell.get_text().set_ha("center")


def _header(fig, exposure, config, title, number):
    """Show supplied dates, risk horizon context and the original denominator."""
    meta = exposure.metadata
    fig.text(.04, .943, _short(title, 76), fontsize=22, weight="bold", color=INK)
    fig.text(.96, .944, _short(config.portfolio_name, 32), ha="right",
             fontsize=12, weight="bold", color=TEAL)
    dates = []
    if config.estimation_start is not None:
        dates.append(f"Estimation period: {config.estimation_start:%d %b %Y} – "
                     f"{config.estimation_end:%d %b %Y}")
    if config.span_months is not None:
        dates.append(f"EWMA span: {config.span_months:g} months")
    dates += [f"Positions {pd.Timestamp(meta['valuation_date']):%d %b %Y}",
              f"Model {pd.Timestamp(meta['risk_date']):%d %b %Y}",
              f"{_short(meta['denominator_label'], 26)} {meta['reference_currency']} "
              f"{meta['reporting_denominator']:,.2f}"]
    fig.text(.04, .902, "    |    ".join(dates), color=BLUE, fontsize=10.5)
    fig.text(.04, .027, _short(config.note or config.portfolio_name, 175),
             color=BLUE, fontsize=9.5)
    fig.text(.96, .027, str(number), ha="right", color=INK, fontsize=10)


def _notes(fig, groups, top, step):
    """Render aligned column definitions with ample separation from the figures."""
    for x, gap, entries in groups:
        for i, (key, value) in enumerate(entries):
            y = top - i * step
            fig.text(x, y, key, color=TEAL, weight="bold", fontsize=10)
            fig.text(x + gap, y, value, color=INK, fontsize=10)


def _contributions(fig, holdings):
    """Rank signed contributions on either side of a common zero line."""
    values = holdings.total
    positive = values[values > 0].nlargest(10)
    negative = values[values < 0].nsmallest(10)
    ranked = pd.concat([positive, negative.iloc[::-1]])
    ax = fig.add_axes([.14, .185, .303, .303])
    if ranked.empty:
        ax.text(.5, .5, "No nonzero contributions", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    labels = [_short(key, 15) for key in ranked.index]
    series = ranked.reset_index(drop=True).rename("Contribution")
    _bars(ax, series, "", percent=True)
    ax.set_yticks(np.arange(len(ranked)), labels=labels, fontsize=9)
    for patch, value in zip(ax.patches, ranked):
        patch.set_facecolor(TEAL if value > 0 else RED)
    ax.set_ylim(len(ranked) - .5, -.5)
    width = max(ranked.abs())
    ax.set_xlim(min(ranked.min(), 0) - width * .34, max(ranked.max(), 0) + width * .34)
    ax.set_xticks([])
    ax.set_ylabel("")
    ax.set_xlabel("")
    ax.spines[:].set_visible(False)


def _curve(fig, grid, target, horizon):
    """Plot the exact conditional grid with its local one-sigma band."""
    ax = fig.add_axes([.555, .215, .396, .273])
    period = "One-month" if np.isclose(horizon, 1 / 12) else f"{horizon * 12:g}-month"
    ax.fill_between(grid.index, grid.lower_1sigma, grid.upper_1sigma, color="#DDECF2",
                    label=f"{period} band (±1 standard deviation)")
    ax.plot(grid.index, grid.portfolio_return, lw=2.3, color=BLUE, label="With co-moves")
    ax.axhline(0, lw=.65, color=INK)
    ax.axvline(0, lw=.65, color=INK)
    ax.set_xlim(grid.index[0], grid.index[-1])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1., decimals=1))
    ax.set_xlabel(f"{target} factor return", color=INK)
    ax.set_ylabel("Portfolio return", color=INK)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="y", color="white", lw=.65)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.legend(loc="upper left", fontsize=9, frameon=False)


def _summary(fig, exposure, tables, target, channel):
    """Compare the headline scenario with fixed and conditional market responses."""
    shocks = tables["scenarios"]
    shock = shocks.at[exposure.spec.headline, "factor_return"]
    coverage = tables["coverage"]
    partial = coverage.status.eq("excluded").any()
    scope = "Modelled subtotal" if partial else "Portfolio"
    via = f"Via {_short(channel, 10)}" if channel else None
    columns = {"conditional": "Co-moves", "fixed": "Fixed", "total": "Total beta",
               "direct": "Direct"}
    if channel:
        columns["via_channel"] = via
    columns.update(other="Other", variance_share="Var. share")
    head = tables["headline"]
    shown = pd.DataFrame(index=head.index)
    for key, label in columns.items():
        if key == "variance_share":
            shown[label] = head[key].map("{:.2%}".format)
        else:
            shown[label] = head[key].map(lambda x: _number(x, key in ("fixed", "conditional")))
    shown.index = [scope] + ([_short(channel, 16)] if channel else [])
    fig.text(.04, .845, f"{target} move of {shock:+.2%} and sensitivity by channel",
             color=INK, weight="bold", fontsize=14)
    caption = "Modelled stress returns" if partial else "Portfolio stress returns"
    fig.text(.673, .845, caption, color=INK, weight="bold", fontsize=14)
    widths = [1.65, 1.05, .9, 1., .85] + ([1.45] if channel else []) + [.85, 1.]
    _table(fig, [.04, .704, .605, .118], shown, "Exposure", widths)
    selected = shocks.iloc[:4]
    if len(shocks) > 4:
        if exposure.spec.headline not in selected.index:
            selected = pd.concat([selected.iloc[:3], shocks.loc[[exposure.spec.headline]]])
        fig.text(.673, .653, f"4 of {len(shocks)} scenarios shown. See the scenario table.",
                 color=BLUE, fontsize=9)
    display = selected[["conditional", "fixed"]].map(lambda x: _number(x, True))
    display.columns = ["Co-moves", "Fixed"]
    labels = []
    for key, move in selected.factor_return.items():
        name = key.removeprefix(exposure.spec.factor + " ")
        if name in {f"{move:+.0%}", f"{move:+.1%}", f"{move:+.2%}"}:
            name = ""
        labels.append(f"{_short(name, 15)}   {move:+.2%}".strip())
    display.index = labels
    _table(fig, [.673, .676, .287, .146], display, "Shock", [2.2, 1., .9], 9)
    fig.text(.04, .663, f"{scope} beta   {exposure.portfolio.total:+z.2f}     /     "
             f"{_count(tables['holdings'], 'holding')}     /     "
             f"Signed weight   {tables['holdings'].weight.sum():.2%}",
             fontsize=13, weight="bold", color=TEAL)
    _notes(fig, [
        (.04, .081, [("Co-moves", "Other factors move with the target."),
                     ("Fixed", "Only the selected factor moves.")]),
        (.365, .088, [("Direct", "Loading with other factors fixed."),
                      (via or "Other", "Effect through the channel factor." if via else
                       "All indirect effects.")]),
        (.673, .078, [("Total beta", "Direct plus all indirect effects."),
                      ("Var. share", "Squared model correlation.")]),
    ], .609, .028)
    fig.text(.04, .529, "Largest contributions and offsets", weight="bold", color=INK, fontsize=14)
    fig.text(.515, .529, f"Sensitivity to {target} returns", weight="bold", color=INK, fontsize=14)
    _contributions(fig, tables["holdings"])
    _curve(fig, exposure.grid, target, exposure.metadata["horizon_years"])
    notes = []
    for status, label in (("excluded", "Unknown exposure"), ("fixed_cash", "Fixed cash")):
        block = coverage.loc[coverage.status == status]
        if len(block):
            notes.append(f"{label}  {_count(block, 'position')} ({block.weight.sum():.2%})")
    if "frequency" in tables["holdings"]:
        for key, name in (("ME", "Monthly"), ("QE", "Quarterly")):
            block = tables["holdings"].loc[tables["holdings"].frequency == key]
            if len(block):
                notes.append(f"{name}  {_count(block, 'position')} "
                             f"({block.weight.sum():.2%}) to {block.last_return.max():%b %Y}")
    fig.text(.04, .12, "    /    ".join(notes), fontsize=10, weight="bold", color=TEAL)
    fig.text(.04, .087, "Weight × total beta gives the contribution. A 1.00% contribution "
             "adds 0.01 to portfolio beta. Scenario returns use full revaluation.",
             fontsize=10, color=INK)
    if channel:
        fig.text(.04, .06, "Other includes all remaining factors. The comparison row shows "
                 "the channel factor’s own response to the selected shock.", color=INK, fontsize=10)


def _blocks(holdings):
    """Keep stable ties and break each native calendar into complete blocks of 15."""
    groups = (holdings.frequency.fillna("") if "frequency" in holdings
              else pd.Series("", index=holdings.index))
    for key in _TITLES:
        group = holdings.loc[groups == key].sort_values(
            "total", key=lambda x: x.abs(), ascending=False, kind="stable")
        for start in range(0, len(group), 15):
            yield key, group.iloc[start:start + 15]


def _holding_page(fig, rows, freq, config):
    """Present per-unit slopes separately from contributions to portfolio beta."""
    latest = f"    /    Latest return  {rows.last_return.max():%d %b %Y}" if freq else ""
    span = config.loading_spans.get(freq)
    if span is not None:
        latest += f"    /    Loading span  {span:g} " + ("quarters" if freq == "QE" else "months")
    count = _count(rows, "holding")
    fig.text(.04, .844, f"{count}    /    Signed weight  {rows.weight.sum():.2%}" + latest,
             fontsize=14, weight="bold", color=TEAL)
    table = pd.DataFrame(index=rows.index)
    table["Instrument"] = rows.name.map(lambda name: _short(name, 44))
    table["Weight"] = rows.weight.map("{:z.2%}".format)
    if freq:
        table["Qtrs" if freq == "QE" else "Months"] = rows.periods.map("{:.0f}".format)
        table["Observed"] = rows.observed.map(_number)
        table["Fitted"] = rows.fitted.map(_number)
    table["Direct"] = rows.unit_direct.map(_number)
    table["Total"] = rows.unit_total.map(_number)
    table["Contribution"] = rows.total.map(lambda x: _number(x, True))
    table.index = [_short(k, 19) for k in rows.index]
    height = .031 * (len(rows) + 1)
    widths = [1.8, 3.85, .94] + ([.8, .91, .86] if freq else []) + [.86, .86, 1.27]
    _table(fig, [.04, .799 - height, .92, height], table, "Holding", widths, 10)
    left = [("Holding", "Source identifier of the position."),
            ("Weight", "Signed value divided by the full reporting denominator.")]
    if freq:
        left += [("Observed", "Sensitivity of reported returns over the available periods."),
                 ("Fitted", "Sensitivity of modelled returns over those same periods.")]
    _notes(fig, [
        (.04, .088, left),
        (.52, .095, [("Direct", "Factor loading with all other factors held fixed."),
                      ("Total", "Direct and indirect effects using common covariance."),
                      ("Contribution", "Weight × Total. Each 1.00% adds 0.01 to beta.")]),
    ], .226, .033)
    if freq:
        fig.text(.04, .071, "Fitted uses the holding’s own return history. Total uses the common "
                 "stress covariance. The two estimates can differ even in sign.",
                 fontsize=11, color=BLUE)
        if freq == "QE" and len(rows) <= 10:
            flips = rows.loc[rows.fitted * rows.unit_total < 0]
            if len(flips):
                key = (flips.fitted - flips.unit_total).abs().idxmax()
                row = rows.loc[key]
                fig.text(.04, .366, f"{_short(key, 25)}    /    Quarterly fit "
                         f"{row.fitted:+z.2f}    /    Common-horizon beta {row.unit_total:+z.2f}"
                         f"    /    Contribution {row.total:+.2%}", color=TEAL,
                         fontsize=13, weight="bold")


def _pages(exposure, config, tables, start_page):
    """Close partially drawn pages on failure and transfer completed figures to the caller."""
    target = _short(config.factor_label or exposure.spec.factor, 26)
    channel = config.channel_label or exposure.spec.channel_factor
    cover = f"{target} exposure and stress scenarios"
    for offset, (freq, rows) in enumerate(
        [(None, None), *_blocks(tables["holdings"])], start_page
    ):
        title = cover if freq is None else f"{target} exposure by holding   /   {_TITLES[freq]}"
        fig = plt.figure(figsize=(16.54, 11.69), facecolor="white")
        try:
            _header(fig, exposure, config, title, offset)
            if rows is None:
                _summary(fig, exposure, tables, target, channel)
            else:
                _holding_page(fig, rows, freq, config)
        except BaseException:
            plt.close(fig)
            raise
        yield title, fig
