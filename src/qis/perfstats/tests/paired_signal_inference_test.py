"""Regression checks for population membership, shared calendar blocks and paired refits."""

import numpy as np
import pandas as pd
import pytest

from qis.perfstats.paired_signal_inference import (
    SEED, compute_paired_lag_tests, compute_paired_signal_report,
)


def test_sparse_moving_group_against_explicit_resampled_regressions():
    dates = pd.bdate_range("2020-01-01", periods=63)
    rng = np.random.default_rng(12)
    x, z, y = rng.normal(size=(3, len(dates)))
    frame = pd.DataFrame(dict(asset="A", end=dates, start=dates - pd.offsets.BDay(),
                              eligible=True, x=x, z=z, y=3 * x + y,
                              sector=np.where(np.arange(len(dates)) % 3 == 0, "R", "S")))
    frame = frame.rename(columns={"start": "formation_date", "end": "realisation_date"})
    frame.loc[10, "x"] = np.nan
    frame.loc[11, "eligible"] = False
    frame = frame.drop([19, 20, 21]).sample(frac=1, random_state=0)
    args = dict(candidate="x", reference="z", target="y", group_column="sector", dates=dates,
                groups=["R", "S", "Empty"], horizon=1, min_dates=7, min_block_rows=9, draws=127)
    result = compute_paired_lag_tests(frame, **args).set_index(["group", "metric"])
    weights = np.random.default_rng([SEED, 1, 0]).multinomial(7, np.full(7, 1 / 7), size=127)
    selected = frame[frame.eligible].dropna(subset=["x", "z", "y"])
    for group in ("Total", "R", "S"):
        sub = selected if group == "Total" else selected[selected.sector.eq(group)]
        block = dates.get_indexer(sub.realisation_date) * 7 // len(dates)
        fitted = []
        for counts in [np.ones(7, dtype=int), *weights]:
            repeated = np.repeat(sub[["x", "z", "y"]].to_numpy(), counts[block], axis=0)
            scores = repeated[:, :2]
            scores = (scores - scores.mean(axis=0)) / scores.std(axis=0)
            corr = np.corrcoef(repeated.T)[:2, 2]
            beta = [np.linalg.lstsq(np.c_[np.ones(len(scores)), v], repeated[:, 2],
                                    rcond=None)[0][1] for v in scores.T]
            fitted.append([corr[0] - corr[1], beta[0] - beta[1]])
        for j, metric in enumerate(["ic", "beta_per_signal_sd"]):
            row = result.loc[(group, metric)]
            effect, *sample = np.asarray(fitted)[:, j]
            assert row.n_assets == 1
            interval = 2 * effect - np.quantile(sample, [.975, .025])
            if metric == "ic":
                interval = np.clip(interval, -2, 2)
            np.testing.assert_allclose([row.effect, row.ci95_low, row.ci95_high],
                                       [effect, *interval], atol=1e-12)
            assert row.p_one_sided == (1 + sum(sample >= 2 * effect)) / 128
    assert result.loc["Empty"].status.eq("no_qualifying_assets").all()


def test_report_keeps_named_groups_horizons_and_common_target_sample():
    dates = pd.bdate_range("2021-02-01", periods=40)
    x = np.sin(np.arange(40))
    frame = pd.DataFrame(dict(asset="A", formation_date=dates - pd.offsets.BDay(),
                              realisation_date=dates, eligible=True, x=x, z=-x, y=x,
                              horizon=1, sector="G", active=x))
    frame.loc[30:, "active"] = np.nan
    frame.loc[30:, "y"] = -100.
    frame = pd.concat([frame, frame.iloc[1::2].assign(
        horizon=2, formation_date=dates[1::2] - 2 * pd.offsets.BDay())])
    args = dict(candidate="x", reference="z", targets=["y", "active"], group_column="sector",
                min_dates=8, min_block_rows=4, draws=39, groups=["G", "Empty"])
    study = compute_paired_signal_report(frame, dates=dates, **args)
    assert len(study.tests) == 24 and len(study.all_lags) == 12
    fields = ["lag", "group", "metric", "effect", "ci95_low", "ci95_high", "p_holm_family"]
    pd.testing.assert_frame_equal(study.tests.query("target=='y'")[fields].reset_index(drop=True),
                                  study.tests.query("target=='active'")[fields].reset_index(drop=True))
    assert study.all_lags.query("group=='Empty'").p_all_lags.isna().all()
    legacy = compute_paired_signal_report(frame.query("horizon==2"), dates=None, **args)
    assert legacy.tests.calendar.eq("completed horizon windows").all()
    assert legacy.tests.lag.eq(2).all() and legacy.tests.lag_rows.eq(1).all()
    with pytest.raises(ValueError, match="non-overlapping"):
        compute_paired_signal_report(frame.assign(formation_date=frame.formation_date
                                                  - pd.offsets.BDay()), dates=dates, **args)


def test_staggered_history_cutoffs_qualify_each_offset_and_adjust_the_full_family():
    from statsmodels.stats.multitest import multipletests
    from qis.perfstats.paired_signal_inference import (
        assemble_paired_history_sensitivity, compute_paired_lag_history_tests,
    )

    dates = pd.bdate_range("2021-02-01", periods=70)
    rng = np.random.default_rng(34)
    options = dict(candidate="x", reference="z", target="y", group_column="sector",
                   dates=dates, min_block_rows=5, draws=99, seed=37, groups=["G", "Absent"])
    grid = [24, 12, 100, 24]
    lags, references = [], []
    for h in (1, 2):
        x, z, noise = rng.normal(size=(3, len(dates)))
        frame = pd.DataFrame(dict(asset="A", realisation_date=dates,
                                  formation_date=dates - h * pd.offsets.BDay(), eligible=True,
                                  sector="G", x=x, z=z, y=x+.5*noise))
        # B has 40 dates, but only 20 windows per offset at the two-row horizon.
        frame = pd.concat([frame, frame.iloc[:40].assign(asset="B")], ignore_index=True)
        lags.append(compute_paired_lag_history_tests(
            frame, horizon=h, offsets=h, min_dates=6, cutoffs=grid, **options,
        ))
        for n in (6, 12, 24, 100):
            reference = compute_paired_lag_tests(frame, horizon=h, offsets=h, min_dates=n,
                                                 **options)
            references.append(reference.assign(min_dates=n))
    primary, history = assemble_paired_history_sensitivity(
        {"y": lags}, candidate="x", reference="z", min_dates=6, cutoffs=grid,
        draws=99, seed=37, min_block_rows=5, calendar="return rows", staggered=True,
    )
    assert history.min_dates.unique().tolist() == [12, 24, 100]
    assert primary.tests.min_dates.eq(6).all()
    cells = pd.concat([primary.tests, history])
    assert cells.offsets.equals(cells.lag_rows)
    counts = cells.query("min_dates == 24 and group == 'Total' and metric == 'ic'")
    assert counts.set_index("lag").n_assets.to_dict() == {1: 2, 2: 1}
    keys = ["min_dates", "metric", "group", "lag"]
    expected = pd.concat(references).set_index(keys).sort_index()
    actual = cells.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(actual[expected.columns], expected, check_exact=True)
    for _, family in actual.groupby(level=["min_dates", "metric"]):
        raw = family.p_one_sided
        holm = multipletests(raw.fillna(1.), method="holm")[1]
        np.testing.assert_allclose(family.p_holm_family, np.where(raw.notna(), holm, np.nan))
    for invalid in ([], [1], [True], [2.5]):
        with pytest.raises(ValueError, match="cutoffs"):
            compute_paired_lag_history_tests(frame, cutoffs=invalid, horizon=1, **options)
