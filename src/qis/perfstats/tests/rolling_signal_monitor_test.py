"""Independent row-clock and moment checks for overlapping rolling signal diagnostics."""
import numpy as np
import pandas as pd
import pytest

from qis.perfstats.rolling_signal_monitor import HISTORICAL_LAGS, compute_rolling_signal_monitor


def panel():
    dates = pd.bdate_range("2020-01-02", periods=190)
    rng = np.random.default_rng(52)
    scores = pd.DataFrame(rng.normal(size=(len(dates), 3)), index=dates, columns=list("ABC"))
    # Each asset changes sign at a different time. The early regime is shared.
    signs = np.where(np.arange(len(dates))[:, None] < [60, 95, 130], 1.0, -1.0)
    returns = 0.01 * (signs * scores.shift(7).fillna(0) + 0.1 * rng.normal(size=scores.shape))
    return returns, scores, pd.Series({"A": "Rates", "B": "Rates", "C": "Equity"})


def reference(r, s, h, historical, member):
    """Scalar variance recursion and explicit weighted sums on actual matched dates."""
    r, s = r.copy(), s.copy()
    n = len(r)
    decay = (h - 1) / (h + 1)
    if historical:
        r, s = np.nan_to_num(r), np.nan_to_num(s)
    var = np.nan
    scaled = np.full(n, np.nan)
    for t, value in enumerate(r):
        previous = var
        if np.isfinite(value):
            d = decay if historical else 0.94
            var = d * var + (1 - d) * value**2 if np.isfinite(var) else value**2
        sigma = np.sqrt(var if historical else previous)
        if np.isfinite(sigma) and not np.isclose(sigma, 0):
            scaled[t] = value / sigma
    x, y, answer = (np.full(n, np.nan) for _ in range(3))
    for t in range(h - 1, n):
        y[t] = scaled[t-h+1:t+1].sum()
        if t >= h and (historical or member[t-h]):
            x[t] = s[t-h]
    vx, vy, cross = np.nanmean(x*x), np.nanmean(y*y), 0.0
    valid = np.isfinite(x*y)
    for t in range(1, n):
        if historical:
            if np.isfinite(x[t]):
                vx = decay*vx + (1-decay)*x[t]**2
            if np.isfinite(y[t]):
                vy = decay*vy + (1-decay)*y[t]**2
            if valid[t]:
                cross = decay*cross + (1-decay)*x[t]*y[t]
            if valid[:t+1].any() and not np.isclose(np.sqrt(vx*vy), 0):
                answer[t] = cross / np.sqrt(vx*vy)
        elif valid[t]:
            rows = np.flatnonzero(valid[:t+1])
            if len(rows) >= h:
                weights = decay ** (t - rows)
                dx = x[rows] - np.average(x[rows], weights=weights)
                dy = y[rows] - np.average(y[rows], weights=weights)
                answer[t] = np.sum(weights*dx*dy) / np.sqrt(np.sum(weights*dx**2)
                                                            * np.sum(weights*dy**2))
    return answer


@pytest.mark.parametrize("mode", ["historical", "pearson"])
def test_rolling_moments_match_scalar_oracle(mode):
    r, s, groups = panel()
    r.iloc[66, 0] = np.nan
    s.iloc[53:58, 0] = np.nan
    member = pd.DataFrame(True, index=r.index, columns=r.columns)
    member.iloc[80:90, 0] = False
    end = r.index[167]
    result = compute_rolling_signal_monitor(r, s[s.columns[::-1]], groups, mode=mode,
                                            eligibility=member, as_of=end,
                                            lags=[("W", 7), ("1M", 30)])
    for label, h in [("W", 7), ("1M", 30)]:
        expected = reference(r.A.loc[:end].to_numpy(), s.A.loc[:end].to_numpy(), h,
                             mode == "historical", member.A.to_numpy())
        np.testing.assert_allclose(result.assets[label].A, expected, atol=2e-12, equal_nan=True)
    assert dict(HISTORICAL_LAGS) == dict(W=7, **{"2W": 14, "3W": 21, "1M": 30, "2M": 60,
                                                  "Q": 91, "2Q": 182, "3Q": 273, "A": 365})


def test_date_boxes_and_point_in_time_invariance():
    r, s, groups = panel()
    kwargs = dict(mode="pearson", lags=[("W", 7)])
    result = compute_rolling_signal_monitor(r, s, groups, **kwargs)
    early = compute_rolling_signal_monitor(r, s, groups, start=r.index[22], as_of=r.index[100],
                                          **kwargs)
    pd.testing.assert_frame_equal(early.assets["W"], result.assets["W"].iloc[22:101])
    rows = result.dated.query("group == 'Rates'").set_index("realisation_date")
    expected = result.assets["W"][["A", "B"]].median(axis=1)
    np.testing.assert_allclose(rows["median"], expected, equal_nan=True)
    np.testing.assert_array_equal(rows.n_assets, result.assets["W"][["A", "B"]].count(axis=1))
    q = expected.quantile([0.25, 0.5, 0.75]).to_numpy()
    box = result.boxes.set_index("group").loc["Rates"]
    np.testing.assert_allclose(q, box[["q1", "median", "q3"]].astype(float))
    assert box.n_dates == expected.count()
    prior_vol = np.sqrt(r.pow(2).ewm(alpha=.06, adjust=False).mean()).shift(1)
    target = r.div(prior_vol).rolling(7).sum()
    static = s.shift(7).corrwith(target)[["A", "B"]].quantile([.25, .5, .75])
    assert np.max(np.abs(q - static)) > 0.15


def test_undefined_assets_and_group_contract():
    r, s, groups = panel()
    s["A"] = 0
    for mode in ("historical", "pearson"):
        result = compute_rolling_signal_monitor(r, s, groups, mode=mode, lags=[("W", 7)])
        assert result.assets["W"].A.isna().all()
        assert result.dated.query("group == 'Rates'").n_assets.max() == 1
    with pytest.raises(ValueError, match="group"):
        compute_rolling_signal_monitor(r, s, groups.drop("A"), mode="pearson")
