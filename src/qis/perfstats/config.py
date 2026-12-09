"""
the configuration objects of the performance layer: what a statistic is called, how it is
formatted, and on what grid it is computed.

``PerfStat`` is the column set of every performance table, each member a ``ColVar`` carrying its
display names and its ``ValueType``, so formatting travels with the statistic. ``PerfParams``
holds the sampling frequencies and the return convention, ``SharpeConvention`` selects which of
the three Sharpe numerators a number reports, and ``ReturnTypes`` fixes log against arithmetic.

Frequencies are explicit, not inferred: the defaults are ``freq_vol='ME'``, ``freq_reg='QE'`` and
``freq_drawdown='D'``, the last daily so the peak-to-trough path is not smoothed onto the
reporting grid. Passing ``freq`` sets ``freq_vol``, ``freq_reg`` and ``freq_excess_return`` only;
``freq_drawdown`` takes ``freq`` only when it is passed as None (its default 'D' is kept), and
``freq_skewness`` is never touched. Column-preset tuples are what reporting selects from; the
numbers themselves are ``perf_stats.py``.
"""
from __future__ import annotations

import pandas as pd
from dataclasses import dataclass
from typing import Optional
from enum import Enum

from qis.utils.generic import ColVar, ValueType


class ReturnTypes(Enum):
    """
    how a price series is converted to a return.

    The choice is stated rather than assumed: log and arithmetic returns aggregate differently
    across time and across assets, and the difference is not a rescaling. Functions taking
    ``is_log_returns`` map onto LOG and RELATIVE.

    Attributes:
        RELATIVE: arithmetic return, S1 / S0 - 1, for finite positive endpoints; additive across
            assets within a period
        LOG: log return, ln(S1 / S0), for finite positive endpoints; additive across periods for
            one asset
        DIFFERENCE: absolute change, S1 - S0, for finite signed series already in rate or spread
            space, where a ratio is meaningless
        LEVEL: the finite signed end-of-period level itself, S1
        LEVEL0: the finite signed start-of-period level, S0
    """
    RELATIVE = 'Relative'  # =S1/S0-1
    LOG = 'Log'  # =ln(S1/S0)
    DIFFERENCE = 'Diff'  # =S1-S0
    LEVEL = 'Level'  # =S1
    LEVEL0 = 'Level0'  # =S0


class RegimeType(Enum):
    RETURNS = 'returns'
    LEVELS = 'levels'
    AVG = 'averages'


class RegimeData(Enum):
    """
    which statistic a regime-conditional table reports.

    Selects the panel produced by :func:`compute_regimes_pa_perf_table` and rendered by
    :func:`plot_regime_data`. Only the average is a within-regime statistic; the p.a. and Sharpe
    panels are frequency-weighted *contributions* of each regime to a full-sample total, so they
    add up across regimes and are not the return or Sharpe ratio earned inside a regime.

    Attributes:
        REGIME_AVG: conditional mean periodic return within each regime, m_g, on the
            classifier's grid and return basis
        REGIME_PA: per-annum contribution of each regime, exp(af * p_g * m_g) - 1 with p_g the
            regime frequency, shifted by p_g times the residual so the regimes add up to the
            table's ``PA_RETURN`` (native endpoints)
        REGIME_SHARPE: Sharpe-ratio contribution of each regime in the convention carried on
            ``PerfParams.sharpe_convention``: under ARITHMETIC and LOG, sqrt(af) * p_g * m_g
            over the full-sample standard deviation, adding up to the Sharpe ratio on the
            regime grid; under PA, the REGIME_PA contribution over ``VOL``, adding up to
            ``PA_RETURN / VOL``, which equals ``SHARPE_RF0`` only when the native endpoints lie
            on the ``freq_vol`` grid. See ``qis/docs/sharpe_conventions.md``
    """
    REGIME_AVG = 'Average'
    REGIME_PA = 'P.a.'
    REGIME_SHARPE = '-Sharpe'


class PerfStat(ColVar, Enum):
    """
    the column set of every performance table in qis.

    Performance output is a frame indexed by asset with PerfStat members as columns, so a
    statistic is selected by enum member rather than by a string literal that can drift.

    Each member is a :class:`ColVar` carrying its display name, its short and wrapped labels
    for table headers, and its :class:`ValueType`, which fixes how the number is formatted —
    percent, ratio, date or count. Formatting therefore travels with the statistic instead of
    being reapplied at each call site.

    Members whose name ends in ``_RF0`` use a zero risk-free rate; the excess variants deduct
    ``PerfParams.rates_data`` and, without it, equal their zero-rate counterparts. The Sharpe
    members are fixed columns, one family per convention: ``SHARPE_RF0``/``SHARPE_EXCESS``
    (compound p.a.), ``SHARPE_LOG_AN``/``SHARPE_LOG_EXCESS`` (log) and
    ``SHARPE_ARITH``/``SHARPE_ARITH_EXCESS`` (arithmetic). The labels 'Sharpe (rf=0)' and
    'Ex Sharpe' denote the compound p.a. convention; the labels are column names that downstream
    code selects on, so the convention is stated here rather than added to them.
    ``PerfParams.sharpe_convention`` does not change these columns; it selects the convention of
    the regime-conditional Sharpe contributions (``BEAR_SHARPE`` and its analogues), whose labels
    likewise do not carry it.

    ``WORST`` and ``BEST`` are the extreme simple returns on the ``PerfParams.freq_drawdown`` grid
    (daily by default), not on ``freq_vol``. ``SKEWNESS`` and ``KURTOSIS`` are sampled on
    ``freq_skewness``.

    A member's ``name`` attribute is the ``ColVar`` display label, not the enumeration name:
    ``PerfStat.VOL.name == 'Vol'``. The ``ColVar`` field shadows ``Enum.name`` and is kept because
    it is how the labels are read throughout qis; use ``PerfStat.VOL._name_`` or
    ``PerfStat['VOL']`` for the member name.
    """
    START_DATE = ColVar(name='Start date', short_n='Start\ndate', value_type=ValueType.DATE)
    END_DATE = ColVar(name='End date', short_n='End\ndate', value_type=ValueType.DATE)
    START_PRICE = ColVar(name='Start', short_n='Start\nprice', value_type=ValueType.PRICE)
    END_PRICE = ColVar(name='End', short_n='End\nprice', value_type=ValueType.PRICE)
    NUM_OBS = ColVar(name='Num Obs', short_n='Num\nObs', value_type=ValueType.INT)

    # computed in compute_pa_return_dict
    TOTAL_RETURN = ColVar(name='Total', short_n='Total\nreturn', value_type=ValueType.PERCT0)
    NAV1 = ColVar(name='1$ Invested', short_n='1$ Invested', value_type=ValueType.FLOAT)
    NUM_YEARS = ColVar(name='Num Years', short_n='Num\nYears', value_type=ValueType.FLOAT)

    # base returns for sharpe
    PA_RETURN = ColVar(name='P.a. return', short='P.a.', short_n='P.a.\nreturn', value_type=ValueType.PERCT)
    PA_EXCESS_RETURN = ColVar(name='P.a. excess return', short_n='P.a.\nexcess', value_type=ValueType.PERCT)
    AN_LOG_RETURN = ColVar(name='An. log return', short_n='An. log\nreturn', value_type=ValueType.PERCT)
    AN_LOG_EXCESS_RETURN = ColVar(name='An. log return ex', short_n='An ex\nlog-return', value_type=ValueType.PERCT)
    AVG_LOG_RETURN = ColVar(name='AvgLogReturn', short_n='AvgReturn', value_type=ValueType.PERCT)
    AN_ARITH_RETURN = ColVar(name='An. arith return', short_n='An. arith\nreturn', value_type=ValueType.PERCT)  # a * mean(r_m), simple returns at freq_vol
    AN_ARITH_EXCESS_RETURN = ColVar(name='An. arith excess return', short_n='An. arith\nexcess', value_type=ValueType.PERCT)  # a * mean(r_m - rf_m)
    AVG_ARITH_RETURN = ColVar(name='Avg Arith Return', short_n='AvgArith\nReturn', value_type=ValueType.PERCT)
    AVG_ARITH_EXCESS_RETURN = ColVar(name='Avg Arith Ex return', short_n='Avg Arith\nEx return', value_type=ValueType.PERCT)

    # computed charpe ratios
    SHARPE_RF0 = ColVar(name='Sharpe (rf=0)', short='Sharpe(rf=0)', short_n='Sharpe\n(rf=0)', value_type=ValueType.SHARPE)  # compounded returns with rate = 0.0
    SHARPE_EXCESS = ColVar(name='Ex Sharpe', short='ExSharpe', short_n='Excess\nSharpe', value_type=ValueType.SHARPE)  # compunded with given rate
    SHARPE_LOG_AN = ColVar(name='Log Sharpe', short_n='Log\nSharpe', value_type=ValueType.SHARPE)  # log return
    SHARPE_LOG_EXCESS = ColVar(name='Log Ex Sharpe', short_n='Log Ex\nSharpe', value_type=ValueType.SHARPE)
    SHARPE_ARITH = ColVar(name='Sharpe Arith', short_n='Sharpe\nArith', value_type=ValueType.SHARPE)  # using avg return
    SHARPE_ARITH_EXCESS = ColVar(name='Ex Sharpe Arith', short_n='ExSharpe\nArith', value_type=ValueType.SHARPE)  # using avg return

    # risk measures
    VOL = ColVar(name='Vol', short_n='An. vol', value_type=ValueType.PERCT)
    DOWNSIDE_VOL = ColVar(name='DownVol', short_n='DownVol', value_type=ValueType.PERCT)
    SORTINO_RATIO = ColVar(name='Sortino', short_n='Sortino', value_type=ValueType.SHARPE)
    CALMAR_RATIO = ColVar(name='Calmar', short_n='Calmar', value_type=ValueType.SHARPE)

    MAX_DD = ColVar(name='Max DD', short='MaxDD', short_n='Max\nDD', value_type=ValueType.PERCT0)
    CURRENT_DD = ColVar(name='Current DD', short='CurDD', short_n='Current\nDD', value_type=ValueType.PERCT0)
    MAX_DD_VOL = ColVar(name='Max DD/Vol', short='MaxDD/Vol', short_n='Max DD\n/Vol', value_type=ValueType.FLOAT)
    SKEWNESS = ColVar(name='Skewness', short='Skew', short_n='Skew', value_type=ValueType.FLOAT2)
    KURTOSIS = ColVar(name='Kurtosis', short_n='Kurt', value_type=ValueType.FLOAT)
    NORMTEST = ColVar(name='P-val', short_n='P-val', value_type=ValueType.FLOAT4)
    WORST = ColVar(name='Worst', short_n='Worst', value_type=ValueType.PERCT)
    BEST = ColVar(name='Best', short_n='Best', value_type=ValueType.PERCT)
    POSITIVE = ColVar(name='Positive', short_n='Positive', value_type=ValueType.PERCT)

    # regime conditional performances; labels match the columns of the regime table,
    # f"{regime} {RegimeData.REGIME_AVG.value}" and so on
    BEAR_AVG = ColVar(name='Bear Average', short_n='Bear\nAvg', value_type=ValueType.PERCT)
    NORMAL_AVG = ColVar(name='Normal Average', short_n='Normal\nAvg', value_type=ValueType.PERCT)
    BULL_AVG = ColVar(name='Bull Average', short_n='Bull\nAvg', value_type=ValueType.PERCT)

    BEAR_PA = ColVar(name='Bear P.a.', short_n='Bear\nP.a.', value_type=ValueType.PERCT)
    NORMAL_PA = ColVar(name='Normal P.a.', short_n='Normal\nP.a.', value_type=ValueType.PERCT)
    BULL_PA = ColVar(name='Bull P.a.', short_n='Bull\nP.a.', value_type=ValueType.PERCT)

    BEAR_SHARPE = ColVar(name='Bear-Sharpe', short_n='Bear-\nSharpe', value_type=ValueType.SHARPE)
    NORMAL_SHARPE = ColVar(name='Normal-Sharpe', short_n='Normal-\nSharpe', value_type=ValueType.SHARPE)
    BULL_SHARPE = ColVar(name='Bull-Sharpe', short_n='Bull-\nSharpe', value_type=ValueType.SHARPE)

    # stats related
    AVG = ColVar(name='Avg', short_n='Avg', value_type=ValueType.FLOAT)
    T_STAT = ColVar(name='T-stat', short_n='T-stat', value_type=ValueType.FLOAT)
    STD = ColVar(name='Std', short_n='Std', value_type=ValueType.FLOAT)
    STD_AN = ColVar(name='Std An', short_n='Std AN', value_type=ValueType.FLOAT)
    MEDIAN = ColVar(name='Median', short_n='50-Q', value_type=ValueType.FLOAT)
    MIN = ColVar(name='Min', short_n='Min', value_type=ValueType.FLOAT)
    MAX = ColVar(name='Max', short_n='Max', value_type=ValueType.FLOAT)
    QUANT_M_1STD = ColVar(name='-1std', short_n='16-Q', value_type=ValueType.FLOAT)
    QUANT_P1_STD = ColVar(name='+1std', short_n='84-Q', value_type=ValueType.FLOAT)
    LAST = ColVar(name='Last', short_n='Last', value_type=ValueType.PERCT)
    RANK = ColVar(name='Rank', short_n='Rank', value_type=ValueType.PERCT)

    # linear ml
    EX_POST_TRE = ColVar(name='Ex-post TRE', short_n='Ex-post\nTRE', value_type=ValueType.PERCT)
    ALPHA = ColVar(name='Alpha', short_n='Alpha', value_type=ValueType.PERCT)
    ALPHA_AN = ColVar(name='An Alpha', short_n='An\nAlpha', value_type=ValueType.PERCT)
    BETA = ColVar(name='Beta', short_n='Beta', value_type=ValueType.FLOAT2)
    R2 = ColVar(name='R2', short_n='R2', value_type=ValueType.PERCT0)
    ALPHA_PVALUE = ColVar(name='p-Alpha', short_n='p-Alpha', value_type=ValueType.FLOAT2)


# regime conditional vars
REGIME_CONDITIONAL_PERFS = (PerfStat.BEAR_AVG, PerfStat.NORMAL_AVG, PerfStat.BULL_AVG,
                            PerfStat.BEAR_PA, PerfStat.NORMAL_PA, PerfStat.BULL_PA,
                            PerfStat.BEAR_SHARPE, PerfStat.NORMAL_SHARPE, PerfStat.BULL_SHARPE)


#  Most common table columns

FULL_TABLE_COLUMNS = (PerfStat.START_DATE,
                      PerfStat.END_DATE,
                      PerfStat.NUM_OBS,
                      PerfStat.AVG_LOG_RETURN,
                      PerfStat.PA_RETURN,
                      PerfStat.VOL,
                      PerfStat.SHARPE_RF0,
                      PerfStat.MAX_DD,
                      PerfStat.MAX_DD_VOL,
                      PerfStat.SKEWNESS,
                      PerfStat.KURTOSIS,
                      PerfStat.WORST,
                      PerfStat.BEST,
                      PerfStat.EX_POST_TRE)


RA_TABLE_COLUMNS = (PerfStat.START_DATE,
                    PerfStat.END_DATE,
                    PerfStat.PA_RETURN,
                    PerfStat.VOL,
                    PerfStat.SHARPE_RF0,
                    PerfStat.MAX_DD,
                    PerfStat.MAX_DD_VOL,
                    PerfStat.SKEWNESS,
                    PerfStat.KURTOSIS,
                    PerfStat.WORST,
                    PerfStat.BEST,
                    PerfStat.EX_POST_TRE)


SD_PERF_COLUMNS = (PerfStat.START_DATE,
                   PerfStat.END_DATE,
                   PerfStat.PA_RETURN,
                   PerfStat.VOL,
                   PerfStat.SHARPE_RF0,
                   PerfStat.BEAR_SHARPE,
                   PerfStat.NORMAL_SHARPE,
                   PerfStat.BULL_SHARPE,
                   PerfStat.MAX_DD,
                   PerfStat.MAX_DD_VOL,
                   PerfStat.SKEWNESS)


RA_TABLE_COMPACT_COLUMNS = (PerfStat.PA_RETURN,
                            PerfStat.VOL,
                            PerfStat.SHARPE_RF0,
                            PerfStat.MAX_DD,
                            PerfStat.MAX_DD_VOL,
                            PerfStat.SKEWNESS,
                            PerfStat.KURTOSIS)


class SharpeConvention(Enum):
    """
    which Sharpe ratio numerator a statistic reports.

    The three are different numbers on the same data, not roundings of each other, so a Sharpe
    ratio should be quoted with its convention. Summary in ``qis/docs/sharpe_conventions.md``;
    derivations in the handbook chapter on Sharpe ratios.

    The enum is read only by the regime-conditional Sharpe contributions, which are computed on
    total returns: no cash is deducted in any of the three branches, whatever
    ``PerfParams.rates_data`` holds. The table columns ``SHARPE_EXCESS``, ``SHARPE_LOG_EXCESS``
    and ``SHARPE_ARITH_EXCESS`` are the excess-of-cash versions of the same conventions.

    Attributes:
        PA: compound annual return over annualised volatility. For the regime contributions,
            the per-annum regime returns are patched to add up to the table's ``PA_RETURN``
            and divided by ``VOL``. The reporting default and the BarclayHedge tradition;
            leaves every pre-5.0.2 output unchanged
        ARITHMETIC: ``sqrt(af) * mean / std`` of periodic simple returns - the Sharpe (1994)
            plug-in estimator and the convention of the Sharpe-inference literature. The regime
            contributions add up exactly to it
        LOG: ``sqrt(af) * mean / std`` of periodic log returns; the regime contributions add up
            exactly to it
    """
    PA = 1
    ARITHMETIC = 2
    LOG = 3


@dataclass
class PerfParams:
    """
    sampling frequencies and conventions for risk-adjusted performance statistics.

    Every statistic is frequency-relative: volatility computed on monthly returns is not the
    same number as volatility computed on daily returns, and the ratio is not a rescaling. The
    frequencies are therefore explicit here rather than assumed, and each factsheet panel
    states the frequency it was computed at. See ``qis/docs/reporting_frequencies.md``.

    Passing ``freq`` sets ``freq_vol``, ``freq_reg`` and ``freq_excess_return`` to the same
    value. It sets ``freq_drawdown`` only when that field is passed as None: the default
    ``freq_drawdown='D'`` is kept, so ``PerfParams(freq='ME')`` still measures drawdowns on
    calendar days. ``freq_skewness`` is never set by ``freq``. The per-statistic fields are for
    the cases where one statistic needs a different grid from the rest.

    Attributes:
        freq: single frequency applied to the fields listed above; None keeps them independent
            and defaults ``freq`` itself to 'ME'
        freq_vol: sampling for volatility, and therefore the Sharpe denominator; also the grid of
            the ratio numerators and of ``NUM_OBS``
        freq_skewness: sampling for skewness and kurtosis
        freq_drawdown: sampling for drawdowns and for the ``WORST`` and ``BEST`` returns; 'D'
            keeps the peak-to-trough path at native resolution rather than on the reporting
            grid. A coarser grid keeps each asset's final observation, so ``CURRENT_DD`` is the
            drawdown at the last observation
        freq_reg: sampling for linear and quadratic regressions against a benchmark
        freq_excess_return: stored, printed and copied for compatibility but not read by any
            calculation; excess returns are formed on the grid of the statistic that uses them
        return_type: log or arithmetic returns for the volatility computation
        sharpe_convention: which Sharpe object the regime-conditional Sharpe contributions
            report — compound p.a., arithmetic, or log. PA is the default and leaves every
            existing output unchanged; the table's Sharpe columns do not depend on it. See
            ``qis/docs/sharpe_conventions.md``
        rates_data: risk-free rate series deducted by the excess-return columns
            (``PA_EXCESS_RETURN``, ``SHARPE_EXCESS``, ``SORTINO_RATIO``, ``CALMAR_RATIO`` and the
            other excess members) and by benchmark regressions. Without it every excess column
            equals its zero-rate counterpart; it is not an error to omit it
    """
    freq: str = None  # if pass this will be default for all
    freq_vol: str = 'ME'  # volatility of Sharpe
    freq_skewness: str = 'ME'  # volatility of skeweness
    freq_drawdown: str = 'D'
    freq_reg: str = 'QE'  # for quadratic/linear regressions
    freq_excess_return: str = 'ME'
    return_type: ReturnTypes = ReturnTypes.LOG  # for vol computation
    sharpe_convention: SharpeConvention = SharpeConvention.PA  # PA keeps all existing outputs byte-stable
    rates_data: Optional[pd.Series] = None  # to compute EXCESS returns

    def __post_init__(self):
        if self.freq is not None:  # global parameter
            self.freq = self.freq
            self.freq_vol = self.freq
            self.freq_drawdown = self.freq_drawdown or self.freq
            self.freq_excess_return = self.freq
            self.freq_reg = self.freq
        else:
            self.freq = 'ME'
            self.freq_vol = self.freq_vol
            self.freq_drawdown = self.freq_drawdown or self.freq_vol
            self.freq_excess_return = self.freq_excess_return

    def print(self):
        print(f"freq_reg: {self.freq_reg}")
        print(f"freq_vol: {self.freq_vol}")
        print(f"return_type: {self.return_type.name}")
        print(f"sharpe_convention: {self.sharpe_convention.name}")
        print(f"freq_drawdown: {self.freq_drawdown}")
        print(f"freq_excess_return: {self.freq_excess_return}")
        if self.rates_data is not None:
            print(f"rate_data:\n{self.rates_data}")

    def copy(self,
             freq_reg: str = None,
             freq_vol: str = None,
             freq_drawdown: str = None,
             freq_excess_return: str = None,
             return_type: ReturnTypes = None,
             rates_data: pd.Series = None,
             sharpe_convention: SharpeConvention = None,
             freq_skewness: str = None,
             **kwargs
             ) -> PerfParams:
        """
        a copy with the given fields replaced and every other field kept.

        ``freq`` is carried over as stored; it is not re-applied, so the copy keeps the per-
        statistic frequencies of this object or the ones passed here.

        Args:
            freq_reg: replacement ``freq_reg``; None keeps the current value
            freq_vol: replacement ``freq_vol``; None keeps the current value
            freq_drawdown: replacement ``freq_drawdown``; None keeps the current value
            freq_excess_return: replacement ``freq_excess_return``; None keeps the current value
            return_type: replacement ``return_type``; None keeps the current value
            rates_data: replacement ``rates_data``; None keeps the current series
            sharpe_convention: replacement ``sharpe_convention``; None keeps the current value
            freq_skewness: replacement ``freq_skewness``; None keeps the current value
            **kwargs: ignored, for compatibility with callers passing report settings

        Returns:
            a new PerfParams
        """
        this_copy = PerfParams(freq_reg=freq_reg or self.freq_reg,
                               freq_vol=freq_vol or self.freq_vol,
                               freq_skewness=freq_skewness or self.freq_skewness,
                               freq_drawdown=freq_drawdown or self.freq_drawdown,
                               freq_excess_return=freq_excess_return or self.freq_excess_return,
                               return_type=return_type or self.return_type,
                               rates_data=rates_data if rates_data is not None else self.rates_data,
                               sharpe_convention=sharpe_convention or self.sharpe_convention)
        # freq is a shortcut applied in __post_init__; passing it to the constructor would
        # overwrite the per-statistic fields above, so restore the stored value afterwards
        this_copy.freq = self.freq
        return this_copy
