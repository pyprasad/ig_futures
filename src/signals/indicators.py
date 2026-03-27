"""
indicators.py — Fully vectorised technical indicators.

All functions operate on pandas Series/DataFrames and return pandas Series.
No Python loops — everything uses pandas/numpy vectorised operations.
"""

import numpy as np
import pandas as pd


# ── Trend indicators ──────────────────────────────────────────────────────────

def ema(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(span=period, adjust=False).mean()


def sma(s: pd.Series, period: int) -> pd.Series:
    return s.rolling(period).mean()


def rsi(s: pd.Series, period: int = 14) -> pd.Series:
    d = s.diff()
    g = d.clip(lower=0).ewm(span=period, adjust=False).mean()
    l = (-d).clip(lower=0).ewm(span=period, adjust=False).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))


def macd(s: pd.Series, fast: int = 12, slow: int = 26,
         signal_p: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (macd_line, signal_line, histogram)."""
    m  = ema(s, fast) - ema(s, slow)
    ms = ema(m, signal_p)
    return m, ms, m - ms


def bollinger(s: pd.Series, period: int = 20,
              n_std: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (lower, mid, upper)."""
    mid = s.rolling(period).mean()
    sd  = s.rolling(period).std()
    return mid - n_std * sd, mid, mid + n_std * sd


# ── Volatility indicators ─────────────────────────────────────────────────────

def atr(h: pd.Series, l: pd.Series, c: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


# ── Momentum / trend strength ─────────────────────────────────────────────────

def adx(h: pd.Series, l: pd.Series, c: pd.Series, period: int = 14) -> pd.Series:
    ph, pl = h.shift(), l.shift()
    dp = pd.Series(np.where((h-ph) > (pl-l), np.maximum(h-ph, 0), 0), index=h.index)
    dn = pd.Series(np.where((pl-l) > (h-ph), np.maximum(pl-l, 0), 0), index=h.index)
    av = atr(h, l, c, period)
    dip = dp.ewm(span=period, adjust=False).mean() / av * 100
    din = dn.ewm(span=period, adjust=False).mean() / av * 100
    dx  = ((dip - din).abs() / (dip + din).replace(0, np.nan)) * 100
    return dx.ewm(span=period, adjust=False).mean()


# ── Statistical indicators ────────────────────────────────────────────────────

def zscore(s: pd.Series, window: int) -> pd.Series:
    """Rolling Z-score of series s over `window` bars."""
    mu = s.rolling(window).mean()
    sd = s.rolling(window).std()
    return (s - mu) / sd.replace(0, np.nan)


def rolling_correlation(s1: pd.Series, s2: pd.Series, window: int) -> pd.Series:
    return s1.rolling(window).corr(s2)


def half_life(spread: pd.Series) -> float:
    """
    Ornstein-Uhlenbeck half-life of mean reversion.
    Uses OLS regression of spread change on lagged spread.
    Returns half-life in bars, or inf if not mean-reverting.
    """
    try:
        s   = spread.dropna()
        lag = s.shift(1).dropna()
        dlt = s.diff().dropna()
        # Align
        idx = lag.index.intersection(dlt.index)
        lag, dlt = lag.loc[idx], dlt.loc[idx]
        # OLS: delta_s = beta * s_{t-1} + const
        X   = np.column_stack([lag.values, np.ones(len(lag))])
        res = np.linalg.lstsq(X, dlt.values, rcond=None)
        beta = res[0][0]
        if beta >= 0:
            return float('inf')
        return float(-np.log(2) / beta)
    except Exception:
        return float('inf')


def vwap(h: pd.Series, l: pd.Series, c: pd.Series, v: pd.Series) -> pd.Series:
    """Cumulative VWAP from the start of the day."""
    tp = (h + l + c) / 3
    return (tp * v).cumsum() / v.cumsum().replace(0, np.nan)


# ── ADF stationarity test ─────────────────────────────────────────────────────

def adf_pvalue(series: pd.Series) -> float:
    """
    Augmented Dickey-Fuller test p-value.
    Low p-value (< 0.05) → series is stationary (mean-reverting).
    """
    try:
        from statsmodels.tsa.stattools import adfuller
        result = adfuller(series.dropna(), maxlags=1, autolag=None)
        return float(result[1])
    except Exception:
        return 1.0


# ── Cointegration hedge ratio ─────────────────────────────────────────────────

def ols_hedge_ratio(y: pd.Series, x: pd.Series) -> float:
    """OLS beta for spread = y - beta * x."""
    try:
        x_vals = np.column_stack([x.values, np.ones(len(x))])
        res    = np.linalg.lstsq(x_vals, y.values, rcond=None)
        return float(res[0][0])
    except Exception:
        return 1.0
