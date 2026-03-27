"""metrics.py — Trading performance metrics."""

import math
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd


@dataclass
class MetricsResult:
    total_return_pct:   float
    annualised_return:  float
    sharpe:             float
    sortino:            float
    calmar:             float
    max_drawdown_pct:   float
    profit_factor:      float
    win_rate_pct:       float
    n_trades:           int
    avg_win:            float
    avg_loss:           float
    expectancy:         float    # avg P&L per trade
    total_pnl:          float

    def summary_str(self) -> str:
        return (
            f"Trades={self.n_trades:4d}  "
            f"WR={self.win_rate_pct:5.1f}%  "
            f"PF={self.profit_factor:5.2f}  "
            f"Return={self.total_return_pct:+7.1f}%  "
            f"Ann={self.annualised_return:+7.1f}%  "
            f"Sharpe={self.sharpe:5.2f}  "
            f"MaxDD={self.max_drawdown_pct:5.1f}%  "
            f"Calmar={self.calmar:5.2f}"
        )


def compute_metrics(
    trades: List[dict],
    equity_curve: List[float],
    risk_free_rate: float = 0.05,
    trading_days: int = 252,
) -> MetricsResult:
    """
    Compute comprehensive performance metrics from a list of trades
    and an equity curve.

    trades: list of {'pnl': float, 'entry_ts': Timestamp, 'exit_ts': Timestamp, ...}
    equity_curve: list of balance values (one per trade or per day)
    """
    pnls    = [t['pnl'] for t in trades]
    n       = len(pnls)
    eq      = np.array(equity_curve, dtype=float)

    if n == 0 or len(eq) < 2:
        return MetricsResult(0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0)

    initial = eq[0]
    final   = eq[-1]

    # Total return
    total_return_pct = (final - initial) / initial * 100

    # ── Annualised return using ACTUAL elapsed calendar time ─────────────────
    # Prefer timestamps from trades; fall back to equity curve length.
    years = None
    try:
        t_start = trades[0].get('entry_ts')
        t_end   = trades[-1].get('exit_ts') or trades[-1].get('entry_ts')
        if t_start is not None and t_end is not None:
            elapsed_days = (pd.Timestamp(t_end) - pd.Timestamp(t_start)).days
            if elapsed_days > 0:
                years = elapsed_days / 365.25
    except Exception:
        pass

    if years is None or years < 0.1:
        # Fallback: assume equity_curve length is in trading bars (H1)
        # Convert bars to years: len bars / (252 trading days × ~6.5 h/day)
        bars = max(len(equity_curve), n)
        years = bars / (trading_days * 6.5)
        years = max(years, 0.25)   # floor at 3 months

    if final > 0 and initial > 0 and years > 0:
        ann_return = ((final / initial) ** (1.0 / years) - 1) * 100
    else:
        ann_return = 0.0

    # ── Daily returns for Sharpe — build a daily P&L series from timestamps ──
    # Map each trade's P&L to its exit date, aggregate, compute daily returns.
    daily_rets = None
    try:
        daily_pnl: dict = {}
        for t in trades:
            exit_ts = t.get('exit_ts')
            if exit_ts is not None:
                day = pd.Timestamp(exit_ts).normalize()
                daily_pnl[day] = daily_pnl.get(day, 0.0) + t['pnl']

        if len(daily_pnl) >= 5:
            # Build full date range, fill non-trading days with 0
            idx  = pd.date_range(min(daily_pnl), max(daily_pnl), freq='B')
            ser  = pd.Series(daily_pnl).reindex(idx, fill_value=0.0)
            # Convert to fractional returns relative to running equity
            run_eq = initial
            frac   = []
            for pnl_day in ser:
                frac.append(pnl_day / run_eq if run_eq > 0 else 0.0)
                run_eq += pnl_day
            daily_rets = np.array(frac)
    except Exception:
        pass

    # Fallback: use per-trade returns (less accurate but still meaningful)
    if daily_rets is None or len(daily_rets) < 5:
        running_eq = [initial]
        for p in pnls:
            running_eq.append(running_eq[-1] + p)
        daily_rets = np.diff(running_eq) / np.array(running_eq[:-1])

    # Sharpe ratio (annualised) — scale by sqrt(trading_days) only
    rf_daily = risk_free_rate / trading_days
    excess   = daily_rets - rf_daily
    sharpe   = 0.0
    if np.std(excess) > 0:
        sharpe = np.mean(excess) / np.std(excess) * math.sqrt(trading_days)

    # Sortino (downside volatility only)
    downside = excess[excess < 0]
    sortino  = 0.0
    if len(downside) > 0 and np.std(downside) > 0:
        sortino = np.mean(excess) / np.std(downside) * math.sqrt(trading_days)

    # Max drawdown
    peak = np.maximum.accumulate(eq)
    dd   = (peak - eq) / peak
    max_dd_pct = float(dd.max()) * 100

    # Calmar ratio
    calmar = 0.0
    if max_dd_pct > 0:
        calmar = ann_return / max_dd_pct

    # Profit factor
    wins  = [p for p in pnls if p > 0]
    loss  = [p for p in pnls if p < 0]
    gross_win  = sum(wins)
    gross_loss = abs(sum(loss))
    profit_factor = gross_win / gross_loss if gross_loss > 0 else float('inf')

    # Win rate
    win_rate = len(wins) / n * 100

    # Average win / loss
    avg_win  = np.mean(wins)  if wins else 0.0
    avg_loss = np.mean(loss)  if loss else 0.0

    # Expectancy
    expectancy = np.mean(pnls)

    return MetricsResult(
        total_return_pct  = total_return_pct,
        annualised_return = ann_return,
        sharpe            = sharpe,
        sortino           = sortino,
        calmar            = calmar,
        max_drawdown_pct  = max_dd_pct,
        profit_factor     = profit_factor,
        win_rate_pct      = win_rate,
        n_trades          = n,
        avg_win           = avg_win,
        avg_loss          = avg_loss,
        expectancy        = expectancy,
        total_pnl         = sum(pnls),
    )
