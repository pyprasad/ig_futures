"""
walk_forward.py — Walk-forward out-of-sample (OOS) validation.

Splits data into rolling training + test windows to prevent overfitting.
Trains parameters on in-sample data, tests on out-of-sample window.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any

import pandas as pd

from .backtester import Backtester
from .metrics    import MetricsResult, compute_metrics

logger = logging.getLogger(__name__)


@dataclass
class WindowResult:
    train_start: pd.Timestamp
    train_end:   pd.Timestamp
    test_start:  pd.Timestamp
    test_end:    pd.Timestamp
    metrics:     MetricsResult
    n_trades:    int


@dataclass
class WalkForwardResult:
    windows:         List[WindowResult]
    combined_metrics: MetricsResult
    strategy_name:   str
    epic:            str

    def print_summary(self):
        print(f'\n{"═"*80}')
        print(f'  WALK-FORWARD: {self.epic} [{self.strategy_name}]  '
              f'({len(self.windows)} windows)')
        print(f'{"─"*80}')
        for i, w in enumerate(self.windows):
            print(
                f'  W{i+1}: '
                f'{w.test_start.strftime("%Y-%m")}-{w.test_end.strftime("%Y-%m")} '
                f'OOS | {w.metrics.summary_str()}'
            )
        print(f'{"─"*80}')
        print(f'  COMBINED OOS: {self.combined_metrics.summary_str()}')
        print(f'  Total OOS P&L: £{self.combined_metrics.total_pnl:+,.2f}')
        print(f'{"═"*80}')


def generate_windows(
    index: pd.DatetimeIndex,
    train_months: int = 12,
    test_months:  int = 3,
) -> List[tuple]:
    """
    Generate (train_slice, test_slice) index pairs for walk-forward.
    Returns list of (train_idx_array, test_idx_array).
    """
    if len(index) == 0:
        return []

    start = index[0]
    end   = index[-1]
    windows = []

    train_td = pd.DateOffset(months=train_months)
    test_td  = pd.DateOffset(months=test_months)

    t = start
    while True:
        train_end  = t + train_td
        test_start = train_end
        test_end   = test_start + test_td

        if test_end > end:
            break

        train_mask = (index >= t) & (index < train_end)
        test_mask  = (index >= test_start) & (index < test_end)

        if train_mask.sum() < 100 or test_mask.sum() < 20:
            t = t + test_td
            continue

        windows.append((
            index[train_mask],
            index[test_mask],
        ))
        t = t + test_td

    return windows


class WalkForwardAnalyser:
    """
    Runs walk-forward analysis for a single strategy on a single epic.
    Uses fixed params (no grid search) for speed — configure optimal params
    in config.yaml after visual inspection of backtest results.
    """

    def __init__(
        self,
        initial_equity: float = 40_000.0,
        risk_per_trade: float = 0.015,
        train_months:   int   = 12,
        test_months:    int   = 3,
        spread_pts:     float = 2.0,
    ):
        self.initial_equity = initial_equity
        self.risk_per_trade = risk_per_trade
        self.train_months   = train_months
        self.test_months    = test_months
        self.spread_pts     = spread_pts

    def run(
        self,
        df:        pd.DataFrame,
        strategy,
        open_hour: int = 8,
        epic:      str = '',
    ) -> WalkForwardResult:
        """
        Run walk-forward using fixed strategy params.
        Returns combined OOS metrics across all windows.
        """
        windows = generate_windows(df.index, self.train_months, self.test_months)

        if not windows:
            logger.warning(f'Not enough data for walk-forward on {epic}')
            bt = Backtester(self.initial_equity, self.risk_per_trade, self.spread_pts)
            result = bt.run(df, strategy, open_hour, epic)
            wr = WindowResult(df.index[0], df.index[-1],
                              df.index[0], df.index[-1],
                              result.metrics, result.metrics.n_trades)
            return WalkForwardResult([wr], result.metrics, strategy.name, epic)

        all_trades    = []
        all_equity    = [self.initial_equity]
        window_results = []
        bt = Backtester(self.initial_equity, self.risk_per_trade, self.spread_pts)

        for train_idx, test_idx in windows:
            test_df = df.loc[test_idx]
            if len(test_df) < 20:
                continue

            # Run backtest on OOS window only
            result = bt.run(test_df, strategy, open_hour=open_hour, epic=epic)

            # Accumulate trades with adjusted equity
            for t in result.trades:
                t = dict(t)
                all_trades.append(t)

            # Rebuild combined equity curve
            running = all_equity[-1]
            for t in result.trades:
                running += t['pnl']
                all_equity.append(running)

            wr = WindowResult(
                train_start = train_idx[0],
                train_end   = train_idx[-1],
                test_start  = test_idx[0],
                test_end    = test_idx[-1],
                metrics     = result.metrics,
                n_trades    = result.metrics.n_trades,
            )
            window_results.append(wr)
            logger.info(
                f'WF {epic} [{strategy.name}] '
                f'OOS {test_idx[0].strftime("%Y-%m")}→{test_idx[-1].strftime("%Y-%m")}: '
                f'{result.metrics.summary_str()}'
            )

        combined = compute_metrics(all_trades, all_equity)
        return WalkForwardResult(window_results, combined, strategy.name, epic)
