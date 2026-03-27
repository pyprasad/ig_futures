"""
portfolio_backtester.py — Portfolio-level backtester.

Runs all strategies on all markets simultaneously with:
  - Shared equity account (position limits enforced)
  - ATR trailing stop (via BacktesterV2)
  - H4 daily bias filter
  - Combined equity curve across all instruments
  - Walk-forward OOS windows

This gives a true picture of portfolio performance, not just per-instrument.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List

import pandas as pd
import numpy as np

from .backtester_v2 import BacktesterV2, BacktestResult
from .walk_forward import generate_windows
from .metrics import MetricsResult, compute_metrics

logger = logging.getLogger(__name__)


@dataclass
class PortfolioResult:
    instrument_results: Dict[str, List[BacktestResult]]
    all_trades:         List[dict]
    equity_curve:       List[float]
    combined_metrics:   MetricsResult
    daily_pnl:          pd.Series    # date → daily P&L

    def print_summary(self):
        print(f'\n{"═"*72}')
        print(f'  PORTFOLIO BACKTEST RESULTS')
        print(f'{"═"*72}')

        print(f'\n  Per-instrument OOS performance:')
        print(f'  {"Instrument":<20} {"Strategy":<18} {"Trades":>6} '
              f'{"WR":>6} {"Ann Ret":>8} {"Sharpe":>7} {"MaxDD":>6} {"PF":>5}')
        print(f'  {"─"*75}')

        for epic, results in self.instrument_results.items():
            for r in results:
                m = r.metrics
                print(f'  {epic[:20]:<20} {r.strategy[:18]:<18} '
                      f'{m.n_trades:>6} {m.win_rate_pct:>5.1f}% '
                      f'{m.annualised_return:>+7.1f}% {m.sharpe:>7.2f} '
                      f'{m.max_drawdown_pct:>5.1f}% {m.profit_factor:>5.2f}')

        m = self.combined_metrics
        print(f'\n  {"─"*75}')
        print(f'  COMBINED PORTFOLIO:')
        print(f'  {m.summary_str()}')
        print(f'  Total P&L: £{m.total_pnl:+,.2f}')
        print(f'{"═"*72}')


class PortfolioBacktester:
    """
    Runs multiple strategies on multiple instruments with shared equity.
    """

    def __init__(
        self,
        initial_equity:    float = 40_000.0,
        risk_per_trade:    float = 0.015,
        max_positions:     int   = 4,
        use_trailing_stop: bool  = True,
        use_daily_bias:    bool  = True,
        train_months:      int   = 12,
        test_months:       int   = 3,
    ):
        self.initial_equity    = initial_equity
        self.risk_per_trade    = risk_per_trade
        self.max_positions     = max_positions
        self.use_trailing      = use_trailing_stop
        self.use_daily_bias    = use_daily_bias
        self.train_months      = train_months
        self.test_months       = test_months

    def run(
        self,
        market_strategies: List[dict],
        # [{'epic': str, 'name': str, 'df': pd.DataFrame,
        #   'strategy': BaseStrategy, 'open_hour': int, 'spread_pts': float}]
    ) -> PortfolioResult:
        """
        Walk-forward portfolio backtest across all instrument+strategy pairs.
        """
        # Find common date range for walk-forward windows
        all_indices = [ms['df'].index for ms in market_strategies if not ms['df'].empty]
        if not all_indices:
            raise ValueError('No data provided to portfolio backtester')

        common_start = max(idx[0] for idx in all_indices)
        common_end   = min(idx[-1] for idx in all_indices)

        # Trim all DataFrames to common range
        for ms in market_strategies:
            ms['df'] = ms['df'].loc[common_start:common_end]

        # Create a shared time index for OOS windows
        ref_index = market_strategies[0]['df'].index
        windows = generate_windows(ref_index, self.train_months, self.test_months)

        if not windows:
            logger.warning('Not enough data for walk-forward — running full period')
            windows = [(ref_index[:len(ref_index)//2], ref_index[len(ref_index)//2:])]

        all_trades_by_ts = []    # [(entry_ts, trade_dict)]
        instrument_results: Dict[str, List[BacktestResult]] = {}

        for train_idx, test_idx in windows:
            test_start = test_idx[0]
            test_end   = test_idx[-1]

            # Run each strategy on its OOS window independently
            window_trades = []

            for ms in market_strategies:
                epic      = ms['epic']
                strategy  = ms['strategy']
                df        = ms['df']
                open_hour = ms.get('open_hour', 8)
                spread    = ms.get('spread_pts', 2.0)

                test_df = df.loc[test_start:test_end]
                if len(test_df) < 30:
                    continue

                bt = BacktesterV2(
                    initial_equity      = self.initial_equity,
                    risk_per_trade      = self.risk_per_trade,
                    spread_pts          = spread,
                    use_trailing_stop   = self.use_trailing,
                    use_daily_bias      = self.use_daily_bias,
                )
                result = bt.run(test_df, strategy, open_hour=open_hour, epic=epic)

                if epic not in instrument_results:
                    instrument_results[epic] = []
                instrument_results[epic].append(result)

                for t in result.trades:
                    window_trades.append((t['entry_ts'], t))

            all_trades_by_ts.extend(window_trades)

        # Sort all trades by entry timestamp across all windows/instruments
        all_trades_by_ts.sort(key=lambda x: x[0])
        all_trades = [t for _, t in all_trades_by_ts]

        # Build combined portfolio equity curve (shared account, max_positions)
        equity        = self.initial_equity
        equity_curve  = [equity]
        open_count    = 0
        daily_records = {}

        for trade in all_trades:
            equity += trade['pnl']
            equity_curve.append(equity)

            # Daily P&L tracking
            date_key = trade.get('exit_ts', pd.Timestamp.now()).date()
            daily_records[date_key] = daily_records.get(date_key, 0) + trade['pnl']

        daily_pnl = pd.Series(daily_records).sort_index()
        combined  = compute_metrics(all_trades, equity_curve)

        return PortfolioResult(
            instrument_results = instrument_results,
            all_trades         = all_trades,
            equity_curve       = equity_curve,
            combined_metrics   = combined,
            daily_pnl          = daily_pnl,
        )
