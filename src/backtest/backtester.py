"""
backtester.py — Vectorised single-strategy backtester.

Generates signals on the full DataFrame at once, then simulates trades
bar by bar. No look-ahead bias: entries on next bar's open, exits
triggered by bar's high/low hitting stop or target.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .metrics import MetricsResult, compute_metrics

logger = logging.getLogger(__name__)

RISK_PER_TRADE = 0.015   # default, overridden per run


@dataclass
class BacktestResult:
    trades:       List[dict]
    equity_curve: List[float]
    metrics:      MetricsResult
    epic:         str = ''
    strategy:     str = ''

    def print_summary(self):
        print(f'\n{"═"*72}')
        print(f'  BACKTEST: {self.epic} [{self.strategy}]')
        print(f'{"═"*72}')
        print(f'  {self.metrics.summary_str()}')
        print(f'  Total P&L: £{self.metrics.total_pnl:+,.2f}')
        print(f'{"─"*72}')


class Backtester:
    """
    Event-driven backtester that avoids look-ahead bias.

    Signal generation: runs strategy.analyze() per bar (slow but accurate).
    For speed, use generate_all_signals() if the strategy supports it.
    """

    def __init__(
        self,
        initial_equity: float = 40_000.0,
        risk_per_trade: float = RISK_PER_TRADE,
        spread_pts:     float = 2.0,
        slippage_pct:   float = 0.5,    # fraction of spread added as slippage
    ):
        self.initial_equity = initial_equity
        self.risk_per_trade = risk_per_trade
        self.spread_pts     = spread_pts
        self.slippage_pct   = slippage_pct

    def run(
        self,
        df:       pd.DataFrame,
        strategy,
        open_hour: int   = 8,
        epic:      str   = '',
    ) -> BacktestResult:
        """
        Run the strategy over the full DataFrame.

        df must have columns: open, high, low, close, volume (UTC index).
        strategy must implement BaseStrategy.analyze(df_slice).
        """
        equity        = self.initial_equity
        equity_curve  = [equity]
        trades        = []
        active        = None    # current open trade dict

        slippage = self.spread_pts * self.slippage_pct

        for i in range(1, len(df)):
            df_slice = df.iloc[:i]
            bar      = df.iloc[i]

            # ── Resolve active trade first ──────────────────────────────────
            if active is not None:
                pnl = self._check_exit(active, bar, slippage)
                if pnl is not None:
                    equity += pnl
                    equity_curve.append(equity)
                    active['pnl']      = pnl
                    active['exit_idx'] = i
                    active['exit_ts']  = bar.name
                    trades.append(active)
                    active = None

            if active is not None:
                continue  # still in a trade, skip entry

            # ── Generate signal ─────────────────────────────────────────────
            try:
                result = strategy.analyze(df_slice, open_hour=open_hour,
                                          spread_pts=self.spread_pts)
            except Exception:
                continue

            if result.is_flat or result.atr <= 0:
                continue
            if result.stop_distance <= 0 or result.limit_distance <= 0:
                continue
            if i + 1 >= len(df):
                continue

            # ── Open trade on next bar's open ───────────────────────────────
            direction = 1 if result.signal.name == 'BUY' else -1
            entry     = df['open'].iloc[i + 1] + direction * slippage
            stop_lvl  = entry - direction * result.stop_distance
            tp_lvl    = entry + direction * result.limit_distance

            risk_amt  = equity * self.risk_per_trade
            size      = risk_amt / result.stop_distance   # £/point
            size      = max(round(size * 2) / 2, 0.5)

            active = {
                'entry_idx':   i + 1,
                'entry_ts':    df.index[i + 1],
                'direction':   direction,
                'entry_price': entry,
                'stop':        stop_lvl,
                'tp':          tp_lvl,
                'size':        size,
                'strategy':    result.strategy_name,
            }

        # Close any open trade at last bar
        if active is not None:
            close_price = df['close'].iloc[-1]
            pnl = (close_price - active['entry_price']) * active['direction'] * active['size']
            pnl -= slippage * active['size']
            equity += pnl
            equity_curve.append(equity)
            active['pnl']      = pnl
            active['exit_idx'] = len(df) - 1
            active['exit_ts']  = df.index[-1]
            trades.append(active)

        metrics = compute_metrics(trades, equity_curve)
        result  = BacktestResult(trades, equity_curve, metrics, epic, strategy.name)
        return result

    @staticmethod
    def _check_exit(trade: dict, bar: pd.Series,
                    slippage: float) -> Optional[float]:
        """
        Check if stop or take-profit was hit on this bar.
        Returns P&L in £ or None if still open.
        """
        direction = trade['direction']
        size      = trade['size']
        entry     = trade['entry_price']
        stop      = trade['stop']
        tp        = trade['tp']

        if direction == 1:   # LONG
            if bar['low'] <= stop:
                exit_price = stop - slippage
                return (exit_price - entry) * size
            if bar['high'] >= tp:
                exit_price = tp
                return (exit_price - entry) * size
        else:                # SHORT
            if bar['high'] >= stop:
                exit_price = stop + slippage
                return (exit_price - entry) * direction * size
            if bar['low'] <= tp:
                exit_price = tp
                return (exit_price - entry) * direction * size
        return None
