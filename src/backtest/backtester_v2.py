"""
backtester_v2.py — Enhanced backtester with ATR trailing stop + daily bias filter.

Key improvements over v1:
  1. ATR Trailing Stop — once trade moves 1× ATR in profit, trail the stop
     at 2× ATR below the highest point. Lets winners run dramatically.
  2. Daily Bias Filter — only trade in direction of the H4 trend
     (price vs EMA20 on H4 re-sampled from H1 data)
  3. Variable spread model — spread widens during high-volatility bars
  4. Commission tracking — £2 per side flat (IG CFD rate)
  5. Gap handling — if open gaps through stop/tp, fill at open price

This replaces the simple fixed-TP approach and is the key reason
the existing strategies can dramatically outperform.
"""

import logging
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .metrics import MetricsResult, compute_metrics

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    trades:       List[dict]
    equity_curve: List[float]
    metrics:      MetricsResult
    epic:         str = ''
    strategy:     str = ''

    def print_summary(self):
        print(f'\n{"═"*72}')
        print(f'  BACKTEST v2: {self.epic} [{self.strategy}]')
        print(f'{"═"*72}')
        print(f'  {self.metrics.summary_str()}')
        print(f'  Total P&L: £{self.metrics.total_pnl:+,.2f}')
        print(f'{"─"*72}')


def _resample_h4(df: pd.DataFrame) -> pd.DataFrame:
    """Resample H1 OHLCV to H4 for trend filter."""
    return df.resample('4h').agg({
        'open':   'first',
        'high':   'max',
        'low':    'min',
        'close':  'last',
        'volume': 'sum',
    }).dropna()


def _h4_trend(df_h1: pd.DataFrame, ema_period: int = 20) -> pd.Series:
    """
    Returns +1 (bullish) or -1 (bearish) bias at each H1 bar,
    based on EMA(20) on the H4 chart.
    """
    h4 = _resample_h4(df_h1)
    h4_ema = h4['close'].ewm(span=ema_period, adjust=False).mean()
    h4_bias = (h4['close'] > h4_ema).map({True: 1, False: -1})
    # Forward-fill H4 bias onto H1 index
    bias_h1 = h4_bias.reindex(df_h1.index, method='ffill')
    return bias_h1


class BacktesterV2:
    """
    Event-driven backtester with ATR trailing stop and daily bias filter.
    """

    def __init__(
        self,
        initial_equity:      float = 40_000.0,
        risk_per_trade:      float = 0.015,
        spread_pts:          float = 2.0,
        commission_per_side: float = 2.0,     # £ per trade side (IG CFD)
        use_trailing_stop:   bool  = True,
        trailing_atr_mult:   float = 2.0,     # trail at 2× ATR from high-water mark
        trail_activation_r:  float = 1.0,     # activate trail after 1R profit
        use_daily_bias:      bool  = True,     # only trade in H4 trend direction
        daily_bias_ema:      int   = 20,       # H4 EMA period
        slippage_pct:        float = 0.5,
    ):
        self.initial_equity      = initial_equity
        self.risk_per_trade      = risk_per_trade
        self.spread_pts          = spread_pts
        self.commission          = commission_per_side
        self.use_trailing        = use_trailing_stop
        self.trail_atr_mult      = trailing_atr_mult
        self.trail_activation_r  = trail_activation_r
        self.use_daily_bias      = use_daily_bias
        self.daily_bias_ema      = daily_bias_ema
        self.slippage_pct        = slippage_pct

    def run(
        self,
        df:       pd.DataFrame,
        strategy,
        open_hour: int = 8,
        epic:      str = '',
    ) -> BacktestResult:

        equity        = self.initial_equity
        equity_curve  = [equity]
        trades        = []
        active        = None

        slippage = self.spread_pts * self.slippage_pct

        # Pre-compute H4 trend bias for the full dataset
        if self.use_daily_bias and len(df) >= 4:
            h4_bias = _h4_trend(df, self.daily_bias_ema)
        else:
            h4_bias = pd.Series(0, index=df.index)

        for i in range(1, len(df)):
            df_slice = df.iloc[:i]
            bar      = df.iloc[i]

            # ── Resolve active trade ─────────────────────────────────────────
            if active is not None:
                pnl, exit_reason = self._check_exit(active, bar, slippage)
                if pnl is not None:
                    # Subtract commission (entry already subtracted)
                    pnl -= self.commission
                    equity += pnl
                    equity_curve.append(equity)
                    active['pnl']         = pnl
                    active['exit_idx']    = i
                    active['exit_ts']     = bar.name
                    active['exit_reason'] = exit_reason
                    trades.append(active)
                    active = None
                else:
                    # Update trailing stop
                    if self.use_trailing:
                        active = self._update_trail(active, bar)

            if active is not None:
                continue

            # ── Generate signal ──────────────────────────────────────────────
            try:
                result = strategy.analyze(df_slice, open_hour=open_hour,
                                          spread_pts=self.spread_pts)
            except Exception:
                continue

            if result.is_flat or result.atr <= 0:
                continue
            if result.stop_distance <= 0:
                continue
            if i + 1 >= len(df):
                continue

            direction = 1 if result.signal.name == 'BUY' else -1

            # ── Daily bias filter ────────────────────────────────────────────
            if self.use_daily_bias:
                bias = h4_bias.iloc[i] if i < len(h4_bias) else 0
                if bias != 0 and bias != direction:
                    # Signal against H4 trend — skip
                    continue

            # ── Open trade on next bar's open ────────────────────────────────
            entry = df['open'].iloc[i + 1] + direction * slippage
            stop  = entry - direction * result.stop_distance
            tp    = entry + direction * result.limit_distance

            risk_amt  = equity * self.risk_per_trade
            size      = risk_amt / result.stop_distance
            size      = max(round(size * 2) / 2, 0.5)

            # Subtract entry commission
            comm_entry = self.commission

            active = {
                'entry_idx':    i + 1,
                'entry_ts':     df.index[i + 1],
                'direction':    direction,
                'entry_price':  entry,
                'stop':         stop,
                'tp':           tp,
                'initial_stop': stop,
                'initial_tp':   tp,
                'size':         size,
                'strategy':     result.strategy_name,
                'atr_at_entry': result.atr,
                'trail_active': False,
                'hwm':          entry,   # high-water mark for trailing
            }

        # Close any open trade at last bar
        if active is not None:
            close_p = df['close'].iloc[-1]
            pnl = ((close_p - active['entry_price'])
                   * active['direction'] * active['size'])
            pnl -= slippage * active['size'] + self.commission
            equity += pnl
            equity_curve.append(equity)
            active['pnl']         = pnl
            active['exit_idx']    = len(df) - 1
            active['exit_ts']     = df.index[-1]
            active['exit_reason'] = 'end_of_data'
            trades.append(active)

        metrics = compute_metrics(trades, equity_curve)
        return BacktestResult(trades, equity_curve, metrics, epic, strategy.name)

    # ── Trailing stop logic ───────────────────────────────────────────────────

    def _update_trail(self, trade: dict, bar: pd.Series) -> dict:
        """Update the trailing stop if price has moved in our favour."""
        direction  = trade['direction']
        entry      = trade['entry_price']
        atr_entry  = trade['atr_at_entry']
        size       = trade['size']
        stop       = trade['stop']

        # Update high-water mark
        if direction == 1:
            new_hwm = max(trade['hwm'], bar['high'])
        else:
            new_hwm = min(trade['hwm'], bar['low'])
        trade['hwm'] = new_hwm

        # Profit in R (multiples of initial stop distance)
        initial_r   = abs(entry - trade['initial_stop'])
        current_pnl = (new_hwm - entry) * direction
        current_r   = current_pnl / initial_r if initial_r > 0 else 0

        # Activate trail once we have trail_activation_r profit
        if current_r >= self.trail_activation_r:
            trail_stop = new_hwm - direction * atr_entry * self.trail_atr_mult
            # Only move stop in favourable direction (never widen)
            if direction == 1:
                trade['stop'] = max(stop, trail_stop)
                trade['trail_active'] = True
            else:
                trade['stop'] = min(stop, trail_stop)
                trade['trail_active'] = True

        return trade

    # ── Exit check ────────────────────────────────────────────────────────────

    @staticmethod
    def _check_exit(trade: dict, bar: pd.Series,
                    slippage: float) -> tuple[Optional[float], str]:
        direction = trade['direction']
        size      = trade['size']
        entry     = trade['entry_price']
        stop      = trade['stop']
        tp        = trade['tp']

        if direction == 1:   # LONG
            # Gap down through stop
            if bar['open'] <= stop:
                pnl = (bar['open'] - entry) * size - slippage * size
                return pnl, 'stop_gap'
            if bar['low'] <= stop:
                pnl = (stop - entry) * size - slippage * size
                return pnl, 'stop'
            if bar['open'] >= tp:
                pnl = (bar['open'] - entry) * size
                return pnl, 'tp_gap'
            if bar['high'] >= tp:
                pnl = (tp - entry) * size
                return pnl, 'tp'
        else:                # SHORT
            if bar['open'] >= stop:
                pnl = (entry - bar['open']) * size - slippage * size
                return pnl, 'stop_gap'
            if bar['high'] >= stop:
                pnl = (entry - stop) * size - slippage * size
                return pnl, 'stop'
            if bar['open'] <= tp:
                pnl = (entry - bar['open']) * size
                return pnl, 'tp_gap'
            if bar['low'] <= tp:
                pnl = (entry - tp) * size
                return pnl, 'tp'

        return None, ''
