"""
orb_strategy.py — Opening Range Breakout (Toby Crabel method).

OOS walk-forward result (from ig_trade):
  Gold:   +16.4%, 7.6% DD, 38.1% WR, PF 1.40
"""

import math
import logging

import pandas as pd

from .base_strategy import BaseStrategy, Signal, SignalResult, flat_result
from .indicators import atr

logger = logging.getLogger(__name__)


class ORBStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return 'ORB'

    def analyze(self, df: pd.DataFrame, open_hour: int = 13,
                spread_pts: float = 0.5, **kwargs) -> SignalResult:
        if len(df) < 50:
            return flat_result(name=self.name)

        c, h, l = df['close'], df['high'], df['low']
        or_hours = self.p('or_hours', 2)

        av    = atr(h, l, c, 14)
        cur_c = c.iloc[-1]
        cur_a = av.iloc[-1]

        if math.isnan(cur_a) or cur_a <= 0:
            return flat_result(name=self.name)

        # Find today's opening range
        last_ts = df.index[-1]
        today   = last_ts.normalize()
        day_df  = df[df.index.normalize() == today]

        open_bars = day_df[day_df.index.hour == open_hour]
        if len(open_bars) < 1:
            return flat_result(cur_a, cur_c, self.name)

        or_start = open_bars.index[0]
        or_end   = or_start + pd.Timedelta(hours=or_hours)
        or_bars  = day_df[day_df.index <= or_end]

        if len(or_bars) < 2:
            return flat_result(cur_a, cur_c, self.name)

        or_high  = or_bars['high'].max()
        or_low   = or_bars['low'].min()
        or_range = or_high - or_low

        # Range must be meaningful
        if or_range < cur_a * 0.3:
            return flat_result(cur_a, cur_c, self.name)

        # Only signal after the opening range window
        if last_ts <= or_end:
            return flat_result(cur_a, cur_c, self.name)

        # Spread floor
        stop_dist = or_range + spread_pts
        if stop_dist < spread_pts * 1.5:
            return flat_result(cur_a, cur_c, self.name)

        # Session gate: only trade within session_hours of open
        hour = df.index[-1].hour
        session_hours = self.p('session_hours', 8)
        if not (open_hour <= hour < open_hour + session_hours):
            return flat_result(cur_a, cur_c, self.name)

        stop  = round(stop_dist, 2)
        limit = round(stop_dist * (self.atr_tp_mult / self.atr_stop_mult), 2)

        signal = Signal.FLAT
        reason = ''

        if cur_c > or_high:
            signal = Signal.BUY
            reason = f'ORB breakout UP close={cur_c:.4f} > OR_high={or_high:.4f}'
            logger.info(f'ORB BUY  | close={cur_c:.4f} > OR_high={or_high:.4f}')
        elif cur_c < or_low:
            signal = Signal.SELL
            reason = f'ORB breakout DOWN close={cur_c:.4f} < OR_low={or_low:.4f}'
            logger.info(f'ORB SELL | close={cur_c:.4f} < OR_low={or_low:.4f}')
        else:
            return flat_result(cur_a, cur_c, self.name)

        dist = abs(cur_c - (or_high if signal == Signal.BUY else or_low))
        confidence = min(dist / cur_a, 1.0)

        return SignalResult(signal, cur_a, cur_c, stop, limit,
                            confidence=confidence,
                            strategy_name=self.name, reasoning=reason)
