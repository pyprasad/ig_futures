"""
bb_squeeze.py — Bollinger Band Squeeze → Expansion breakout.

OOS walk-forward result (from ig_trade):
  FTSE100: +10.3%, 2.2% DD, 53.3% WR, PF 2.30  ← best risk-adjusted
"""

import math
import logging

import pandas as pd

from .base_strategy import BaseStrategy, Signal, SignalResult, flat_result
from .indicators import bollinger, atr

logger = logging.getLogger(__name__)


class BBSqueezeStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return 'BB_SQUEEZE'

    def analyze(self, df: pd.DataFrame, open_hour: int = 8,
                spread_pts: float = 7.0, **kwargs) -> SignalResult:
        if len(df) < 50:
            return flat_result(name=self.name)

        c, h, l = df['close'], df['high'], df['low']
        period   = self.p('bb_period', 20)
        n_std    = self.p('bb_std', 2.0)
        lookback = self.p('squeeze_lookback', 30)

        lb, lm, ub = bollinger(c, period, n_std)
        bb_width   = (ub - lb) / lm * 100
        width_min  = bb_width.rolling(lookback).min().shift(1)
        av         = atr(h, l, c, 14)

        cur_c  = c.iloc[-1]
        cur_a  = av.iloc[-1]
        cur_ub = ub.iloc[-1]
        cur_lb = lb.iloc[-1]
        cur_bw = bb_width.iloc[-1]
        prev_bw= bb_width.iloc[-2]
        wm     = width_min.iloc[-1]

        if math.isnan(cur_a) or cur_a <= 0:
            return flat_result(name=self.name)
        if math.isnan(wm) or math.isnan(cur_bw):
            return flat_result(cur_a, cur_c, self.name)

        # Session gate
        hour = df.index[-1].hour
        session_hours = self.p('session_hours', 11)
        if not (open_hour <= hour < open_hour + session_hours):
            return flat_result(cur_a, cur_c, self.name)

        # Spread floor
        if cur_a * self.atr_stop_mult < spread_pts * 1.5:
            return flat_result(cur_a, cur_c, self.name)

        # Squeeze condition: previous bar was at or near 30-bar minimum width
        in_squeeze = prev_bw <= wm * 1.05
        if not in_squeeze:
            logger.debug(f'BB: not from squeeze (prev_bw={prev_bw:.2f} wm={wm:.2f})')
            return flat_result(cur_a, cur_c, self.name)

        stop  = round(cur_a * self.atr_stop_mult, 2)
        limit = round(cur_a * self.atr_tp_mult,   2)
        signal = Signal.FLAT
        reason = ''

        if cur_c > cur_ub:
            signal = Signal.BUY
            reason = f'BB squeeze breakout UP close={cur_c:.2f} > upper={cur_ub:.2f}'
            logger.info(f'BB BUY  | close={cur_c:.2f} > BB_upper={cur_ub:.2f} width={cur_bw:.2f}%')
        elif cur_c < cur_lb:
            signal = Signal.SELL
            reason = f'BB squeeze breakout DOWN close={cur_c:.2f} < lower={cur_lb:.2f}'
            logger.info(f'BB SELL | close={cur_c:.2f} < BB_lower={cur_lb:.2f} width={cur_bw:.2f}%')
        else:
            return flat_result(cur_a, cur_c, self.name)

        # Confidence: how far outside the band relative to ATR
        dist = abs(cur_c - (cur_ub if signal == Signal.BUY else cur_lb))
        confidence = min(dist / cur_a, 1.0)

        return SignalResult(signal, cur_a, cur_c, stop, limit,
                            confidence=confidence,
                            strategy_name=self.name, reasoning=reason)
