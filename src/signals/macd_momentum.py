"""
macd_momentum.py — MACD histogram zero-cross + EMA(200) trend filter.

OOS walk-forward results (from ig_trade):
  FTSE100: +16.9%, 6.4% DD, 42.9% WR, PF 1.52
  US30:    +7.8%,  4.0% DD, 40.0% WR, PF 1.49
"""

import math
import logging

import pandas as pd

from .base_strategy import BaseStrategy, Signal, SignalResult, flat_result
from .indicators import ema, atr, macd

logger = logging.getLogger(__name__)


class MACDMomentumStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return 'MACD_MOMENTUM'

    def analyze(self, df: pd.DataFrame, open_hour: int = 8,
                spread_pts: float = 2.0, **kwargs) -> SignalResult:
        if len(df) < 210:
            return flat_result(name=self.name)

        c, h, l, v = df['close'], df['high'], df['low'], df['volume']
        _, _, hist = macd(c,
                          self.p('macd_fast', 12),
                          self.p('macd_slow', 26),
                          self.p('macd_signal', 9))
        e200  = ema(c, self.p('ema_trend', 200))
        av    = atr(h, l, c, 14)
        vol50 = v.rolling(50).mean()

        cur_h  = hist.iloc[-1]
        prev_h = hist.iloc[-2]
        cur_c  = c.iloc[-1]
        cur_e  = e200.iloc[-1]
        cur_a  = av.iloc[-1]
        cur_v  = v.iloc[-1]
        avg_v  = vol50.iloc[-1]

        if math.isnan(cur_a) or cur_a <= 0 or math.isnan(cur_h):
            return flat_result(name=self.name)

        # Session gate: only trade within session_hours of market open
        hour = df.index[-1].hour
        session_hours = self.p('session_hours', 10)
        if not (open_hour <= hour < open_hour + session_hours):
            return flat_result(cur_a, cur_c, self.name)

        # Volume gate
        min_vol_pct = self.p('volume_min_pct', 0.8)
        if not math.isnan(avg_v) and avg_v > 0 and cur_v < avg_v * min_vol_pct:
            return flat_result(cur_a, cur_c, self.name)

        # Spread floor
        if cur_a * self.atr_stop_mult < spread_pts * 1.5:
            return flat_result(cur_a, cur_c, self.name)

        stop  = round(cur_a * self.atr_stop_mult, 2)
        limit = round(cur_a * self.atr_tp_mult, 2)

        signal = Signal.FLAT
        reason = ''

        if prev_h < 0 < cur_h and cur_c > cur_e:
            signal = Signal.BUY
            reason = f'MACD hist cross up ({cur_h:.4f}), above EMA200 ({cur_e:.2f})'
            logger.info(f'MACD BUY  | hist={cur_h:.4f} price={cur_c:.2f} EMA200={cur_e:.2f}')
        elif prev_h > 0 > cur_h and cur_c < cur_e:
            signal = Signal.SELL
            reason = f'MACD hist cross down ({cur_h:.4f}), below EMA200 ({cur_e:.2f})'
            logger.info(f'MACD SELL | hist={cur_h:.4f} price={cur_c:.2f} EMA200={cur_e:.2f}')
        else:
            logger.debug(f'MACD: no cross (hist={cur_h:.4f} prev={prev_h:.4f})')
            return flat_result(cur_a, cur_c, self.name)

        confidence = min(abs(cur_h) / (cur_a * 0.01 + 0.001), 1.0)
        return SignalResult(signal, cur_a, cur_c, stop, limit,
                            confidence=confidence,
                            strategy_name=self.name, reasoning=reason)
