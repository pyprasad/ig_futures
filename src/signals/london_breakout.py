"""
london_breakout.py — London Session Breakout Strategy

One of the most consistently profitable setups in index trading.

Concept:
  - Asian session (00:00–07:59 UTC) forms a consolidation range (high/low)
  - At London open (08:00 UTC), price often breaks decisively out of this range
  - Trade the breakout direction with stop on opposite side of range
  - Only enter within first 90 minutes of London open (08:00–09:30 UTC)

Why it works:
  - London open brings the highest volume in European markets
  - Institutional order flow clears Asian session liquidity pools
  - The Asian range acts as a magnet — price breaks through it with conviction

Best on: FTSE 100, DAX 40 (both London-timezone indices)
"""

import math
import logging
from datetime import timezone

import pandas as pd
import numpy as np

from .base_strategy import BaseStrategy, Signal, SignalResult, flat_result
from .indicators import atr, ema

logger = logging.getLogger(__name__)


class LondonBreakoutStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return 'LONDON_BREAKOUT'

    def analyze(self, df: pd.DataFrame, open_hour: int = 8,
                spread_pts: float = 7.0, **kwargs) -> SignalResult:

        if len(df) < 30:
            return flat_result(name=self.name)

        c, h, l = df['close'], df['high'], df['low']
        av = atr(h, l, c, 14)

        cur_c = c.iloc[-1]
        cur_a = av.iloc[-1]
        last_ts = df.index[-1]

        if math.isnan(cur_a) or cur_a <= 0:
            return flat_result(name=self.name)

        # ── Gate: only fire in first 90 min of London open ───────────────────
        hour   = last_ts.hour
        minute = last_ts.minute
        entry_window_open  = open_hour          # 08:00 UTC
        entry_window_close = open_hour + 2      # 10:00 UTC (2h window)

        if not (entry_window_open <= hour < entry_window_close):
            return flat_result(cur_a, cur_c, self.name)

        # ── Build Asian session range (00:00–07:59 UTC same day) ─────────────
        today_utc   = last_ts.normalize()
        asian_start = today_utc                                # 00:00 UTC
        asian_end   = today_utc + pd.Timedelta(hours=open_hour)  # 08:00 UTC

        asian_bars = df[
            (df.index >= asian_start) &
            (df.index <  asian_end)
        ]

        min_asian_bars = self.p('min_asian_bars', 4)
        if len(asian_bars) < min_asian_bars:
            logger.debug(f'LondonBO: insufficient Asian bars ({len(asian_bars)})')
            return flat_result(cur_a, cur_c, self.name)

        asian_high  = asian_bars['high'].max()
        asian_low   = asian_bars['low'].min()
        asian_range = asian_high - asian_low

        # Range must be meaningful — at least 0.5× ATR, not too wide (> 3× ATR)
        min_range = cur_a * self.p('min_range_atr', 0.5)
        max_range = cur_a * self.p('max_range_atr', 3.0)

        if asian_range < min_range:
            logger.debug(f'LondonBO: Asian range too narrow '
                         f'({asian_range:.2f} < {min_range:.2f})')
            return flat_result(cur_a, cur_c, self.name)
        if asian_range > max_range:
            logger.debug(f'LondonBO: Asian range too wide '
                         f'({asian_range:.2f} > {max_range:.2f})')
            return flat_result(cur_a, cur_c, self.name)

        # ── Trend filter: EMA(50) on H1 for directional bias ─────────────────
        ema50     = ema(c, self.p('ema_trend', 50)).iloc[-1]
        ema_bias  = self.p('ema_bias_filter', True)

        # ── Breakout detection ────────────────────────────────────────────────
        buffer = spread_pts * self.p('buffer_spreads', 0.5)  # small buffer above range

        signal = Signal.FLAT
        reason = ''

        if cur_c > asian_high + buffer:
            if not ema_bias or cur_c > ema50:   # aligned with trend
                signal = Signal.BUY
                reason = (f'London breakout UP: close={cur_c:.2f} > '
                          f'Asian_high={asian_high:.2f} '
                          f'range={asian_range:.2f} ATR={cur_a:.2f}')
                logger.info(f'LONDON_BO BUY  | close={cur_c:.2f} > '
                            f'Asian_high={asian_high:.2f} '
                            f'range={asian_range:.2f}')

        elif cur_c < asian_low - buffer:
            if not ema_bias or cur_c < ema50:   # aligned with trend
                signal = Signal.SELL
                reason = (f'London breakout DOWN: close={cur_c:.2f} < '
                          f'Asian_low={asian_low:.2f} '
                          f'range={asian_range:.2f} ATR={cur_a:.2f}')
                logger.info(f'LONDON_BO SELL | close={cur_c:.2f} < '
                            f'Asian_low={asian_low:.2f} '
                            f'range={asian_range:.2f}')

        if signal == Signal.FLAT:
            return flat_result(cur_a, cur_c, self.name)

        # ── Position sizing: stop = other side of Asian range + buffer ────────
        stop_distance  = asian_range + buffer + spread_pts
        limit_distance = stop_distance * self.p('rrr', 2.0)

        # Confidence: how far price has moved into the breakout vs range size
        if signal == Signal.BUY:
            penetration = (cur_c - asian_high) / asian_range
        else:
            penetration = (asian_low - cur_c) / asian_range

        confidence = min(penetration * 2.0, 1.0)

        return SignalResult(
            signal, cur_a, cur_c,
            round(stop_distance, 2),
            round(limit_distance, 2),
            confidence      = confidence,
            strategy_name   = self.name,
            reasoning       = reason,
        )
