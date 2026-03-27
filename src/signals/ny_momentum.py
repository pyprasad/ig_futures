"""
ny_momentum.py — New York Open Momentum Strategy

Concept:
  - Measure the direction and magnitude of the European session move
    (08:00–12:59 UTC) as the "pre-NY" bias
  - At NY open (13:00–13:30 UTC), if price is trending clearly in one
    direction AND MACD confirms, enter in that direction
  - Strong statistical edge: NY open brings the highest global volume,
    and momentum established in European session often continues

Enhancement over basic MACD:
  - Uses European session return as directional filter (not just EMA)
  - Requires momentum to have built up BEFORE entry (no false breakouts)
  - ATR-normalised threshold so it self-adjusts to volatility regimes

Best on: US30, Gold, Crude Oil
"""

import math
import logging

import pandas as pd
import numpy as np

from .base_strategy import BaseStrategy, Signal, SignalResult, flat_result
from .indicators import atr, ema, rsi, macd

logger = logging.getLogger(__name__)


class NYMomentumStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return 'NY_MOMENTUM'

    def analyze(self, df: pd.DataFrame, open_hour: int = 13,
                spread_pts: float = 4.8, **kwargs) -> SignalResult:

        if len(df) < 60:
            return flat_result(name=self.name)

        c, h, l, v = df['close'], df['high'], df['low'], df['volume']
        av    = atr(h, l, c, 14)
        e200  = ema(c, 200)
        r14   = rsi(c, 14)
        _, _, hist = macd(c, 12, 26, 9)

        cur_c  = c.iloc[-1]
        cur_a  = av.iloc[-1]
        cur_e  = e200.iloc[-1]
        cur_r  = r14.iloc[-1]
        cur_h  = hist.iloc[-1]
        prev_h = hist.iloc[-2]

        if math.isnan(cur_a) or cur_a <= 0:
            return flat_result(name=self.name)

        # ── Gate: NY open window only (13:00–15:00 UTC) ──────────────────────
        hour = df.index[-1].hour
        if not (open_hour <= hour < open_hour + self.p('session_hours', 2)):
            return flat_result(cur_a, cur_c, self.name)

        # ── European session momentum (08:00–12:59 UTC) ───────────────────────
        last_ts     = df.index[-1]
        today_utc   = last_ts.normalize()
        eu_start    = today_utc + pd.Timedelta(hours=8)
        eu_end      = today_utc + pd.Timedelta(hours=13)

        eu_bars = df[(df.index >= eu_start) & (df.index < eu_end)]

        if len(eu_bars) < 3:
            logger.debug('NYMom: insufficient European session bars')
            return flat_result(cur_a, cur_c, self.name)

        eu_open  = eu_bars['open'].iloc[0]
        eu_close = eu_bars['close'].iloc[-1]
        eu_return = (eu_close - eu_open) / eu_open * 100   # %

        # Normalised EU move: must exceed threshold to confirm momentum
        eu_move_pts  = abs(eu_close - eu_open)
        eu_threshold = cur_a * self.p('eu_momentum_atr', 0.8)

        if eu_move_pts < eu_threshold:
            logger.debug(f'NYMom: EU move {eu_move_pts:.2f} < threshold {eu_threshold:.2f}')
            return flat_result(cur_a, cur_c, self.name)

        eu_bullish = eu_close > eu_open
        eu_bearish = eu_close < eu_open

        # ── MACD confirmation ─────────────────────────────────────────────────
        macd_bull = prev_h < 0 < cur_h or cur_h > 0
        macd_bear = prev_h > 0 > cur_h or cur_h < 0

        # ── EMA(200) trend filter ─────────────────────────────────────────────
        above_ema = cur_c > cur_e
        below_ema = cur_c < cur_e

        # ── RSI filter: not overbought/oversold at entry ──────────────────────
        rsi_ok_long  = self.p('rsi_long_min', 40) <= cur_r <= self.p('rsi_long_max', 75)
        rsi_ok_short = self.p('rsi_short_min', 25) <= cur_r <= self.p('rsi_short_max', 60)

        # ── Spread floor ──────────────────────────────────────────────────────
        if cur_a * self.atr_stop_mult < spread_pts * 1.5:
            return flat_result(cur_a, cur_c, self.name)

        stop  = round(cur_a * self.atr_stop_mult, 2)
        limit = round(cur_a * self.atr_tp_mult,   2)

        signal = Signal.FLAT
        reason = ''

        if eu_bullish and macd_bull and above_ema and rsi_ok_long:
            signal = Signal.BUY
            reason = (f'EU session +{eu_return:.1f}%, MACD bull, '
                      f'above EMA200, RSI={cur_r:.0f}')
            logger.info(f'NY_MOM BUY  | EU={eu_return:+.1f}% MACD={cur_h:.4f} '
                        f'RSI={cur_r:.0f} price={cur_c:.2f}')

        elif eu_bearish and macd_bear and below_ema and rsi_ok_short:
            signal = Signal.SELL
            reason = (f'EU session {eu_return:.1f}%, MACD bear, '
                      f'below EMA200, RSI={cur_r:.0f}')
            logger.info(f'NY_MOM SELL | EU={eu_return:+.1f}% MACD={cur_h:.4f} '
                        f'RSI={cur_r:.0f} price={cur_c:.2f}')

        if signal == Signal.FLAT:
            return flat_result(cur_a, cur_c, self.name)

        # Confidence: bigger EU move + stronger MACD = higher confidence
        eu_conf   = min(eu_move_pts / (cur_a * 2), 1.0)
        macd_conf = min(abs(cur_h) / (cur_a * 0.01 + 0.001), 1.0)
        confidence = (eu_conf + macd_conf) / 2

        return SignalResult(
            signal, cur_a, cur_c, stop, limit,
            confidence    = confidence,
            strategy_name = self.name,
            reasoning     = reason,
        )
