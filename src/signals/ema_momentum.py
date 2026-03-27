"""
ema_momentum.py — EMA(20/50) crossover + RSI + ADX + volume filter.

OOS walk-forward result (from ig_trade):
  Oil-WTI: +11.9%, 6.0% DD, 44.4% WR, PF 1.67
"""

import math
import logging

import pandas as pd

from .base_strategy import BaseStrategy, Signal, SignalResult, flat_result
from .indicators import ema, rsi, atr, adx

logger = logging.getLogger(__name__)


class EMAMomentumStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return 'EMA_MOMENTUM'

    def analyze(self, df: pd.DataFrame, open_hour: int = 13,
                spread_pts: float = 4.8, **kwargs) -> SignalResult:
        if len(df) < 60:
            return flat_result(name=self.name)

        c, h, l, v = df['close'], df['high'], df['low'], df['volume']

        e_fast = ema(c, self.p('ema_fast', 20))
        e_slow = ema(c, self.p('ema_slow', 50))
        r14    = rsi(c, self.p('rsi_period', 14))
        av     = atr(h, l, c, 14)
        adxv   = adx(h, l, c, 14)
        vol50  = v.rolling(50).mean()

        cf  = e_fast.iloc[-1];  cs  = e_slow.iloc[-1]
        pf  = e_fast.iloc[-4];  ps  = e_slow.iloc[-4]
        cr  = r14.iloc[-1]
        ca  = av.iloc[-1]
        cad = adxv.iloc[-1]
        cv  = v.iloc[-1];       mv  = vol50.iloc[-1]
        cc  = c.iloc[-1]

        if math.isnan(ca) or ca <= 0 or math.isnan(cad):
            return flat_result(name=self.name)

        # Session gate
        hour = df.index[-1].hour
        session_hours = self.p('session_hours', 10)
        if not (open_hour <= hour < open_hour + session_hours):
            return flat_result(ca, cc, self.name)

        # ADX gate (trend strength)
        adx_min = self.p('adx_min', 22)
        if cad < adx_min:
            logger.debug(f'EMA: ADX={cad:.1f} < {adx_min}')
            return flat_result(ca, cc, self.name)

        # Volume gate
        vol_pct = self.p('volume_min_pct', 0.7)
        if not math.isnan(mv) and mv > 0 and cv < mv * vol_pct:
            return flat_result(ca, cc, self.name)

        # Spread floor
        if ca * self.atr_stop_mult < spread_pts * 1.5:
            return flat_result(ca, cc, self.name)

        crossed_up   = (pf <= ps) and (cf > cs)
        crossed_down = (pf >= ps) and (cf < cs)

        rsi_lo_min = self.p('rsi_long_min',  42)
        rsi_lo_max = self.p('rsi_long_max',  72)
        rsi_sh_min = self.p('rsi_short_min', 28)
        rsi_sh_max = self.p('rsi_short_max', 58)

        stop  = round(ca * self.atr_stop_mult, 2)
        limit = round(ca * self.atr_tp_mult,   2)
        signal = Signal.FLAT
        reason = ''

        if crossed_up and rsi_lo_min <= cr <= rsi_lo_max:
            signal = Signal.BUY
            reason = (f'EMA cross up ({cf:.4f}>{cs:.4f}), RSI={cr:.1f}, ADX={cad:.1f}')
            logger.info(f'EMA BUY  | EMA20={cf:.4f} EMA50={cs:.4f} RSI={cr:.1f} ADX={cad:.1f}')
        elif crossed_down and rsi_sh_min <= cr <= rsi_sh_max:
            signal = Signal.SELL
            reason = (f'EMA cross down ({cf:.4f}<{cs:.4f}), RSI={cr:.1f}, ADX={cad:.1f}')
            logger.info(f'EMA SELL | EMA20={cf:.4f} EMA50={cs:.4f} RSI={cr:.1f} ADX={cad:.1f}')
        else:
            return flat_result(ca, cc, self.name)

        confidence = min(cad / 50.0, 1.0)
        return SignalResult(signal, ca, cc, stop, limit,
                            confidence=confidence,
                            strategy_name=self.name, reasoning=reason)
