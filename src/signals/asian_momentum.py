"""
asian_momentum.py — Asian Session Momentum strategy.

Concept: Nikkei closing direction (Tokyo session) predicts FTSE/DAX opening.
When Nikkei closes significantly up and correlation with target is positive,
bias toward BUY on London open. Vice versa for SELL.
"""

import logging
import math
from datetime import datetime, timezone

import pandas as pd

from .base_strategy import BaseStrategy, Signal, SignalResult, flat_result
from .indicators import ema, atr, rolling_correlation

logger = logging.getLogger(__name__)


class AsianMomentumStrategy(BaseStrategy):
    """
    Fires at London open (08:00–10:30 UTC) using Nikkei session data
    as a directional leading indicator for FTSE/DAX.
    """

    @property
    def name(self) -> str:
        return 'ASIAN_MOMENTUM'

    def analyze(self, df: pd.DataFrame, open_hour: int = 8,
                spread_pts: float = 7.0,
                nikkei_df: pd.DataFrame = None, **kwargs) -> SignalResult:
        """
        df:        OHLCV for the target instrument (FTSE or DAX)
        nikkei_df: OHLCV for Nikkei 225 (IX.D.NIKKEI.DAILY.IP)
        """
        if len(df) < 60:
            return flat_result(name=self.name)

        # Only fire at London open session
        hour = df.index[-1].hour
        if not (open_hour <= hour < open_hour + 3):
            return flat_result(name=self.name)

        c, h, l = df['close'], df['high'], df['low']
        cur_a = atr(h, l, c, 14).iloc[-1]
        cur_c = c.iloc[-1]

        if math.isnan(cur_a) or cur_a <= 0:
            return flat_result(name=self.name)

        # No Nikkei data — cannot compute signal
        if nikkei_df is None or len(nikkei_df) < 10:
            return flat_result(cur_a, cur_c, self.name)

        # Nikkei move during Tokyo session (UTC 00:00–09:00)
        today_utc = df.index[-1].normalize()
        tokyo_bars = nikkei_df[
            (nikkei_df.index >= today_utc) &
            (nikkei_df.index.hour < 9)
        ]

        if len(tokyo_bars) < 3:
            return flat_result(cur_a, cur_c, self.name)

        nikkei_open  = tokyo_bars['open'].iloc[0]
        nikkei_close = tokyo_bars['close'].iloc[-1]
        nikkei_return = (nikkei_close - nikkei_open) / nikkei_open

        # Rolling correlation between Nikkei and target daily returns
        corr_window = self.p('correlation_window', 20)
        nikkei_ret  = nikkei_df['close'].pct_change()
        target_ret  = df['close'].pct_change()

        # Align indices for correlation
        common_idx = nikkei_ret.index.intersection(target_ret.index)
        if len(common_idx) < corr_window:
            return flat_result(cur_a, cur_c, self.name)

        corr_series = nikkei_ret.loc[common_idx].rolling(corr_window).corr(
            target_ret.loc[common_idx]
        )
        corr = corr_series.iloc[-1]

        if math.isnan(corr):
            return flat_result(cur_a, cur_c, self.name)

        # Check correlation is strong enough
        corr_threshold = self.p('correlation_threshold', 0.55)
        if abs(corr) < corr_threshold:
            logger.debug(f'AsianMom: corr={corr:.2f} below threshold {corr_threshold}')
            return flat_result(cur_a, cur_c, self.name)

        # Trend filter: price above/below EMA(50)
        ema50 = ema(c, self.p('ema_trend', 50)).iloc[-1]
        momentum_threshold = cur_a * self.p('momentum_atr_mult', 0.4) / nikkei_close

        stop  = round(cur_a * self.atr_stop_mult, 2)
        limit = round(cur_a * self.atr_tp_mult,   2)

        signal = Signal.FLAT
        reason = ''

        if nikkei_return > momentum_threshold and corr > 0:
            if cur_c > ema50:  # trend confirmation
                signal = Signal.BUY
                reason = (f'Nikkei +{nikkei_return:.2%}, corr={corr:.2f}, '
                          f'price above EMA50')
        elif nikkei_return < -momentum_threshold and corr > 0:
            if cur_c < ema50:  # trend confirmation
                signal = Signal.SELL
                reason = (f'Nikkei {nikkei_return:.2%}, corr={corr:.2f}, '
                          f'price below EMA50')

        if signal == Signal.FLAT:
            return flat_result(cur_a, cur_c, self.name)

        if signal == Signal.BUY:
            logger.info(f'ASIAN_MOM BUY  | Nikkei={nikkei_return:.2%} corr={corr:.2f}')
        else:
            logger.info(f'ASIAN_MOM SELL | Nikkei={nikkei_return:.2%} corr={corr:.2f}')

        confidence = min(abs(corr), 1.0)
        return SignalResult(signal, cur_a, cur_c, stop, limit,
                            confidence=confidence,
                            strategy_name=self.name, reasoning=reason)
