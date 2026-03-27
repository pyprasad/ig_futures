"""
signal_engine.py — Multi-strategy signal aggregator.

Runs all configured strategies for a given epic, applies the news filter,
and returns the best (highest-confidence) non-conflicting signal.
"""

import logging
from datetime import datetime, timezone
from typing import List, Optional

import pandas as pd

from .base_strategy     import Signal, SignalResult, flat_result
from .macd_momentum     import MACDMomentumStrategy
from .ema_momentum      import EMAMomentumStrategy
from .bb_squeeze        import BBSqueezeStrategy
from .orb_strategy      import ORBStrategy
from .asian_momentum    import AsianMomentumStrategy
from .london_breakout   import LondonBreakoutStrategy
from .ny_momentum       import NYMomentumStrategy
from .news_filter       import NewsFilter

logger = logging.getLogger(__name__)

# Strategy factory
STRATEGY_CLASSES = {
    'macd_momentum':    MACDMomentumStrategy,
    'ema_momentum':     EMAMomentumStrategy,
    'bb_squeeze':       BBSqueezeStrategy,
    'orb':              ORBStrategy,
    'asian_momentum':   AsianMomentumStrategy,
    'london_breakout':  LondonBreakoutStrategy,
    'ny_momentum':      NYMomentumStrategy,
}


class SignalEngine:
    """
    Evaluates all enabled strategies for an epic and returns the
    highest-confidence signal, subject to the news filter gate.
    """

    def __init__(self, config):
        self.config      = config
        self.strategies  = {}   # strategy_name → BaseStrategy instance
        self.news_filter = None
        self._build_strategies()

    def _build_strategies(self):
        strat_cfg = self.config.get('strategies', {})
        risk_cfg  = self.config.get('risk', {})
        stop_mult = float(risk_cfg.get('atr_stop_multiplier', 1.5))
        tp_mult   = float(risk_cfg.get('atr_tp_multiplier',   3.5))

        for name, cls in STRATEGY_CLASSES.items():
            cfg = strat_cfg.get(name, {})
            if not cfg:
                cfg = {}
            if cfg.get('enabled', True):
                self.strategies[name] = cls(
                    params=cfg,
                    atr_stop_mult=stop_mult,
                    atr_tp_mult=tp_mult,
                )

        news_cfg = self.config.get('news_filter', {})
        self.news_filter = NewsFilter(news_cfg)

    def get_signal(
        self,
        epic:       str,
        df:         pd.DataFrame,
        open_hour:  int   = 8,
        spread_pts: float = 2.0,
    ) -> SignalResult:
        """Run all relevant strategies and return the best signal."""
        now = datetime.now(timezone.utc)
        results:    List[SignalResult] = []

        # Determine which strategies to run for this epic
        market_cfg = self.config.get('markets', {}).get(epic, {})
        allowed    = market_cfg.get('strategies', list(self.strategies.keys()))

        for strat_name in allowed:
            strategy = self.strategies.get(strat_name)
            if strategy is None:
                continue

            try:
                # NY Momentum always fires at NY open (13:00 UTC) regardless of
                # the instrument's own market open hour
                strat_open_hour = 13 if strat_name == 'ny_momentum' else open_hour

                result = strategy.analyze(
                    df,
                    open_hour  = strat_open_hour,
                    spread_pts = spread_pts,
                )

                if not result.is_flat:
                    # Apply news filter
                    result = self.news_filter.apply(result, epic, now)

                if not result.is_flat:
                    results.append(result)
                    logger.debug(f'{epic} | {strat_name}: {result.signal.name} '
                                 f'conf={result.confidence:.2f}')

            except Exception as e:
                logger.error(f'Strategy {strat_name} error on {epic}: {e}')

        if not results:
            return flat_result(name='ENGINE')

        buys  = [r for r in results if r.signal == Signal.BUY]
        sells = [r for r in results if r.signal == Signal.SELL]

        # Need at least one signal — pick highest confidence
        if len(buys) > len(sells):
            best = max(buys, key=lambda r: r.confidence)
        elif len(sells) > len(buys):
            best = max(sells, key=lambda r: r.confidence)
        elif buys:
            # Tie: pick highest confidence overall
            best = max(buys + sells, key=lambda r: r.confidence)
        else:
            return flat_result(name='ENGINE')

        logger.info(f'{epic} | FINAL SIGNAL: {best.signal.name} '
                    f'[{best.strategy_name}] conf={best.confidence:.2f} '
                    f'stop={best.stop_distance:.2f} limit={best.limit_distance:.2f}')
        return best
