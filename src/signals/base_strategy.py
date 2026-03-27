"""base_strategy.py — Abstract base class for all trading strategies."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Signal(Enum):
    FLAT = 0
    BUY  = 1
    SELL = -1


@dataclass
class SignalResult:
    signal:         Signal
    atr:            float
    price:          float
    stop_distance:  float        # points from entry to stop
    limit_distance: float        # points from entry to target
    confidence:     float = 0.5  # 0–1 (used by Kelly sizer)
    strategy_name:  str   = ''
    reasoning:      str   = ''

    @property
    def is_flat(self) -> bool:
        return self.signal == Signal.FLAT

    @property
    def direction(self) -> str:
        return 'BUY' if self.signal == Signal.BUY else 'SELL'

    @property
    def rrr(self) -> float:
        """Reward-to-risk ratio."""
        if self.stop_distance <= 0:
            return 0.0
        return self.limit_distance / self.stop_distance


def flat_result(atr: float = 0.0, price: float = 0.0,
                name: str = '') -> SignalResult:
    return SignalResult(Signal.FLAT, atr, price, 0.0, 0.0,
                        confidence=0.0, strategy_name=name)


class BaseStrategy(ABC):
    """Abstract base for all trading strategies."""

    def __init__(self, params: dict, atr_stop_mult: float = 1.5,
                 atr_tp_mult: float = 3.5):
        self.params        = params
        self.atr_stop_mult = atr_stop_mult
        self.atr_tp_mult   = atr_tp_mult

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def analyze(self, df, **kwargs) -> SignalResult:
        """
        Analyse the given OHLCV DataFrame and return a SignalResult.
        df: pandas DataFrame with columns [open, high, low, close, volume]
            and UTC DatetimeIndex.
        """
        pass

    def p(self, key, default=None):
        """Get a parameter value."""
        return self.params.get(key, default)
