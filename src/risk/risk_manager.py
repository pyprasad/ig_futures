"""
risk_manager.py — Enhanced risk management with Kelly Criterion + global drawdown gate.

Risk rules:
  • Risk exactly RISK_PER_TRADE % of current balance per trade (1.5% default)
  • Kelly Criterion (quarter-Kelly) as secondary cap
  • Stop = ATR_STOP_MULT × ATR, Target = ATR_TP_MULT × ATR
  • Global halt at MAX_DRAWDOWN_PCT from equity peak
  • Daily halt at MAX_DAILY_LOSS_PCT
  • Weekly halt at MAX_WEEKLY_LOSS_PCT
  • Max concurrent open positions
"""

import logging
from dataclasses import dataclass, field
from typing import List

logger = logging.getLogger(__name__)


@dataclass
class RiskState:
    starting_balance:  float = 0.0
    peak_balance:      float = 0.0
    daily_pnl:         float = 0.0
    weekly_pnl:        float = 0.0
    total_trades:      int   = 0
    winning_trades:    int   = 0
    closed_pnl:        float = 0.0
    equity_curve:      List[float] = field(default_factory=list)
    halted:            bool  = False


class RiskManager:

    def __init__(
        self,
        risk_per_trade:      float = 0.015,
        kelly_fraction:      float = 0.25,
        max_positions:       int   = 6,
        max_daily_loss_pct:  float = 0.03,
        max_weekly_loss_pct: float = 0.08,
        max_drawdown_pct:    float = 0.15,
        atr_stop_multiplier: float = 1.5,
        atr_tp_multiplier:   float = 3.5,
        min_rrr:             float = 2.0,
    ):
        self.risk_per_trade      = risk_per_trade
        self.kelly_fraction      = kelly_fraction
        self.max_positions       = max_positions
        self.max_daily_loss_pct  = max_daily_loss_pct
        self.max_weekly_loss_pct = max_weekly_loss_pct
        self.max_drawdown_pct    = max_drawdown_pct
        self.atr_stop_mult       = atr_stop_multiplier
        self.atr_tp_mult         = atr_tp_multiplier
        self.min_rrr             = min_rrr
        self.state               = RiskState()

    # ── Setup ──────────────────────────────────────────────────────────────────

    def set_starting_balance(self, balance: float):
        self.state.starting_balance = balance
        self.state.peak_balance     = balance
        self.state.equity_curve     = [balance]
        logger.info(f'Risk: starting balance £{balance:,.2f}')

    # ── Gate: can we open a new trade? ────────────────────────────────────────

    def can_trade(self, current_balance: float, open_positions_count: int) -> bool:
        """Returns True if a new position is allowed, False otherwise."""
        if self.state.halted:
            logger.warning('Risk: SYSTEM HALTED — no new trades')
            return False

        # Max positions
        if open_positions_count >= self.max_positions:
            logger.info(f'Risk: position limit ({open_positions_count}/{self.max_positions})')
            return False

        ref = self.state.starting_balance or current_balance

        # Daily drawdown
        daily_dd = self.state.daily_pnl / ref
        if daily_dd <= -self.max_daily_loss_pct:
            logger.warning(f'Risk: daily loss limit {daily_dd:.1%} — halting today')
            return False

        # Weekly drawdown
        weekly_dd = self.state.weekly_pnl / ref
        if weekly_dd <= -self.max_weekly_loss_pct:
            logger.warning(f'Risk: weekly loss limit {weekly_dd:.1%} — halting week')
            return False

        # Global max drawdown from peak equity
        if self.state.peak_balance > 0:
            current_dd = (self.state.peak_balance - current_balance) / self.state.peak_balance
            if current_dd >= self.max_drawdown_pct:
                logger.critical(
                    f'Risk: MAX DRAWDOWN {current_dd:.1%} from peak '
                    f'£{self.state.peak_balance:,.2f} — SYSTEM HALTED'
                )
                self.state.halted = True
                return False

        return True

    # ── Position sizing ────────────────────────────────────────────────────────

    def calculate_position(
        self,
        account_balance: float,
        atr:             float,
        min_size:        float = 0.5,
        confidence:      float = 0.5,
    ) -> tuple[float, float, float]:
        """
        Calculate (size, stop_distance, limit_distance) for a new trade.

        Uses the MINIMUM of:
          • Fixed fractional: RISK_PER_TRADE × balance
          • Quarter-Kelly:    kelly_f × balance

        Returns (0, 0, 0) if sizing fails.
        """
        if atr <= 0:
            logger.error('Risk: ATR is zero — cannot size position')
            return 0.0, 0.0, 0.0

        stop_distance  = round(atr * self.atr_stop_mult, 2)
        limit_distance = round(atr * self.atr_tp_mult,   2)

        if stop_distance <= 0:
            return 0.0, 0.0, 0.0

        # RRR check
        rrr = limit_distance / stop_distance
        if rrr < self.min_rrr:
            logger.warning(f'Risk: RRR={rrr:.2f} below minimum {self.min_rrr} — skip')
            return 0.0, 0.0, 0.0

        # Method 1: Fixed fractional
        risk_fixed = account_balance * self.risk_per_trade

        # Method 2: Quarter-Kelly
        risk_kelly = self._kelly_risk(account_balance, rrr)

        # Use the safer (smaller) of the two
        risk_amount = min(risk_fixed, risk_kelly)
        risk_amount = max(risk_amount, account_balance * 0.005)  # floor 0.5%

        # Size in £/point
        raw_size = risk_amount / stop_distance
        size     = max(round(raw_size * 2) / 2, min_size)

        logger.info(
            f'Risk sizing: balance=£{account_balance:,.2f} '
            f'risk=£{risk_amount:.2f} (fixed=£{risk_fixed:.0f} kelly=£{risk_kelly:.0f}) '
            f'ATR={atr:.4f} stop={stop_distance:.2f}pts '
            f'target={limit_distance:.2f}pts RRR={rrr:.1f}x size={size:.1f}'
        )
        return size, stop_distance, limit_distance

    def _kelly_risk(self, balance: float, rrr: float) -> float:
        """Quarter-Kelly position size in £."""
        n = max(self.state.total_trades, 10)  # need at least 10 trades for Kelly
        if self.state.total_trades < 10:
            return balance * self.risk_per_trade  # fall back to fixed fractional

        win_rate = self.state.winning_trades / n
        # Kelly f = W - (1-W)/RRR
        kelly_f  = win_rate - (1.0 - win_rate) / max(rrr, 0.1)
        kelly_f  = max(0.0, kelly_f) * self.kelly_fraction
        return balance * kelly_f

    # ── P&L tracking ──────────────────────────────────────────────────────────

    def record_closed_trade(self, pnl: float, current_balance: float = None):
        self.state.daily_pnl   += pnl
        self.state.weekly_pnl  += pnl
        self.state.closed_pnl  += pnl
        self.state.total_trades += 1
        if pnl > 0:
            self.state.winning_trades += 1

        # Update peak balance
        if current_balance and current_balance > self.state.peak_balance:
            self.state.peak_balance = current_balance

        if current_balance:
            self.state.equity_curve.append(current_balance)

        win_rate = (self.state.winning_trades / self.state.total_trades * 100
                    if self.state.total_trades else 0)

        logger.info(
            f'Trade closed: P&L=£{pnl:+.2f} | '
            f'Closed total=£{self.state.closed_pnl:+.2f} | '
            f'WR={win_rate:.0f}% ({self.state.winning_trades}/{self.state.total_trades})'
        )

    def reset_daily_pnl(self):
        logger.info(f'Risk: daily P&L reset (was £{self.state.daily_pnl:+.2f})')
        self.state.daily_pnl = 0.0

    def reset_weekly_pnl(self):
        logger.info(f'Risk: weekly P&L reset (was £{self.state.weekly_pnl:+.2f})')
        self.state.weekly_pnl = 0.0

    def resume_trading(self):
        """Manually resume after halt (use with caution)."""
        logger.warning('Risk: halt manually lifted — trading resumed')
        self.state.halted = False

    # ── Summary ────────────────────────────────────────────────────────────────

    def summary(self) -> dict:
        s = self.state
        wr = s.winning_trades / s.total_trades * 100 if s.total_trades else 0
        dd = 0.0
        if s.peak_balance > 0 and s.equity_curve:
            current = s.equity_curve[-1]
            dd = (s.peak_balance - current) / s.peak_balance * 100
        return {
            'starting_balance': s.starting_balance,
            'peak_balance':     s.peak_balance,
            'closed_pnl':       s.closed_pnl,
            'daily_pnl':        s.daily_pnl,
            'weekly_pnl':       s.weekly_pnl,
            'total_trades':     s.total_trades,
            'win_rate_pct':     wr,
            'current_drawdown_pct': dd,
            'halted':           s.halted,
        }
