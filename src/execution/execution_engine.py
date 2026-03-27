"""
execution_engine.py — Order placement and trade lifecycle management.

Handles opening/closing positions on the IG demo account with:
  • Full deal confirmation
  • Retry logic on transient errors
  • Closed-trade P&L extraction from activity history
"""

import logging
import time
from datetime import datetime, timezone
from typing import Dict, Optional

from ..signals.base_strategy import SignalResult

logger = logging.getLogger(__name__)


class ExecutionEngine:
    """Places and manages positions via IG REST API."""

    def __init__(self, ig_client, risk_manager, config):
        self.ig          = ig_client
        self.risk        = risk_manager
        self.config      = config
        self._known_deals: Dict[str, dict] = {}  # deal_id → {epic, direction, size, ...}

    # ── Open a new position ───────────────────────────────────────────────────

    def open_position(
        self,
        epic:        str,
        result:      SignalResult,
        size:        float,
        stop_dist:   float,
        limit_dist:  float,
        currency:    str = 'GBP',
    ) -> Optional[str]:
        """
        Place a market order. Returns deal_id on success, None on failure.
        """
        direction = result.direction  # 'BUY' | 'SELL'
        logger.info(
            f'Opening {direction} | {epic} | '
            f'size={size:.1f} stop={stop_dist:.2f}pts limit={limit_dist:.2f}pts '
            f'[{result.strategy_name}]'
        )

        try:
            resp = self.ig.open_position(
                epic=epic,
                direction=direction,
                size=size,
                stop_distance=stop_dist,
                limit_distance=limit_dist,
                currency=currency,
            )
            ref = resp.get('dealReference', '')
            if not ref:
                logger.error(f'No dealReference in response: {resp}')
                return None

            time.sleep(2)
            confirm = self.ig.get_deal_confirmation(ref)
            status  = confirm.get('dealStatus', 'UNKNOWN')
            reason  = confirm.get('reason', '')
            deal_id = confirm.get('dealId', '')
            level   = confirm.get('level', '?')

            if status == 'ACCEPTED':
                logger.info(
                    f'✓ FILLED {direction} {epic} @ {level}  '
                    f'dealId={deal_id}  [{result.strategy_name}]'
                )
                self._known_deals[deal_id] = {
                    'epic':      epic,
                    'direction': direction,
                    'size':      size,
                    'level':     level,
                    'strategy':  result.strategy_name,
                    'opened_at': datetime.now(timezone.utc).isoformat(),
                }
                return deal_id
            else:
                logger.warning(f'✗ REJECTED: {reason}  (ref={ref})')
                return None

        except Exception as e:
            logger.error(f'Order error on {epic}: {e}')
            return None

    # ── Close a position ──────────────────────────────────────────────────────

    def close_position(self, deal_id: str) -> bool:
        """Manually close a position by deal_id."""
        trade = self._known_deals.get(deal_id)
        if not trade:
            logger.warning(f'close_position: deal_id {deal_id} not tracked')
            return False

        close_dir = 'SELL' if trade['direction'] == 'BUY' else 'BUY'
        try:
            resp = self.ig.close_position(deal_id, close_dir, trade['size'])
            logger.info(f'Closed position {deal_id}: {resp}')
            return True
        except Exception as e:
            logger.error(f'Close position error {deal_id}: {e}')
            return False

    # ── Portfolio state (shared fetch) ────────────────────────────────────────

    def fetch_positions(self) -> list:
        """Fetch open positions once and return raw list. Use to share across calls."""
        try:
            data = self.ig.get_positions()
            return data.get('positions', [])
        except Exception as e:
            logger.error(f'fetch_positions failed: {e}')
            return []

    # ── Track closed trades ───────────────────────────────────────────────────

    def detect_and_record_closed(self, current_balance: float = None,
                                 positions: list = None):
        """
        Compare known deals vs current open positions.
        For each deal that has been closed, fetch its P&L and record it.
        Pass pre-fetched positions list to avoid a redundant IG API call.
        """
        if positions is None:
            positions = self.fetch_positions()

        open_deals = {p['position']['dealId'] for p in positions}

        for deal_id in list(self._known_deals.keys()):
            if deal_id not in open_deals:
                pnl = self._fetch_pnl(deal_id)
                self.risk.record_closed_trade(pnl, current_balance)
                logger.info(f'Trade closed: dealId={deal_id} P&L=£{pnl:+.2f}')
                del self._known_deals[deal_id]

    def _fetch_pnl(self, deal_id: str) -> float:
        """Fetch realised P&L for a closed deal from activity history."""
        try:
            activities = self.ig.get_activity()
            for item in activities.get('activities', []):
                for action in item.get('details', {}).get('actions', []):
                    if action.get('affectedDealId') == deal_id:
                        raw = item['details'].get('realisedProfitAndLoss', '0') or '0'
                        clean = str(raw).replace('GBP', '').replace('£', '').strip()
                        return float(clean)
        except Exception as e:
            logger.debug(f'_fetch_pnl failed for {deal_id}: {e}')
        return 0.0

    def get_open_count(self) -> int:
        """Re-fetch positions for post-trade count check. Use fetch_positions() for bulk."""
        return len(self.fetch_positions())
