"""
engine.py — Core trading engine.

Coordinates data fetching, signal generation, risk management, and execution
for all markets in the watchlist.
"""

import logging
import time
from datetime import datetime, timezone, timedelta
from typing import Dict

import pandas as pd

logger = logging.getLogger(__name__)


class TradingEngine:
    """
    Ties together DataManager, SignalEngine, RiskManager, and ExecutionEngine.
    Called by the SessionScheduler at each scan interval.
    """

    def __init__(
        self,
        ig_client,
        data_manager,
        signal_engine,
        risk_manager,
        execution_engine,
        tracker,
        config,
    ):
        self.ig        = ig_client
        self.data      = data_manager
        self.signals   = signal_engine
        self.risk      = risk_manager
        self.executor  = execution_engine
        self.tracker   = tracker
        self.config    = config
        self._market_details_cache: Dict = {}   # epic → (details, fetched_at)

    # ── Main scan cycle ───────────────────────────────────────────────────────

    def scan_all_markets(self):
        now = datetime.now(timezone.utc)
        logger.info('─' * 64)
        logger.info(f'SCAN  {now.strftime("%Y-%m-%d %H:%M UTC")}')

        self.ig.ensure_session()

        # Get current account state
        try:
            bal_data  = self.ig.get_account_balance() or {}
            balance   = bal_data.get('balance', 0)
            available = bal_data.get('available', 0)
            open_pnl  = bal_data.get('profitLoss', 0) or 0
        except Exception as e:
            logger.error(f'Cannot get balance: {e}')
            return

        logger.info(f'Balance=£{balance:,.2f}  Available=£{available:,.2f}  '
                    f'Open P&L=£{open_pnl:+,.2f}')

        # Fetch positions ONCE and share across all calls this scan
        # (avoids 4× get_positions() IG API calls per scan)
        positions = self.executor.fetch_positions()
        open_count = len(positions)
        open_epics = {p['market']['epic'] for p in positions}

        # Detect closed trades using already-fetched positions
        self.executor.detect_and_record_closed(
            current_balance=balance, positions=positions
        )

        logger.info(f'Open positions: {open_count}/{self.config.get("risk", {}).get("max_positions", 6)}')

        if not self.risk.can_trade(balance, open_count):
            logger.info('Risk gate closed — no new entries this scan')
            return

        # Evaluate each market
        watchlist = self.config.get('watchlist', [])
        for epic in watchlist:
            if epic in open_epics:
                continue  # already have an open position

            # Re-check after each position opened (re-fetch — position count changed)
            open_count = self.executor.get_open_count()
            if not self.risk.can_trade(balance, open_count):
                break

            try:
                self._evaluate_market(epic, balance)
            except Exception as e:
                logger.error(f'Error evaluating {epic}: {e}')

            time.sleep(0.3)

        logger.info('Scan complete')

    # ── Market evaluation ─────────────────────────────────────────────────────

    def _evaluate_market(self, epic: str, balance: float):
        market_cfg = self.config.get('markets', {}).get(epic, {})
        name       = market_cfg.get('name', epic)
        spread_pts = float(market_cfg.get('spread_pts', 2.0))
        open_hour  = int(market_cfg.get('open_hour_utc', 8))
        min_size   = float(market_cfg.get('min_deal_size', 0.5))
        currency   = market_cfg.get('currency', 'GBP')

        logger.info(f'Evaluating {name} …')

        # Check market is tradeable (cache details for 15 min to reduce IG API calls)
        try:
            cached = self._market_details_cache.get(epic)
            if cached and (datetime.now(timezone.utc) - cached[1]) < timedelta(minutes=15):
                details = cached[0]
            else:
                details = self.ig.get_market_details(epic)
                self._market_details_cache[epic] = (details, datetime.now(timezone.utc))
            snapshot = details.get('snapshot', {})
            status   = snapshot.get('marketStatus', 'TRADEABLE')
            if status != 'TRADEABLE':
                logger.info(f'  {name}: {status} — skip')
                return
            live_spread = abs((snapshot.get('offer') or 0) - (snapshot.get('bid') or 0))
            if live_spread > 0:
                spread_pts = live_spread
        except Exception:
            pass  # assume tradeable, use config spread

        # Get price data
        resolution  = self.config.get('data', {}).get('resolution', 'HOUR')
        n_bars      = int(self.config.get('data', {}).get('lookback_bars', 250))
        df          = self.data.get_bars(epic, resolution, n_bars)

        if df.empty or len(df) < 60:
            logger.info(f'  {name}: insufficient data ({len(df)} bars) — skip')
            return

        # Generate signal
        result = self.signals.get_signal(
            epic       = epic,
            df         = df,
            open_hour  = open_hour,
            spread_pts = spread_pts,
        )

        if result.is_flat:
            logger.info(f'  {name}: no signal')
            return

        # Position sizing
        size, stop_dist, limit_dist = self.risk.calculate_position(
            account_balance = balance,
            atr             = result.atr,
            min_size        = min_size,
            confidence      = result.confidence,
        )

        if size <= 0:
            logger.warning(f'  {name}: size=0 — skip')
            return

        # Execute
        self.executor.open_position(
            epic       = epic,
            result     = result,
            size       = size,
            stop_dist  = stop_dist,
            limit_dist = limit_dist,
            currency   = currency,
        )


