"""
session_scheduler.py — Session-aware trading scheduler.

Fires scans at market open times:
  Tokyo: 00:02 UTC
  London: 08:02, 08:17, 08:32, 08:47 UTC (every 15 min for first 2h)
  London main: 09:02, 09:32, 10:02, 10:32 ... 15:32 UTC (every 30 min)
  NY open: 13:02, 13:17, 13:32, 13:47 UTC (every 15 min for first 2h)
  NY main: 14:02, 14:32, ... 21:02 UTC (every 30 min)
"""

import logging
import time
from datetime import datetime, timezone

import schedule

logger = logging.getLogger(__name__)


class SessionScheduler:

    def __init__(self, engine, tracker, risk_manager, config):
        self.engine  = engine
        self.tracker = tracker
        self.risk    = risk_manager
        self.config  = config

    def _schedule_interval(self, times: list, fn):
        for t in times:
            schedule.every().day.at(t).do(fn)

    def start(self):
        # ── Tokyo/pre-London check (07:32 UTC only) ───────────────────────────
        # No strategy fires before 08:00 UTC so we don't waste IG API allowance
        # scanning 15 times through the Asian session. One pre-London check is
        # enough to warm the Parquet cache before the London open.
        self._schedule_interval(['07:32'], self._scan)

        # ── London open (high frequency first 2h) ─────────────────────────────
        london_open = ['08:02', '08:17', '08:32', '08:47',
                       '09:02', '09:17', '09:32', '09:47']
        self._schedule_interval(london_open, self._scan)

        # ── London main (every 30 min) ────────────────────────────────────────
        london_main = ['10:02', '10:32', '11:02', '11:32',
                       '12:02', '12:32']
        self._schedule_interval(london_main, self._scan)

        # ── NY pre-open (every 15 min) ────────────────────────────────────────
        ny_pre = ['12:47', '13:02', '13:17', '13:32', '13:47']
        self._schedule_interval(ny_pre, self._scan)

        # ── NY main (every 30 min) ────────────────────────────────────────────
        ny_main = ['14:02', '14:32', '15:02', '15:32', '16:02', '16:32',
                   '17:02', '17:32', '18:02', '18:32', '19:02', '19:32',
                   '20:02', '20:32']
        self._schedule_interval(ny_main, self._scan)

        # ── Maintenance jobs ──────────────────────────────────────────────────
        schedule.every().day.at('00:01').do(self._daily_reset)
        schedule.every().monday.at('00:00').do(self._weekly_reset)
        schedule.every().day.at('00:05').do(self._session_refresh)
        schedule.every(30).minutes.do(self._equity_snapshot)
        schedule.every().day.at('17:30').do(self._daily_report)

        logger.info('Scheduler started — watching all sessions')

    def _scan(self):
        try:
            self.engine.scan_all_markets()
        except Exception as e:
            logger.error(f'Scan error: {e}')

    def _daily_reset(self):
        try:
            self.risk.reset_daily_pnl()
            logger.info('Daily P&L reset')
        except Exception as e:
            logger.error(f'Daily reset error: {e}')

    def _weekly_reset(self):
        try:
            self.risk.reset_weekly_pnl()
            logger.info('Weekly P&L reset')
        except Exception as e:
            logger.error(f'Weekly reset error: {e}')

    def _session_refresh(self):
        try:
            self.engine.ig.ensure_session(max_age_hours=5)
        except Exception as e:
            logger.error(f'Session refresh error: {e}')

    def _equity_snapshot(self):
        try:
            self.tracker.append_equity()
        except Exception as e:
            logger.debug(f'Equity snapshot error: {e}')

    def _daily_report(self):
        try:
            report = self.tracker.daily_report()
            logger.info('\n' + report)
        except Exception as e:
            logger.error(f'Daily report error: {e}')
