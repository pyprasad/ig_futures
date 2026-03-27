"""
tracker.py — Portfolio performance tracker and daily reporting.

Monitors open positions, calculates P&L, compares against weekly target,
and writes performance snapshots to CSV for analysis.
"""

import csv
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class PortfolioTracker:

    def __init__(
        self,
        ig_client,
        risk_manager,
        starting_balance: float = 40_000.0,
        weekly_target:    float = 3_000.0,
        reports_dir:      str   = 'reports',
    ):
        self.ig              = ig_client
        self.risk            = risk_manager
        self.starting_balance = starting_balance
        self.weekly_target   = weekly_target
        self.reports_dir     = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        # Equity CSV
        self._eq_path = self.reports_dir / 'equity_curve.csv'
        self._init_equity_csv()

    def _init_equity_csv(self):
        if not self._eq_path.exists():
            with open(self._eq_path, 'w', newline='') as f:
                csv.writer(f).writerow(['timestamp', 'balance', 'available',
                                        'open_pnl', 'closed_pnl'])

    # ── Snapshot ──────────────────────────────────────────────────────────────

    def snapshot(self) -> dict:
        try:
            bal_data = self.ig.get_account_balance() or {}
            pos_data = self.ig.get_positions()
        except Exception as e:
            logger.error(f'Tracker snapshot error: {e}')
            return {}

        balance    = bal_data.get('balance',    0.0)
        available  = bal_data.get('available',  0.0)
        open_pnl   = bal_data.get('profitLoss', 0.0) or 0.0
        positions  = pos_data.get('positions',  [])

        rs = self.risk.summary()

        return {
            'timestamp':    datetime.now(timezone.utc).isoformat(),
            'balance':      balance,
            'available':    available,
            'open_pnl':     open_pnl,
            'closed_pnl':   rs['closed_pnl'],
            'daily_pnl':    rs['daily_pnl'],
            'weekly_pnl':   rs['weekly_pnl'],
            'total_return': (balance - self.starting_balance) / self.starting_balance * 100,
            'positions':    positions,
            'risk':         rs,
        }

    def append_equity(self):
        """Write current balance snapshot to equity curve CSV."""
        snap = self.snapshot()
        if not snap:
            return
        with open(self._eq_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                snap['timestamp'], snap['balance'], snap['available'],
                snap['open_pnl'],  snap['closed_pnl'],
            ])

    # ── Reports ───────────────────────────────────────────────────────────────

    def daily_report(self) -> str:
        snap = self.snapshot()
        if not snap:
            return 'Report unavailable'

        balance     = snap['balance']
        open_pnl    = snap['open_pnl']
        closed_pnl  = snap['closed_pnl']
        daily_pnl   = snap['daily_pnl']
        weekly_pnl  = snap['weekly_pnl']
        total_ret   = snap['total_return']
        positions   = snap['positions']
        rs          = snap['risk']

        daily_target  = self.weekly_target / 5
        pace_flag     = 'ON PACE ✓' if daily_pnl >= daily_target else 'BEHIND  ✗'

        lines = [
            '═' * 64,
            f'  DAILY REPORT  {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}',
            '═' * 64,
            f'  Balance      : £{balance:>12,.2f}',
            f'  Available    : £{snap["available"]:>12,.2f}',
            f'  Open P&L     : £{open_pnl:>+12,.2f}',
            f'  Closed P&L   : £{closed_pnl:>+12,.2f}',
            f'  Daily P&L    : £{daily_pnl:>+12,.2f}   [{pace_flag}]',
            f'  Weekly P&L   : £{weekly_pnl:>+12,.2f}',
            f'  Total return : {total_ret:>+11.2f}%',
            f'  Daily target : £{daily_target:>12,.0f}',
            f'  Weekly target: £{self.weekly_target:>12,.0f}',
            '─' * 64,
            f'  Win rate     :  {rs["win_rate_pct"]:>10.0f}%  '
            f'({rs["winning_trades"] if "winning_trades" in rs else "-"}'
            f'/{rs["total_trades"]} trades)',
            f'  Max drawdown :  {rs["current_drawdown_pct"]:>9.1f}%',
        ]

        if positions:
            lines += ['─' * 64, f'  Open positions ({len(positions)}):']
            for p in positions:
                mkt = p.get('market', {})
                pos = p.get('position', {})
                lines.append(
                    f'    [{pos.get("direction","?"):4s}] '
                    f'{mkt.get("instrumentName",""):28s} '
                    f'size={pos.get("size",0):5.1f}  '
                    f'P&L=£{pos.get("upl",0):+.2f}'
                )

        lines.append('═' * 64)
        report = '\n'.join(lines)

        # Also save to file
        date_str = datetime.now(timezone.utc).strftime('%Y%m%d')
        rpt_path = self.reports_dir / f'daily_{date_str}.txt'
        with open(rpt_path, 'w') as f:
            f.write(report)

        return report

    def weekly_report(self) -> str:
        snap  = self.snapshot()
        week  = snap.get('weekly_pnl', 0)
        tgt   = self.weekly_target
        pct   = week / self.starting_balance * 100 if self.starting_balance else 0

        report = (
            f'\n{"═"*50}\n'
            f'  WEEKLY REPORT\n'
            f'{"─"*50}\n'
            f'  Weekly P&L   : £{week:>+10,.2f}  ({pct:+.2f}%)\n'
            f'  Weekly target: £{tgt:>10,.0f}\n'
            f'  Achievement  : {week/tgt*100:>9.0f}%\n'
            f'{"═"*50}\n'
        )
        logger.info(report)
        return report
