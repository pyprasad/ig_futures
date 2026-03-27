"""
news_filter.py — Economic calendar gate.

Blocks new entries 30 minutes before/after high-impact events.
Optionally generates post-news momentum signals.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

from .base_strategy import Signal, SignalResult, flat_result

logger = logging.getLogger(__name__)

# Currency codes that affect each epic
EPIC_CURRENCIES = {
    'IX.D.FTSE.DAILY.IP':   ['GBP', 'EUR'],
    'IX.D.DAX.DAILY.IP':    ['EUR'],
    'IX.D.DOW.DAILY.IP':    ['USD'],
    'CS.D.USCGC.TODAY.IP':  ['USD'],
    'CC.D.CL.USS.IP':       ['USD'],
    'CS.D.GBPUSD.CFD.IP':   ['GBP', 'USD'],
    'IX.D.NIKKEI.DAILY.IP': ['JPY'],
}


class NewsFilter:
    """
    Wraps strategy signals with an economic calendar gate.
    Usage:
        result = strategy.analyze(df)
        result = news_filter.apply(result, epic, current_dt)
    """

    def __init__(self, params: dict):
        self.params       = params
        self._calendar    = []
        self._last_fetch  = None
        self._cache_hours = 1.0

    def _refresh_calendar(self):
        now = datetime.now(timezone.utc)
        if (self._last_fetch and
                (now - self._last_fetch).total_seconds() < self._cache_hours * 3600):
            return

        url = self.params.get('calendar_url',
                              'https://nfs.faireconomy.media/ff_calendar_thisweek.json')
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            events = resp.json()
            self._calendar = []
            for e in events:
                try:
                    dt_str = e.get('date', '') or e.get('datetime', '')
                    if not dt_str:
                        continue
                    # Try parsing with timezone
                    try:
                        dt = datetime.fromisoformat(dt_str.replace('Z', '+00:00'))
                    except ValueError:
                        continue
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    self._calendar.append({
                        'dt':       dt,
                        'currency': e.get('country', '').upper(),
                        'impact':   e.get('impact', '').lower(),
                        'title':    e.get('title', ''),
                    })
                except Exception:
                    pass
            self._last_fetch = now
            logger.info(f'NewsFilter: loaded {len(self._calendar)} events')
        except Exception as ex:
            logger.warning(f'NewsFilter: calendar fetch failed ({ex})')

    def is_blackout(self, epic: str, current_dt: datetime) -> bool:
        if not self.params.get('enabled', True):
            return False
        self._refresh_calendar()

        currencies = EPIC_CURRENCIES.get(epic, [])
        before     = timedelta(minutes=self.params.get('blackout_minutes_before', 30))
        after      = timedelta(minutes=self.params.get('blackout_minutes_after', 30))

        for event in self._calendar:
            if event['impact'] not in ('high', 'red'):
                continue
            if event['currency'] not in currencies:
                continue
            ev_dt = event['dt']
            if (ev_dt - before) <= current_dt <= (ev_dt + after):
                logger.info(
                    f'NewsFilter BLACKOUT: {event["title"]} ({event["currency"]}) '
                    f'at {ev_dt.strftime("%H:%M")} UTC — blocking {epic}'
                )
                return True
        return False

    def apply(self, result: SignalResult, epic: str,
              current_dt: datetime = None) -> SignalResult:
        """Gate a signal through the news filter. Returns FLAT if blacked out."""
        if current_dt is None:
            current_dt = datetime.now(timezone.utc)

        if not result.is_flat and self.is_blackout(epic, current_dt):
            logger.info(f'NewsFilter: signal suppressed for {epic}')
            return flat_result(result.atr, result.price, result.strategy_name)

        return result
