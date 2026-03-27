"""
dukascopy_fetcher.py — Dukascopy binary .bi5 tick data fetcher.

Fetches hour-by-hour tick data and aggregates to H1, H4, or D1 candles.
Reuses proven binary parsing from dukascopy-m30-downloader project.
"""

import lzma
import logging
import struct
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterator, List, Optional, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

BASE_URL = 'https://datafeed.dukascopy.com/datafeed'
UTC      = timezone.utc

# Price divisors per symbol (indices need /100)
EXPLICIT_DIVISORS = {
    'USA30IDXUSD': 100, 'USA500IDXUSD': 100, 'JPNIDXJPY': 100,
    'GBRIDXGBP':   100, 'DEUIDXEUR':    100, 'FRAIDXEUR': 100,
    'EUSIDXEUR':   100, 'USOIL':        100, 'UKOIL':     100,
}

# IG epic → Dukascopy symbol mapping
EPIC_TO_DUKA = {
    'IX.D.FTSE.DAILY.IP':   'GBRIDXGBP',
    'IX.D.DAX.DAILY.IP':    'DEUIDXEUR',
    'IX.D.DOW.DAILY.IP':    'USA30IDXUSD',
    'CS.D.USCGC.TODAY.IP':  'XAUUSD',
    'CC.D.CL.USS.IP':       'USOIL',
    'CS.D.GBPUSD.CFD.IP':   'GBPUSD',
    'IX.D.NIKKEI.DAILY.IP': 'JPNIDXJPY',
    'IX.D.NASDAQ.CASH.IP':  'USA500IDXUSD',
}

BAR_MS = {
    'M30': 30 * 60 * 1000,
    'H1':   1 * 3600 * 1000,
    'H4':   4 * 3600 * 1000,
    'D1':  24 * 3600 * 1000,
}


@dataclass
class Candle:
    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float


def auto_price_divisor(symbol: str) -> int:
    s = symbol.upper()
    if s in EXPLICIT_DIVISORS:
        return EXPLICIT_DIVISORS[s]
    if len(s) == 6 and s.isalpha():
        return 100_000   # FX pair
    if 'IDX' in s:
        return 100
    return 100


def make_session(retries: int = 3, backoff: float = 0.5) -> requests.Session:
    sess  = requests.Session()
    retry = Retry(
        total=retries, backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(['GET']),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
    sess.mount('http://', adapter)
    sess.mount('https://', adapter)
    return sess


def is_weekday_utc(dt: datetime) -> bool:
    return dt.weekday() < 5


def hours_range_utc(start: datetime, end: datetime) -> Iterator[datetime]:
    t = start.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    end = end.astimezone(UTC)
    while t < end:
        yield t
        t += timedelta(hours=1)


def dukascopy_hour_url(symbol: str, t_utc: datetime) -> str:
    t = t_utc.astimezone(UTC)
    y, m0, d, h = t.year, t.month - 1, t.day, t.hour
    return f'{BASE_URL}/{symbol}/{y}/{m0:02d}/{d:02d}/{h:02d}h_ticks.bi5'


def fetch_hour_ticks(
    session: requests.Session,
    symbol: str,
    hour_dt: datetime,
    price_divisor: int,
    timeout: Tuple[float, float] = (5.0, 10.0),
    sleep_s: float = 0.2,
) -> List[Tuple[int, float, float]]:
    """Return list of (ts_ms, mid_price, volume) for the given UTC hour."""
    url = dukascopy_hour_url(symbol, hour_dt)
    try:
        r = session.get(url, timeout=timeout)
        if sleep_s > 0:
            time.sleep(sleep_s)
        if r.status_code == 404 or not r.content:
            return []
        r.raise_for_status()
    except requests.RequestException as e:
        logger.debug(f'Dukascopy request error {symbol} {hour_dt}: {e}')
        return []

    try:
        raw = lzma.decompress(r.content)
    except lzma.LZMAError:
        logger.debug(f'LZMA decompress error {url}')
        return []

    rec_size = 20
    if not raw or (len(raw) % rec_size != 0):
        return []

    hb = hour_dt.astimezone(UTC)
    hour_base_ms = int(hb.timestamp() * 1000)
    upper_ms     = hour_base_ms + 3_600_000
    scale        = float(price_divisor)

    out = []
    for i in range(0, len(raw), rec_size):
        ms_offset, bid_i, ask_i, bid_vol, ask_vol = struct.unpack('>i i i f f', raw[i:i+rec_size])
        ts_ms = hour_base_ms + int(ms_offset)
        if ts_ms < hour_base_ms or ts_ms >= upper_ms:
            continue
        mid = (bid_i / scale + ask_i / scale) / 2.0
        vol = float(bid_vol + ask_vol)
        out.append((ts_ms, mid, vol))
    return out


def update_candles(candles: Dict[int, Candle], ts_ms: int, price: float,
                   vol: float, bar_ms: int):
    bucket = (ts_ms // bar_ms) * bar_ms
    c = candles.get(bucket)
    if c is None:
        candles[bucket] = Candle(bucket, price, price, price, price, vol)
    else:
        c.high   = max(c.high, price)
        c.low    = min(c.low,  price)
        c.close  = price
        c.volume += vol


def candles_to_dataframe(candles: Dict[int, Candle]) -> pd.DataFrame:
    if not candles:
        return pd.DataFrame()
    rows = sorted(candles.values(), key=lambda c: c.ts)
    df = pd.DataFrame([{
        'timestamp': pd.Timestamp(c.ts, unit='ms', tz='UTC'),
        'open': c.open, 'high': c.high, 'low': c.low,
        'close': c.close, 'volume': c.volume,
    } for c in rows])
    df = df.set_index('timestamp').sort_index()
    return df


class DukascopyFetcher:
    """Fetch and cache historical OHLCV data from Dukascopy public feed."""

    def __init__(self, sleep_s: float = 0.2):
        self.session  = make_session()
        self.sleep_s  = sleep_s

    def fetch_range(
        self,
        symbol: str,
        from_dt: datetime,
        to_dt:   datetime,
        resolution: str = 'H1',
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for `symbol` between from_dt and to_dt.
        resolution: 'M30' | 'H1' | 'H4' | 'D1'
        """
        if resolution not in BAR_MS:
            raise ValueError(f'Unsupported resolution: {resolution}. Use M30/H1/H4/D1')

        bar_ms   = BAR_MS[resolution]
        divisor  = auto_price_divisor(symbol)
        candles: Dict[int, Candle] = {}

        logger.info(f'Dukascopy fetch: {symbol} {from_dt.date()} → {to_dt.date()} [{resolution}]')

        for hour_dt in hours_range_utc(from_dt, to_dt):
            if not is_weekday_utc(hour_dt):
                continue
            ticks = fetch_hour_ticks(
                self.session, symbol, hour_dt, divisor,
                sleep_s=self.sleep_s,
            )
            for ts_ms, mid, vol in ticks:
                update_candles(candles, ts_ms, mid, vol, bar_ms)

        df = candles_to_dataframe(candles)
        logger.info(f'Dukascopy: {symbol} → {len(df)} bars fetched')
        return df

    def fetch_for_epic(
        self,
        epic: str,
        from_dt: datetime,
        to_dt:   datetime,
        resolution: str = 'H1',
    ) -> pd.DataFrame:
        """Fetch using IG epic (auto-maps to Dukascopy symbol)."""
        symbol = EPIC_TO_DUKA.get(epic)
        if not symbol:
            logger.warning(f'No Dukascopy symbol for epic {epic}')
            return pd.DataFrame()
        return self.fetch_range(symbol, from_dt, to_dt, resolution)
