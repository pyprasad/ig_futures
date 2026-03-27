"""
data_manager.py — Unified data router with 3-tier fallback.

Priority: IG REST API → Parquet cache → Dukascopy → yfinance
"""

import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# yfinance ticker mapping
EPIC_TO_YF = {
    'IX.D.FTSE.DAILY.IP':   '^FTSE',
    'IX.D.DAX.DAILY.IP':    '^GDAXI',
    'IX.D.DOW.DAILY.IP':    '^DJI',
    'CS.D.USCGC.TODAY.IP':  'GC=F',
    'CC.D.CL.USS.IP':       'CL=F',
    'CS.D.GBPUSD.CFD.IP':   'GBPUSD=X',
    'IX.D.NIKKEI.DAILY.IP': '^N225',
    'IX.D.NASDAQ.CASH.IP':  '^NDX',
}

# yfinance resolution mapping
YF_INTERVAL = {
    'MINUTE':   '1m', 'MINUTE_5': '5m', 'MINUTE_15': '15m',
    'MINUTE_30': '30m', 'HOUR': '1h', 'HOUR_4': '4h', 'DAY': '1d',
}


def prices_to_df(prices_data: dict) -> pd.DataFrame:
    """Convert IG API price response → clean OHLCV DataFrame."""
    candles = prices_data.get('prices', [])
    if not candles:
        return pd.DataFrame()
    rows = []
    for c in candles:
        try:
            bo, ao = c['openPrice']['bid'],  c['openPrice']['ask']
            bh, ah = c['highPrice']['bid'],  c['highPrice']['ask']
            bl, al = c['lowPrice']['bid'],   c['lowPrice']['ask']
            bc, ac = c['closePrice']['bid'], c['closePrice']['ask']
        except (KeyError, TypeError):
            continue
        if any(v is None for v in [bo, ao, bh, ah, bl, al, bc, ac]):
            continue
        rows.append({
            'timestamp': c['snapshotTimeUTC'],
            'open':   (bo+ao)/2, 'high': (bh+ah)/2,
            'low':    (bl+al)/2, 'close':(bc+ac)/2,
            'volume': c.get('lastTradedVolume', 0) or 0,
        })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.set_index('timestamp').sort_index()
    return df


class DataManager:
    """
    Fetches OHLCV data with 3-tier fallback:
      1. IG REST API (real-time)
      2. Parquet cache on disk
      3. Dukascopy historical (if available)
      4. yfinance as last resort
    """

    def __init__(self, ig_client, dukascopy_fetcher=None,
                 cache_dir: str = 'data/cache',
                 cache_max_age_hours: float = 2.0):
        self.ig          = ig_client
        self.duka        = dukascopy_fetcher
        self.cache_dir   = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_age     = cache_max_age_hours

    # ── Public API ────────────────────────────────────────────────────────────

    def get_bars(self, epic: str, resolution: str = 'HOUR',
                 n_bars: int = 250) -> pd.DataFrame:
        """
        Get OHLCV bars for an epic. Returns DataFrame or empty on failure.

        Fetch priority:
          1. Fresh cache  (last bar < max_age hours ago)
          2. IG REST API  (fast but usually empty on demo accounts)
          3. Dukascopy    (authoritative; may be slow on network issues)
          4. yfinance     (reliable fallback for main 4 instruments)
          5. Stale cache  (last resort — slightly old data beats no data)
        """
        # 1. Fresh cache
        df_cached = self._from_cache(epic, resolution)  # empty if stale
        if self._valid(df_cached, min_bars=50):
            logger.debug(f'  {epic}: cache hit ({len(df_cached)} bars)')
            return df_cached

        # 2. IG API (rarely works on demo, but costs almost nothing to try)
        df = self._from_ig(epic, resolution, n_bars)
        if self._valid(df, min_bars=50):
            self._save_cache(epic, resolution, df)
            return df

        # 3. Dukascopy
        if self.duka:
            df = self._from_dukascopy(epic, resolution, n_bars)
            if self._valid(df, min_bars=50):
                self._save_cache(epic, resolution, df)
                return df

        # 4. yfinance
        df = self._from_yfinance(epic, resolution, n_bars)
        if self._valid(df, min_bars=50):
            self._save_cache(epic, resolution, df)
            return df

        # 5. Stale cache as last resort — better than nothing
        stale = self._from_cache_any_age(epic, resolution)
        if self._valid(stale, min_bars=50):
            logger.warning(f'  {epic}: using stale cache ({len(stale)} bars) — '
                           f'all live sources failed')
            return stale

        logger.error(f'All data sources failed for {epic}')
        return pd.DataFrame()

    # ── Source implementations ────────────────────────────────────────────────

    def _from_ig(self, epic: str, resolution: str, n_bars: int) -> pd.DataFrame:
        try:
            data = self.ig.get_prices(epic, resolution, n_bars)
            return prices_to_df(data)
        except Exception as e:
            logger.debug(f'IG price fetch failed for {epic}: {e}')
            return pd.DataFrame()

    def _from_cache(self, epic: str, resolution: str) -> pd.DataFrame:
        """Return cached data only if last bar is within max_age hours."""
        path = self._cache_path(epic, resolution)
        if not path.exists():
            return pd.DataFrame()
        try:
            df = pd.read_parquet(path)
            if df.empty:
                return pd.DataFrame()
            # Check recency by last bar timestamp, not file mtime.
            last_bar = df.index[-1]
            if hasattr(last_bar, 'tzinfo') and last_bar.tzinfo is None:
                last_bar = last_bar.tz_localize('UTC')
            age_hours = (datetime.now(timezone.utc) - last_bar).total_seconds() / 3600
            if age_hours > self.max_age:
                logger.debug(f'  {epic}: cache stale ({age_hours:.1f}h, limit {self.max_age}h)')
                return pd.DataFrame()
            return df
        except Exception:
            return pd.DataFrame()

    def _from_cache_any_age(self, epic: str, resolution: str) -> pd.DataFrame:
        """Return cached data regardless of age (last-resort fallback)."""
        path = self._cache_path(epic, resolution)
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_parquet(path)
        except Exception:
            return pd.DataFrame()

    def _from_dukascopy(self, epic: str, resolution: str,
                        n_bars: int) -> pd.DataFrame:
        try:
            duka_res = 'H1' if resolution == 'HOUR' else resolution
            to_dt    = datetime.now(timezone.utc)
            from_dt  = to_dt - timedelta(hours=n_bars * 1.5)
            df       = self.duka.fetch_for_epic(epic, from_dt, to_dt, duka_res)
            if not df.empty:
                return df.tail(n_bars)
        except Exception as e:
            logger.debug(f'Dukascopy fetch failed for {epic}: {e}')
        return pd.DataFrame()

    def _from_yfinance(self, epic: str, resolution: str,
                       n_bars: int) -> pd.DataFrame:
        ticker = EPIC_TO_YF.get(epic)
        if not ticker:
            return pd.DataFrame()
        try:
            import yfinance as yf
            interval = YF_INTERVAL.get(resolution, '1h')
            period   = '60d' if interval in ('1h', '30m') else '5y'
            df       = yf.download(ticker, period=period, interval=interval,
                                   auto_adjust=True, progress=False)
            if df.empty:
                return pd.DataFrame()
            df = df.rename(columns={
                'Open': 'open', 'High': 'high', 'Low': 'low',
                'Close': 'close', 'Volume': 'volume',
            })
            df.index = pd.to_datetime(df.index, utc=True)
            df.index.name = 'timestamp'
            df = df[['open', 'high', 'low', 'close', 'volume']].dropna()
            logger.info(f'  {epic}: yfinance fallback ({len(df)} bars)')
            return df.tail(n_bars)
        except Exception as e:
            logger.debug(f'yfinance failed for {epic}: {e}')
        return pd.DataFrame()

    # ── Cache helpers ─────────────────────────────────────────────────────────

    def _cache_path(self, epic: str, resolution: str) -> Path:
        safe = epic.replace('.', '_').replace('/', '_')
        return self.cache_dir / f'{safe}_{resolution}.parquet'

    def _save_cache(self, epic: str, resolution: str, df: pd.DataFrame):
        if df.empty:
            return
        try:
            df.to_parquet(self._cache_path(epic, resolution))
        except Exception as e:
            logger.debug(f'Cache save failed for {epic}: {e}')

    def seed_from_csv(self, epic: str, resolution: str, csv_path: str):
        """Pre-load cache from a historical CSV file (timestamp,o,h,l,c,v)."""
        try:
            df = pd.read_csv(csv_path)
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
                df = df.set_index('timestamp')
            df.columns = [c.lower() for c in df.columns]
            self._save_cache(epic, resolution, df)
            logger.info(f'Seeded cache {epic} from {csv_path} ({len(df)} bars)')
        except Exception as e:
            logger.warning(f'CSV seed failed for {epic}: {e}')

    @staticmethod
    def _valid(df: pd.DataFrame, min_bars: int = 50) -> bool:
        if df is None or df.empty:
            return False
        if len(df) < min_bars:
            return False
        required = {'open', 'high', 'low', 'close'}
        if not required.issubset(df.columns):
            return False
        return True
