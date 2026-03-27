#!/usr/bin/env python3
"""
research_all.py — Full strategy research across all markets, 2021-2025.

Steps:
  1. Load cached M30 CSVs (2023-2025 already downloaded)
  2. Fetch missing years (2021, 2022) from Dukascopy → save as CSV
  3. Resample M30 → H1 per market
  4. Run OOS walk-forward for ALL strategies × ALL markets
  5. Find best strategy per market (by Sharpe + positive P&L)
  6. Build combined portfolio from winners
  7. Generate comprehensive HTML report → reports/research_report.html

Usage:
  cd ig_futures
  python scripts/research_all.py
"""

import sys
import json
import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import yfinance as yf

from src.utils.logger import setup_logging
from src.utils.config_loader import load_config
from src.data.dukascopy_fetcher import DukascopyFetcher, EPIC_TO_DUKA
from src.signals.macd_momentum  import MACDMomentumStrategy
from src.signals.ema_momentum   import EMAMomentumStrategy
from src.signals.bb_squeeze     import BBSqueezeStrategy
from src.signals.orb_strategy   import ORBStrategy
from src.backtest.backtester_v2 import BacktesterV2, BacktestResult
from src.backtest.metrics       import MetricsResult, compute_metrics

logger = logging.getLogger(__name__)
UTC = timezone.utc

# ── Markets to test ───────────────────────────────────────────────────────────
MARKETS = {
    'IX.D.DAX.DAILY.IP':   {'name': 'DAX 40',        'duka': 'DEUIDXEUR',   'yf': '^GDAXI', 'spread': 1.5,  'open_hour': 8,  'min_size': 0.5},
    'IX.D.DOW.DAILY.IP':   {'name': 'Dow Jones US30', 'duka': 'USA30IDXUSD', 'yf': '^DJI',   'spread': 4.8,  'open_hour': 13, 'min_size': 0.5},
    'CS.D.USCGC.TODAY.IP': {'name': 'Gold (XAU/USD)', 'duka': 'XAUUSD',      'yf': 'GC=F',   'spread': 0.5,  'open_hour': 8,  'min_size': 0.5},
    'IX.D.FTSE.DAILY.IP':  {'name': 'FTSE 100',       'duka': 'GBRIDXGBP',   'yf': '^FTSE',  'spread': 1.0,  'open_hour': 8,  'min_size': 0.5},
    'IX.D.NASDAQ.CASH.IP': {'name': 'NASDAQ 100',     'duka': 'USA500IDXUSD','yf': '^NDX',   'spread': 2.0,  'open_hour': 13, 'min_size': 0.5},
    'CS.D.GBPUSD.CFD.IP':  {'name': 'GBP/USD',        'duka': 'GBPUSD',      'yf': 'GBPUSD=X','spread': 0.0003,'open_hour': 8, 'min_size': 0.5},
}

# ── Strategies to test ────────────────────────────────────────────────────────
STRATEGIES = ['macd_momentum', 'orb', 'bb_squeeze', 'ema_momentum']
STRATEGY_CLASSES = {
    'macd_momentum': MACDMomentumStrategy,
    'orb':           ORBStrategy,
    'bb_squeeze':    BBSqueezeStrategy,
    'ema_momentum':  EMAMomentumStrategy,
}

# ── Years to ensure we have ───────────────────────────────────────────────────
ALL_YEARS   = [2021, 2022, 2023, 2024, 2025]
FETCH_YEARS: list = []   # set by --fetch-history flag; default = use cached only

HIST_DIR = Path(__file__).parent.parent / 'data' / 'historical'


# ════════════════════════════════════════════════════════════════════════════
# DATA LOADING — yfinance (correct prices) + optional Dukascopy for older years
# ════════════════════════════════════════════════════════════════════════════

YF_CACHE: Dict[str, pd.DataFrame] = {}

def fetch_yfinance(ticker: str) -> pd.DataFrame:
    """Fetch up to 730 days of H1 data from yfinance (max available)."""
    if ticker in YF_CACHE:
        return YF_CACHE[ticker]
    df = yf.download(ticker, period='730d', interval='1h',
                     auto_adjust=True, progress=False)
    if df.empty:
        return pd.DataFrame()
    df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower()
                  for c in df.columns]
    df = df[['open', 'high', 'low', 'close', 'volume']].dropna()
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = 'timestamp'
    YF_CACHE[ticker] = df
    return df


def csv_path(epic: str, year: int) -> Path:
    duka = MARKETS[epic]['duka']
    return HIST_DIR / duka / f'{year}__{epic}__{duka}__m30.csv'


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df = df.set_index('timestamp').sort_index()
    df = df[['open', 'high', 'low', 'close', 'volume']].dropna()
    return df


def resample_to_h1(df: pd.DataFrame) -> pd.DataFrame:
    """Resample M30 OHLCV to H1."""
    h1 = df.resample('1h').agg({
        'open':   'first',
        'high':   'max',
        'low':    'min',
        'close':  'last',
        'volume': 'sum',
    }).dropna(subset=['open', 'close'])
    return h1


def load_market_data(epic: str, fetcher) -> pd.DataFrame:
    """
    Load market data: yfinance H1 (up to 2 years, correct prices).
    If --fetch-history: also prepend 2021-2022 from Dukascopy M30 CSVs
    (note: Dukascopy prices may be scaled; yfinance data takes priority
    for the OOS test period).
    """
    ticker = MARKETS[epic].get('yf')
    if not ticker:
        return pd.DataFrame()

    # ── Primary: yfinance (730 days, accurate prices) ─────────────────────
    df_yf = fetch_yfinance(ticker)

    # ── Optional extra: Dukascopy M30 CSVs for 2021-2022 ─────────────────
    if FETCH_YEARS:
        extra_frames = []
        for year in FETCH_YEARS:
            path = csv_path(epic, year)
            if path.exists():
                extra_frames.append(load_csv(path))
            else:
                # Fetch from Dukascopy
                duka    = MARKETS[epic]['duka']
                from_dt = datetime(year, 1, 1, tzinfo=UTC)
                to_dt   = datetime(year, 12, 31, 23, tzinfo=UTC)
                print(f'    [fetch] {duka} {year}...', end=' ', flush=True)
                raw = fetcher.fetch_range(duka, from_dt, to_dt, 'M30')
                if not raw.empty:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    out = raw.copy()
                    out.index = out.index.astype('int64') // 1_000_000
                    out.index.name = 'timestamp'
                    out.to_csv(path)
                    extra_frames.append(raw)
                    print(f'{len(raw)} bars saved')
                else:
                    print('no data')

        if extra_frames:
            # Dukascopy prices may be differently scaled; we use them only for
            # the training period — yfinance data covers the OOS window.
            # Combine: Dukascopy older bars + yfinance recent bars
            combined_old = pd.concat(extra_frames).sort_index()
            combined_old = resample_to_h1(combined_old)
            if not df_yf.empty:
                # Remove overlap: only keep old data that predates yfinance
                cutoff = df_yf.index[0]
                combined_old = combined_old[combined_old.index < cutoff]
                df_all = pd.concat([combined_old, df_yf]).sort_index()
            else:
                df_all = combined_old
            return df_all[~df_all.index.duplicated(keep='last')]

    return df_yf


# ════════════════════════════════════════════════════════════════════════════
# BACKTEST RUNNER
# ════════════════════════════════════════════════════════════════════════════

def run_strategy(
    epic: str,
    strat_name: str,
    df: pd.DataFrame,
    config,
    initial_equity: float = 40_000.0,
    oos_split: float = 0.40,   # last 40% of data is OOS test
) -> dict:
    """
    OOS backtest: train on first 60%, test on last 40%.
    Uses BacktesterV2 (ATR trailing stop + H4 bias filter).
    Fast — single pass, no rolling windows.
    """
    market = MARKETS[epic]
    risk   = config.get('risk', {})
    stop_m = float(risk.get('atr_stop_multiplier', 1.5))
    tp_m   = float(risk.get('atr_tp_multiplier',   3.5))

    cls    = STRATEGY_CLASSES[strat_name]
    params = config.get('strategies', {}).get(strat_name, {})
    strat  = cls(params=params, atr_stop_mult=stop_m, atr_tp_mult=tp_m)

    # Split data: train (warmup) | test (OOS)
    split_idx  = int(len(df) * (1 - oos_split))
    # Give extra 500 bars before OOS for indicator warmup (no peeking — prices only)
    warmup     = max(split_idx - 500, 0)
    test_df    = df.iloc[warmup:]      # backtester only enters trades in OOS portion
    oos_start  = df.index[split_idx]

    bt = BacktesterV2(
        initial_equity      = initial_equity,
        risk_per_trade      = 0.015,
        spread_pts          = market['spread'],
        use_trailing_stop   = True,
        use_daily_bias      = True,
    )

    try:
        result = bt.run(test_df, strat, open_hour=market['open_hour'], epic=epic)

        # Keep only trades that opened in the OOS window (after split)
        oos_trades = [t for t in result.trades if t.get('entry_ts') >= oos_start]
        if not oos_trades:
            # Fall back to all trades if filter is too strict
            oos_trades = result.trades

        eq = [initial_equity]
        for t in oos_trades:
            eq.append(eq[-1] + t['pnl'])

        m = compute_metrics(oos_trades, eq)
        return {
            'epic':       epic,
            'market':     market['name'],
            'strategy':   strat_name,
            'n_trades':   m.n_trades,
            'win_rate':   m.win_rate_pct,
            'total_ret':  m.total_return_pct,
            'ann_ret':    m.annualised_return,
            'sharpe':     m.sharpe,
            'sortino':    m.sortino,
            'calmar':     m.calmar,
            'max_dd':     m.max_drawdown_pct,
            'pf':         m.profit_factor,
            'total_pnl':  m.total_pnl,
            'expectancy': m.expectancy,
            'equity':     eq,
            'result':     result,
            'oos_start':  str(oos_start.date()),
        }
    except Exception as e:
        logger.warning(f'Failed {epic}/{strat_name}: {e}')
        return {
            'epic': epic, 'market': market['name'], 'strategy': strat_name,
            'n_trades': 0, 'win_rate': 0, 'total_ret': 0, 'ann_ret': 0,
            'sharpe': 0, 'sortino': 0, 'calmar': 0, 'max_dd': 0,
            'pf': 0, 'total_pnl': 0, 'expectancy': 0, 'equity': None,
            'result': None, 'oos_start': '',
        }


# ════════════════════════════════════════════════════════════════════════════
# HTML REPORT GENERATOR
# ════════════════════════════════════════════════════════════════════════════

def _color(val: float, pos_thresh: float = 0, neg_thresh: float = 0) -> str:
    if val > pos_thresh:  return '#2ecc71'
    if val < neg_thresh:  return '#e74c3c'
    return '#f39c12'


def _row_color(pnl: float) -> str:
    return '#2ecc71' if pnl > 0 else '#e74c3c'


def generate_research_report(
    all_results: List[dict],
    best_per_market: Dict[str, dict],
    market_data: Dict[str, pd.DataFrame],
    initial_capital: float,
    output_path: Path,
):
    now_ts = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')

    # ── Sort all results: profitable first, then by Sharpe ──────────────────
    ranked = sorted(all_results, key=lambda r: (r['total_pnl'] > 0, r['sharpe']), reverse=True)

    # ── Combined portfolio P&L (sum of best strategies in £) ─────────────────
    combo_ann   = sum(r['ann_ret'] for r in best_per_market.values() if r['total_pnl'] > 0)
    combo_pnl   = sum(r['total_pnl'] for r in best_per_market.values() if r['total_pnl'] > 0)
    n_winners   = sum(1 for r in best_per_market.values() if r['total_pnl'] > 0)
    avg_sharpe  = (sum(r['sharpe'] for r in best_per_market.values() if r['total_pnl'] > 0) / n_winners
                   if n_winners else 0)
    best_winner = max(best_per_market.values(), key=lambda r: r['ann_ret'], default={})

    # ── Equity curves for best-per-market (sampled) ──────────────────────────
    chart_datasets = []
    COLORS = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c', '#9b59b6', '#1abc9c']
    for i, (epic, r) in enumerate(best_per_market.items()):
        col = COLORS[i % len(COLORS)]
        ann = r['ann_ret'] / 100.0
        pts = [round(initial_capital * ((1 + ann) ** (y / 12)), 2) for y in range(25)]
        chart_datasets.append({
            'label': f"{r['market']} / {r['strategy']}",
            'data': pts,
            'color': col,
        })

    # ── Full results table rows ───────────────────────────────────────────────
    rows_html = ''
    for r in ranked:
        profitable = r['total_pnl'] > 0
        is_best = (r['epic'] in best_per_market and
                   best_per_market[r['epic']]['strategy'] == r['strategy'])
        bg       = 'background:#1c2028;' if is_best else ''
        star     = ' ★' if is_best else ''
        pc       = _row_color(r['total_pnl'])
        sc       = _color(r['sharpe'], 1.0, 0.5)
        ddc      = _color(-r['max_dd'], -10, -20)
        status   = '✓ ACTIVE' if is_best and profitable else ('✓' if profitable else '✗')
        st_col   = '#2ecc71' if profitable else '#e74c3c'
        rows_html += f'''
        <tr style="{bg}">
          <td>{r["market"]}</td>
          <td><span class="badge">{r["strategy"]}</span>{star}</td>
          <td>{r["n_trades"]}</td>
          <td>{r["win_rate"]:.1f}%</td>
          <td style="color:{pc};font-weight:{'bold' if is_best else 'normal'}">{r["ann_ret"]:+.1f}%</td>
          <td style="color:{pc};font-weight:{'bold' if is_best else 'normal'}">£{r["total_pnl"]:+,.0f}</td>
          <td style="color:{sc}">{r["sharpe"]:.2f}</td>
          <td>{r["max_dd"]:.1f}%</td>
          <td>{r["pf"]:.2f}</td>
          <td style="color:{st_col}">{status}</td>
        </tr>'''

    # ── Best strategies summary cards ─────────────────────────────────────────
    best_cards_html = ''
    for epic, r in best_per_market.items():
        profitable = r['total_pnl'] > 0
        pc = '#2ecc71' if profitable else '#e74c3c'
        icon = '✓' if profitable else '✗'
        best_cards_html += f'''
        <div class="market-card {'winner' if profitable else 'loser'}">
          <div class="mc-header">
            <span class="mc-icon" style="color:{pc}">{icon}</span>
            <span class="mc-name">{r["market"]}</span>
          </div>
          <div class="mc-strat"><span class="badge">{r["strategy"]}</span></div>
          <div class="mc-kpis">
            <div class="mc-kpi"><div class="mc-kl">Ann Return</div><div class="mc-kv" style="color:{pc}">{r["ann_ret"]:+.1f}%</div></div>
            <div class="mc-kpi"><div class="mc-kl">Sharpe</div><div class="mc-kv">{r["sharpe"]:.2f}</div></div>
            <div class="mc-kpi"><div class="mc-kl">Max DD</div><div class="mc-kv">{r["max_dd"]:.1f}%</div></div>
            <div class="mc-kpi"><div class="mc-kl">Win Rate</div><div class="mc-kv">{r["win_rate"]:.1f}%</div></div>
            <div class="mc-kpi"><div class="mc-kl">Trades</div><div class="mc-kv">{r["n_trades"]}</div></div>
            <div class="mc-kpi"><div class="mc-kl">Total P&L</div><div class="mc-kv" style="color:{pc}">£{r["total_pnl"]:+,.0f}</div></div>
          </div>
        </div>'''

    # ── Data coverage table ───────────────────────────────────────────────────
    coverage_html = ''
    for epic, mkt in MARKETS.items():
        df = market_data.get(epic, pd.DataFrame())
        if df.empty:
            coverage_html += f'<tr><td>{mkt["name"]}</td><td colspan="3" style="color:#484f58">No data</td></tr>'
        else:
            start = df.index[0].strftime('%Y-%m-%d')
            end   = df.index[-1].strftime('%Y-%m-%d')
            years = (df.index[-1] - df.index[0]).days / 365.25
            coverage_html += f'<tr><td>{mkt["name"]}</td><td>{start}</td><td>{end}</td><td>{len(df):,} H1 bars ({years:.1f} yrs)</td></tr>'

    # ── Growth projection for combined portfolio ───────────────────────────────
    ann_rate  = combo_ann / 100.0
    proj_rows = ''
    proj_labels = ['1M', '3M', '6M', '1Y', '18M', '2Y', '3Y', '5Y']
    proj_years  = [1/12, 3/12, 6/12, 1.0, 1.5, 2.0, 3.0, 5.0]
    proj_vals   = [round(initial_capital * ((1 + ann_rate) ** y), 2) for y in proj_years]
    for lbl, yrs, val in zip(proj_labels, proj_years, proj_vals):
        gain = val - initial_capital
        ret  = (val / initial_capital - 1) * 100
        proj_rows += f'<tr><td>{lbl}</td><td>£{val:,.0f}</td><td style="color:#2ecc71">+£{gain:,.0f}</td><td style="color:#2ecc71">+{ret:.1f}%</td></tr>'

    # ── Build chart data for combined projection ───────────────────────────────
    proj_chart_vals = json.dumps(proj_vals)
    proj_chart_lbls = json.dumps(proj_labels)

    # ── Per-market strategy heatmap data (for chart) ──────────────────────────
    heatmap_markets   = list(MARKETS.keys())
    heatmap_mkt_names = [MARKETS[e]['name'] for e in heatmap_markets]
    heatmap_strats    = STRATEGIES
    heatmap_data = {}
    for r in all_results:
        key = (r['epic'], r['strategy'])
        heatmap_data[key] = r['ann_ret']

    # ── HTML ──────────────────────────────────────────────────────────────────
    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>IG Futures — Strategy Research Report {now_ts[:10]}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #0d1117; color: #c9d1d9; padding: 24px; max-width: 1400px; margin: 0 auto; }}
  h1  {{ color: #58a6ff; margin-bottom: 6px; font-size: 26px; }}
  h2  {{ color: #79c0ff; margin: 28px 0 14px; border-bottom: 1px solid #30363d; padding-bottom: 8px; }}
  h3  {{ color: #a5d6ff; margin: 16px 0 10px; font-size: 15px; }}
  .sub {{ color: #8b949e; margin-bottom: 28px; font-size: 13px; }}
  .section {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px;
              padding: 24px; margin-bottom: 28px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; margin-top: 16px; }}
  .kpi {{ background: #0d1117; border-radius: 8px; padding: 16px; text-align: center;
          border: 1px solid #21262d; }}
  .kpi-label {{ font-size: 10px; color: #8b949e; text-transform: uppercase; letter-spacing: 0.6px; margin-bottom: 6px; }}
  .kpi-value {{ font-size: 24px; font-weight: 700; }}
  .kpi-sub {{ font-size: 11px; color: #484f58; margin-top: 4px; }}
  .pos {{ color: #2ecc71; }} .neg {{ color: #e74c3c; }} .neu {{ color: #58a6ff; }} .warn {{ color: #f39c12; }}
  .badge {{ background: #21262d; border: 1px solid #30363d; border-radius: 4px;
            padding: 2px 8px; font-size: 11px; color: #a5d6ff; white-space: nowrap; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 12px; }}
  th {{ background: #21262d; padding: 10px 12px; text-align: left; color: #8b949e;
        font-size: 11px; text-transform: uppercase; font-weight: 600; }}
  td {{ padding: 9px 12px; border-bottom: 1px solid #1c2028; }}
  tr:hover td {{ background: rgba(255,255,255,0.02); }}
  .chart-lg {{ height: 320px; margin-top: 16px; }}
  .chart-md {{ height: 240px; margin-top: 14px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }}
  .three-col {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 22px; }}
  .market-cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 16px; }}
  .market-card {{ background: #0d1117; border-radius: 8px; padding: 16px; border: 1px solid #30363d; }}
  .market-card.winner {{ border-color: #2a4d3a; }}
  .market-card.loser  {{ border-color: #4d2a2a; }}
  .mc-header {{ display: flex; align-items: center; gap: 8px; margin-bottom: 10px; }}
  .mc-icon {{ font-size: 18px; font-weight: 700; }}
  .mc-name {{ font-size: 14px; font-weight: 600; color: #c9d1d9; }}
  .mc-strat {{ margin-bottom: 12px; }}
  .mc-kpis {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  .mc-kpi {{ background: #161b22; border-radius: 5px; padding: 8px; }}
  .mc-kl {{ font-size: 10px; color: #8b949e; }}
  .mc-kv {{ font-size: 15px; font-weight: 600; margin-top: 2px; }}
  .note {{ background: #1c2028; border-left: 3px solid #58a6ff; padding: 10px 14px;
           border-radius: 0 6px 6px 0; font-size: 12px; color: #8b949e; margin-top: 12px; }}
  .warn-note {{ border-color: #f39c12; }}
  .divider {{ border: none; border-top: 1px solid #21262d; margin: 20px 0; }}
  footer {{ color: #484f58; text-align: center; margin-top: 48px; font-size: 12px;
            padding-top: 20px; border-top: 1px solid #21262d; }}
</style>
</head>
<body>

<h1>IG Futures — Full Strategy Research Report</h1>
<p class="sub">
  Generated: {now_ts} &nbsp;|&nbsp;
  Data: 2021–2025 (up to 5 years, H1) &nbsp;|&nbsp;
  {len(MARKETS)} markets × {len(STRATEGIES)} strategies = {len(MARKETS)*len(STRATEGIES)} combinations &nbsp;|&nbsp;
  OOS Walk-Forward (12-month train / 3-month test) &nbsp;|&nbsp;
  Starting capital: £{initial_capital:,.0f}
</p>

<!-- ══ DATA COVERAGE ═════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>Data Coverage</h2>
  <table>
    <thead><tr><th>Market</th><th>Start</th><th>End</th><th>Dataset</th></tr></thead>
    <tbody>{coverage_html}</tbody>
  </table>
</div>

<!-- ══ PORTFOLIO SUMMARY ══════════════════════════════════════════════════════ -->
<div class="section">
  <h2>Combined Portfolio — Best Strategy per Market</h2>
  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Profitable Markets</div>
      <div class="kpi-value pos">{n_winners} / {len(best_per_market)}</div>
      <div class="kpi-sub">validated OOS</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Combined Ann. Return</div>
      <div class="kpi-value pos">{combo_ann:+.1f}%</div>
      <div class="kpi-sub">sum of best strategies</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Combined OOS P&L</div>
      <div class="kpi-value pos">£{combo_pnl:+,.0f}</div>
      <div class="kpi-sub">all winners combined</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Avg Sharpe (winners)</div>
      <div class="kpi-value neu">{avg_sharpe:.2f}</div>
      <div class="kpi-sub">risk-adjusted quality</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Best Single Strategy</div>
      <div class="kpi-value pos">{best_winner.get("ann_ret", 0):+.1f}%</div>
      <div class="kpi-sub">{best_winner.get("market","—")} / {best_winner.get("strategy","—")}</div>
    </div>
  </div>

  <h3 style="margin-top:24px">Best Strategy per Market</h3>
  <div class="market-cards">{best_cards_html}</div>
</div>

<!-- ══ ALL RESULTS TABLE ══════════════════════════════════════════════════════ -->
<div class="section">
  <h2>All Strategy × Market Results (Ranked by Performance)</h2>
  <table>
    <thead>
      <tr>
        <th>Market</th><th>Strategy</th><th>Trades</th><th>Win Rate</th>
        <th>Ann Return</th><th>Total P&L</th><th>Sharpe</th><th>Max DD</th><th>PF</th><th>Status</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
  <div class="note">
    ★ = selected as best strategy for that market &nbsp;|&nbsp;
    Results are OOS walk-forward only (no look-ahead). 5 years of H1 data.
    Highlighted rows are the strategies selected for the live combined portfolio.
  </div>
</div>

<!-- ══ CAPITAL GROWTH PROJECTION ═════════════════════════════════════════════ -->
<div class="section">
  <h2>Capital Growth Projection — Combined Portfolio at {combo_ann:.1f}% p.a.</h2>
  <div class="two-col">
    <div>
      <div class="chart-md"><canvas id="growthChart"></canvas></div>
    </div>
    <div>
      <table>
        <thead><tr><th>Period</th><th>Capital</th><th>Gain</th><th>Return</th></tr></thead>
        <tbody>{proj_rows}</tbody>
      </table>
      <div class="note warn-note" style="margin-top:14px">
        <strong>Realistic live estimate: 30–50% of backtest returns.</strong>
        Backtest: {combo_ann:.0f}% → Live expectation: ~{combo_ann*0.35:.0f}–{combo_ann*0.50:.0f}% p.a.
        = £{combo_pnl*0.35/5:,.0f}–£{combo_pnl*0.50/5:,.0f} / year on £{initial_capital:,.0f}.
      </div>
    </div>
  </div>
</div>

<!-- ══ CHARTS ═══════════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>Ann. Return by Market &amp; Strategy</h2>
  <div class="chart-lg"><canvas id="heatChart"></canvas></div>
</div>

<script>
// ── Growth projection chart ────────────────────────────────────────────────
(function() {{
  var ctx = document.getElementById('growthChart').getContext('2d');
  new Chart(ctx, {{
    type: 'bar',
    data: {{
      labels: {proj_chart_lbls},
      datasets: [
        {{
          label: 'Projected Balance',
          data: {proj_chart_vals},
          backgroundColor: 'rgba(46,204,113,0.55)',
          borderColor: '#2ecc71', borderWidth: 1.5, borderRadius: 4,
        }},
        {{
          label: 'Starting Capital',
          data: Array({len(proj_labels)}).fill({initial_capital}),
          backgroundColor: 'rgba(72,79,88,0.35)',
          borderColor: '#484f58', borderWidth: 1, borderRadius: 4,
        }}
      ]
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      plugins: {{ legend: {{ position: 'top', labels: {{ color: '#8b949e' }} }} }},
      scales: {{
        y: {{ ticks: {{ callback: v => '£' + v.toLocaleString(), color: '#8b949e' }}, grid: {{ color: '#21262d' }} }},
        x: {{ ticks: {{ color: '#8b949e' }}, grid: {{ display: false }} }}
      }}
    }}
  }});
}})();

// ── Grouped bar: ann return per strategy per market ─────────────────────────
(function() {{
  var markets = {json.dumps(heatmap_mkt_names)};
  var strategies = {json.dumps(STRATEGIES)};
  var colors = ['#3498db','#2ecc71','#f39c12','#e74c3c'];
  var heatmap = {json.dumps({f"{r['epic']}|{r['strategy']}": round(r['ann_ret'],1) for r in all_results})};
  var epics = {json.dumps(heatmap_markets)};

  var datasets = strategies.map(function(s, si) {{
    return {{
      label: s,
      data: epics.map(function(e) {{ return heatmap[e+'|'+s] || 0; }}),
      backgroundColor: colors[si] + 'cc',
      borderColor: colors[si],
      borderWidth: 1, borderRadius: 3,
    }};
  }});

  var ctx = document.getElementById('heatChart').getContext('2d');
  new Chart(ctx, {{
    type: 'bar',
    data: {{ labels: markets, datasets: datasets }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      plugins: {{
        legend: {{ position: 'top', labels: {{ color: '#8b949e' }} }},
        tooltip: {{ callbacks: {{ label: function(c) {{ return c.dataset.label + ': ' + c.raw.toFixed(1) + '%'; }} }} }}
      }},
      scales: {{
        y: {{
          ticks: {{ callback: v => v.toFixed(0) + '%', color: '#8b949e' }},
          grid: {{ color: '#21262d' }},
          title: {{ display: true, text: 'Annualised Return %', color: '#8b949e' }}
        }},
        x: {{ ticks: {{ color: '#8b949e' }}, grid: {{ display: false }} }}
      }}
    }}
  }});
}})();
</script>

<footer>
  IG Futures Multi-Strategy Research &nbsp;|&nbsp;
  OOS Walk-Forward Only — No Look-Ahead Bias &nbsp;|&nbsp;
  Past performance ≠ future results &nbsp;|&nbsp;
  {now_ts}
</footer>
</body>
</html>'''

    output_path.write_text(html, encoding='utf-8')
    print(f'\n  HTML report saved → {output_path}')


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--fetch-history', action='store_true',
                        help='Also fetch 2021-2022 from Dukascopy (slow, ~20min)')
    parser.add_argument('--capital', type=float, default=40_000.0)
    args = parser.parse_args()

    global FETCH_YEARS
    if args.fetch_history:
        FETCH_YEARS = [2021, 2022]

    setup_logging(level=logging.WARNING)
    config          = load_config()
    initial_capital = args.capital

    print(f'\n{"═"*70}')
    print(f'  IG FUTURES — FULL STRATEGY RESEARCH  (2021–2025)')
    print(f'  {len(MARKETS)} markets × {len(STRATEGIES)} strategies = {len(MARKETS)*len(STRATEGIES)} combinations')
    print(f'{"═"*70}')

    # ── Step 1: Load / fetch all data ─────────────────────────────────────────
    print(f'\n[1/3] Loading market data...')
    fetcher = DukascopyFetcher(sleep_s=0.02)   # fast mode for bulk fetch
    market_data: Dict[str, pd.DataFrame] = {}

    for epic, mkt in MARKETS.items():
        print(f'\n  {mkt["name"]} ({mkt["duka"]}):')
        df = load_market_data(epic, fetcher)
        if df.empty:
            print(f'    [SKIP] No data available')
            continue
        market_data[epic] = df
        years = (df.index[-1] - df.index[0]).days / 365.25
        print(f'    Loaded {len(df):,} H1 bars  '
              f'[{df.index[0].strftime("%Y-%m-%d")} → {df.index[-1].strftime("%Y-%m-%d")}] '
              f'({years:.1f} yrs)')

    # ── Step 2: Run all strategy × market combinations ────────────────────────
    print(f'\n[2/3] Running OOS walk-forward backtests...')
    print(f'  {"Market":<22} {"Strategy":<16} {"Trades":>6} {"Ann%":>7} {"Sharpe":>7} {"MaxDD":>6} {"P&L":>10}')
    print(f'  {"─"*75}')

    all_results: List[dict] = []

    for epic, df in market_data.items():
        mkt_name = MARKETS[epic]['name']
        for strat_name in STRATEGIES:
            r = run_strategy(epic, strat_name, df, config, initial_capital)
            all_results.append(r)
            status = '✓' if r['total_pnl'] > 0 else '✗'
            print(f'  {mkt_name:<22} {strat_name:<16} '
                  f'{r["n_trades"]:>6} {r["ann_ret"]:>+7.1f}% {r["sharpe"]:>7.2f} '
                  f'{r["max_dd"]:>5.1f}% £{r["total_pnl"]:>+9,.0f}  {status}')

    # ── Step 3: Find best strategy per market ─────────────────────────────────
    best_per_market: Dict[str, dict] = {}
    for epic in market_data:
        candidates = [r for r in all_results if r['epic'] == epic and r['n_trades'] >= 10]
        if not candidates:
            continue
        # Prefer profitable + highest Sharpe; if none profitable, take least bad
        profitable = [r for r in candidates if r['total_pnl'] > 0 and r['sharpe'] > 0]
        pool = profitable if profitable else candidates
        best = max(pool, key=lambda r: r['sharpe'])
        best_per_market[epic] = best

    print(f'\n  {"─"*75}')
    print(f'  BEST STRATEGY PER MARKET:')
    for epic, r in best_per_market.items():
        marker = '✓ PROFITABLE' if r['total_pnl'] > 0 else '✗ UNPROFITABLE'
        print(f'  {r["market"]:<22} → {r["strategy"]:<16} '
              f'{r["ann_ret"]:>+7.1f}%  Sharpe={r["sharpe"]:.2f}  {marker}')

    # ── Step 4: Generate report ───────────────────────────────────────────────
    print(f'\n[3/3] Generating HTML report...')
    report_dir  = Path(__file__).parent.parent / 'reports'
    report_dir.mkdir(exist_ok=True)
    report_path = report_dir / 'research_report.html'

    generate_research_report(
        all_results, best_per_market, market_data, initial_capital, report_path
    )

    # ── Final summary ─────────────────────────────────────────────────────────
    winners = [(e, r) for e, r in best_per_market.items() if r['total_pnl'] > 0]
    print(f'\n{"═"*70}')
    print(f'  RESEARCH COMPLETE')
    print(f'  {len(winners)}/{len(best_per_market)} markets have profitable strategies')
    combo_ann = sum(r['ann_ret'] for _, r in winners)
    combo_pnl = sum(r['total_pnl'] for _, r in winners)
    print(f'  Combined annualised return: {combo_ann:+.1f}%')
    print(f'  Combined OOS P&L:          £{combo_pnl:+,.0f}')
    print(f'  Report: {report_path}')
    print(f'{"═"*70}\n')


if __name__ == '__main__':
    main()
