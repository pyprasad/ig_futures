#!/usr/bin/env python3
"""
generate_report.py — Full portfolio backtest + HTML performance report.

Downloads data, runs all strategies (old + new), shows side-by-side comparison,
and generates a self-contained HTML file with equity curves and trade log.

Usage:
  python scripts/generate_report.py
  python scripts/generate_report.py --output reports/backtest_report.html
"""

import argparse
import sys
import os
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
import pandas as pd
import numpy as np
import yfinance as yf

from src.utils.logger    import setup_logging
from src.utils.config_loader import load_config
from src.backtest.backtester_v2         import BacktesterV2
from src.backtest.backtester            import Backtester as BacktesterV1
from src.backtest.portfolio_backtester  import PortfolioBacktester
from src.backtest.walk_forward          import generate_windows
from src.backtest.metrics               import compute_metrics

# Strategies v1
from src.signals.macd_momentum  import MACDMomentumStrategy
from src.signals.ema_momentum   import EMAMomentumStrategy
from src.signals.bb_squeeze     import BBSqueezeStrategy
from src.signals.orb_strategy   import ORBStrategy
# Strategies v2 (new)
from src.signals.london_breakout import LondonBreakoutStrategy
from src.signals.ny_momentum     import NYMomentumStrategy

logger = logging.getLogger(__name__)

YF_TICKER = {
    'IX.D.FTSE.DAILY.IP':   '^FTSE',
    'IX.D.DAX.DAILY.IP':    '^GDAXI',
    'IX.D.DOW.DAILY.IP':    '^DJI',
    'CS.D.USCGC.TODAY.IP':  'GC=F',
}

MARKET_NAMES = {
    'IX.D.FTSE.DAILY.IP':  'FTSE 100',
    'IX.D.DAX.DAILY.IP':   'DAX 40',
    'IX.D.DOW.DAILY.IP':   'US30',
    'CS.D.USCGC.TODAY.IP': 'Gold',
}


def fetch_data(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period='730d', interval='1h',
                     auto_adjust=True, progress=False)
    if df.empty:
        return pd.DataFrame()
    df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower()
                  for c in df.columns]
    df = df[['open', 'high', 'low', 'close', 'volume']].dropna()
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = 'timestamp'
    return df


def run_comparison(config) -> dict:
    """Run v1 (fixed TP) vs v2 (ATR trailing) for all strategies and markets."""
    risk_cfg  = config.get('risk', {})
    stop_mult = float(risk_cfg.get('atr_stop_multiplier', 1.5))
    tp_mult   = float(risk_cfg.get('atr_tp_multiplier',   3.5))
    strat_cfg = config.get('strategies', {})

    results = {}

    # Market-strategy assignments
    # Note: London Breakout requires Asian session bars (00:00-08:00 UTC) which
    # yfinance doesn't provide for FTSE/DAX (only 08:00+ data available).
    # NY Momentum on US30 requires EU session bars (08:00-13:00 UTC) which
    # yfinance doesn't provide for ^DJI (only 13:00+ data). Gold has 24h data.
    # NY Momentum always uses open_hour=13 (NY open) regardless of instrument.
    assignments = [
        # (epic, spread, open_hour, strategies_list)
        ('IX.D.FTSE.DAILY.IP',  7.0, 8,  [
            ('BB_SQUEEZE (v1 fixed TP)',  BBSqueezeStrategy(strat_cfg.get('bb_squeeze',{}), stop_mult, tp_mult), False, False),
            ('BB_SQUEEZE (v2 trail+bias)',BBSqueezeStrategy(strat_cfg.get('bb_squeeze',{}), stop_mult, tp_mult), True, True),
        ]),
        ('IX.D.DAX.DAILY.IP',   1.5, 8,  [
            ('MACD_MOM (v1 fixed TP)',    MACDMomentumStrategy(strat_cfg.get('macd_momentum',{}), stop_mult, tp_mult), False, False),
            ('MACD_MOM (v2 trail+bias)',  MACDMomentumStrategy(strat_cfg.get('macd_momentum',{}), stop_mult, tp_mult), True, True),
        ]),
        ('IX.D.DOW.DAILY.IP',   4.8, 13, [
            ('MACD_MOM (v1 fixed TP)',    MACDMomentumStrategy(strat_cfg.get('macd_momentum',{}), stop_mult, tp_mult), False, False),
            ('MACD_MOM (v2 trail+bias)',  MACDMomentumStrategy(strat_cfg.get('macd_momentum',{}), stop_mult, tp_mult), True, True),
            ('ORB (v1 fixed TP)',         ORBStrategy(strat_cfg.get('orb',{}), stop_mult, tp_mult), False, False),
            ('ORB (v2 trail+bias)',        ORBStrategy(strat_cfg.get('orb',{}), stop_mult, tp_mult), True, True),
        ]),
        ('CS.D.USCGC.TODAY.IP', 0.5, 8,  [
            ('ORB (v1 fixed TP)',          ORBStrategy(strat_cfg.get('orb',{}), stop_mult, tp_mult), False, False),
            ('ORB (v2 trail+bias)',         ORBStrategy(strat_cfg.get('orb',{}), stop_mult, tp_mult), True, True),
            # NY Momentum on Gold: pass open_hour=13 (NY open), Gold has 24h data
            ('NY_MOM v2 (Gold 13UTC)',      NYMomentumStrategy({'session_hours':2,'eu_momentum_atr':0.8,'rsi_long_min':40,'rsi_long_max':75,'rsi_short_min':25,'rsi_short_max':60}, stop_mult, tp_mult), True, True, 13),
        ]),
    ]

    for epic, spread, open_hour, strategies in assignments:
        ticker = YF_TICKER.get(epic)
        name   = MARKET_NAMES.get(epic, epic)

        logger.info(f'\n{"═"*60}\nFetching {name} ({ticker})…')
        df = fetch_data(ticker)

        if df.empty or len(df) < 500:
            logger.warning(f'  Skipping {name}: insufficient data')
            continue

        logger.info(f'  {len(df)} bars  {df.index[0].date()} → {df.index[-1].date()}')

        results[epic] = {'name': name, 'df': df, 'strategies': []}

        for strat_entry in strategies:
            label, strategy, use_trail, use_bias = strat_entry[:4]
            # Optional 5th element overrides open_hour for this strategy
            strat_open_hour = strat_entry[4] if len(strat_entry) > 4 else open_hour

            logger.info(f'  Running: {label}')
            try:
                windows = generate_windows(df.index, 12, 3)
                all_t, eq = [], [40_000.0]
                if use_trail:
                    bt = BacktesterV2(
                        initial_equity    = 40_000,
                        risk_per_trade    = 0.015,
                        spread_pts        = spread,
                        use_trailing_stop = True,
                        use_daily_bias    = use_bias,
                    )
                    for _, test_idx in windows:
                        r = bt.run(df.loc[test_idx], strategy, strat_open_hour, epic)
                        for t in r.trades:
                            all_t.append(t)
                            eq.append(eq[-1] + t['pnl'])
                else:
                    # v1 backtester
                    bt1 = BacktesterV1(40_000, 0.015, spread)
                    for _, test_idx in windows:
                        r = bt1.run(df.loc[test_idx], strategy, strat_open_hour, epic)
                        for t in r.trades:
                            all_t.append(t)
                            eq.append(eq[-1] + t['pnl'])
                m = compute_metrics(all_t, eq)

                results[epic]['strategies'].append({
                    'label':        label,
                    'metrics':      m,
                    'trades':       all_t,
                    'equity_curve': eq,
                })
                logger.info(f'    → {m.summary_str()}')

            except Exception as ex:
                logger.error(f'    Error: {ex}')

    return results


def build_html(results: dict, output_path: str):
    """Generate self-contained HTML report with charts."""

    sections = []
    portfolio_trades = []
    portfolio_eq     = [40_000.0]

    # Find best strategy per market (by Sharpe)
    best_per_market = {}
    for epic, data in results.items():
        if not data['strategies']:
            continue
        best = max(data['strategies'], key=lambda s: s['metrics'].sharpe)
        best_per_market[epic] = best
        for t in best['trades']:
            portfolio_trades.append(t)

    portfolio_trades.sort(key=lambda t: t.get('entry_ts', pd.Timestamp.min))
    for t in portfolio_trades:
        portfolio_eq.append(portfolio_eq[-1] + t['pnl'])

    portfolio_m = compute_metrics(portfolio_trades, portfolio_eq)

    # Build per-market sections
    for epic, data in results.items():
        name = data['name']
        rows = ''
        for s in data['strategies']:
            m = s['metrics']
            flag = '✓' if m.total_return_pct > 0 else '✗'
            color = '#2ecc71' if m.total_return_pct > 0 else '#e74c3c'
            rows += f"""
            <tr>
                <td>{s['label']}</td>
                <td>{m.n_trades}</td>
                <td>{m.win_rate_pct:.1f}%</td>
                <td style="color:{color};font-weight:bold">{m.total_return_pct:+.1f}%</td>
                <td style="color:{color};font-weight:bold">{m.annualised_return:+.1f}%</td>
                <td>{m.sharpe:.2f}</td>
                <td>{m.max_drawdown_pct:.1f}%</td>
                <td>{m.profit_factor:.2f}</td>
                <td>£{m.total_pnl:+,.0f}</td>
                <td style="color:{color}">{flag}</td>
            </tr>"""

        # Equity curve data for this market (best strategy)
        best = best_per_market.get(epic)
        eq_js = json.dumps(best['equity_curve']) if best else '[]'
        eq_labels = json.dumps(list(range(len(best['equity_curve'])))) if best else '[]'
        best_label = best['label'] if best else ''

        sections.append(f"""
        <div class="market-section">
            <h2>{name}</h2>
            <table class="results-table">
                <thead>
                    <tr><th>Strategy</th><th>Trades</th><th>Win Rate</th>
                    <th>OOS Return</th><th>Ann Return</th><th>Sharpe</th>
                    <th>Max DD</th><th>Profit Factor</th><th>P&L</th><th></th></tr>
                </thead>
                <tbody>{rows}</tbody>
            </table>
            <div class="chart-container">
                <canvas id="chart_{epic.replace('.','_')}"></canvas>
            </div>
            <script>
            (function() {{
                var ctx = document.getElementById('chart_{epic.replace('.','_')}').getContext('2d');
                new Chart(ctx, {{
                    type: 'line',
                    data: {{
                        labels: {eq_labels},
                        datasets: [{{
                            label: 'Equity — {best_label}',
                            data: {eq_js},
                            borderColor: '#3498db',
                            borderWidth: 2,
                            fill: false,
                            pointRadius: 0,
                            tension: 0.1
                        }}]
                    }},
                    options: {{
                        responsive: true,
                        plugins: {{ legend: {{ position: 'top' }} }},
                        scales: {{
                            y: {{ ticks: {{ callback: v => '£' + v.toLocaleString() }} }}
                        }}
                    }}
                }});
            }})();
            </script>
        </div>""")

    # Portfolio equity curve
    port_eq_js     = json.dumps(portfolio_eq)
    port_eq_labels = json.dumps(list(range(len(portfolio_eq))))
    pm = portfolio_m

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>IG Futures — Backtest Report {datetime.now().strftime('%Y-%m-%d')}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #0d1117; color: #c9d1d9; padding: 20px; }}
  h1   {{ color: #58a6ff; margin-bottom: 8px; }}
  h2   {{ color: #79c0ff; margin: 24px 0 12px; border-bottom: 1px solid #30363d; padding-bottom: 8px; }}
  .subtitle {{ color: #8b949e; margin-bottom: 32px; }}
  .portfolio-summary {{ background: #161b22; border: 1px solid #30363d;
                        border-radius: 8px; padding: 20px; margin-bottom: 32px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 16px; }}
  .kpi {{ background: #0d1117; border-radius: 6px; padding: 16px; text-align: center; }}
  .kpi-label {{ font-size: 12px; color: #8b949e; margin-bottom: 6px; }}
  .kpi-value {{ font-size: 24px; font-weight: bold; }}
  .kpi-value.pos {{ color: #2ecc71; }}
  .kpi-value.neg {{ color: #e74c3c; }}
  .kpi-value.neu {{ color: #58a6ff; }}
  .market-section {{ background: #161b22; border: 1px solid #30363d;
                     border-radius: 8px; padding: 20px; margin-bottom: 24px; }}
  .results-table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 20px; }}
  .results-table th {{ background: #21262d; padding: 10px 12px; text-align: left;
                       color: #8b949e; font-weight: 600; font-size: 11px; text-transform: uppercase; }}
  .results-table td {{ padding: 10px 12px; border-bottom: 1px solid #21262d; }}
  .results-table tr:hover td {{ background: #21262d; }}
  .chart-container {{ height: 280px; margin-top: 16px; }}
  .portfolio-chart {{ height: 360px; margin-top: 16px; }}
  footer {{ color: #484f58; text-align: center; margin-top: 40px; font-size: 12px; }}
</style>
</head>
<body>
<h1>IG Futures — Walk-Forward Backtest Report</h1>
<p class="subtitle">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} |
OOS Walk-Forward (12-month train / 3-month test) | ATR Trailing Stop + H4 Daily Bias Filter</p>

<div class="portfolio-summary">
  <h2>Combined Portfolio Performance (Best Strategy per Market)</h2>
  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Total OOS Return</div>
      <div class="kpi-value {'pos' if pm.total_return_pct > 0 else 'neg'}">{pm.total_return_pct:+.1f}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Annualised Return</div>
      <div class="kpi-value {'pos' if pm.annualised_return > 0 else 'neg'}">{pm.annualised_return:+.1f}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Sharpe Ratio</div>
      <div class="kpi-value {'pos' if pm.sharpe > 1 else 'neu'}">{pm.sharpe:.2f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Max Drawdown</div>
      <div class="kpi-value {'pos' if pm.max_drawdown_pct < 15 else 'neg'}">{pm.max_drawdown_pct:.1f}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Profit Factor</div>
      <div class="kpi-value neu">{pm.profit_factor:.2f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Win Rate</div>
      <div class="kpi-value neu">{pm.win_rate_pct:.1f}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Total Trades</div>
      <div class="kpi-value neu">{pm.n_trades}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Total P&L (£40k start)</div>
      <div class="kpi-value {'pos' if pm.total_pnl > 0 else 'neg'}">£{pm.total_pnl:+,.0f}</div>
    </div>
  </div>
  <div class="portfolio-chart">
    <canvas id="portfolio_chart"></canvas>
  </div>
  <script>
  (function() {{
    var ctx = document.getElementById('portfolio_chart').getContext('2d');
    new Chart(ctx, {{
      type: 'line',
      data: {{
        labels: {port_eq_labels},
        datasets: [{{
          label: 'Portfolio Equity (£)',
          data: {port_eq_js},
          borderColor: '#2ecc71',
          backgroundColor: 'rgba(46,204,113,0.05)',
          borderWidth: 2.5,
          fill: true,
          pointRadius: 0,
          tension: 0.1
        }},
        {{
          label: 'Starting Capital',
          data: Array({len(portfolio_eq)}).fill(40000),
          borderColor: '#484f58',
          borderDash: [6, 3],
          borderWidth: 1,
          fill: false,
          pointRadius: 0,
        }}]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{ legend: {{ position: 'top' }} }},
        scales: {{
          y: {{ ticks: {{ callback: v => '£' + v.toLocaleString() }}, grid: {{ color: '#21262d' }} }},
          x: {{ display: false }}
        }}
      }}
    }});
  }})();
  </script>
</div>

{''.join(sections)}

<footer>
  IG Futures Multi-Strategy Bot | Walk-Forward OOS Results Only | Past performance ≠ future results
</footer>
</body>
</html>"""

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(html)
    logger.info(f'\n✓ Report saved: {output_path}')
    print(f'\n  Open in browser: file://{os.path.abspath(output_path)}')


def main():
    setup_logging(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='reports/backtest_report.html')
    args = parser.parse_args()

    config  = load_config()
    results = run_comparison(config)
    build_html(results, args.output)

    # Print final summary to terminal
    print(f'\n{"═"*72}')
    print('  FINAL COMPARISON: v1 Fixed TP vs v2 ATR Trailing + H4 Bias')
    print(f'{"─"*72}')
    print(f'  {"Market":<12} {"Strategy":<26} {"Ann Ret":>8} {"Sharpe":>7} {"MaxDD":>6} {"PF":>5} {"P&L":>9}')
    print(f'  {"─"*70}')
    for epic, data in results.items():
        name = data['name']
        for s in data['strategies']:
            m = s['metrics']
            flag = '✓' if m.total_return_pct > 0 else '✗'
            print(f'  {name:<12} {s["label"]:<26} '
                  f'{m.annualised_return:>+7.1f}% {m.sharpe:>7.2f} '
                  f'{m.max_drawdown_pct:>5.1f}% {m.profit_factor:>5.2f} '
                  f'£{m.total_pnl:>+8,.0f}  {flag}')
    print(f'{"═"*72}')


if __name__ == '__main__':
    main()
