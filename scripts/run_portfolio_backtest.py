#!/usr/bin/env python3
"""
run_portfolio_backtest.py — Combined portfolio simulation on shared £40,000 account.

Runs ALL validated strategies simultaneously on ONE account:
  - DAX 40      / MACD Momentum
  - Dow Jones   / MACD Momentum
  - Dow Jones   / ORB
  - Gold        / ORB

Shows: daily P&L breakdown, weekly/monthly averages, growth projection,
combined risk metrics, and drawdown analysis.

Usage:
  cd ig_futures
  python scripts/run_portfolio_backtest.py
  python scripts/run_portfolio_backtest.py --capital 40000
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
import pandas as pd
import numpy as np
import yfinance as yf

from src.utils.logger import setup_logging
from src.utils.config_loader import load_config
from src.signals.macd_momentum import MACDMomentumStrategy
from src.signals.orb_strategy  import ORBStrategy
from src.backtest.portfolio_backtester import PortfolioBacktester

logger = logging.getLogger(__name__)

YF_TICKER = {
    'IX.D.DAX.DAILY.IP':   '^GDAXI',
    'IX.D.DOW.DAILY.IP':   '^DJI',
    'CS.D.USCGC.TODAY.IP': 'GC=F',
}

STRATEGY_CLASSES = {
    'macd_momentum': MACDMomentumStrategy,
    'orb':           ORBStrategy,
}


def fetch_data(ticker: str) -> pd.DataFrame:
    """Download 2 years of hourly data from yfinance (max 730 days)."""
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


def print_daily_breakdown(daily_pnl: pd.Series, initial_capital: float):
    """Print a table of daily P&L with weekly subtotals."""
    if daily_pnl.empty:
        return

    print(f'\n{"─"*62}')
    print(f'  DAILY P&L BREAKDOWN  (shared £{initial_capital:,.0f} account)')
    print(f'{"─"*62}')
    print(f'  {"Date":<12} {"Day":<4} {"Daily P&L":>10} {"Balance":>12} {"WoW":>6}')
    print(f'  {"─"*58}')

    balance    = initial_capital
    week_pnl   = 0.0
    week_start = None
    week_num   = 0

    for date, pnl in daily_pnl.items():
        ts = pd.Timestamp(date)
        if week_start is None or ts.isocalendar().week != week_start:
            if week_start is not None:
                sign = '+' if week_pnl >= 0 else ''
                print(f'  {"─"*58}')
                print(f'  {"  Week " + str(week_num) + " total":<16} {sign}£{week_pnl:>8,.0f}')
                print(f'  {"─"*58}')
            week_start = ts.isocalendar().week
            week_pnl   = 0.0
            week_num  += 1

        balance  += pnl
        week_pnl += pnl
        sign = '+' if pnl >= 0 else ''
        print(f'  {str(date):<12} {ts.strftime("%a"):<4} '
              f'{sign}£{pnl:>8,.0f}   £{balance:>10,.0f}')

    # Final week
    if week_pnl != 0:
        sign = '+' if week_pnl >= 0 else ''
        print(f'  {"─"*58}')
        print(f'  {"  Week " + str(week_num) + " total":<16} {sign}£{week_pnl:>8,.0f}')


def print_growth_projection(metrics, initial_capital: float, daily_pnl: pd.Series):
    """Print capital growth projection based on OOS annual return."""
    ann = metrics.annualised_return / 100.0
    capital = initial_capital

    print(f'\n{"═"*62}')
    print(f'  CAPITAL GROWTH PROJECTION  (starting £{initial_capital:,.0f})')
    print(f'  Based on OOS annualised return: {metrics.annualised_return:+.1f}%')
    print(f'{"─"*62}')
    print(f'  {"Period":<16} {"Capital":>12} {"Gain":>10} {"Return":>8}')
    print(f'  {"─"*46}')

    milestones = [
        ('1 Month',  1/12),
        ('3 Months', 3/12),
        ('6 Months', 6/12),
        ('1 Year',   1.0),
        ('18 Months',1.5),
        ('2 Years',  2.0),
        ('3 Years',  3.0),
    ]
    for label, years in milestones:
        projected = initial_capital * ((1 + ann) ** years)
        gain      = projected - initial_capital
        ret_pct   = (projected / initial_capital - 1) * 100
        sign      = '+' if gain >= 0 else ''
        print(f'  {label:<16} £{projected:>10,.0f}  {sign}£{gain:>8,.0f}  {ret_pct:>+7.1f}%')

    # Daily/weekly averages from actual data
    if not daily_pnl.empty:
        ts_pnl     = daily_pnl.copy()
        ts_pnl.index = pd.to_datetime(ts_pnl.index)
        avg_daily  = ts_pnl.mean()
        avg_weekly = ts_pnl.resample('W').sum().mean()
        avg_monthly= ts_pnl.resample('ME').sum().mean()
        print(f'{"─"*62}')
        print(f'  Average daily  P&L : £{avg_daily:>+,.0f}')
        print(f'  Average weekly P&L : £{avg_weekly:>+,.0f}')
        print(f'  Average monthly P&L: £{avg_monthly:>+,.0f}')

    print(f'{"═"*62}')


def print_risk_summary(metrics, initial_capital: float):
    """Print combined risk metrics and drawdown analysis."""
    max_dd_gbp = initial_capital * metrics.max_drawdown_pct / 100

    print(f'\n{"═"*62}')
    print(f'  COMBINED RISK ANALYSIS')
    print(f'{"─"*62}')
    print(f'  Sharpe ratio          : {metrics.sharpe:>8.2f}')
    print(f'  Sortino ratio         : {metrics.sortino:>8.2f}')
    print(f'  Calmar ratio          : {metrics.calmar:>8.2f}')
    print(f'  Profit factor         : {metrics.profit_factor:>8.2f}')
    print(f'  Win rate              : {metrics.win_rate_pct:>7.1f}%')
    print(f'  Avg win / avg loss    : £{metrics.avg_win:>+,.0f} / £{metrics.avg_loss:>,.0f}')
    print(f'  Expectancy per trade  : £{metrics.expectancy:>+,.0f}')
    print(f'  Total trades          : {metrics.n_trades:>8d}')
    print(f'{"─"*62}')
    print(f'  Max drawdown          : {metrics.max_drawdown_pct:>7.1f}%  (£{max_dd_gbp:>+,.0f})')
    print(f'  Risk gate: halt if account drops below £{initial_capital * 0.85:>,.0f} (-15%)')
    print(f'  Daily loss limit:  -3%  = £{initial_capital * 0.03:>+,.0f}')
    print(f'  Weekly loss limit: -8%  = £{initial_capital * 0.08:>+,.0f}')
    print(f'{"═"*62}')


def generate_html_report(
    result,
    metrics,
    initial_capital: float,
    daily_pnl: pd.Series,
    output_path: Path,
):
    """Generate a dark-themed HTML report matching the existing backtest_report.html style."""
    import json
    from datetime import date as date_type

    m = metrics
    final_balance = initial_capital + m.total_pnl
    ann = m.annualised_return / 100.0

    # ── Equity curve (sampled to max 500 points for chart performance) ───────
    eq = result.equity_curve
    step = max(1, len(eq) // 500)
    eq_sampled = eq[::step]
    if eq[-1] not in eq_sampled:
        eq_sampled = list(eq_sampled) + [eq[-1]]
    eq_labels  = list(range(len(eq_sampled)))

    # ── Drawdown series ───────────────────────────────────────────────────────
    eq_arr  = np.array(eq_sampled)
    peak    = np.maximum.accumulate(eq_arr)
    dd_pct  = ((peak - eq_arr) / peak * 100).tolist()

    # ── Daily P&L chart data ─────────────────────────────────────────────────
    if not daily_pnl.empty:
        daily_labels = [str(d) for d in daily_pnl.index]
        daily_vals   = [round(v, 2) for v in daily_pnl.values]
        daily_colors = ['rgba(46,204,113,0.7)' if v >= 0 else 'rgba(231,76,60,0.7)'
                        for v in daily_vals]
    else:
        daily_labels, daily_vals, daily_colors = [], [], []

    # ── Weekly P&L aggregation ────────────────────────────────────────────────
    if not daily_pnl.empty:
        ts_pnl = daily_pnl.copy()
        ts_pnl.index = pd.to_datetime(ts_pnl.index)
        weekly = ts_pnl.resample('W').sum()
        wk_labels = [str(d.date()) for d in weekly.index]
        wk_vals   = [round(v, 2) for v in weekly.values]
        wk_colors = ['rgba(46,204,113,0.8)' if v >= 0 else 'rgba(231,76,60,0.8)'
                     for v in wk_vals]
    else:
        wk_labels, wk_vals, wk_colors = [], [], []

    # ── Capital growth projection ─────────────────────────────────────────────
    milestones = [
        ('1M',  1/12), ('3M', 3/12), ('6M', 6/12),
        ('1Y',  1.0),  ('18M', 1.5), ('2Y', 2.0), ('3Y', 3.0),
    ]
    proj_labels = [m[0] for m in milestones]
    proj_vals   = [round(initial_capital * ((1 + ann) ** y), 2) for _, y in milestones]

    # ── Per-instrument rows ───────────────────────────────────────────────────
    EPIC_NAMES = {
        'IX.D.DAX.DAILY.IP':   'DAX 40',
        'IX.D.DOW.DAILY.IP':   'Dow Jones US30',
        'CS.D.USCGC.TODAY.IP': 'Gold (XAU/USD)',
    }
    instrument_rows_html = ''
    for epic, results_list in result.instrument_results.items():
        market_name = EPIC_NAMES.get(epic, epic)
        # Aggregate across windows for this epic
        all_trades = []
        for r in results_list:
            all_trades.extend(r.trades)
        if not all_trades:
            continue
        wins      = [t['pnl'] for t in all_trades if t['pnl'] > 0]
        losses    = [t['pnl'] for t in all_trades if t['pnl'] < 0]
        n         = len(all_trades)
        wr        = len(wins) / n * 100 if n else 0
        pf        = sum(wins) / abs(sum(losses)) if losses else float('inf')
        total_pnl = sum(t['pnl'] for t in all_trades)
        strat     = results_list[0].strategy if results_list else ''
        ret_color = '#2ecc71' if total_pnl >= 0 else '#e74c3c'
        instrument_rows_html += f'''
            <tr>
                <td>{market_name}</td>
                <td><span class="badge">{strat}</span></td>
                <td>{n}</td>
                <td>{wr:.1f}%</td>
                <td style="color:{ret_color};font-weight:bold">£{total_pnl:+,.0f}</td>
                <td>{pf:.2f}</td>
                <td style="color:{ret_color}">{"✓" if total_pnl > 0 else "✗"}</td>
            </tr>'''

    # ── Avg daily/weekly from data ────────────────────────────────────────────
    avg_daily_val   = round(daily_pnl.mean(), 0) if not daily_pnl.empty else 0
    if not daily_pnl.empty:
        ts_pnl2 = daily_pnl.copy()
        ts_pnl2.index = pd.to_datetime(ts_pnl2.index)
        avg_weekly_val  = round(ts_pnl2.resample('W').sum().mean(), 0)
        avg_monthly_val = round(ts_pnl2.resample('ME').sum().mean(), 0)
    else:
        avg_weekly_val = avg_monthly_val = 0

    generated_ts = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
    dd_color = '#2ecc71' if m.max_drawdown_pct < 15 else '#e74c3c'
    sharpe_color = '#2ecc71' if m.sharpe > 1.5 else ('#f39c12' if m.sharpe > 0.8 else '#e74c3c')

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>IG Futures — Portfolio Report {generated_ts[:10]}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #0d1117; color: #c9d1d9; padding: 20px; }}
  h1   {{ color: #58a6ff; margin-bottom: 8px; }}
  h2   {{ color: #79c0ff; margin: 28px 0 12px; border-bottom: 1px solid #30363d;
          padding-bottom: 8px; }}
  h3   {{ color: #a5d6ff; margin: 18px 0 10px; }}
  .subtitle {{ color: #8b949e; margin-bottom: 32px; font-size: 13px; }}
  .section {{ background: #161b22; border: 1px solid #30363d;
              border-radius: 8px; padding: 24px; margin-bottom: 28px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 18px; }}
  .kpi {{ background: #0d1117; border-radius: 6px; padding: 16px; text-align: center;
          border: 1px solid #21262d; }}
  .kpi-label {{ font-size: 11px; color: #8b949e; margin-bottom: 6px; text-transform: uppercase;
                letter-spacing: 0.5px; }}
  .kpi-value {{ font-size: 22px; font-weight: bold; }}
  .kpi-sub {{ font-size: 11px; color: #484f58; margin-top: 4px; }}
  .pos {{ color: #2ecc71; }}
  .neg {{ color: #e74c3c; }}
  .neu {{ color: #58a6ff; }}
  .warn {{ color: #f39c12; }}
  .chart-lg {{ height: 340px; margin-top: 18px; }}
  .chart-md {{ height: 240px; margin-top: 18px; }}
  .chart-sm {{ height: 180px; margin-top: 18px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 14px; }}
  th {{ background: #21262d; padding: 10px 14px; text-align: left; color: #8b949e;
        font-weight: 600; font-size: 11px; text-transform: uppercase; }}
  td {{ padding: 10px 14px; border-bottom: 1px solid #21262d; }}
  tr:hover td {{ background: #21262d; }}
  .badge {{ background: #21262d; border: 1px solid #30363d; border-radius: 4px;
            padding: 2px 7px; font-size: 11px; color: #a5d6ff; }}
  .risk-bar {{ display: flex; gap: 12px; margin-top: 14px; }}
  .risk-item {{ flex: 1; background: #0d1117; border-radius: 6px; padding: 14px;
                border: 1px solid #21262d; text-align: center; }}
  .risk-label {{ font-size: 11px; color: #8b949e; }}
  .risk-val {{ font-size: 17px; font-weight: bold; margin-top: 4px; }}
  .proj-table td:first-child {{ color: #8b949e; }}
  .proj-table td {{ font-size: 14px; padding: 8px 14px; }}
  footer {{ color: #484f58; text-align: center; margin-top: 48px; font-size: 12px;
            padding-top: 20px; border-top: 1px solid #21262d; }}
  .note {{ background: #1c2028; border-left: 3px solid #58a6ff; padding: 12px 16px;
           border-radius: 0 6px 6px 0; font-size: 12px; color: #8b949e; margin-top: 14px; }}
</style>
</head>
<body>

<h1>IG Futures — Combined Portfolio Report</h1>
<p class="subtitle">
  Generated: {generated_ts} &nbsp;|&nbsp;
  OOS Walk-Forward (12-month train / 3-month test) &nbsp;|&nbsp;
  ATR Trailing Stop + H4 Daily Bias Filter &nbsp;|&nbsp;
  Starting Capital: £{initial_capital:,.0f}
</p>

<!-- ══ PORTFOLIO KPIs ══════════════════════════════════════════════════════ -->
<div class="section">
  <h2>Combined Portfolio Performance — 4 Strategies, 1 Shared Account</h2>
  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Total OOS Return</div>
      <div class="kpi-value pos">{m.total_return_pct:+.1f}%</div>
      <div class="kpi-sub">£{initial_capital:,.0f} → £{final_balance:,.0f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Annualised Return</div>
      <div class="kpi-value pos">{m.annualised_return:+.1f}%</div>
      <div class="kpi-sub">compounded per year</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Sharpe Ratio</div>
      <div class="kpi-value" style="color:{sharpe_color}">{m.sharpe:.2f}</div>
      <div class="kpi-sub">risk-adjusted return</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Max Drawdown</div>
      <div class="kpi-value" style="color:{dd_color}">{m.max_drawdown_pct:.1f}%</div>
      <div class="kpi-sub">£{initial_capital * m.max_drawdown_pct / 100:,.0f} peak-to-trough</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Profit Factor</div>
      <div class="kpi-value neu">{m.profit_factor:.2f}</div>
      <div class="kpi-sub">gross win / gross loss</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Win Rate</div>
      <div class="kpi-value neu">{m.win_rate_pct:.1f}%</div>
      <div class="kpi-sub">of {m.n_trades} total trades</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Avg Expectancy</div>
      <div class="kpi-value pos">£{m.expectancy:+,.0f}</div>
      <div class="kpi-sub">per trade</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Total OOS P&L</div>
      <div class="kpi-value pos">£{m.total_pnl:+,.0f}</div>
      <div class="kpi-sub">over OOS test period</div>
    </div>
  </div>

  <!-- Portfolio Equity Curve -->
  <div class="chart-lg">
    <canvas id="portfolioEquity"></canvas>
  </div>
  <script>
  (function() {{
    var ctx = document.getElementById('portfolioEquity').getContext('2d');
    new Chart(ctx, {{
      type: 'line',
      data: {{
        labels: {json.dumps(eq_labels)},
        datasets: [
          {{
            label: 'Portfolio Equity (£)',
            data: {json.dumps([round(v, 2) for v in eq_sampled])},
            borderColor: '#2ecc71',
            backgroundColor: 'rgba(46,204,113,0.06)',
            borderWidth: 2.5,
            fill: true,
            pointRadius: 0,
            tension: 0.15
          }},
          {{
            label: 'Starting Capital',
            data: Array({len(eq_labels)}).fill({initial_capital}),
            borderColor: '#484f58',
            borderDash: [6, 4],
            borderWidth: 1.2,
            fill: false,
            pointRadius: 0,
          }}
        ]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{ legend: {{ position: 'top', labels: {{ color: '#8b949e' }} }} }},
        scales: {{
          y: {{
            ticks: {{ callback: v => '£' + v.toLocaleString(), color: '#8b949e' }},
            grid: {{ color: '#21262d' }}
          }},
          x: {{ display: false }}
        }}
      }}
    }});
  }})();
  </script>
</div>

<!-- ══ DAILY & WEEKLY P&L ══════════════════════════════════════════════════ -->
<div class="section">
  <h2>Daily &amp; Weekly P&L</h2>
  <div class="risk-bar" style="margin-bottom:16px">
    <div class="risk-item">
      <div class="risk-label">Avg Daily P&L</div>
      <div class="risk-val pos">£{avg_daily_val:+,.0f}</div>
    </div>
    <div class="risk-item">
      <div class="risk-label">Avg Weekly P&L</div>
      <div class="risk-val pos">£{avg_weekly_val:+,.0f}</div>
    </div>
    <div class="risk-item">
      <div class="risk-label">Avg Monthly P&L</div>
      <div class="risk-val pos">£{avg_monthly_val:+,.0f}</div>
    </div>
    <div class="risk-item">
      <div class="risk-label">Avg Win / Avg Loss</div>
      <div class="risk-val">£{m.avg_win:+,.0f} / £{abs(m.avg_loss):,.0f}</div>
    </div>
  </div>
  <div class="two-col">
    <div>
      <h3>Daily P&L</h3>
      <div class="chart-md">
        <canvas id="dailyPnl"></canvas>
      </div>
    </div>
    <div>
      <h3>Weekly P&L</h3>
      <div class="chart-md">
        <canvas id="weeklyPnl"></canvas>
      </div>
    </div>
  </div>
  <script>
  (function() {{
    var ctx1 = document.getElementById('dailyPnl').getContext('2d');
    new Chart(ctx1, {{
      type: 'bar',
      data: {{
        labels: {json.dumps(daily_labels)},
        datasets: [{{
          label: 'Daily P&L (£)',
          data: {json.dumps(daily_vals)},
          backgroundColor: {json.dumps(daily_colors)},
          borderWidth: 0,
        }}]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{ legend: {{ display: false }} }},
        scales: {{
          y: {{ ticks: {{ callback: v => '£' + v.toLocaleString(), color: '#8b949e' }},
               grid: {{ color: '#21262d' }} }},
          x: {{ display: false }}
        }}
      }}
    }});
    var ctx2 = document.getElementById('weeklyPnl').getContext('2d');
    new Chart(ctx2, {{
      type: 'bar',
      data: {{
        labels: {json.dumps(wk_labels)},
        datasets: [{{
          label: 'Weekly P&L (£)',
          data: {json.dumps(wk_vals)},
          backgroundColor: {json.dumps(wk_colors)},
          borderWidth: 0,
        }}]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{ legend: {{ display: false }} }},
        scales: {{
          y: {{ ticks: {{ callback: v => '£' + v.toLocaleString(), color: '#8b949e' }},
               grid: {{ color: '#21262d' }} }},
          x: {{ ticks: {{ color: '#484f58', maxRotation: 45 }},
               grid: {{ display: false }} }}
        }}
      }}
    }});
  }})();
  </script>
</div>

<!-- ══ DRAWDOWN ══════════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>Drawdown Analysis</h2>
  <div class="two-col">
    <div>
      <div class="risk-bar" style="flex-direction:column; gap:8px;">
        <div class="risk-item">
          <div class="risk-label">Max Drawdown (OOS)</div>
          <div class="risk-val" style="color:{dd_color}">{m.max_drawdown_pct:.1f}%  =  £{initial_capital * m.max_drawdown_pct / 100:,.0f}</div>
        </div>
        <div class="risk-item">
          <div class="risk-label">Global Halt Gate (−15%)</div>
          <div class="risk-val neg">£{initial_capital * 0.85:,.0f}</div>
        </div>
        <div class="risk-item">
          <div class="risk-label">Daily Loss Limit (−3%)</div>
          <div class="risk-val warn">£{initial_capital * 0.03:,.0f}</div>
        </div>
        <div class="risk-item">
          <div class="risk-label">Weekly Loss Limit (−8%)</div>
          <div class="risk-val warn">£{initial_capital * 0.08:,.0f}</div>
        </div>
      </div>
    </div>
    <div>
      <div class="chart-md">
        <canvas id="drawdownChart"></canvas>
      </div>
    </div>
  </div>
  <script>
  (function() {{
    var ctx = document.getElementById('drawdownChart').getContext('2d');
    new Chart(ctx, {{
      type: 'line',
      data: {{
        labels: {json.dumps(eq_labels)},
        datasets: [{{
          label: 'Drawdown %',
          data: {json.dumps([round(v, 3) for v in dd_pct])},
          borderColor: '#e74c3c',
          backgroundColor: 'rgba(231,76,60,0.12)',
          borderWidth: 1.5,
          fill: true,
          pointRadius: 0,
          tension: 0.1
        }},
        {{
          label: '−15% halt gate',
          data: Array({len(eq_labels)}).fill(15),
          borderColor: '#f39c12',
          borderDash: [6, 3],
          borderWidth: 1.2,
          fill: false,
          pointRadius: 0,
        }}]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{ legend: {{ position: 'top', labels: {{ color: '#8b949e' }} }} }},
        scales: {{
          y: {{
            reverse: false,
            ticks: {{ callback: v => v.toFixed(1) + '%', color: '#8b949e' }},
            grid: {{ color: '#21262d' }}
          }},
          x: {{ display: false }}
        }}
      }}
    }});
  }})();
  </script>
  <div class="note">
    The drawdown chart shows how far the portfolio dropped from its peak at each point.
    Trading halts automatically when any gate is breached — protecting the £{initial_capital:,.0f} base.
  </div>
</div>

<!-- ══ CAPITAL GROWTH PROJECTION ════════════════════════════════════════════ -->
<div class="section">
  <h2>Capital Growth Projection (Compounded)</h2>
  <div class="two-col">
    <div>
      <div class="chart-md">
        <canvas id="growthChart"></canvas>
      </div>
    </div>
    <div>
      <h3>Projected Balances at {m.annualised_return:.1f}% p.a.</h3>
      <table class="proj-table">
        <thead><tr><th>Period</th><th>Capital</th><th>Gain</th><th>Return</th></tr></thead>
        <tbody>'''

    for label, yrs in milestones:
        proj = initial_capital * ((1 + ann) ** yrs)
        gain = proj - initial_capital
        ret  = (proj / initial_capital - 1) * 100
        html += f'''
          <tr>
            <td>{label}</td>
            <td style="color:#c9d1d9">£{proj:,.0f}</td>
            <td style="color:#2ecc71">+£{gain:,.0f}</td>
            <td style="color:#2ecc71">+{ret:.1f}%</td>
          </tr>'''

    html += f'''
        </tbody>
      </table>
    </div>
  </div>
  <script>
  (function() {{
    var ctx = document.getElementById('growthChart').getContext('2d');
    new Chart(ctx, {{
      type: 'bar',
      data: {{
        labels: {json.dumps(proj_labels)},
        datasets: [
          {{
            label: 'Projected Balance (£)',
            data: {json.dumps(proj_vals)},
            backgroundColor: 'rgba(46,204,113,0.5)',
            borderColor: '#2ecc71',
            borderWidth: 1.5,
            borderRadius: 4,
          }},
          {{
            label: 'Starting Capital',
            data: Array({len(proj_labels)}).fill({initial_capital}),
            backgroundColor: 'rgba(72,79,88,0.4)',
            borderColor: '#484f58',
            borderWidth: 1,
            borderRadius: 4,
          }}
        ]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{ legend: {{ position: 'top', labels: {{ color: '#8b949e' }} }} }},
        scales: {{
          y: {{ ticks: {{ callback: v => '£' + v.toLocaleString(), color: '#8b949e' }},
               grid: {{ color: '#21262d' }} }},
          x: {{ ticks: {{ color: '#8b949e' }}, grid: {{ display: false }} }}
        }}
      }}
    }});
  }})();
  </script>
</div>

<!-- ══ PER-INSTRUMENT BREAKDOWN ══════════════════════════════════════════════ -->
<div class="section">
  <h2>Per-Instrument OOS Performance</h2>
  <table>
    <thead>
      <tr>
        <th>Market</th><th>Strategy</th><th>Trades</th>
        <th>Win Rate</th><th>Total P&L</th><th>Profit Factor</th><th></th>
      </tr>
    </thead>
    <tbody>{instrument_rows_html}</tbody>
  </table>
  <div class="note">
    All strategies share one £{initial_capital:,.0f} account. Risk per trade = 1.5% of current equity (£{initial_capital * 0.015:,.0f} at start).
    Trailing ATR stop + H4 daily bias filter applied. OOS walk-forward: 12-month train / 3-month test windows.
  </div>
</div>

<!-- ══ RISK METRICS ══════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>Risk Metrics Summary</h2>
  <div class="risk-bar">
    <div class="risk-item">
      <div class="risk-label">Sharpe Ratio</div>
      <div class="risk-val" style="color:{sharpe_color}">{m.sharpe:.2f}</div>
    </div>
    <div class="risk-item">
      <div class="risk-label">Sortino Ratio</div>
      <div class="risk-val pos">{m.sortino:.2f}</div>
    </div>
    <div class="risk-item">
      <div class="risk-label">Calmar Ratio</div>
      <div class="risk-val pos">{m.calmar:.2f}</div>
    </div>
    <div class="risk-item">
      <div class="risk-label">Profit Factor</div>
      <div class="risk-val neu">{m.profit_factor:.2f}</div>
    </div>
    <div class="risk-item">
      <div class="risk-label">Avg Win</div>
      <div class="risk-val pos">£{m.avg_win:+,.0f}</div>
    </div>
    <div class="risk-item">
      <div class="risk-label">Avg Loss</div>
      <div class="risk-val neg">£{abs(m.avg_loss):,.0f}</div>
    </div>
  </div>
</div>

<footer>
  IG Futures Multi-Strategy Bot &nbsp;|&nbsp; OOS Walk-Forward Results Only &nbsp;|&nbsp;
  Past performance does not guarantee future results &nbsp;|&nbsp;
  Report: {generated_ts}
</footer>
</body>
</html>'''

    output_path.write_text(html, encoding='utf-8')
    print(f'\n  HTML report saved → {output_path}')


def main():
    setup_logging(level=logging.WARNING)   # suppress verbose logs
    parser = argparse.ArgumentParser(description='Portfolio combined backtest')
    parser.add_argument('--capital', type=float, default=40_000.0,
                        help='Starting capital in GBP (default: 40000)')
    args = parser.parse_args()

    config     = load_config()
    risk_cfg   = config.get('risk', {})
    stop_mult  = float(risk_cfg.get('atr_stop_multiplier', 1.5))
    tp_mult    = float(risk_cfg.get('atr_tp_multiplier',   3.5))
    bt_cfg     = config.get('backtest', {})
    markets    = config.get('markets', {})

    print(f'\n{"═"*62}')
    print(f'  COMBINED PORTFOLIO BACKTEST  (OOS Walk-Forward)')
    print(f'  Starting capital: £{args.capital:,.0f}')
    print(f'  Risk per trade:   1.5% = £{args.capital * 0.015:,.0f}')
    print(f'{"═"*62}')

    # Build market_strategies list for the portfolio backtester
    market_strategies = []
    fetch_cache = {}

    for epic, market_cfg in markets.items():
        ticker    = YF_TICKER.get(epic)
        if not ticker:
            continue

        name       = market_cfg.get('name', epic)
        open_hour  = int(market_cfg.get('open_hour_utc', 8))
        spread_pts = float(market_cfg.get('spread_pts', 2.0))
        strat_list = market_cfg.get('strategies', [])

        print(f'  Fetching {name} ({ticker})...', end=' ', flush=True)

        if ticker not in fetch_cache:
            df = fetch_data(ticker)
            fetch_cache[ticker] = df
        else:
            df = fetch_cache[ticker]

        if df.empty or len(df) < 300:
            print(f'SKIP (insufficient data: {len(df)} bars)')
            continue

        print(f'{len(df)} bars  [{df.index[0].date()} → {df.index[-1].date()}]')

        for strat_name in strat_list:
            cls = STRATEGY_CLASSES.get(strat_name)
            if not cls:
                continue

            strat_params = config.get('strategies', {}).get(strat_name, {})
            strategy = cls(
                params=strat_params,
                atr_stop_mult=stop_mult,
                atr_tp_mult=tp_mult,
            )

            market_strategies.append({
                'epic':       epic,
                'name':       f'{name} / {strat_name}',
                'df':         df.copy(),
                'strategy':   strategy,
                'open_hour':  open_hour,
                'spread_pts': spread_pts,
            })

    if not market_strategies:
        print('No strategies loaded — check config.yaml and data.')
        sys.exit(1)

    print(f'\n  Running portfolio backtest on {len(market_strategies)} strategy/market pairs...')

    portfolio = PortfolioBacktester(
        initial_equity    = args.capital,
        risk_per_trade    = float(bt_cfg.get('risk_per_trade', 0.015)),
        max_positions     = int(risk_cfg.get('max_positions', 4)),
        use_trailing_stop = True,
        use_daily_bias    = True,
        train_months      = int(bt_cfg.get('train_months', 12)),
        test_months       = int(bt_cfg.get('test_months', 3)),
    )

    result = portfolio.run(market_strategies)
    m      = result.combined_metrics

    # ── Print combined metrics ───────────────────────────────────────────────
    print(f'\n{"═"*62}')
    print(f'  COMBINED PORTFOLIO RESULTS  (all strategies, one account)')
    print(f'{"─"*62}')
    print(f'  OOS Total return       : {m.total_return_pct:>+8.1f}%')
    print(f'  OOS Annualised return  : {m.annualised_return:>+8.1f}%')
    print(f'  Total P&L              : £{m.total_pnl:>+10,.0f}')
    print(f'  Final balance          : £{args.capital + m.total_pnl:>10,.0f}')
    print(f'{"─"*62}')
    result.print_summary()

    print_risk_summary(m, args.capital)
    print_growth_projection(m, args.capital, result.daily_pnl)

    # ── Print daily breakdown (last 60 days only to keep readable) ───────────
    recent = result.daily_pnl.iloc[-60:] if len(result.daily_pnl) > 60 else result.daily_pnl
    print_daily_breakdown(recent, args.capital)

    print(f'\n  NOTE: Results are OOS walk-forward (no look-ahead bias).')
    print(f'  Live results will vary — use as directional guide only.\n')

    # ── Generate HTML report ─────────────────────────────────────────────────
    report_dir = Path(__file__).parent.parent / 'reports'
    report_dir.mkdir(exist_ok=True)
    report_path = report_dir / 'portfolio_report.html'
    generate_html_report(result, m, args.capital, result.daily_pnl, report_path)


if __name__ == '__main__':
    main()
