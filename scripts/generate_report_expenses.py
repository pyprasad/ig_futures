#!/usr/bin/env python3
"""
generate_report_expenses.py — Realistic Net P&L report after ALL charges.

Adds on top of the v2 backtest (which already deducts commission + spread):
  1. IG CFD overnight financing  (the biggest missing cost for swing trades)
  2. Currency-conversion spread  (0.3% on P&L for USD-denominated instruments)

Produces:  reports/backtest_report_expenses.html
Does NOT touch the existing backtest_report.html.

Charge methodology
──────────────────
COMMISSION (£4 round-trip):   Already deducted in backtester_v2 (£2/side).
SPREAD:                        Already embedded in stop_distance / slippage.
OVERNIGHT FINANCING:           Computed here per trade.
  • FTSE / DAX long  : SONIA 4.45% + IG 2.5% = 6.95%/yr ≈ 7.0%/yr
  • FTSE / DAX short : SONIA 4.45% - IG 2.5% = 1.95%/yr ≈ 2.0%/yr  (RECEIVE)
  • US30 long        : SOFR 4.30% + IG 2.5%  = 6.80%/yr
  • US30 short       : SOFR 4.30% - IG 2.5%  = 1.80%/yr  (RECEIVE)
  • Gold  long       : LIBOR ~4.0% + IG 2.5%  = 6.50%/yr  (metals rate)
  • Gold  short      : 4.0% - 2.5%            = 1.50%/yr  (RECEIVE)
  Nights held = floor( duration_hours / 24 )
  Notional GBP = size × entry_price × fx_to_gbp
  Charge = notional_GBP × (rate/365) × nights  (positive = cost, negative = receive)
CURRENCY CONVERSION:
  • USD instruments (US30, Gold): 0.30% × abs(trade P&L) on exit conversion
  • GBP instruments (FTSE): 0.00%
  • EUR instruments (DAX): 0.15%  (tighter EUR/GBP spread)

Usage:
  python scripts/generate_report_expenses.py
"""

import sys
import os
import json
import logging
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import yfinance as yf

from src.utils.logger        import setup_logging
from src.utils.config_loader import load_config
from src.backtest.backtester_v2         import BacktesterV2
from src.backtest.walk_forward          import generate_windows
from src.backtest.metrics               import compute_metrics

from src.signals.bb_squeeze      import BBSqueezeStrategy
from src.signals.macd_momentum   import MACDMomentumStrategy
from src.signals.orb_strategy    import ORBStrategy
from src.signals.ny_momentum     import NYMomentumStrategy

logger = logging.getLogger(__name__)

# ── Instrument charge parameters ─────────────────────────────────────────────

EPIC_CHARGES = {
    'IX.D.FTSE.DAILY.IP': {
        'name':               'FTSE 100',
        'ticker':             '^FTSE',
        'spread_pts':         7.0,
        'open_hour':          8,
        'fx_to_gbp':          1.000,   # already GBP
        'rate_long':          0.0700,  # 7.0% p.a.
        'rate_short':        -0.0200,  # receive 2.0% p.a. (negative = income)
        'fx_conv_pct':        0.0000,  # no conversion
        'commission_per_rt':  4.0,     # £4 round-trip (already in v2 pnl)
    },
    'IX.D.DAX.DAILY.IP': {
        'name':               'DAX 40',
        'ticker':             '^GDAXI',
        'spread_pts':         1.5,
        'open_hour':          8,
        'fx_to_gbp':          0.835,   # EUR → GBP
        'rate_long':          0.0700,
        'rate_short':        -0.0200,
        'fx_conv_pct':        0.0015,  # 0.15% EUR/GBP conversion on P&L
        'commission_per_rt':  4.0,
    },
    'IX.D.DOW.DAILY.IP': {
        'name':               'US30',
        'ticker':             '^DJI',
        'spread_pts':         4.8,
        'open_hour':          13,
        'fx_to_gbp':          0.787,   # USD → GBP (1/1.270)
        'rate_long':          0.0680,  # 6.8% p.a.
        'rate_short':        -0.0180,  # receive 1.8%
        'fx_conv_pct':        0.0030,  # 0.30% USD/GBP conversion
        'commission_per_rt':  4.0,
    },
    'CS.D.USCGC.TODAY.IP': {
        'name':               'Gold',
        'ticker':             'GC=F',
        'spread_pts':         0.5,
        'open_hour':          8,
        'fx_to_gbp':          0.787,
        'rate_long':          0.0650,  # metals LIBOR-based ~6.5%
        'rate_short':        -0.0150,
        'fx_conv_pct':        0.0030,
        'commission_per_rt':  4.0,
    },
}

NY_MOM_CFG = {
    'session_hours': 2, 'eu_momentum_atr': 0.8,
    'rsi_long_min': 40, 'rsi_long_max': 75,
    'rsi_short_min': 25, 'rsi_short_max': 60,
}

# ── Data fetch ────────────────────────────────────────────────────────────────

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

# ── Cost calculation ──────────────────────────────────────────────────────────

def compute_trade_charges(trade: dict, params: dict) -> dict:
    """
    Returns a breakdown of charges for a single trade.
    'pnl' in the trade already has commission + spread deducted.
    We compute the *additional* overnight and FX conversion charges here.
    """
    entry_ts = trade.get('entry_ts')
    exit_ts  = trade.get('exit_ts')
    size     = trade.get('size', 0)
    entry_px = trade.get('entry_price', 0)
    direction= trade.get('direction', 1)   # +1 long, -1 short
    gross_pnl= trade.get('pnl', 0)        # already after commission+spread

    # ── Duration ────────────────────────────────────────────────────────────
    if entry_ts and exit_ts:
        hours_held = (exit_ts - entry_ts).total_seconds() / 3600
    else:
        hours_held = 0
    nights_held = max(0, int(hours_held / 24))

    # ── Notional (GBP equivalent) ─────────────────────────────────────────
    notional_gbp = abs(size) * abs(entry_px) * params['fx_to_gbp']

    # ── Overnight financing ───────────────────────────────────────────────
    if direction == 1:   # long
        annual_rate = params['rate_long']
    else:                # short
        annual_rate = params['rate_short']

    daily_rate   = annual_rate / 365
    overnight_cost = notional_gbp * daily_rate * nights_held
    # Positive = cost (long pays); negative = income (short receives)

    # ── FX conversion cost ────────────────────────────────────────────────
    fx_conv_cost = abs(gross_pnl) * params['fx_conv_pct']

    # ── Commission already in pnl — extract for reporting only ───────────
    commission_already = params['commission_per_rt']

    net_pnl = gross_pnl - overnight_cost - fx_conv_cost

    return {
        'hours_held':        hours_held,
        'nights_held':       nights_held,
        'notional_gbp':      notional_gbp,
        'commission':        commission_already,   # info only (already in pnl)
        'overnight_cost':    overnight_cost,
        'fx_conv_cost':      fx_conv_cost,
        'total_extra_cost':  overnight_cost + fx_conv_cost,
        'gross_pnl':         gross_pnl,
        'net_pnl':           net_pnl,
    }

# ── Run backtests ─────────────────────────────────────────────────────────────

def run_backtests(config) -> dict:
    risk_cfg  = config.get('risk', {})
    stop_mult = float(risk_cfg.get('atr_stop_multiplier', 1.5))
    tp_mult   = float(risk_cfg.get('atr_tp_multiplier',   3.5))
    strat_cfg = config.get('strategies', {})

    # Best-performing v2 strategy per market (from baseline report)
    assignments = [
        ('IX.D.FTSE.DAILY.IP', [
            ('BB Squeeze',     BBSqueezeStrategy(strat_cfg.get('bb_squeeze', {}), stop_mult, tp_mult), 8),
        ]),
        ('IX.D.DAX.DAILY.IP', [
            ('MACD Momentum',  MACDMomentumStrategy(strat_cfg.get('macd_momentum', {}), stop_mult, tp_mult), 8),
        ]),
        ('IX.D.DOW.DAILY.IP', [
            ('MACD Momentum',  MACDMomentumStrategy(strat_cfg.get('macd_momentum', {}), stop_mult, tp_mult), 13),
            ('ORB',            ORBStrategy(strat_cfg.get('orb', {}), stop_mult, tp_mult), 13),
        ]),
        ('CS.D.USCGC.TODAY.IP', [
            ('ORB',            ORBStrategy(strat_cfg.get('orb', {}), stop_mult, tp_mult), 8),
            ('NY Momentum',    NYMomentumStrategy(NY_MOM_CFG, stop_mult, tp_mult), 13),
        ]),
    ]

    results = {}

    for epic, strat_list in assignments:
        params = EPIC_CHARGES[epic]
        logger.info(f'\n{"═"*60}')
        logger.info(f'Fetching {params["name"]} ({params["ticker"]})…')
        df = fetch_data(params['ticker'])

        if df.empty or len(df) < 500:
            logger.warning(f'  Insufficient data — skipping')
            continue

        logger.info(f'  {len(df)} bars  {df.index[0].date()} → {df.index[-1].date()}')
        results[epic] = {'name': params['name'], 'strategies': []}

        for label, strategy, open_hour in strat_list:
            logger.info(f'  Running: {label}')
            try:
                bt = BacktesterV2(
                    initial_equity    = 40_000,
                    risk_per_trade    = 0.015,
                    spread_pts        = params['spread_pts'],
                    use_trailing_stop = True,
                    use_daily_bias    = True,
                )
                windows = generate_windows(df.index, 12, 3)
                all_trades, eq_gross, eq_net = [], [40_000.0], [40_000.0]

                for _, test_idx in windows:
                    r = bt.run(df.loc[test_idx], strategy, open_hour, epic)
                    for t in r.trades:
                        charges = compute_trade_charges(t, params)
                        t.update(charges)
                        all_trades.append(t)
                        eq_gross.append(eq_gross[-1] + t['gross_pnl'])
                        eq_net.append(eq_net[-1] + t['net_pnl'])

                m_gross = compute_metrics(all_trades, eq_gross)
                # Rebuild net metrics using net_pnl
                net_trades = [{**t, 'pnl': t['net_pnl']} for t in all_trades]
                m_net      = compute_metrics(net_trades, eq_net)

                results[epic]['strategies'].append({
                    'label':      label,
                    'trades':     all_trades,
                    'eq_gross':   eq_gross,
                    'eq_net':     eq_net,
                    'm_gross':    m_gross,
                    'm_net':      m_net,
                })
                logger.info(f'    Gross: {m_gross.summary_str()}')
                logger.info(f'    Net:   {m_net.summary_str()}')

            except Exception as ex:
                logger.error(f'    Error: {ex}', exc_info=True)

    return results

# ── Cost summary aggregation ──────────────────────────────────────────────────

def aggregate_costs(trades: list) -> dict:
    if not trades:
        return {}
    tot = {
        'gross_pnl':      sum(t['gross_pnl']     for t in trades),
        'overnight_cost': sum(t['overnight_cost'] for t in trades),
        'fx_conv_cost':   sum(t['fx_conv_cost']   for t in trades),
        'net_pnl':        sum(t['net_pnl']        for t in trades),
        'commission':     sum(t['commission']     for t in trades),
        'n_trades':       len(trades),
        'avg_nights':     sum(t['nights_held']    for t in trades) / len(trades),
    }
    tot['total_costs'] = tot['overnight_cost'] + tot['fx_conv_cost']
    return tot

# ── HTML builder ──────────────────────────────────────────────────────────────

def build_html(results: dict, output_path: str):

    all_trades_gross = []
    all_trades_net   = []
    port_eq_gross    = [40_000.0]
    port_eq_net      = [40_000.0]

    # Flatten all strategies' best-by-net-Sharpe trades for portfolio view
    for epic, data in results.items():
        if not data['strategies']:
            continue
        best = max(data['strategies'], key=lambda s: s['m_net'].sharpe)
        for t in best['trades']:
            all_trades_gross.append(t)

    all_trades_gross.sort(key=lambda t: t.get('entry_ts', pd.Timestamp.min))
    for t in all_trades_gross:
        port_eq_gross.append(port_eq_gross[-1] + t['gross_pnl'])
        port_eq_net.append(port_eq_net[-1]     + t['net_pnl'])
        all_trades_net.append({**t, 'pnl': t['net_pnl']})

    pm_gross = compute_metrics(all_trades_gross, port_eq_gross)
    pm_net   = compute_metrics(all_trades_net,   port_eq_net)
    agg_port = aggregate_costs(all_trades_gross)

    port_eq_gross_js = json.dumps(port_eq_gross)
    port_eq_net_js   = json.dumps(port_eq_net)
    port_labels_js   = json.dumps(list(range(len(port_eq_gross))))

    # ── Build per-market sections ────────────────────────────────────────────
    market_sections = []
    cost_bar_labels, cost_bar_gross, cost_bar_on, cost_bar_fx, cost_bar_net = [], [], [], [], []

    for epic, data in results.items():
        name = data['name']
        strat_rows = ''

        for s in data['strategies']:
            mg  = s['m_gross']
            mn  = s['m_net']
            agg = aggregate_costs(s['trades'])
            if not agg:
                continue

            pct_drag = (agg['total_costs'] / abs(agg['gross_pnl']) * 100) if agg['gross_pnl'] else 0

            strat_rows += f"""
            <tr>
              <td><strong>{s['label']}</strong></td>
              <td class="num">£{agg['commission']:,.0f}</td>
              <td class="num on-cost">£{agg['overnight_cost']:,.0f}</td>
              <td class="num fx-cost">£{agg['fx_conv_cost']:,.0f}</td>
              <td class="num">£{agg['total_costs']:,.0f}</td>
              <td class="num pct-col">{pct_drag:.1f}%</td>
              <td class="num gross-col">£{agg['gross_pnl']:+,.0f}</td>
              <td class="num net-col">£{agg['net_pnl']:+,.0f}</td>
              <td class="num">{mg.annualised_return:+.1f}% → {mn.annualised_return:+.1f}%</td>
              <td class="num">{mg.sharpe:.2f} → {mn.sharpe:.2f}</td>
              <td class="num">{mg.max_drawdown_pct:.1f}% → {mn.max_drawdown_pct:.1f}%</td>
              <td class="num">{agg['avg_nights']:.1f}</td>
            </tr>"""

            cost_bar_labels.append(f'{name}\\n{s["label"]}')
            cost_bar_gross.append(round(agg['gross_pnl'], 0))
            cost_bar_on.append(round(agg['overnight_cost'], 0))
            cost_bar_fx.append(round(agg['fx_conv_cost'], 0))
            cost_bar_net.append(round(agg['net_pnl'], 0))

        # equity chart data — use best by net Sharpe
        best = max(data['strategies'], key=lambda s: s['m_net'].sharpe) if data['strategies'] else None
        eq_gross_js = json.dumps(best['eq_gross']) if best else '[]'
        eq_net_js   = json.dumps(best['eq_net'])   if best else '[]'
        eq_labels_js = json.dumps(list(range(len(best['eq_gross'])))) if best else '[]'
        best_label  = best['label'] if best else ''

        chart_id = epic.replace('.', '_')
        market_sections.append(f"""
        <div class="market-section">
          <h2>{name}</h2>
          <table class="cost-table">
            <thead>
              <tr>
                <th>Strategy</th>
                <th>Commission<br><small>(in v2 pnl)</small></th>
                <th class="on-cost">Overnight<br>Financing</th>
                <th class="fx-cost">FX Conv.</th>
                <th>Total<br>Extra Cost</th>
                <th>Cost<br>Drag</th>
                <th class="gross-col">Gross P&L</th>
                <th class="net-col">Net P&L</th>
                <th>Ann Return<br>Gross→Net</th>
                <th>Sharpe<br>Gross→Net</th>
                <th>MaxDD<br>Gross→Net</th>
                <th>Avg Nights<br>Held</th>
              </tr>
            </thead>
            <tbody>{strat_rows}</tbody>
          </table>
          <div class="chart-container">
            <canvas id="chart_{chart_id}"></canvas>
          </div>
          <script>
          (function() {{
            var ctx = document.getElementById('chart_{chart_id}').getContext('2d');
            new Chart(ctx, {{
              type: 'line',
              data: {{
                labels: {eq_labels_js},
                datasets: [
                  {{
                    label: 'Gross P&L — {best_label}',
                    data: {eq_gross_js},
                    borderColor: '#3498db',
                    borderWidth: 2,
                    fill: false,
                    pointRadius: 0,
                    tension: 0.1,
                    borderDash: [5,3]
                  }},
                  {{
                    label: 'Net P&L (after overnight + FX)',
                    data: {eq_net_js},
                    borderColor: '#2ecc71',
                    borderWidth: 2.5,
                    fill: false,
                    pointRadius: 0,
                    tension: 0.1
                  }}
                ]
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
        </div>""")

    # Cost bar chart data
    cb_labels_js = json.dumps(cost_bar_labels)
    cb_gross_js  = json.dumps(cost_bar_gross)
    cb_on_js     = json.dumps(cost_bar_on)
    cb_fx_js     = json.dumps(cost_bar_fx)
    cb_net_js    = json.dumps(cost_bar_net)

    # Portfolio summary numbers
    total_extra = agg_port.get('total_costs', 0)
    total_gross = agg_port.get('gross_pnl', 0)
    total_comm  = agg_port.get('commission', 0)
    total_on    = agg_port.get('overnight_cost', 0)
    total_fx    = agg_port.get('fx_conv_cost', 0)
    total_net   = agg_port.get('net_pnl', 0)
    overall_drag = (total_extra / abs(total_gross) * 100) if total_gross else 0

    def kpi(label, value, cls='neu'):
        return f"""
    <div class="kpi">
      <div class="kpi-label">{label}</div>
      <div class="kpi-value {cls}">{value}</div>
    </div>"""

    p_cls = lambda v: 'pos' if v > 0 else 'neg'

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>IG Futures — Backtest With Expenses {datetime.now().strftime('%Y-%m-%d')}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #0d1117; color: #c9d1d9; padding: 20px; }}
  h1   {{ color: #58a6ff; margin-bottom: 8px; }}
  h2   {{ color: #79c0ff; margin: 24px 0 12px; border-bottom: 1px solid #30363d; padding-bottom: 8px; }}
  .subtitle {{ color: #8b949e; margin-bottom: 24px; font-size: 13px; line-height: 1.6; }}
  .summary-box {{ background: #161b22; border: 1px solid #30363d;
                  border-radius: 8px; padding: 20px; margin-bottom: 28px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 16px; }}
  .kpi {{ background: #0d1117; border-radius: 6px; padding: 16px; text-align: center; }}
  .kpi-label {{ font-size: 11px; color: #8b949e; margin-bottom: 6px; text-transform: uppercase; letter-spacing: .5px; }}
  .kpi-value {{ font-size: 22px; font-weight: bold; }}
  .kpi-value.pos {{ color: #2ecc71; }}
  .kpi-value.neg {{ color: #e74c3c; }}
  .kpi-value.neu {{ color: #58a6ff; }}
  .kpi-value.warn {{ color: #f39c12; }}
  .market-section {{ background: #161b22; border: 1px solid #30363d;
                     border-radius: 8px; padding: 20px; margin-bottom: 24px; }}
  .cost-table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-bottom: 18px; overflow-x: auto; }}
  .cost-table th {{ background: #21262d; padding: 9px 10px; text-align: center;
                    color: #8b949e; font-weight: 600; font-size: 10px; text-transform: uppercase; }}
  .cost-table td {{ padding: 10px; border-bottom: 1px solid #21262d; text-align: center; }}
  .cost-table tr:hover td {{ background: #21262d; }}
  .on-cost {{ color: #e74c3c !important; }}
  .fx-cost {{ color: #f39c12 !important; }}
  .gross-col {{ color: #3498db !important; }}
  .net-col {{ color: #2ecc71 !important; font-weight: bold; }}
  .pct-col {{ color: #f39c12 !important; }}
  .num {{ font-family: 'SF Mono', Consolas, monospace; }}
  .chart-container {{ height: 260px; margin-top: 16px; }}
  .port-chart {{ height: 340px; margin-top: 16px; }}
  .cost-chart {{ height: 300px; margin-top: 16px; }}
  .legend-box {{ display: flex; gap: 24px; flex-wrap: wrap; margin: 12px 0; font-size: 12px; }}
  .legend-item {{ display: flex; align-items: center; gap: 6px; }}
  .dot {{ width: 12px; height: 12px; border-radius: 2px; display: inline-block; }}
  .info-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }}
  .info-box {{ background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 14px; font-size: 12px; }}
  .info-box h3 {{ color: #79c0ff; margin-bottom: 8px; font-size: 13px; }}
  .info-box table {{ width: 100%; border-collapse: collapse; }}
  .info-box td {{ padding: 4px 8px; border-bottom: 1px solid #21262d; }}
  .info-box td:first-child {{ color: #8b949e; }}
  .info-box td:last-child {{ text-align: right; font-family: monospace; }}
  footer {{ color: #484f58; text-align: center; margin-top: 40px; font-size: 11px; line-height: 1.7; }}
  .badge-warn {{ background: #f39c12; color: #0d1117; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; }}
  .badge-ok   {{ background: #2ecc71; color: #0d1117; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; }}
</style>
</head>
<body>

<h1>IG Futures — Backtest Report: Full Cost Analysis</h1>
<p class="subtitle">
  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp;
  OOS Walk-Forward (12-month train / 3-month test) &nbsp;|&nbsp;
  Costs included: <strong>Commission</strong> (£4/RT, in v2 baseline) +
  <strong>Overnight Financing</strong> (IG CFD rates, computed here) +
  <strong>FX Conversion</strong> (USD/EUR instruments, computed here)<br>
  <br>
  <strong>Gross P&L</strong> = after commission + spread (already in v2 backtester).<br>
  <strong>Net P&L</strong>   = after <em>all</em> charges including overnight financing and FX conversion.
</p>

<!-- ── Charge methodology reference ────────────────────────────────────── -->
<div class="info-grid">
  <div class="info-box">
    <h3>Overnight Financing Rates (IG CFD, March 2026)</h3>
    <table>
      <tr><td>FTSE / DAX — Long</td><td>SONIA 4.45% + 2.5% = <strong>6.95%</strong>/yr</td></tr>
      <tr><td>FTSE / DAX — Short</td><td>SONIA 4.45% − 2.5% = <strong>1.95%</strong>/yr (receive)</td></tr>
      <tr><td>US30 — Long</td><td>SOFR 4.30% + 2.5% = <strong>6.80%</strong>/yr</td></tr>
      <tr><td>US30 — Short</td><td>SOFR 4.30% − 2.5% = <strong>1.80%</strong>/yr (receive)</td></tr>
      <tr><td>Gold — Long</td><td>Metals LIBOR ~4.0% + 2.5% = <strong>6.50%</strong>/yr</td></tr>
      <tr><td>Gold — Short</td><td>~4.0% − 2.5% = <strong>1.50%</strong>/yr (receive)</td></tr>
      <tr><td>Formula</td><td>Notional × Rate/365 × Nights held</td></tr>
    </table>
  </div>
  <div class="info-box">
    <h3>Other Charges</h3>
    <table>
      <tr><td>Commission (already in v2)</td><td>£4.00 round-trip flat</td></tr>
      <tr><td>Spread (already in v2)</td><td>Embedded in stop/slippage model</td></tr>
      <tr><td>FX — USD instruments</td><td>0.30% of trade P&L</td></tr>
      <tr><td>FX — EUR instruments</td><td>0.15% of trade P&L</td></tr>
      <tr><td>FX — GBP instruments</td><td>0.00% (no conversion)</td></tr>
      <tr><td>Margin interest</td><td>Not applicable (CFD, no leverage cost)</td></tr>
      <tr><td>Platform fee</td><td>£0 (IG demo — live: included in spread)</td></tr>
    </table>
  </div>
</div>

<!-- ── Portfolio summary ─────────────────────────────────────────────────── -->
<div class="summary-box">
  <h2>Combined Portfolio — Gross vs Net</h2>
  <div class="kpi-grid">
    {kpi('Gross P&L (£40k start)', f'£{total_gross:+,.0f}', p_cls(total_gross))}
    {kpi('Overnight Financing Cost', f'£{total_on:,.0f}', 'neg')}
    {kpi('FX Conversion Cost', f'£{total_fx:,.0f}', 'warn')}
    {kpi('Commission (in baseline)', f'£{total_comm:,.0f}', 'warn')}
    {kpi('Net P&L (all charges)', f'£{total_net:+,.0f}', p_cls(total_net))}
    {kpi('Cost Drag on Gross', f'{overall_drag:.1f}%', 'warn')}
    {kpi('Gross Ann. Return', f'{pm_gross.annualised_return:+.1f}%', p_cls(pm_gross.annualised_return))}
    {kpi('Net Ann. Return', f'{pm_net.annualised_return:+.1f}%', p_cls(pm_net.annualised_return))}
    {kpi('Gross Sharpe', f'{pm_gross.sharpe:.2f}', 'neu')}
    {kpi('Net Sharpe', f'{pm_net.sharpe:.2f}', 'neu')}
    {kpi('Gross Max DD', f'{pm_gross.max_drawdown_pct:.1f}%', 'pos')}
    {kpi('Net Max DD', f'{pm_net.max_drawdown_pct:.1f}%', 'pos')}
  </div>

  <!-- Portfolio equity curve: Gross vs Net -->
  <div class="port-chart">
    <canvas id="portfolio_chart"></canvas>
  </div>
  <script>
  (function() {{
    var ctx = document.getElementById('portfolio_chart').getContext('2d');
    new Chart(ctx, {{
      type: 'line',
      data: {{
        labels: {port_labels_js},
        datasets: [
          {{
            label: 'Gross P&L (commission+spread already deducted)',
            data: {port_eq_gross_js},
            borderColor: '#3498db',
            borderDash: [6,3],
            borderWidth: 2,
            fill: false,
            pointRadius: 0,
            tension: 0.1
          }},
          {{
            label: 'Net P&L (all charges incl. overnight + FX)',
            data: {port_eq_net_js},
            borderColor: '#2ecc71',
            backgroundColor: 'rgba(46,204,113,0.05)',
            borderWidth: 2.5,
            fill: true,
            pointRadius: 0,
            tension: 0.1
          }},
          {{
            label: 'Starting Capital £40,000',
            data: Array({len(port_eq_gross)}).fill(40000),
            borderColor: '#484f58',
            borderDash: [4,4],
            borderWidth: 1,
            fill: false,
            pointRadius: 0
          }}
        ]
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

  <!-- Cost breakdown bar chart -->
  <h2 style="margin-top:28px">Cost Breakdown by Strategy</h2>
  <div class="cost-chart">
    <canvas id="cost_breakdown_chart"></canvas>
  </div>
  <script>
  (function() {{
    var ctx = document.getElementById('cost_breakdown_chart').getContext('2d');
    new Chart(ctx, {{
      type: 'bar',
      data: {{
        labels: {cb_labels_js},
        datasets: [
          {{
            label: 'Net P&L',
            data: {cb_net_js},
            backgroundColor: 'rgba(46,204,113,0.7)',
            stack: 'stack'
          }},
          {{
            label: 'Overnight Cost',
            data: {cb_on_js},
            backgroundColor: 'rgba(231,76,60,0.7)',
            stack: 'stack'
          }},
          {{
            label: 'FX Conversion Cost',
            data: {cb_fx_js},
            backgroundColor: 'rgba(243,156,18,0.7)',
            stack: 'stack'
          }}
        ]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{
          legend: {{ position: 'top' }},
          tooltip: {{
            callbacks: {{
              label: function(ctx) {{
                return ctx.dataset.label + ': £' + ctx.parsed.y.toLocaleString();
              }}
            }}
          }}
        }},
        scales: {{
          y: {{ stacked: true, ticks: {{ callback: v => '£' + v.toLocaleString() }}, grid: {{ color: '#21262d' }} }},
          x: {{ stacked: true }}
        }}
      }}
    }});
  }})();
  </script>
</div>

<!-- ── Per-market sections ───────────────────────────────────────────────── -->
{''.join(market_sections)}

<footer>
  IG Futures Multi-Strategy Bot &nbsp;|&nbsp;
  Overnight rates sourced from IG Group published CFD charges (March 2026) &nbsp;|&nbsp;
  Past performance does not guarantee future results &nbsp;|&nbsp;
  Commission = £4 round-trip already embedded in Gross P&L figures above
</footer>

</body>
</html>"""

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(html)
    logger.info(f'\n✓ Report saved: {output_path}')
    print(f'\n  Open in browser: file://{os.path.abspath(output_path)}')


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    setup_logging(level=logging.INFO)
    config  = load_config()
    results = run_backtests(config)

    output = 'reports/backtest_report_expenses.html'
    build_html(results, output)

    # Terminal summary
    print(f'\n{"═"*72}')
    print('  EXPENSES REPORT — Gross vs Net P&L after all charges')
    print(f'{"─"*72}')
    print(f'  {"Market":<10} {"Strategy":<18} {"GrossP&L":>10} {"Overnight":>10}'
          f' {"FX Conv":>8} {"NetP&L":>10} {"Drag":>6}')
    print(f'  {"─"*70}')
    for epic, data in results.items():
        for s in data['strategies']:
            agg = aggregate_costs(s['trades'])
            if not agg:
                continue
            drag = agg['total_costs'] / abs(agg['gross_pnl']) * 100 if agg['gross_pnl'] else 0
            print(f'  {data["name"]:<10} {s["label"]:<18} '
                  f'£{agg["gross_pnl"]:>+8,.0f}  '
                  f'£{agg["overnight_cost"]:>7,.0f}  '
                  f'£{agg["fx_conv_cost"]:>5,.0f}  '
                  f'£{agg["net_pnl"]:>+8,.0f}  '
                  f'{drag:>5.1f}%')
    print(f'{"═"*72}')


if __name__ == '__main__':
    main()
