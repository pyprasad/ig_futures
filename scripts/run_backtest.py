#!/usr/bin/env python3
"""
run_backtest.py — Walk-forward backtesting script.

Downloads historical data from yfinance and runs walk-forward analysis
for all strategies across all configured markets.

Usage:
  cd ig_futures
  python scripts/run_backtest.py                    # all markets
  python scripts/run_backtest.py --epic IX.D.FTSE.DAILY.IP
  python scripts/run_backtest.py --strategy bb_squeeze
  python scripts/run_backtest.py --years 3         # use 3 years of data
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
import pandas as pd
import yfinance as yf

from src.utils.logger import setup_logging
from src.utils.config_loader import load_config
from src.signals.macd_momentum  import MACDMomentumStrategy
from src.signals.ema_momentum   import EMAMomentumStrategy
from src.signals.bb_squeeze     import BBSqueezeStrategy
from src.signals.orb_strategy   import ORBStrategy
from src.backtest.backtester    import Backtester
from src.backtest.walk_forward  import WalkForwardAnalyser

logger = logging.getLogger(__name__)

STRATEGY_CLASSES = {
    'macd_momentum': MACDMomentumStrategy,
    'ema_momentum':  EMAMomentumStrategy,
    'bb_squeeze':    BBSqueezeStrategy,
    'orb':           ORBStrategy,
}

YF_TICKER = {
    'IX.D.FTSE.DAILY.IP':   '^FTSE',
    'IX.D.DAX.DAILY.IP':    '^GDAXI',
    'IX.D.DOW.DAILY.IP':    '^DJI',
    'CS.D.USCGC.TODAY.IP':  'GC=F',
    'CC.D.CL.USS.IP':       'CL=F',
    'IX.D.NIKKEI.DAILY.IP': '^N225',
}


def fetch_yfinance(ticker: str, years: int = 3) -> pd.DataFrame:
    # yfinance caps 1h data at 730 days
    period = '730d'
    df = yf.download(ticker, period=period, interval='1h',
                     auto_adjust=True, progress=False)
    if df.empty:
        return pd.DataFrame()
    df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower()
                  for c in df.columns]
    df = df[['open', 'high', 'low', 'close', 'volume']].dropna()
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = 'timestamp'
    return df


def run_all(config, target_epic=None, target_strategy=None, years=3):
    risk_cfg  = config.get('risk', {})
    stop_mult = float(risk_cfg.get('atr_stop_multiplier', 1.5))
    tp_mult   = float(risk_cfg.get('atr_tp_multiplier',   3.5))
    markets   = config.get('markets', {})
    bt_cfg    = config.get('backtest', {})

    results_summary = []

    for epic, market_cfg in markets.items():
        if target_epic and epic != target_epic:
            continue

        ticker     = YF_TICKER.get(epic)
        if not ticker:
            continue

        name       = market_cfg.get('name', epic)
        open_hour  = int(market_cfg.get('open_hour_utc', 8))
        spread_pts = float(market_cfg.get('spread_pts', 2.0))
        strategies = market_cfg.get('strategies', [])

        logger.info(f'\n{"═"*60}')
        logger.info(f'Fetching data: {name} ({ticker}) — {years}y hourly')
        df = fetch_yfinance(ticker, years)

        if df.empty or len(df) < 500:
            logger.warning(f'  Insufficient data for {name}: {len(df)} bars')
            continue

        logger.info(f'  {len(df)} bars from {df.index[0].date()} to {df.index[-1].date()}')

        for strat_name in strategies:
            if target_strategy and strat_name != target_strategy:
                continue

            cls = STRATEGY_CLASSES.get(strat_name)
            if not cls:
                continue

            strat_params = config.get('strategies', {}).get(strat_name, {})
            strategy     = cls(
                params=strat_params,
                atr_stop_mult=stop_mult,
                atr_tp_mult=tp_mult,
            )

            analyser = WalkForwardAnalyser(
                initial_equity = float(bt_cfg.get('initial_equity', 40_000)),
                risk_per_trade = float(bt_cfg.get('risk_per_trade', 0.015)),
                train_months   = int(bt_cfg.get('train_months', 12)),
                test_months    = int(bt_cfg.get('test_months', 3)),
                spread_pts     = spread_pts,
            )

            result = analyser.run(df, strategy, open_hour=open_hour, epic=epic)
            result.print_summary()

            m = result.combined_metrics
            results_summary.append({
                'epic':     epic,
                'name':     name,
                'strategy': strat_name,
                'n_trades': m.n_trades,
                'win_rate': f'{m.win_rate_pct:.1f}%',
                'return':   f'{m.total_return_pct:+.1f}%',
                'ann_ret':  f'{m.annualised_return:+.1f}%',
                'sharpe':   f'{m.sharpe:.2f}',
                'max_dd':   f'{m.max_drawdown_pct:.1f}%',
                'pf':       f'{m.profit_factor:.2f}',
                'pnl':      f'£{m.total_pnl:+,.0f}',
            })

    # Summary table
    if results_summary:
        print(f'\n{"═"*90}')
        print('  BACKTEST SUMMARY (OOS Walk-Forward Results)')
        print(f'{"─"*90}')
        hdr = f'{"Market":22s} {"Strategy":16s} {"Trades":>6} {"WR":>6} {"Return":>8} {"Sharpe":>7} {"MaxDD":>6} {"PF":>5} {"P&L":>10}'
        print(f'  {hdr}')
        print(f'{"─"*90}')
        for r in results_summary:
            row = (f'{r["name"]:22s} {r["strategy"]:16s} '
                   f'{r["n_trades"]:>6} {r["win_rate"]:>6} '
                   f'{r["ann_ret"]:>8} {r["sharpe"]:>7} '
                   f'{r["max_dd"]:>6} {r["pf"]:>5} {r["pnl"]:>10}')
            print(f'  {row}')
        print(f'{"═"*90}')


def main():
    setup_logging(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument('--epic',     default=None, help='Specific epic to test')
    parser.add_argument('--strategy', default=None, help='Specific strategy to test')
    parser.add_argument('--years',    type=int, default=3, help='Years of data')
    args = parser.parse_args()

    config = load_config()
    run_all(config, args.epic, args.strategy, args.years)


if __name__ == '__main__':
    main()
