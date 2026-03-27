#!/usr/bin/env python3
"""
main.py — IG Futures Multi-Strategy Trading Bot

DEMO account trading using backtest-validated strategies.
Target: 20-30% annual return on £40,000 capital.

Usage:
  python main.py                    # start live trading on demo
  python main.py --scan-once        # run one scan and exit (useful for testing)
  python main.py --report           # print account report and exit
"""

import argparse
import os
import sys
import time
import logging
from pathlib import Path

import schedule
from dotenv import load_dotenv

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import setup_logging
from src.utils.config_loader import load_config
from src.data.ig_client import IGClient
from src.data.dukascopy_fetcher import DukascopyFetcher
from src.data.data_manager import DataManager
from src.signals.signal_engine import SignalEngine
from src.risk.risk_manager import RiskManager
from src.backtest.backtester import Backtester
from src.execution.execution_engine import ExecutionEngine
from src.portfolio.tracker import PortfolioTracker
from src.scheduler.session_scheduler import SessionScheduler
from src.engine import TradingEngine

logger = logging.getLogger(__name__)


def build_system():
    """Initialise all system components and return the trading engine."""
    # Load credentials
    env_path = PROJECT_ROOT / '.env.demo'
    if env_path.exists():
        load_dotenv(env_path)
    else:
        load_dotenv()  # look for .env in cwd

    api_key      = os.getenv('IG_API_KEY')
    username     = os.getenv('IG_USERNAME')
    password     = os.getenv('IG_PASSWORD')
    account_type = os.getenv('IG_ACCOUNT_TYPE', 'DEMO')
    account_id   = os.getenv('IG_ACCOUNT_ID')   # e.g. Z5VPHJ (CFD)

    if not all([api_key, username, password]):
        logger.critical('Missing IG credentials in .env.demo — cannot start')
        sys.exit(1)

    # Load config
    config = load_config()

    # IG client — pass account_id so it switches after login if needed
    ig = IGClient(api_key, username, password, account_type, account_id)
    ig.login()

    # Data layer
    duka     = DukascopyFetcher(sleep_s=0.15)
    data_mgr = DataManager(ig, duka, cache_dir='data/cache',
                           cache_max_age_hours=float(
                               config.get('data', {}).get('cache_max_age_hours', 2)
                           ))

    # Signal engine
    signals = SignalEngine(config)

    # Risk manager
    risk_cfg = config.get('risk', {})
    risk = RiskManager(
        risk_per_trade      = float(risk_cfg.get('risk_per_trade',      0.015)),
        kelly_fraction      = float(risk_cfg.get('kelly_fraction',      0.25)),
        max_positions       = int(  risk_cfg.get('max_positions',       6)),
        max_daily_loss_pct  = float(risk_cfg.get('max_daily_loss_pct',  0.03)),
        max_weekly_loss_pct = float(risk_cfg.get('max_weekly_loss_pct', 0.08)),
        max_drawdown_pct    = float(risk_cfg.get('max_drawdown_pct',    0.15)),
        atr_stop_multiplier = float(risk_cfg.get('atr_stop_multiplier', 1.5)),
        atr_tp_multiplier   = float(risk_cfg.get('atr_tp_multiplier',   3.5)),
        min_rrr             = float(risk_cfg.get('min_rrr',             2.0)),
    )

    # Set starting balance
    bal_data = ig.get_account_balance()
    if bal_data:
        starting_balance = bal_data.get('balance', float(
            config.get('account', {}).get('initial_capital', 40000)
        ))
        risk.set_starting_balance(starting_balance)

    # Execution engine
    executor = ExecutionEngine(ig, risk, config)

    # Portfolio tracker
    weekly_target = float(config.get('account', {}).get('weekly_target', 3000))
    tracker = PortfolioTracker(
        ig_client        = ig,
        risk_manager     = risk,
        starting_balance = risk.state.starting_balance,
        weekly_target    = weekly_target,
        reports_dir      = 'reports',
    )

    # Core engine
    engine = TradingEngine(
        ig_client        = ig,
        data_manager     = data_mgr,
        signal_engine    = signals,
        risk_manager     = risk,
        execution_engine = executor,
        tracker          = tracker,
        config           = config,
    )

    return engine, tracker, risk, config


def print_banner(config):
    markets_cfg = config.get('markets', {})
    risk_cfg    = config.get('risk', {})
    logger.info('═' * 66)
    logger.info('  IG FUTURES MULTI-STRATEGY TRADING ENGINE')
    logger.info('  DEMO Account | Walk-forward validated strategies')
    logger.info('═' * 66)
    logger.info(f'  Capital     : £{config.get("account", {}).get("initial_capital", 40000):,.0f}')
    logger.info(f'  Risk/trade  : {float(risk_cfg.get("risk_per_trade", 0.015))*100:.1f}%')
    logger.info(f'  Max DD      : {float(risk_cfg.get("max_drawdown_pct", 0.15))*100:.0f}%')
    logger.info(f'  Weekly tgt  : £{config.get("account", {}).get("weekly_target", 3000):,.0f}')
    logger.info('─' * 66)
    for epic, mcfg in markets_cfg.items():
        strats = ', '.join(mcfg.get('strategies', []))
        logger.info(f'  {mcfg.get("name",""):22s} → {strats}')
    logger.info('═' * 66)


def main():
    parser = argparse.ArgumentParser(description='IG Futures Multi-Strategy Bot')
    parser.add_argument('--scan-once', action='store_true',
                        help='Run one scan and exit')
    parser.add_argument('--report', action='store_true',
                        help='Print account report and exit')
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug logging')
    args = parser.parse_args()

    log_level = logging.DEBUG if args.debug else logging.INFO
    setup_logging(log_dir='logs', level=log_level)

    engine, tracker, risk, config = build_system()
    print_banner(config)

    if args.report:
        report = tracker.daily_report()
        print(report)
        return

    if args.scan_once:
        engine.scan_all_markets()
        return

    # ── Live trading loop ─────────────────────────────────────────────────────
    scheduler = SessionScheduler(engine, tracker, risk, config)
    scheduler.start()

    # Run first scan immediately
    engine.scan_all_markets()

    logger.info('Bot running. Press Ctrl+C to stop.')
    try:
        while True:
            schedule.run_pending()
            time.sleep(10)
    except KeyboardInterrupt:
        logger.info('Bot stopped by user.')
        try:
            report = tracker.daily_report()
            logger.info('\n' + report)
        except Exception:
            pass
        sys.exit(0)


if __name__ == '__main__':
    main()
