"""logger.py — Rotating file + console logger."""

import logging
import sys
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path


def setup_logging(log_dir: str = 'logs', level: int = logging.INFO):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(
        '%(asctime)s | %(levelname)-5s | %(name)-22s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    root = logging.getLogger()
    root.setLevel(level)

    if not root.handlers:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        root.addHandler(ch)

        fh = TimedRotatingFileHandler(
            f'{log_dir}/trading.log',
            when='midnight', backupCount=30, utc=True,
        )
        fh.setFormatter(fmt)
        root.addHandler(fh)
