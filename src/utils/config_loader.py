"""config_loader.py — YAML config loader with dot-access."""

import yaml
from pathlib import Path


class Config(dict):
    """Dict with attribute-style access and nested Config objects."""

    def __getattr__(self, key):
        try:
            v = self[key]
            return Config(v) if isinstance(v, dict) else v
        except KeyError:
            raise AttributeError(f"Config has no key '{key}'")

    def get(self, key, default=None):
        v = super().get(key, default)
        return Config(v) if isinstance(v, dict) else v


def load_config(path: str | Path = None) -> Config:
    if path is None:
        path = Path(__file__).parent.parent.parent / 'config' / 'config.yaml'
    with open(path, 'r') as f:
        raw = yaml.safe_load(f)
    return Config(raw)
