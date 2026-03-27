"""
ig_client.py — IG REST API wrapper for the futures trading system.
Adapted from ig_trade/ig_client.py with session auto-refresh.
"""

import time
import logging
from datetime import datetime, timezone, timedelta

import requests

logger = logging.getLogger(__name__)


class IGClient:
    def __init__(self, api_key: str, username: str, password: str,
                 account_type: str = 'DEMO', account_id: str = None):
        self.api_key          = api_key
        self.username         = username
        self.password         = password
        self._desired_account = account_id   # e.g. 'Z5VPHJ' (CFD)
        self.base_url         = (
            'https://demo-api.ig.com/gateway/deal'
            if account_type == 'DEMO'
            else 'https://api.ig.com/gateway/deal'
        )
        self.cst            = None
        self.security_token = None
        self.account_id     = None
        self._session_start: datetime | None = None

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _headers(self, version: str = '1') -> dict:
        h = {
            'Content-Type': 'application/json',
            'Accept':       'application/json; charset=UTF-8',
            'X-IG-API-KEY': self.api_key,
            'Version':      version,
        }
        if self.cst:
            h['CST'] = self.cst
        if self.security_token:
            h['X-SECURITY-TOKEN'] = self.security_token
        return h

    def _get(self, path: str, version: str = '1', params: dict = None) -> dict:
        url  = f'{self.base_url}/{path}'
        resp = requests.get(url, headers=self._headers(version),
                            params=params, timeout=15)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, payload: dict, version: str = '1',
              extra_headers: dict = None) -> dict:
        url     = f'{self.base_url}/{path}'
        headers = self._headers(version)
        if extra_headers:
            headers.update(extra_headers)
        resp = requests.post(url, json=payload, headers=headers, timeout=15)
        resp.raise_for_status()
        return resp.json()

    # ── Session ───────────────────────────────────────────────────────────────

    def login(self) -> dict:
        url  = f'{self.base_url}/session'
        resp = requests.post(
            url,
            json={'identifier': self.username, 'password': self.password,
                  'encryptedPassword': False},
            headers=self._headers(version='2'),
            timeout=15,
        )
        resp.raise_for_status()
        self.cst            = resp.headers.get('CST')
        self.security_token = resp.headers.get('X-SECURITY-TOKEN')
        data                = resp.json()
        self.account_id     = data.get('accountId') or data.get('currentAccountId')
        self._session_start = datetime.now(timezone.utc)
        logger.info(f'Logged in | account={self.account_id}')

        # Switch to the desired account if different from the default
        if self._desired_account and self._desired_account != self.account_id:
            self._switch_account(self._desired_account)

        return data

    def _switch_account(self, account_id: str):
        """Switch active account via PUT /session (required for non-default accounts)."""
        url  = f'{self.base_url}/session'
        resp = requests.put(
            url,
            json={'accountId': account_id, 'defaultAccount': False},
            headers=self._headers(version='1'),
            timeout=15,
        )
        resp.raise_for_status()
        # IG returns new tokens after account switch
        if resp.headers.get('CST'):
            self.cst = resp.headers.get('CST')
        if resp.headers.get('X-SECURITY-TOKEN'):
            self.security_token = resp.headers.get('X-SECURITY-TOKEN')
        self.account_id = account_id
        logger.info(f'Switched to account={self.account_id}')

    def ensure_session(self, max_age_hours: float = 5.0):
        """Re-login if session is older than max_age_hours."""
        if not self._session_start:
            self.login()
            return
        age = (datetime.now(timezone.utc) - self._session_start).total_seconds() / 3600
        if age >= max_age_hours:
            logger.info('Session refresh …')
            self.login()

    # ── Account ───────────────────────────────────────────────────────────────

    def get_accounts(self) -> dict:
        return self._get('accounts')

    def get_account_balance(self) -> dict | None:
        try:
            data = self.get_accounts()
            for acc in data.get('accounts', []):
                if acc['accountId'] == self.account_id:
                    return acc['balance']
            accounts = data.get('accounts', [])
            if accounts:
                return accounts[0]['balance']
        except Exception as e:
            logger.error(f'get_account_balance failed: {e}')
        return None

    # ── Markets ───────────────────────────────────────────────────────────────

    def get_market_details(self, epic: str) -> dict:
        return self._get(f'markets/{epic}')

    def get_prices(self, epic: str, resolution: str = 'HOUR',
                   num_points: int = 250) -> dict:
        """Fetch price history. Tries max= first, then date-range fallback."""
        # Attempt 1: simple max= param
        try:
            result = self._get(
                f'prices/{epic}', version='3',
                params={'resolution': resolution, 'max': num_points, 'pageSize': 0},
            )
            if result.get('prices'):
                return result
        except Exception:
            pass

        # Attempt 2: date-range window
        hrs_map = {
            'MINUTE': 1/60, 'MINUTE_5': 5/60, 'MINUTE_15': 15/60,
            'MINUTE_30': 0.5, 'HOUR': 1, 'HOUR_2': 2, 'HOUR_4': 4,
            'DAY': 24, 'WEEK': 168, 'MONTH': 720,
        }
        hrs_per_bar = hrs_map.get(resolution, 1)
        window_hrs  = int(num_points * hrs_per_bar * 1.5) + 72
        to_dt   = datetime.now(timezone.utc)
        from_dt = to_dt - timedelta(hours=window_hrs)
        try:
            result = self._get(
                f'prices/{epic}', version='3',
                params={
                    'resolution': resolution,
                    'from':       from_dt.strftime('%Y-%m-%dT%H:%M:%S'),
                    'to':         to_dt.strftime('%Y-%m-%dT%H:%M:%S'),
                    'max':        0,
                    'pageSize':   max(num_points, 500),
                },
            )
            if result.get('prices'):
                return result
        except Exception:
            pass

        logger.warning(f'All price fetch attempts failed for {epic}')
        return {'prices': [], 'instrumentType': resolution}

    # ── Positions ─────────────────────────────────────────────────────────────

    def get_positions(self) -> dict:
        return self._get('positions', version='2')

    def open_position(self, epic: str, direction: str, size: float,
                      stop_distance: float, limit_distance: float,
                      currency: str = 'GBP') -> dict:
        payload = {
            'epic':           epic,
            'expiry':         '-',
            'direction':      direction,
            'size':           size,
            'orderType':      'MARKET',
            'timeInForce':    'FILL_OR_KILL',
            'guaranteedStop': False,
            'stopDistance':   stop_distance,
            'limitDistance':  limit_distance,
            'forceOpen':      True,
            'currencyCode':   currency,
        }
        return self._post('positions/otc', payload, version='2')

    def close_position(self, deal_id: str, direction: str, size: float) -> dict:
        payload = {
            'dealId':      deal_id,
            'direction':   direction,
            'size':        size,
            'orderType':   'MARKET',
            'timeInForce': 'FILL_OR_KILL',
        }
        return self._post('positions/otc', payload, version='1',
                          extra_headers={'_method': 'DELETE'})

    def get_deal_confirmation(self, deal_reference: str, retries: int = 3) -> dict:
        for attempt in range(retries):
            try:
                return self._get(f'confirms/{deal_reference}')
            except Exception as e:
                if attempt < retries - 1:
                    time.sleep(2)
                else:
                    raise e

    def get_activity(self, from_date: str = None) -> dict:
        params = {}
        if from_date:
            params['from'] = from_date
        return self._get('history/activity', version='3', params=params)
