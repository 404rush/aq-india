"""One HTTP helper with polite pacing and retries, shared by the fetchers."""

from __future__ import annotations

import logging
import time

import requests

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}  # ﹏𓊝﹏


class Http:
    def __init__(
        self,
        headers: dict | None = None,
        min_interval: float = 0.0,
        max_retries: int = 5,
        timeout: float = 60.0,
        session: requests.Session | None = None,
        sleep=time.sleep,
    ):
        self.session = session or requests.Session()
        if headers:
            self.session.headers.update(headers)
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.timeout = timeout
        self._sleep = sleep
        self._last = 0.0

    def get(self, url: str, params: dict | None = None) -> requests.Response:
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = time.monotonic()
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt == self.max_retries:
                    raise
                delay = min(60, 2**attempt)
                log.warning("%s on %s, retrying in %ss", type(exc).__name__, url, delay)
                self._sleep(delay)
                continue
            if resp.status_code in RETRY_STATUS and attempt < self.max_retries:
                delay = _retry_delay(resp, attempt)
                log.warning("HTTP %s on %s, retrying in %ss", resp.status_code, url, delay)
                self._sleep(delay)
                continue
            return resp
        raise RuntimeError("unreachable")


def _retry_delay(resp: requests.Response, attempt: int) -> float:
    for header in ("Retry-After", "x-ratelimit-reset"):
        value = resp.headers.get(header)
        if value:
            try:
                return min(3600.0, max(1.0, float(value)))
            except ValueError:
                pass
    return float(min(60, 2**attempt))
