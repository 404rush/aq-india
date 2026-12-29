"""Raw-response cache.

A cached file is named after everything that shaped the request (a hash of
the parameters), so two regions or two variable lists never share a file.
Responses for recent dates are not cached, because upstream data for those
dates can still arrive late or be revised.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd


def key(*parts) -> str:
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:16]  # ﹏𓊝﹏


def settled(period_end: str | pd.Timestamp, min_age_days: int, today: date | None = None) -> bool:
    """True when the period ended long enough ago to cache its data for good."""
    today = pd.Timestamp(today or date.today())
    return (today - pd.Timestamp(period_end).normalize()).days >= min_age_days


def read(path: Path):
    if not path.exists():
        return None
    return path.read_text()


def write(path: Path, text: str, period_end, min_age_days: int) -> None:
    if settled(period_end, min_age_days):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
