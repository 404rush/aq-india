"""Check that every API key works, with one small request each.

Run by hand (`python -m aqindia check-keys`) or from the "Check API keys"
workflow. A key's value is never printed: any text a service sends back is
cleaned of it first. ﹏𓊝﹏

Each key ends up as one of:
  ok         the service accepted it
  missing    the key is not set
  refused    the service answered and rejected it
  no answer  the service did not answer (down or slow); the key was not tested
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import requests

from .config import DATA_GOV_IN_RESOURCE
from .http import Http

OPENAQ_URL = "https://api.openaq.org/v3/locations"
FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/data_availability/csv"
DATA_GOV_IN_URL = f"https://api.data.gov.in/resource/{DATA_GOV_IN_RESOURCE}"

OK, MISSING, REFUSED, NO_ANSWER = "ok", "missing", "refused", "no answer"


@dataclass
class Result:
    name: str
    used_for: str
    status: str
    detail: str
    required: bool = True

    @property
    def failed(self) -> bool:
        """A refused key fails the check; so does a missing one the daily job needs."""
        return self.status == REFUSED or (self.status == MISSING and self.required)


def _clean(text: str, *secrets: str) -> str:
    text = " ".join(str(text).split())[:200]
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text


def _http() -> Http:
    return Http(max_retries=1, timeout=(10, 60))


def check_openaq(key: str, http: Http | None = None) -> tuple[str, str]:
    http = http or Http(headers={"X-API-Key": key}, max_retries=1, timeout=(10, 60))
    resp = http.get(OPENAQ_URL, params={"limit": 1})
    if resp.status_code in (401, 403):
        return REFUSED, f"HTTP {resp.status_code}"
    if resp.status_code >= 500:
        return NO_ANSWER, f"HTTP {resp.status_code}"
    if resp.status_code != 200 or "results" not in resp.json():
        return REFUSED, f"HTTP {resp.status_code}: {resp.text}"
    return OK, "returned a location"


def check_firms(key: str, http: Http | None = None) -> tuple[str, str]:
    resp = (http or _http()).get(f"{FIRMS_URL}/{key}/ALL")
    first = resp.text.strip().splitlines()[0] if resp.text.strip() else ""
    if resp.status_code >= 500:
        return NO_ANSWER, f"HTTP {resp.status_code}"
    if resp.status_code != 200 or "," not in first:
        return REFUSED, f"HTTP {resp.status_code}: {resp.text}"
    return OK, "returned the data availability table"


def check_data_gov_in(key: str, http: Http | None = None) -> tuple[str, str]:
    resp = (http or _http()).get(DATA_GOV_IN_URL, params={
        "api-key": key, "format": "json", "limit": 1, "filters[pollutant_id]": "PM2.5"})
    if resp.status_code in (401, 403):
        return REFUSED, f"HTTP {resp.status_code}"
    if resp.status_code >= 500:
        return NO_ANSWER, f"HTTP {resp.status_code}"
    body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
    if resp.status_code != 200 or "records" not in body:
        return REFUSED, f"HTTP {resp.status_code}: {body.get('message') or resp.text}"
    return OK, "returned a record" if body["records"] else "answered, with no PM2.5 records right now"


def check_earthdata(user: str, password: str, login: Callable | None = None) -> tuple[str, str]:
    if login is None:
        import earthaccess

        login = earthaccess.login
    # earthaccess reads EARTHDATA_USERNAME and EARTHDATA_PASSWORD from the
    # environment, which is where run() found them.
    auth = login(strategy="environment")
    if auth is None or not getattr(auth, "authenticated", False):
        return REFUSED, "login failed (check the user name and password)"
    return OK, "logged in"


CHECKS = [  # name(s), what it is used for, check, needed by the daily job
    (("OPENAQ_API_KEY",), "ground PM2.5", check_openaq, True),
    (("FIRMS_MAP_KEY",), "fires", check_firms, True),
    (("EARTHDATA_USERNAME", "EARTHDATA_PASSWORD"), "satellite haze, boundary layer height", check_earthdata, True),
    (("DATA_GOV_IN_API_KEY",), "hourly CPCB feed (optional)", check_data_gov_in, False),
]


def run(env: dict | None = None) -> list[Result]:
    env = os.environ if env is None else env
    out = []
    for names, used_for, check, required in CHECKS:
        values = [env.get(n, "").strip() for n in names]
        label = " + ".join(names)
        missing = [n for n, v in zip(names, values) if not v]
        if missing:
            out.append(Result(label, used_for, MISSING, f"not set: {', '.join(missing)}", required))
            continue
        try:
            status, detail = check(*values)
        except (requests.ConnectionError, requests.Timeout) as exc:
            status, detail = NO_ANSWER, type(exc).__name__
        except Exception as exc:  # report, never crash the other checks
            status, detail = REFUSED, f"{type(exc).__name__}: {exc}"
        out.append(Result(label, used_for, status, _clean(detail, *values), required))
    return out


def table(results: list[Result]) -> str:
    mark = {OK: "✅", MISSING: "⬜", REFUSED: "❌", NO_ANSWER: "⚠️"}
    lines = ["| Key | Used for | Result | Detail |", "|---|---|---|---|"]
    lines += [f"| `{r.name}` | {r.used_for} | {mark[r.status]} {r.status} | {r.detail} |" for r in results]
    return "\n".join(lines)
