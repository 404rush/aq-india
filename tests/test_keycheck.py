"""The API key check: each outcome, and that a key is never printed. ﹏𓊝﹏"""

from __future__ import annotations

import json
from types import SimpleNamespace

import requests

from aqindia import cli, keycheck


class Resp:
    def __init__(self, status=200, body=None, text=None):
        self.status_code = status
        self._body = body
        self.text = text if text is not None else json.dumps(body or {})
        self.headers = {"content-type": "application/json"} if body is not None else {"content-type": "text/csv"}

    def json(self):
        return self._body


class FakeHttp:
    def __init__(self, resp):
        self.resp, self.calls = resp, []

    def get(self, url, params=None):
        self.calls.append((url, params))
        if isinstance(self.resp, Exception):
            raise self.resp
        return self.resp


def test_each_service_ok_refused_and_down():
    assert keycheck.check_openaq("k", FakeHttp(Resp(200, {"results": [{}]})))[0] == "ok"
    assert keycheck.check_openaq("k", FakeHttp(Resp(401, {"detail": "bad"})))[0] == "refused"
    assert keycheck.check_openaq("k", FakeHttp(Resp(503, {})))[0] == "no answer"
    assert keycheck.check_firms("k", FakeHttp(Resp(200, text="data_id,min_date,max_date\nX,2020-01-01,2026-12-31")))[0] == "ok"
    assert keycheck.check_firms("k", FakeHttp(Resp(200, text="Invalid MAP_KEY.")))[0] == "refused"
    assert keycheck.check_data_gov_in("k", FakeHttp(Resp(200, {"records": [{}], "total": 560})))[0] == "ok"
    assert keycheck.check_data_gov_in("k", FakeHttp(Resp(403, {"message": "Invalid key"})))[0] == "refused"
    assert keycheck.check_data_gov_in("k", FakeHttp(Resp(502, {})))[0] == "no answer"
    assert keycheck.check_earthdata("u", "p", login=lambda strategy: SimpleNamespace(authenticated=True))[0] == "ok"
    assert keycheck.check_earthdata("u", "p", login=lambda strategy: SimpleNamespace(authenticated=False))[0] == "refused"


def test_a_key_never_appears_in_the_results(monkeypatch):
    secret = "SECRET123456"

    def leaky(key, http=None):
        raise RuntimeError(f"bad url https://x/{key}/ALL")

    monkeypatch.setattr(keycheck, "CHECKS", [(("FIRMS_MAP_KEY",), "fires", leaky, True)])
    results = keycheck.run({"FIRMS_MAP_KEY": secret})
    assert results[0].status == "refused" and secret not in keycheck.table(results)


def test_missing_required_fails_missing_optional_and_no_answer_only_warn(monkeypatch):
    def down(key, http=None):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(keycheck, "CHECKS", [
        (("A",), "a", lambda k: ("ok", "fine"), True),
        (("B",), "b", down, True),
        (("C",), "c", lambda k: ("ok", "fine"), False),
    ])
    results = keycheck.run({"A": "x", "B": "y"})
    assert [r.status for r in results] == ["ok", "no answer", "missing"]
    assert not any(r.failed for r in results)
    assert keycheck.run({"B": "y"})[0].failed  # A is required and missing


def test_check_keys_command_writes_a_summary_and_sets_the_exit_code(monkeypatch, tmp_path, capsys):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(keycheck, "CHECKS", [(("A",), "a", lambda k: ("refused", "HTTP 401"), True)])
    monkeypatch.setenv("A", "x")
    assert cli.main(["check-keys"]) == 1
    assert "| `A` | a | ❌ refused | HTTP 401 |" in summary.read_text()
    assert "::error title=A refused::HTTP 401" in capsys.readouterr().out
    monkeypatch.setattr(keycheck, "CHECKS", [(("A",), "a", lambda k: ("ok", "fine"), True)])
    assert cli.main(["check-keys"]) == 0


def test_the_workflow_only_runs_by_hand_and_passes_every_secret():
    text = open(".github/workflows/check-keys.yml").read()
    assert "workflow_dispatch" in text and "schedule" not in text
    for name in ("OPENAQ_API_KEY", "FIRMS_MAP_KEY", "EARTHDATA_USERNAME", "EARTHDATA_PASSWORD", "DATA_GOV_IN_API_KEY"):
        assert f"secrets.{name}" in text
