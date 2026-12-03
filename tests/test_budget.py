"""Tests for the weekly spend cap (no network)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from reviewer_sim import budget as bq
from reviewer_sim.llm import LLMClient

PRICES = [("deepseek-v4.1-flash-1017", 0.02, 0.20), ("deepseek-v4.1-flash", 0.05, 0.48),
          ("gemini-2.5-flash-lite", 0.10, 0.40), ("gemini-2.5-flash", 0.30, 2.50)]


def _line(ts: str, model: str, prompt: int, completion: int) -> str:
    return json.dumps({"req_hash": ts + model, "ts": ts, "model_version": model,
                       "usage": {"prompt_tokens": prompt, "completion_tokens": completion}})


def test_week_starts_monday_utc():
    assert bq.week_start(datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc)) == datetime(
        2026, 11, 30, 0, 0, tzinfo=timezone.utc)
    assert bq.week_start(datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc)) == datetime(
        2026, 11, 30, 0, 0, tzinfo=timezone.utc)
    assert bq.week_start(datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc)) != bq.week_start(
        datetime(2026, 11, 29, 23, 59, tzinfo=timezone.utc))


def test_most_specific_price_wins():
    assert bq.price_for("google/gemini-2.5-flash-lite", PRICES) == (0.10, 0.40)
    assert bq.price_for("google/gemini-2.5-flash", PRICES) == (0.30, 2.50)
    assert bq.price_for("deepseek/deepseek-v4.1-flash", PRICES) == (0.05, 0.48)
    assert bq.price_for("deepseek/deepseek-v4.1-flash-1017", PRICES) == (0.02, 0.20)
    assert bq.price_for("unknown/model", PRICES) is None


def test_project_prices_file_covers_the_current_model():
    assert bq.price_for("deepseek/deepseek-v4.1-flash") == (0.05, 0.48)


def test_spent_since_counts_only_this_week(tmp_path):
    cache = tmp_path / "cache.jsonl"
    cache.write_text("\n".join([
        _line("2026-11-29T23:59:00.000Z", "deepseek/deepseek-v4.1-flash", 1_000_000, 0),  # last week
        _line("2026-11-30T00:01:00.000Z", "deepseek/deepseek-v4.1-flash", 1_000_000, 0),  # 0.05
        _line("2026-12-01T10:00:00.000Z", "deepseek/deepseek-v4.1-flash", 0, 1_000_000),  # 0.48
        _line("2026-12-02T10:00:00.000Z", "mystery/model", 500, 500),                    # unpriced
        "not json",
    ]) + "\n")
    s = bq.spent_since(datetime(2026, 11, 30, tzinfo=timezone.utc), [cache], PRICES)
    assert s["total"] == pytest.approx(0.53)
    assert s["calls"] == 3 and s["unpriced_calls"] == 1


def test_budget_blocks_only_a_call_that_would_exceed_the_cap(tmp_path):
    cache = tmp_path / "cache.jsonl"
    cache.write_text(_line("2026-12-02T10:00:00.000Z", "deepseek/deepseek-v4.1-flash",
                           10_000_000, 0) + "\n")  # $0.50 this week
    b = bq.WeeklyBudget(cap=0.60, cache_files=[cache])
    assert b.spent() == pytest.approx(0.50)
    # 0.50 + up to 0.53 > 0.60
    with pytest.raises(bq.BudgetExceeded):
        b.check("deepseek/deepseek-v4.1-flash", 1_000_000, 1_000_000)
    # a small call fits
    assert b.check("deepseek/deepseek-v4.1-flash", 1_000_000, 100_000) == pytest.approx(0.098)
    b.add("deepseek/deepseek-v4.1-flash", {"prompt_tokens": 1_000_000, "completion_tokens": 100_000})
    assert b.remaining() == pytest.approx(0.002)


class _FakeAPI:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        if kwargs.get("extra_body", {}).get("reasoning"):
            extra = {"reasoning_tokens": 40}
        else:
            extra = {}
        details = SimpleNamespace(**extra) if extra else None
        return SimpleNamespace(
            model="deepseek/deepseek-v4.1-flash",
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
            usage=SimpleNamespace(prompt_tokens=1_000, completion_tokens=100 + extra.get("reasoning_tokens", 0),
                                  total_tokens=1_100, completion_tokens_details=details),
        )


def _client(tmp_path, cache_text: str, cap: float) -> tuple[LLMClient, _FakeAPI]:
    cache = tmp_path / "cache.jsonl"
    cache.write_text(cache_text)
    c = LLMClient(cache_path=cache, log_path=tmp_path / "calls.jsonl", api_key="test-key",
                  weekly_cap=cap, budget_cache_files=[cache])
    api = _FakeAPI()
    c._client = api
    return c, api


MSG = [{"role": "user", "content": "Return JSON only: {\"ok\": true}"}]


def test_client_refuses_to_call_when_the_cap_would_be_exceeded(tmp_path):
    c, api = _client(tmp_path, _line("2026-12-02T10:00:00.000Z", "deepseek/deepseek-v4.1-flash",
                                     2_000_000, 0), cap=0.10)  # $0.10 spent of $0.10
    with pytest.raises(bq.BudgetExceeded):
        c.chat(MSG, model="deepseek/deepseek-v4.1-flash", purpose="t")
    assert api.calls == 0


def test_client_records_spend_and_keeps_legacy_hashes(tmp_path):
    c, api = _client(tmp_path, "", cap=1.0)
    assert c.budget.spent() == 0.0
    r = c.chat(MSG, model="deepseek/deepseek-v4.1-flash", purpose="t")
    assert r.content == '{"ok": true}' and api.calls == 1
    assert c.budget.spent() == pytest.approx(1_000 / 1e6 * 0.05 + 100 / 1e6 * 0.48)
    # a repeat is served from the cache: no new call, no new spend
    r2 = c.chat(MSG, model="deepseek/deepseek-v4.1-flash", purpose="t")
    assert r2.cached and api.calls == 1 and c.budget.spent() == pytest.approx(c.budget.spent())
    # the reasoning flag is recorded in the usage when the provider reports it
    r3 = c.chat(MSG, model="deepseek/deepseek-v4.1-flash", purpose="t", reasoning={"enabled": True})
    assert r3.usage.get("reasoning_tokens") == 40 and api.calls == 2
    # hashes made before the reasoning parameter existed are unchanged
    legacy = json.dumps({"model": "m", "messages": MSG, "temperature": 1.0, "top_p": 1.0,
                         "max_completion_tokens": 5, "response_format": None, "seed": 1},
                        sort_keys=True, ensure_ascii=False)
    import hashlib  # noqa: PLC0415

    assert LLMClient.request_hash("m", MSG, 1.0, 1.0, 5, None, 1) == hashlib.sha256(
        legacy.encode()).hexdigest()
    assert LLMClient.request_hash("m", MSG, 1.0, 1.0, 5, None, 1, {"enabled": False}) != (
        LLMClient.request_hash("m", MSG, 1.0, 1.0, 5, None, 1))


def test_client_default_reasoning_is_sent_through_extra_body(tmp_path):
    c, api = _client(tmp_path, "", cap=1.0)
    c.default_reasoning = {"enabled": False}
    seen = []
    orig = api._create

    def spy(**kwargs):
        seen.append(kwargs.get("extra_body"))
        return orig(**kwargs)

    api.chat.completions.create = spy
    c.chat(MSG, model="deepseek/deepseek-v4.1-flash", purpose="t")
    assert seen == [{"reasoning": {"enabled": False}}]
    # an explicit setting on the call wins, and the two are cached separately
    c.chat(MSG, model="deepseek/deepseek-v4.1-flash", purpose="t", reasoning={"enabled": True})
    assert seen[1] == {"reasoning": {"enabled": True}} and api.calls == 2
    # without a default and without an explicit setting nothing extra is sent
    c.default_reasoning = None
    c.chat(MSG, model="deepseek/deepseek-v4.1-flash", purpose="t", seed=5)
    assert seen[2] is None
