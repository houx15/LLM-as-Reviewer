"""Project-level weekly spend cap.

The user's rule for this project: spend less than USD 200 a week. Every API
call this project makes is cached (one line per call, with a UTC timestamp
and the token usage), so this week's spend is computed from the cache files
under ``runs/``. The week starts Monday 00:00 UTC, the schedule OpenRouter
uses for weekly key limits.

A live call whose maximum cost would push the week's spend over the cap is
not made: ``BudgetExceeded`` is raised instead. Cached calls are free and
never blocked. Only this project's caches are counted; other projects
sharing the API key are not visible here.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PRICES_FILE = REPO_ROOT / "configs" / "model_prices.json"
WEEKLY_CAP_USD = 190.0  # strictly below the user's USD 200 weekly limit
CACHE_FILENAME = "cache.jsonl"


class BudgetExceeded(RuntimeError):
    """A live call would push this week's spend over the cap."""


def week_start(now: datetime | None = None) -> datetime:
    """Monday 00:00 UTC of the week containing ``now``."""
    now = now or datetime.now(timezone.utc)
    return (now - timedelta(days=now.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0
    )


def load_prices(path: Path = PRICES_FILE) -> list[tuple[str, float, float]]:
    data = json.loads(Path(path).read_text())
    return [(k, float(v[0]), float(v[1])) for k, v in data.items()]


def price_for(
    model_version: str, prices: list[tuple[str, float, float]] | None = None
) -> tuple[float, float] | None:
    """USD per million (input, output) tokens; the most specific matching key wins."""
    prices = prices if prices is not None else load_prices()
    hits = [(k, i, o) for k, i, o in prices if k in model_version]
    if not hits:
        return None
    key, pin, pout = max(hits, key=lambda h: len(h[0]))
    return pin, pout


def cost_of(
    model_version: str, usage: dict, prices: list[tuple[str, float, float]] | None = None
) -> float:
    p = price_for(model_version, prices)
    if p is None:
        return 0.0
    return usage.get("prompt_tokens", 0) / 1e6 * p[0] + usage.get(
        "completion_tokens", 0
    ) / 1e6 * p[1]


def parse_ts(ts: str) -> datetime | None:
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def project_cache_files(root: Path = REPO_ROOT) -> list[Path]:
    return sorted(Path(root).glob(f"runs/**/{CACHE_FILENAME}"))


def spent_since(
    since: datetime, cache_files: list[Path], prices: list[tuple[str, float, float]] | None = None
) -> dict:
    """This project's spend from cached API calls at or after ``since`` (UTC)."""
    prices = prices if prices is not None else load_prices()
    by_model: dict[str, float] = {}
    calls = unpriced = 0
    for path in cache_files:
        if not Path(path).exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    ts = parse_ts(rec.get("ts", ""))
                except json.JSONDecodeError:
                    continue
                if ts is None or ts < since:
                    continue
                model = str(rec.get("model_version", ""))
                usage = rec.get("usage", {}) or {}
                calls += 1
                if price_for(model, prices) is None:
                    unpriced += 1
                    continue
                by_model[model] = by_model.get(model, 0.0) + cost_of(model, usage, prices)
    return {
        "total": float(sum(by_model.values())),
        "by_model": by_model,
        "calls": calls,
        "unpriced_calls": unpriced,
    }


class WeeklyBudget:
    """Running total of this week's spend; blocks a live call that would exceed the cap."""

    def __init__(self, cap: float = WEEKLY_CAP_USD, cache_files: list[Path] | None = None):
        self.cap = float(cap)
        self.since = week_start()
        self._cache_files = cache_files
        self._lock = threading.Lock()
        self._spent: float | None = None
        self.by_model: dict[str, float] = {}
        self.unpriced_calls = 0

    def _load(self) -> None:
        """Called with the lock held; scans the caches once."""
        if self._spent is not None:
            return
        files = self._cache_files
        if files is None:
            files = project_cache_files()
        s = spent_since(self.since, files)
        self._spent = s["total"]
        self.by_model = dict(s["by_model"])
        self.unpriced_calls = s["unpriced_calls"]

    def spent(self) -> float:
        with self._lock:
            self._load()
            return float(self._spent)

    def remaining(self) -> float:
        with self._lock:
            self._load()
            return self.cap - float(self._spent)

    def check(self, model: str, tokens_in: int, tokens_out: int) -> float:
        """Raise ``BudgetExceeded`` if a call of this size would exceed the cap.

        Returns the call's estimated maximum cost.
        """
        with self._lock:
            self._load()
            pin, pout = price_for(model) or (0.0, 0.0)
            estimate = tokens_in / 1e6 * pin + tokens_out / 1e6 * pout
            if self._spent + estimate > self.cap:
                raise BudgetExceeded(
                    f"weekly spend cap: ${self._spent:.2f} spent since {self.since:%Y-%m-%d} "
                    f"+ up to ${estimate:.4f} for this call would exceed ${self.cap:.2f}"
                )
            return estimate

    def add(self, model_version: str, usage: dict) -> float:
        """Record a completed call; returns its cost."""
        with self._lock:
            self._load()
            if price_for(model_version) is None and usage:
                self.unpriced_calls += 1
            cost = cost_of(model_version, usage)
            self._spent += cost
            self.by_model[model_version] = self.by_model.get(model_version, 0.0) + cost
            return cost
