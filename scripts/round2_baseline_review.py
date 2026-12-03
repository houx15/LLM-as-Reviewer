#!/usr/bin/env python
"""Round 2 on a still-served model: baseline + final-review experiment.

Run on the development evaluation rows (the benchmark's 1,000 test rows are
not touched). Stages, each skipped when its result is already on disk:

  b4              official generation (the benchmark's own method)
  p4              stated distribution tables -> copula (wording W1)
  rulefix         program rule removing hard contradictions (no model calls)
  review_raw      model review pass on the raw P4 profiles
  review_fixed    model review pass on the rule-fixed profiles
  table_probe     a few table questions, to check JSON reliability on a new model
  review_probe    a few review calls on stored P4 profiles (no scoring)

Usage:
  uv run python scripts/round2_baseline_review.py --model deepseek/deepseek-v4.1-flash
  uv run python scripts/round2_baseline_review.py --model M --stages table_probe,review_probe

Spend is limited by reviewer_sim/budget.py: less than the weekly cap for the
whole project (runs/**/cache.jsonl), enforced before every live call.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reviewer_sim import budget as bq  # noqa: E402
from reviewer_sim import devdata  # noqa: E402
from reviewer_sim.conditions import phase2 as p2  # noqa: E402
from reviewer_sim.conditions.b4 import generate_b4  # noqa: E402
from reviewer_sim.conditions.review import (  # noqa: E402
    contradiction_rates,
    rule_fix,
    run_repair,
)
from reviewer_sim.llm import LLMClient  # noqa: E402
from reviewer_sim.tables import ask_table_row, group_phrase  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def spent(cache: Path, model: str) -> float:
    """This run's spend on ``model``, priced by configs/model_prices.json."""
    prices = bq.load_prices()
    key = bq.price_for(model, prices)
    if key is None:
        print(f"[round2] WARNING: no price for {model} in configs/model_prices.json; "
              "spend is not counted", flush=True)
        return 0.0
    pin, pout = key
    total = 0.0
    with open(cache, encoding="utf-8") as f:
        for line in f:
            try:
                u = json.loads(line).get("usage", {})
            except json.JSONDecodeError:
                continue
            total += u.get("prompt_tokens", 0) / 1e6 * pin
            total += u.get("completion_tokens", 0) / 1e6 * pout
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", default="evaluation")
    ap.add_argument("--stages", default="b4,p4,rulefix,review_raw,review_fixed")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--cap", type=float, default=10.0, help="stop before exceeding this spend")
    ap.add_argument("--out", default=str(REPO / "runs" / "round2"))
    ap.add_argument("--thinking", action="store_true",
                    help="leave the model's own thinking mode on (deepseek v4.1 flash "
                         "thinks by default and did not finish within 3000 tokens)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache" / "cache.jsonl"
    client = LLMClient(cache_path=cache, log_path=out / "cache" / "calls.jsonl",
                       default_reasoning=None if args.thinking else {"enabled": False})
    rows = devdata.load_rows(args.rows)
    if args.max_rows:
        rows = rows.head(args.max_rows).reset_index(drop=True)
    real_csv = devdata.build_dev_split()[args.rows]
    real = pd.read_csv(real_csv, low_memory=False)
    res_path = out / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else []

    def guard(estimate: float, stage: str) -> None:
        s = spent(cache, args.model)
        if s + estimate > args.cap:
            sys.exit(f"[round2] budget cap: ${s:.2f} spent + ~${estimate:.2f} for {stage} "
                     f"would exceed ${args.cap:.2f}; stopping.")

    def record(stage: str, sim: pd.DataFrame | None, **extra) -> None:
        if sim is not None and not args.no_score:
            r = p2.score_condition(sim, real_csv, out / stage / "run1", 1)
            extra.update(r)
            sim.to_csv(out / stage / "sim.csv", index=False)
        results[:] = [x for x in results if x.get("stage") != stage]
        results.append({"stage": stage, **extra})
        res_path.write_text(json.dumps(results, indent=1, default=float))
        print(f"[round2] {stage}: " + json.dumps(extra, default=float)[:400], flush=True)

    todo = [s.strip() for s in args.stages.split(",") if s.strip()]
    if "b4" in todo and not any(r["stage"] == "b4" for r in results):
        guard(0.001 * len(rows), "b4")
        record("b4", generate_b4(client, args.model, rows, seed=5_900_000))

    p4_dir = out / "p4" / "run1" / "sim.csv"
    if "p4" in todo and not p4_dir.exists():
        guard(2.5, "p4")
        df, marg, _corr, _sims = p2.run_p4(
            client, args.model, rows, real_csv, out / "p4", "W1", 5_910_000,
            tables_dir=out / "tables", runs=(1,),
        )
        sim = pd.read_csv(out / "p4" / "W1" / "run1" / "sim_profiles.csv", low_memory=False)
        sim.to_csv(p4_dir, index=False)
        np.savez(out / "tables" / "marginals.npz", **marg)
        if not args.no_score:
            results[:] = [x for x in results if x.get("stage") != "p4"]
            results.append({"stage": "p4", **df.iloc[0].to_dict()})
            res_path.write_text(json.dumps(results, indent=1, default=float))
            print(f"[round2] p4: {df.iloc[0].to_dict()}", flush=True)

    if any(s in todo for s in ("rulefix", "review_fixed")) and p4_dir.exists():
        sim = pd.read_csv(p4_dir, low_memory=False)
        marg = {q: np.array(v) for q, v in np.load(out / "tables" / "marginals.npz").items()}
        fixed_path = out / "rulefix" / "sim.csv"
        if "rulefix" in todo and not any(r["stage"] == "rulefix" for r in results):
            fixed = rule_fix(sim, marg)
            if args.no_score and not fixed_path.exists():
                fixed_path.parent.mkdir(parents=True, exist_ok=True)
                fixed.to_csv(fixed_path, index=False)
            record("rulefix", None if args.no_score else fixed,
                   contradictions=contradiction_rates(fixed))

    if "review_raw" in todo and p4_dir.exists() and not any(
        r["stage"] == "review_raw" for r in results
    ):
        guard(0.0015 * len(rows), "review_raw")
        sim = pd.read_csv(p4_dir, low_memory=False)
        fixed, st = run_repair(client, args.model, rows, sim, out / "review_raw",
                               "review_raw", 5_930_000, real)
        record("review_raw", None if args.no_score else fixed, review=st)

    if "review_fixed" in todo and (out / "rulefix" / "sim.csv").exists() and not any(
        r["stage"] == "review_fixed" for r in results
    ):
        guard(0.0015 * len(rows), "review_fixed")
        sim = pd.read_csv(out / "rulefix" / "sim.csv", low_memory=False)
        fixed, st = run_repair(client, args.model, rows, sim, out / "review_fixed",
                               "review_fixed", 5_940_000, real)
        record("review_fixed", None if args.no_score else fixed, review=st)

    if "table_probe" in todo:
        guard(0.05, "table_probe")
        for q, g in [("marital_status", group_phrase("gender", "Female")),
                     ("laborforce", group_phrase("age", "55+")),
                     ("mental_health", group_phrase("gender", "Male")),
                     ("child_number", "respondents whose father occupation is missing")]:
            d, meta = ask_table_row(client, args.model, q, g, "W1", 1)
            top = sorted(d.probs.items(), key=lambda kv: -kv[1])[:4]
            print(f"[probe] {q} | {g} | fallback={meta.get('fallback')} | "
                  + ", ".join(f"{k}={v:.2f}" for k, v in top), flush=True)

    if "review_probe" in todo:
        guard(0.05, "review_probe")
        stored = REPO / "runs" / "phase3" / "P4" / "W1" / "run1" / "sim_profiles.csv"
        probe_rows = devdata.load_rows("evaluation").head(args.max_rows or 10).reset_index(drop=True)
        stored_sim = pd.read_csv(stored, low_memory=False).head(len(probe_rows))
        _, st = run_repair(client, args.model, probe_rows, stored_sim, out / "review_probe",
                           "review_probe", 5_950_000, real)
        print("[probe] review: " + json.dumps(st, default=float)[:900], flush=True)

    print(f"[round2] spent so far on {args.model}: ${spent(cache, args.model):.2f}")


if __name__ == "__main__":
    main()
