"""CLI: run conditions and score runs.

Usage:
  uv run python -m reviewer_sim.run study1 --judge-model M --generator name=id [--question q]*
  uv run python -m reviewer_sim.run split        # build/freeze the dev split
  uv run python -m reviewer_sim.run models       # list candidate models + prices
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import devdata

REPO = Path(__file__).resolve().parents[1]


def cmd_split(_args) -> None:
    paths = devdata.build_dev_split()
    for name, p in paths.items():
        import pandas as pd  # noqa: PLC0415

        print(f"{name:10s} {p}  ({len(pd.read_csv(p))} rows)")


def cmd_models(_args) -> None:
    import os  # noqa: PLC0415

    import requests  # noqa: PLC0415

    key = os.getenv("OPENROUTER_API_KEY")
    r = requests.get(
        "https://openrouter.ai/api/v1/models",
        headers={"Authorization": f"Bearer {key}"},
        timeout=30,
    )
    r.raise_for_status()
    models = r.json()["data"]
    interest = [
        "google/gemini-2.5-flash", "openai/gpt-4o", "openai/gpt-5",
        "anthropic/claude-3.5-sonnet", "deepseek/deepseek-chat",
        "qwen/qwen2.5-vl-32b-instruct:free", "x-ai/grok-4",
        "qwen/qwen3-32b", "meta-llama/llama-3.3-70b-instruct",
        "google/gemma-3-27b-it", "mistralai/mistral-small-3.2-24b-instruct",
        "openai/gpt-4o-mini",
    ]
    by_id = {m["id"]: m for m in models}
    for mid in interest:
        m = by_id.get(mid)
        if not m:
            print(f"{mid:45s} NOT SERVED")
            continue
        p = m.get("pricing", {})
        ki = float(p.get("prompt", 0)) * 1e6
        ko = float(p.get("completion", 0)) * 1e6
        print(f"{mid:45s} in=${ki:.2f}/M out=${ko:.2f}/M  ctx={m.get('context_length')}")


def cmd_study1(args) -> None:
    from .conditions.study1 import Study1Config, run_study1  # noqa: PLC0415

    generators = dict(g.split("=", 1) for g in args.generator)
    cfg = Study1Config(
        judge_model=args.judge_model,
        generators=generators,
        questions=args.question or ["political_view", "mental_health"],
        wordings=tuple(args.wordings) if args.wordings else ("W1", "W2", "W3"),
        n_candidates=args.n_candidates,
        rows_name=args.rows,
        max_rows=args.max_rows,
    )
    tag = args.tag or "study1"
    out_root = REPO / "runs" / "phase0" / tag
    cache_root = REPO / "runs" / "phase0" / "cache"
    result = run_study1(cfg, out_root, cache_root)
    df = result["results"]
    print("\n==== Study 1 summary (mean over runs and wordings) ====")
    agg = (
        df.groupby(["question", "generator", "rule"])
        .agg(
            aggregate=("aggregate", "mean"),
            spread=("spread_ratio", "mean"),
            tv=("tv_distance", "mean"),
            assoc_diff=("assoc_diff", "mean"),
        )
        .round(3)
    )
    print(agg.to_string())
    print(f"\nfull results: {out_root / 'study1_results.csv'}")


def cmd_genchoice(args) -> None:
    from .conditions.genchoice import run_genchoice  # noqa: PLC0415

    models = dict(g.split("=", 1) for g in args.model)
    df = run_genchoice(
        models,
        out_dir=REPO / "runs" / "phase0" / "genchoice",
        cache_root=REPO / "runs" / "phase0" / "cache",
        n_rows=args.n_rows,
    )
    print("\n==== Table S1: generator choice ====")
    print(df.to_string(index=False))


def cmd_refs(_args) -> None:
    from .conditions.phase1 import run_references  # noqa: PLC0415

    out = run_references(REPO / "runs" / "phase1")
    print(out["results"].groupby("ref").agg(
        t1=("type1", "mean"), t2=("type2", "mean"), t3=("type3", "mean"),
        agg=("aggregate", "mean")).round(3).to_string())


def cmd_b4(args) -> None:
    from .conditions.phase1 import run_b4_preliminary  # noqa: PLC0415

    out = run_b4_preliminary(
        args.model,
        out_root=REPO / "runs" / "phase1" / "b4",
        cache_root=REPO / "runs" / "phase0" / "cache",
        rows_name=args.rows,
        runs=args.runs,
    )
    print(out["results"].to_string(index=False))


def cmd_study3refs(_args) -> None:
    from . import devdata, study3refs  # noqa: PLC0415

    fit = devdata.load_rows("fitting")
    bn = study3refs.fit_bayesian_network(fit)
    n_edges = len(bn.edges())
    clf, train_acc = study3refs.fit_discriminator(fit)
    import pickle  # noqa: PLC0415

    out = REPO / "data" / "study3_refs"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "bn.pkl", "wb") as f:
        pickle.dump(bn, f)
    with open(out / "gbm.pkl", "wb") as f:
        pickle.dump(clf, f)
    print(f"BN: {n_edges} edges; GBM train acc vs swapped: {train_acc:.3f}; saved to {out}")


def cmd_phase2(args) -> None:
    from .conditions.phase2_main import run_phase2  # noqa: PLC0415
    from .conditions.study3 import run_study3  # noqa: PLC0415

    out = run_phase2(
        judge_model=args.judge_model,
        small_model=args.small_model,
        out_root=REPO / "runs" / "phase2",
        cache_root=REPO / "runs" / "phase0" / "cache",
    )
    print(out["results"].groupby(["condition", "wording"])[
        ["type1", "type2", "type3", "aggregate"]].mean().round(3).to_string())

    if not args.skip_study3:
        import pandas as pd  # noqa: PLC0415

        b4 = pd.read_csv(REPO / "runs" / "phase1" / "b4" / "b4_profiles.csv")
        client = out.get("client")
        if client is None:
            from .llm import LLMClient  # noqa: PLC0415

            client = LLMClient(
                cache_path=REPO / "runs" / "phase0" / "cache" / "cache.jsonl",
                log_path=REPO / "runs" / "phase0" / "cache" / "calls.jsonl",
            )
        run_study3(client, args.judge_model, REPO / "runs" / "phase2" / "study3", b4)


def cmd_phase3(args) -> None:
    from .conditions.phase3_main import run_phase3  # noqa: PLC0415

    out = run_phase3(
        judge_model=args.judge_model,
        weekly_cap=args.weekly_cap,
    )
    df = out["results"]
    print("\n==== Phase 3 summary ====")
    print(df.groupby("condition")[["type1", "type2", "type3", "aggregate"]]
          .agg(["mean", "std"]).round(3).to_string())


def cmd_budget(_args) -> None:
    from .budget import WEEKLY_CAP_USD, WeeklyBudget  # noqa: PLC0415

    b = WeeklyBudget(WEEKLY_CAP_USD)
    spent = b.spent()
    print(f"week since {b.since:%Y-%m-%d %H:%M} UTC (Monday); cap ${b.cap:.2f} "
          f"(rule: less than $200 a week)")
    for model, usd in sorted(b.by_model.items(), key=lambda kv: -kv[1]):
        print(f"  {model:40s} ${usd:.2f}")
    if b.unpriced_calls:
        print(f"  {b.unpriced_calls} calls have no price in configs/model_prices.json "
              "and are not counted")
    print(f"spent ${spent:.2f}; remaining ${b.cap - spent:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="reviewer_sim")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("split").set_defaults(func=cmd_split)
    sub.add_parser("models").set_defaults(func=cmd_models)
    sub.add_parser("budget").set_defaults(func=cmd_budget)

    s1 = sub.add_parser("study1")
    s1.add_argument("--judge-model", required=True)
    s1.add_argument("--generator", action="append", required=True,
                    help="name=model_id, repeatable")
    s1.add_argument("--question", action="append",
                    choices=["political_view", "mental_health"])
    s1.add_argument("--wordings", nargs="+")
    s1.add_argument("--n-candidates", type=int, default=10)
    s1.add_argument("--rows", default="pilot")
    s1.add_argument("--max-rows", type=int, default=None)
    s1.add_argument("--tag", default=None)
    s1.set_defaults(func=cmd_study1)

    gc = sub.add_parser("genchoice")
    gc.add_argument("--model", action="append", required=True, help="name=model_id")
    gc.add_argument("--n-rows", type=int, default=50)
    gc.set_defaults(func=cmd_genchoice)

    sub.add_parser("refs").set_defaults(func=cmd_refs)

    b4p = sub.add_parser("b4")
    b4p.add_argument("--model", default="google/gemini-2.5-flash")
    b4p.add_argument("--rows", default="pilot")
    b4p.add_argument("--runs", type=int, default=1)
    b4p.set_defaults(func=cmd_b4)

    sub.add_parser("study3refs").set_defaults(func=cmd_study3refs)

    ph2 = sub.add_parser("phase2")
    ph2.add_argument("--judge-model", default="google/gemini-2.5-flash")
    ph2.add_argument("--small-model", default="qwen/qwen3-32b")
    ph2.add_argument("--skip-study3", action="store_true")
    ph2.set_defaults(func=cmd_phase2)

    ph3 = sub.add_parser("phase3")
    ph3.add_argument("--judge-model", default="google/gemini-2.5-flash")
    ph3.add_argument("--weekly-cap", type=float, default=195.0)
    ph3.set_defaults(func=cmd_phase3)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
