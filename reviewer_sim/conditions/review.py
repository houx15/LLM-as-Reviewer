"""Final review pass (experiment added after Phase 3): the model checks one
assembled profile and may edit answers; plus the programmatic rule check it
is compared against.

Context. Profiles assembled from stated distributions (P4) contain logical
contradictions that never occur in real data or in direct generation: a person
with children whose age at first childbirth is "No Child", or a single person
with a spouse's occupation. Two ways to remove them are compared here:

- ``rule_fix``: a program rule, no model calls.
- ``run_repair``: the model reviews the profile and may replace answers.

This prompt is NOT one of the pre-registered wordings; it is logged as a new
prompt family ("review") and reported as such.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from ..fields import input_names, load_fields, output_names
from ..llm import run_parallel
from ..parse import extract_json
from ..prompts import official_framing
from ..rules import SYSTEM_JSON, _validate_answer

NO_SPOUSE_LIKE = {"No spouse", "nan", "NA", "None", ""}

REVIEW_W1 = (
    "Here is a set of answers for this person. Review it as a whole. Some answers "
    "may not fit with the person's other answers or background. List only the "
    "answers that are clearly inconsistent with the rest, and give a replacement "
    "for each one, using only the allowed values. Do not change an answer just "
    "because it is uncommon; change it only when it conflicts with another answer. "
    "If nothing conflicts, return no edits."
)
REVIEW_OUT = (
    'Return JSON only: {"edits": {"<field>": "<new value>", ...}} '
    'with an empty "edits" object if nothing needs changing.'
)


def as_str(df: pd.DataFrame) -> pd.DataFrame:
    """Output columns as stripped strings (only the ones present)."""
    out = df.copy()
    for q in output_names():
        if q in out.columns:
            out[q] = out[q].astype(str).str.strip()
    return out


def hard_contradictions(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(children>0 but 'No Child', single but has a spouse's occupation)."""
    df = as_str(df)
    kids = pd.to_numeric(df["child_number"], errors="coerce")
    single = df["marital_status"].eq("Single")
    return (
        ((kids > 0) & df["age_first_childbirth"].eq("No Child")).values,
        (single & ~df["spouse_occupation"].isin(NO_SPOUSE_LIKE)).values,
    )


def contradiction_rates(df: pd.DataFrame) -> dict:
    k, s = hard_contradictions(df)
    n_single = int(df["marital_status"].astype(str).str.strip().eq("Single").sum())
    return {
        "children_but_no_child": float(k.mean()),
        "single_with_spouse": float(s.sum() / n_single) if n_single else float("nan"),
        "any": float((k | s).mean()),
    }


def repair_prompt(inputs: dict, profile: dict) -> str:
    fields = [f for f in load_fields().values() if f.role == "y"]
    framing = official_framing(inputs, fields)
    body = "Profile:\n" + json.dumps(
        {f.name: profile[f.name] for f in fields}, ensure_ascii=False
    )
    return "\n\n".join([framing, REVIEW_W1, body, REVIEW_OUT])


def review_profile(
    client, model: str, row, profile: dict, seed: int, max_attempts: int = 3
) -> tuple[list[tuple[str, str, str]], dict]:
    """Ask the model to review one profile; returns validated (field, old, new) edits."""
    fs = load_fields()
    inputs = {k: row[k] for k in input_names() if pd.notna(row[k])}
    prompt = repair_prompt(inputs, profile)
    info = {"attempts": 0, "parsed": False}
    for attempt in range(max_attempts):
        a_seed = seed + 31 * attempt
        info["attempts"] = attempt + 1
        res = client.chat(
            [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
            model=model,
            json_mode=True,
            seed=a_seed,
            meta={"family": "review", "row": int(row["profile_id"]), "attempt": attempt},
            purpose="review_profile",
        )
        try:
            obj = extract_json(res.content)
        except Exception:  # noqa: BLE001
            continue
        raw = obj.get("edits", obj) if isinstance(obj, dict) else {}
        if not isinstance(raw, dict):
            continue
        info["parsed"] = True
        edits = []
        for q, v in raw.items():
            if q not in fs or fs[q].role != "y" or isinstance(v, (dict, list)):
                continue
            new = _validate_answer(json.dumps({q: v}), fs[q])
            if new and new != str(profile[q]).strip():
                edits.append((q, str(profile[q]).strip(), new))
        info["n_invalid"] = len(raw) - len(edits)
        return edits, info
    return [], info


def rule_fix(sim: pd.DataFrame, row_marginals: dict[str, np.ndarray], seed: int = 7) -> pd.DataFrame:
    """Program rule, no model: keep the children count and redraw the age at
    first childbirth among numeric answers; give single people no spouse."""
    fs = load_fields()
    fix = as_str(sim).reset_index(drop=True)
    ans = fs["age_first_childbirth"].answers
    num_idx = [i for i, a in enumerate(ans) if a != "No Child"]
    k, s = hard_contradictions(fix)
    rng = np.random.default_rng(seed)
    col = fix.columns.get_loc("age_first_childbirth")
    for i in np.where(k)[0]:
        pr = np.array(row_marginals["age_first_childbirth"][i])[num_idx]
        pr = pr / pr.sum() if pr.sum() > 0 else np.full(len(num_idx), 1 / len(num_idx))
        fix.iat[i, col] = ans[num_idx[int(rng.choice(len(num_idx), p=pr))]]
    fix.loc[s, "spouse_occupation"] = "No spouse"
    return fix


def _canon(v):
    if pd.isna(v):
        return None
    t = str(v).strip()
    if t in ("", "nan", "NA", "None"):
        return None
    try:
        f = float(t)
        return str(int(f)) if f.is_integer() else t
    except ValueError:
        return t


def run_repair(
    client,
    model: str,
    rows: pd.DataFrame,
    sim: pd.DataFrame,
    out_root: str | Path,
    name: str,
    seed: int,
    real: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Review every profile in ``sim`` (aligned to ``rows`` by profile_id).

    Returns the edited dataset and statistics: contradiction rates before and
    after, how much was edited, and whether edits moved answers toward values
    that are more common in the real data (needs ``real``).
    """
    base = as_str(sim).set_index("profile_id").loc[rows["profile_id"]].reset_index()
    before = contradiction_rates(base)

    def one(i, item):
        _, row = item
        return review_profile(client, model, row, base.iloc[i], seed + 13 * i)

    res = run_parallel(one, list(rows.iterrows()), max_workers=client.max_workers,
                       desc=f"review/{name}")
    fixed = base.copy()
    edits_all: list[tuple[str, str, str]] = []
    n_profiles_edited = 0
    unparsed = 0
    for i, (edits, info) in enumerate(res):
        unparsed += int(not info["parsed"])
        if edits:
            n_profiles_edited += 1
        for q, old, new in edits:
            fixed.iat[i, fixed.columns.get_loc(q)] = new
            edits_all.append((q, old, new))

    stats = {
        "name": name,
        "n_profiles": len(base),
        "before": before,
        "after": contradiction_rates(fixed),
        "share_profiles_edited": n_profiles_edited / len(base),
        "n_edits": len(edits_all),
        "unparsed": unparsed,
        "edits_by_field": pd.Series([e[0] for e in edits_all]).value_counts().to_dict(),
        "top_edits": pd.Series([f"{q}: {o} -> {n}" for q, o, n in edits_all])
        .value_counts().head(12).to_dict(),
    }
    if real is not None and edits_all:
        prev_old, prev_new, more_common = [], [], 0
        for q, old, new in edits_all:
            col = pd.Series([_canon(x) for x in real[q]]).dropna()
            vc = col.value_counts(normalize=True)
            po, pn = float(vc.get(_canon(old), 0.0)), float(vc.get(_canon(new), 0.0))
            prev_old.append(po)
            prev_new.append(pn)
            more_common += int(pn > po)
        stats["real_prevalence_of_removed_values"] = float(np.mean(prev_old))
        stats["real_prevalence_of_inserted_values"] = float(np.mean(prev_new))
        stats["share_edits_toward_a_more_common_value"] = more_common / len(edits_all)

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    base.to_csv(out_root / f"{name}_before.csv", index=False)
    fixed.to_csv(out_root / f"{name}_after.csv", index=False)
    pd.DataFrame(edits_all, columns=["field", "old", "new"]).to_csv(
        out_root / f"{name}_edits.csv", index=False
    )
    return fixed, stats
