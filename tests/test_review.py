"""Tests for the final-review experiment module (no network)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from reviewer_sim import devdata  # noqa: E402
from reviewer_sim.conditions import phase2 as p2  # noqa: E402
from reviewer_sim.conditions import review as rv  # noqa: E402
from reviewer_sim.fields import input_names, load_fields, output_names  # noqa: E402

MANAGER = "Management, professional, and related occupations"


class _R:
    def __init__(self, content):
        self.content = content
        self.model_version = "mock"
        self.cached = False
        self.usage = {}


class MockClient:
    """One edit per reviewed profile (the second allowed answer); uniform tables."""

    max_workers = 2

    def chat(self, messages, *, model, meta=None, seed=None, purpose="", **_):
        fs = load_fields()
        if purpose == "review_profile":
            q = output_names()[seed % 21]
            return _R(json.dumps({"edits": {q: fs[q].answers[1]}}))
        if purpose == "table_row":
            answers = fs[meta["question"]].answers
            return _R(json.dumps({a: round(1 / len(answers), 4) for a in answers}))
        raise ValueError(f"unexpected purpose {purpose}")


@pytest.fixture(autouse=True)
def fast_scoring():
    old = p2.SCORING_B
    p2.SCORING_B = 2
    yield
    p2.SCORING_B = old


def _sim_with_contradictions():
    return pd.DataFrame(
        {
            "profile_id": range(6),
            "child_number": ["0", "2", "0", "3", "1", "0"],
            "age_first_childbirth": ["No Child", "No Child", "22", "No Child", "30", "No Child"],
            "marital_status": ["Single", "Married", "Single", "Married", "Divorced/widowed", "Single"],
            "spouse_occupation": [MANAGER, "No spouse", "Service occupations", "No spouse",
                                  "No spouse", "No spouse"],
        }
    )


def test_rule_fix_removes_hard_contradictions_and_nothing_else():
    fs = load_fields()
    sim = _sim_with_contradictions()
    before = rv.contradiction_rates(sim)
    assert before["children_but_no_child"] == pytest.approx(2 / 6)
    assert before["single_with_spouse"] == pytest.approx(2 / 3)
    assert before["any"] == pytest.approx(4 / 6)  # rows 0, 1, 2, 3

    answers = fs["age_first_childbirth"].answers
    marg = {"age_first_childbirth": np.full((6, len(answers)), 1 / len(answers))}
    fixed = rv.rule_fix(sim, marg)

    assert rv.contradiction_rates(fixed)["any"] == 0
    # the children count and marital status are kept; only the dependent answer changes
    assert fixed["child_number"].tolist() == sim["child_number"].tolist()
    assert fixed["marital_status"].tolist() == sim["marital_status"].tolist()
    assert fixed.loc[[1, 3], "age_first_childbirth"].isin(answers[:-1]).all()
    assert fixed.loc[2, "age_first_childbirth"] == "22"
    assert fixed.loc[1, "spouse_occupation"] == "No spouse"


def test_repair_prompt_shows_the_profile_and_the_rule():
    fs = load_fields()
    profile = {q: fs[q].answers[0] for q in output_names()}
    prompt = rv.repair_prompt({"age": 43, "gender": "Male"}, profile)
    assert "age: 43" in prompt and "gender: Male" in prompt
    assert "Do not change an answer just because it is uncommon" in prompt
    assert json.dumps({q: fs[q].answers[0] for q in output_names()}, ensure_ascii=False) in prompt


def test_run_repair_applies_edits_and_reports(tmp_path):
    rows = devdata.load_rows("evaluation").head(10).reset_index(drop=True)
    fs = load_fields()
    sim = rows[["profile_id", *input_names()]].copy()
    for q in output_names():
        sim[q] = fs[q].answers[0]
    real = pd.read_csv(devdata.build_dev_split()["evaluation"], low_memory=False)

    fixed, st = rv.run_repair(MockClient(), "mock/m", rows, sim, tmp_path, "t", 3, real)

    assert st["n_profiles"] == 10
    assert st["share_profiles_edited"] == pytest.approx(1.0)
    assert st["n_edits"] == 10
    assert st["unparsed"] == 0
    assert sum(st["edits_by_field"].values()) == 10
    # exactly one answer changed per person, and it is a valid allowed value
    changed = [
        [q for q in output_names() if fixed.loc[i, q] != sim.loc[i, q]]
        for i in range(10)
    ]
    assert all(len(c) == 1 for c in changed)
    for i, c in enumerate(changed):
        assert fixed.loc[i, c[0]] == fs[c[0]].answers[1]
    # inputs are untouched
    assert fixed["age"].tolist() == sim["age"].tolist()
    # typicality statistics are well-formed
    assert 0.0 <= st["real_prevalence_of_inserted_values"] <= 1.0
    assert 0.0 <= st["share_edits_toward_a_more_common_value"] <= 1.0
    assert (tmp_path / "t_edits.csv").exists()


def test_script_compiles():
    import py_compile  # noqa: PLC0415

    py_compile.compile(str(REPO / "scripts" / "round2_baseline_review.py"), doraise=True)
