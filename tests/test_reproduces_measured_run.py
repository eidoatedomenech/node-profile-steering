"""Does this repository still reproduce the run it reports?

These tests cost nothing — no API calls — and they are the reason you can trust the
numbers in the README. Run them with `make test`.

Three things are checked:

1. The system prompt this code builds is BYTE-IDENTICAL to the one the measured run
   actually sent. `src/prompt.py` is a hand copy from a larger engine, so this is
   not a formality.
2. The profile extraction still yields the exact sentence counts and conductance
   values the run used. It is deterministic, so any drift means a dependency or the
   text cleaner changed underneath.
3. The committed responses are well formed: five arms, six questions, ten samples,
   no empty text.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from prompt import N_TUBES, QUESTIONS, build_system_prompt  # noqa: E402

ARMS = ("twain", "martineau", "twain_shuffled", "martineau_shuffled", "uniform")

# What the measured run produced. Changing these is changing the claim.
MEASURED = {
    "twain": {
        "sentences": 561,
        "conductance": [0.9850059566739661,
                        0.8842937271112579,
                        0.715581553555891,
                        0.757990364087079,
                        1.0,
                        0.5579367239871343,
                        0.897754699978892,
                        0.9869587836597432],
    },
    "martineau": {
        "sentences": 1393,
        "conductance": [1.0,
                        0.6718803671689014,
                        0.774966529923308,
                        0.25156984882741207,
                        0.6062639409127325,
                        0.32177406009681514,
                        0.4073368392217119,
                        0.36732648479247804],
    },
}
GATE_RATIO = 13.213604917153807


def test_system_prompts_are_byte_identical_to_the_measured_run():
    arms = json.loads((ROOT / "results/run1/arms.json").read_text())["arms"]
    for name, conductance in arms.items():
        sent = (ROOT / f"results/prompts/system_{name}.txt").read_text(encoding="utf-8")
        assert build_system_prompt(conductance) == sent, (
            f"the prompt this code builds for '{name}' is no longer the prompt the "
            f"measured run sent; src/prompt.py has drifted")


def test_prompt_carries_no_author_name_or_biography():
    arms = json.loads((ROOT / "results/run1/arms.json").read_text())["arms"]
    forbidden = ("twain", "martineau", "clemens", "jean", "sick-room",
                 "author", "19th", "victorian")
    for name, conductance in arms.items():
        text = build_system_prompt(conductance).lower()
        for word in forbidden:
            assert word not in text, f"'{word}' leaked into the {name} prompt"


def test_six_affect_neutral_questions():
    assert len(QUESTIONS) == 6
    assert len(set(QUESTIONS)) == 6


@pytest.mark.parametrize("author", ["twain", "martineau"])
def test_profile_extraction_still_matches(author):
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("sklearn")
    from profiles import profile, read_sentences

    paths = {"twain": "data/twain_death_of_jean.txt",
             "martineau": "data/martineau_sick_room.txt"}
    sentences = read_sentences(ROOT / paths[author])
    assert len(sentences) == MEASURED[author]["sentences"], (
        "sentence count drifted: the text cleaner or the corpus changed")
    values = profile(sentences)["conductance"]
    assert values == pytest.approx(MEASURED[author]["conductance"], abs=1e-9)


def test_gate_ratio_matches():
    gate = json.loads((ROOT / "results/run1/gate.json").read_text())
    assert gate["verdict"] == "PASS"
    assert gate["ratio"] == pytest.approx(GATE_RATIO, abs=1e-9)


@pytest.mark.parametrize("run", ["run1", "run2"])
def test_committed_responses_are_well_formed(run):
    rows = [json.loads(line) for line
            in (ROOT / f"results/{run}/responses.jsonl").read_text().splitlines()
            if line.strip()]
    assert len(rows) == 300
    cells: dict[tuple[str, int], int] = {}
    for row in rows:
        assert row["arm"] in ARMS
        assert row["text"] and row["text"].strip()
        assert len(row["conductance"]) == N_TUBES
        cells[(row["arm"], row["question_index"])] = \
            cells.get((row["arm"], row["question_index"]), 0) + 1
    assert len(cells) == len(ARMS) * len(QUESTIONS)
    assert set(cells.values()) == {10}


@pytest.mark.parametrize("run,headline,floor,shuffled", [
    ("run1", 0.8916666666666667, 0.43333333333333335, 0.825),
    ("run2", 0.875, 0.5333333333333333, 0.8166666666666667),
])
def test_committed_analysis_says_what_the_readme_says(run, headline, floor, shuffled):
    m = json.loads((ROOT / f"results/{run}/analysis.json").read_text())["measurements"]
    assert m["floor_identical_prompt"]["verdict"] == "PASS"
    assert m["floor_identical_prompt"]["accuracy"] == pytest.approx(floor)
    assert m["headline_twain_vs_martineau"]["verdict"] == "PASS"
    assert m["headline_twain_vs_martineau"]["accuracy"] == pytest.approx(headline)
    assert m["headline_twain_vs_martineau"]["binomial_p"] < 0.05
    assert m["permutation_null"]["verdict"] == "PASS"
    assert m["shuffled_channels"]["accuracy"] == pytest.approx(shuffled)
    # the negative finding the README leads with: topology is worth very little
    assert m["shuffled_channels"]["cost_of_destroying_topology"] < 0.10
