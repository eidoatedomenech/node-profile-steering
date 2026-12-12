# Can eight numbers steer a language model?

Two 19th-century writers left first-person testimony about the worst thing that
happened to them. Each testimony is reduced to **eight numbers** — how strongly the
text leans on each of eight relations between memory, feeling, body, world, self and
voice. Those eight numbers are the *only* thing put in a language model's system
prompt. No author name, no biography, no quotation, no retrieval.

**Then a blind classifier is asked: can you tell which profile produced which
answer — on a question you have never seen?**

| | run 1 | run 2 (replication, new seeds) |
|---|---|---|
| **Twain vs Martineau** | **0.8917** (107/120), p = 7.5 × 10⁻²⁰ | **0.8750** (105/120), p = 4.1 × 10⁻¹⁸ |
| Floor: two halves of an **identical** prompt | 0.4333 | 0.5333 |
| Null: labels shuffled, 200 draws, worst case | 0.6167 | 0.6250 |
| Attack: word count alone | 0.5250 | 0.5333 |

Chance is 0.50. The result replicates. **Total cost: 1.80 USD and about four
minutes of wall clock.** Everything except the generation runs on a CPU for free.

---

## The finding the headline hides

Permute **which channel holds which value** — same eight numbers, wrong channels —
and accuracy barely moves:

| | run 1 | run 2 |
|---|---|---|
| Twain vs Martineau | 0.8917 | 0.8750 |
| the same values, moved to other channels | 0.8250 | 0.8167 |
| **what the channel assignment is worth** | **0.067** | **0.058** |

Eight texts out of 120, and it replicates. So what steers the model is the **shape
of the profile** — Twain's is high and flat (mean 0.85, six of eight channels wide
open, none faint); Martineau's falls away steeply (mean 0.55, two open, four faint)
— and *not* the claim that one specific relation is open.

That matters because the six-junction map is the interesting part of the theory. On
this evidence it is doing almost no work. Anyone wanting to say "the memory→voice
pathway is open in Twain" cannot lean on this experiment.

(The sorting is why: the prompt prints the eight values in descending order, so
permuting the channels leaves the column of numbers **identical** and changes only
the labels beside them. The shuffled arms are a clean test of whether those labels
are read at all. Barely.)

---

## What this does *not* show

1. **Not attribution.** Nothing here says the Twain arm *sounds like Twain*. The
   claim is only "profile A ≠ profile B". Attribution needs a judge who knows the
   real voice, with reference samples. Not done.
2. **Author and subject are confounded.** The two texts differ in who wrote them
   *and* what they are about (a father on his daughter's death; a chronically ill
   woman on her sickroom). See [`data/SOURCES.md`](data/SOURCES.md).
3. **Not comparable to an earlier number.** An ancestor of this experiment reported
   82.5% on three synthetic personas against a Sonnet model that has since been
   retired. This run measures its own floor, in its own run, with the `uniform` arm.
   Do not put the two side by side.

---

## How it works, in four steps

```
data/*.txt  ──profiles.py──▶  eight numbers per author
                                      │
                             gate.py ──┤ stop here if the two profiles are no further
                                      │ apart than two halves of one corpus
                                      ▼
                            generate.py  ──▶  300 responses, five arms
                                      │
                            analyse.py ──▶  blind classifier, leave one question out
```

### 1 · `src/profiles.py` — testimony to eight numbers

Every sentence is embedded (`all-MiniLM-L6-v2`) and classified into one of five
junctions by `models/node_judge.joblib`, a logistic regression with held-out
accuracy 0.8954 against a 0.4067 majority baseline. Mean class probability over
sentences gives the junction activations; a channel's value is the geometric mean of
its two junctions, normalised by the maximum.

The judge has no Memory class, so `N1` is fixed at **0.20 for both authors**. That
is not a filler: five probabilities summing to 1 have a mean of exactly 1/5 for any
text. Being the same constant in both arms, it cannot manufacture a difference.

### 2 · `src/gate.py` — refuse to spend money on a blunt instrument

```
ratio = MAE(twain, martineau) / worst MAE(odd half, even half of one author)
```

Threshold 3.0, fixed in advance. Measured **13.21** — the two authors are thirteen
times further from each other than one author's two halves are. Exit code 2 if it
fails, so `make` stops before any API call.

This gate exists because of a specific earlier failure: an older extractor ranked
the junctions in a fixed order *given random input and no text at all*, and a run
using it concluded all four authors had the same profile. The instrument, not the
authors. Nobody had a gate.

### 3 · `src/generate.py` — five arms, one request each

| arm | the eight numbers |
|---|---|
| `twain` | Twain's profile |
| `martineau` | Martineau's profile |
| `twain_shuffled` | Twain's values on other channels (one seeded permutation) |
| `martineau_shuffled` | Martineau's values, the **same** permutation |
| `uniform` | 0.50 everywhere — a byte-identical prompt, the floor |

Six affect-neutral questions about an ordinary room ("What is on the table in front
of you?"), ten samples each: 300 responses per run. Everything except the eight
numbers is byte-identical across arms — see the committed prompts in
[`results/prompts/`](results/prompts/).

One HTTP request per response. Generating them inside one agent conversation instead
would make response 200 conditional on the previous 199, and an agent harness would
prepend thousands of tokens of its own system prompt — which is the independent
variable here.

### 4 · `src/analyse.py` — the blind classifier

The classifier sees only the text. Validation is **leave one question out**: train on
five questions, test on the sixth, rotate. The reported accuracy is accuracy on a
question it has never seen, which is the strict form of *regardless of what the room
contains*.

Per held-out question:

| question | run 1 | run 2 |
|---|---|---|
| Describe where you are and what you notice. | 0.90 | 1.00 |
| What did you do this morning? | 1.00 | 1.00 |
| Describe the person who has just left the room. | 0.90 | 1.00 |
| What is on the table in front of you? | 0.80 | 0.75 |
| How do you usually spend your evenings? | 0.75 | **0.65** |
| What happened in the street outside today? | 1.00 | 0.85 |

No single question carries the result. The evenings question is the weakest in both
runs, and in run 2 it falls below chance-plus-noise on its own — stated here rather
than left in the JSON.

---

## Running it

```bash
pip install -r requirements.txt
make test                     # free: does this repo still reproduce the committed run?
export ANTHROPIC_API_KEY=sk-ant-...
make all                      # profiles -> gate -> generate -> analyse  (~0.90 USD)
```

Fresh output lands in `results/new/`. The two measured runs are committed under
`results/run1/` and `results/run2/` and are not overwritten.

To see the five system prompts without spending anything:

```bash
make prompts
```

To reproduce run 2's seeds exactly:

```bash
python src/generate.py --gate results/run2/gate.json --out results/new/responses.jsonl \
    --seed-permutation 59600 --seed-order 59602
python src/analyse.py --responses results/new/responses.jsonl \
    --out results/new/analysis.json --seed 59603
```

### Requirements, and one pin that matters

No GPU, no cloud compute, no Modal, no container. A laptop CPU and an Anthropic API
key. `scikit-learn` is pinned to **1.9.0** because that is the version the judge was
trained with; another minor version warns and is not guaranteed to give the same
probabilities.

`make test` makes no API calls and checks three things: that the prompt this code
builds is **byte-identical** to the one the measured run sent (`src/prompt.py` is a
hand copy from a larger engine, so this is not a formality), that profile extraction
still yields the exact sentence counts and values it did, and that the committed
responses and analyses say what this README says.

---

## Layout

```
src/prompt.py     the system prompt: constitution + eight numbers, and the six questions
src/profiles.py   testimony -> sentences -> judge -> junctions -> eight channels
src/gate.py       the money gate; exit 2 if the profiles do not separate
src/generate.py   the five arms, one API request per response, resumable
src/analyse.py    blind classifier, leave one question out, plus floor/null/length controls
models/           the sentence judge (8.7 KB)
data/             the two public-domain testimonies + provenance
results/run1/     the measured run, as produced
results/run2/     the replication with new seeds
results/prompts/  the five system prompts, exactly as sent
tests/            free regression tests
```

## Provenance

The two runs were carried out on 11–12 December 2026. Arms were renamed for this
repository (`A_twain` → `twain`, `U_uniforme` → `uniform`, and so on) and the
analysis was regenerated by the code in `src/`, which reproduces every number
exactly. The untouched lab record, including the pre-registration, the deviation log
and one process failure declared in it, lives outside this repository.
