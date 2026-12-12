# node-profile-steering

**Twain vs Martineau nodes produce discernible output 89% of the time.**

Six cognitive primitives — Memory, Affect, Body, World, Self, Voice — joined by eight
channels. An author's own testimony sets how much each channel conducts. Those eight
numbers are the entire system prompt: no name, no biography, no retrieval.

A blind classifier then reads only the generated text and says which profile wrote it.

| | run 1 | run 2 (new seeds) |
|---|---|---|
| **Twain vs Martineau** | **0.8917** (107/120), p = 7.5 × 10⁻²⁰ | **0.8750** (105/120) |
| same values, moved to other channels | 0.8250 | 0.8167 |
| identical prompt, split in two | 0.4333 | 0.5333 |
| labels shuffled, 200 draws, worst case | 0.6167 | 0.6250 |
| word count alone | 0.5250 | 0.5333 |

Chance is 0.50. Validation is leave-one-question-out: the classifier is scored on a
question it has never seen.

---

## Layers

**1. Conductance from testimony** — `src/profiles.py`
- Every sentence is embedded and assigned to one of five primitives by a trained judge
  (held-out accuracy 0.8954 against a 0.4067 majority baseline)
- A channel's conductance is the geometric mean of its two nodes, normalised by the maximum
- Memory is held at 0.20 in both authors, so it cannot carry a difference

**2. The gate** — `src/gate.py`
- Two authors must sit further apart than two halves of one corpus
- Measured 13.21× against a threshold of 3.0
- Exits non-zero below it, so nothing is generated through a blunt instrument

**3. Generation** — `src/generate.py`
- Five arms: `twain`, `martineau`, `twain_shuffled`, `martineau_shuffled`, `uniform`
- Six affect-neutral questions about an ordinary room, ten samples each, 300 responses
- One HTTP request per response; every arm byte-identical except the eight numbers

**4. Blind classification** — `src/analyse.py`
- MiniLM embeddings of the text, logistic regression, leave one question out
- Floor, permutation null and word-count baseline measured in the same run

---

## What steers

| | run 1 | run 2 |
|---|---|---|
| Twain vs Martineau | 0.8917 | 0.8750 |
| the same eight values on other channels | 0.8250 | 0.8167 |
| **worth of the channel assignment** | **0.067** | **0.058** |

The profile shape carries the signal. Twain's is high and flat — mean 0.85, six of eight
channels wide open. Martineau's falls away steeply — mean 0.55, two open, four faint.

![Node graphs for Twain and Martineau](results/run1/brains.png)

Width and darkness are conductance; the number on each channel is what went into the
prompt. Drawn from `results/run1/gate.json` by `make figure`.

---

## Run it

```bash
pip install -r requirements.txt
make test                       # no API calls
export ANTHROPIC_API_KEY=sk-ant-...
make all                        # profiles → gate → generate → analyse
```

Output lands in `results/new/`. The two measured runs stay in `results/run1/` and
`results/run2/`.

CPU and an API key. No GPU, no cloud compute, no container. `scikit-learn` is pinned to
1.9.0, the version the judge was trained with.

`make test` checks that the prompt this code builds is byte-identical to the one the
measured run sent, that profile extraction still gives the same values, and that the
committed results say what this page says.

---

## Layout

```
src/prompt.py     the system prompt and the six questions
src/profiles.py   testimony → nodes → eight channels
src/gate.py       separation gate
src/generate.py   five arms, one request per response, resumable
src/analyse.py    blind classifier and controls
models/           the sentence judge
data/             two public-domain testimonies
results/run1/     the measured run
results/run2/     the replication
results/prompts/  the five system prompts as sent
```
