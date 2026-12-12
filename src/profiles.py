"""Step 1 — turn each author's testimony into eight numbers.

corpus text  ->  sentences  ->  judge  ->  6 junction activations  ->  8 channel values

The judge (`models/node_judge.joblib`) is a multinomial logistic regression over
all-MiniLM-L6-v2 sentence embeddings (384 dims), held-out accuracy 0.8954 against a
0.4067 majority baseline. It classifies one sentence into one of five junctions and
never sees the profile it is contributing to.

Two things worth knowing before you trust the output:

* The judge has no Memory class, so N1 is fixed at 0.20 for every author. That is
  not a filler value: the five probabilities sum to 1, so their mean is exactly 1/5
  for any text whatsoever. Being the same constant in both authors, N1 cannot
  manufacture a difference between them — it only enters as a common factor in the
  two channels that touch it (T1 and T5), which still vary through their other end.

* An earlier lexicon-based extractor was used for this and is disabled upstream on
  purpose: it ranked Self > ... > Body given random input and no text at all, which
  is why an August 2026 run found all four authors had the same profile. If you
  resurrect anything from the original pipeline, do not resurrect that.

Run with `--halves` to also profile two interleaved halves of each corpus. Odd and
even sentences both cover the whole book, so the distance between them measures the
instrument's own noise rather than a change of subject. `gate.py` needs it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JUDGE_PATH = ROOT / "models" / "node_judge.joblib"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
MEMORY_CONSTANT = 0.20

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt import TUBES, TUBE_IDS, N_TUBES  # noqa: E402

JUNCTION_OF = {"Memory": "N1", "Affect": "N2", "Body": "N3",
               "World": "N4", "Self": "N5", "Voice": "N6"}

_judge: dict = {}


def judge() -> dict:
    if not _judge:
        import joblib
        from sentence_transformers import SentenceTransformer
        d = joblib.load(JUDGE_PATH)
        _judge.update(clf=d["clf"], names=d["node_names"],
                      accuracy=d["acc"], majority=d["majority"],
                      embedder=SentenceTransformer(EMBEDDER, device="cpu"))
    return _judge


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return parts or [text.strip()]


_PG_START = re.compile(r"\*\*\*\s*START OF (?:THIS |THE )?PROJECT GUTENBERG.*?\*\*\*",
                       re.I | re.S)
_PG_END = re.compile(r"\*\*\*\s*END OF (?:THIS |THE )?PROJECT GUTENBERG.*?\*\*\*",
                     re.I | re.S)
_EXCERPT_MARK = re.compile(r"^\s*(?:#|//)\s*(?:excerpt|note|source|citation)\b.*$",
                           re.I | re.M)


def clean_text(raw: str) -> str:
    """Strip Gutenberg wrappers, comment lines, chapter headings, hard wraps.

    Ported byte-faithfully from the original engine (`saltbrains/corpus.py`,
    `clean_text`). Do not "improve" it: `tests/test_reproduces_measured_run.py`
    checks that it still yields 561 and 1494 sentences and the exact conductance
    values the measured run used. A gentler cleaner gave 582 sentences for Twain and
    a different profile, which would silently stop reproducing the committed run.
    """
    text = raw.replace("\r\n", "\n").replace("\r", "\n")

    m = _PG_START.search(text)
    if m:
        text = text[m.end():]
    m = _PG_END.search(text)
    if m:
        text = text[:m.start()]

    text = _EXCERPT_MARK.sub("", text)

    # Drop transcriber notes, tables of contents, all-caps headings.
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        letters = [c for c in stripped if c.isalpha()]
        if stripped and letters and len(stripped) < 70:
            if sum(c.isupper() for c in letters) / len(letters) > 0.7:
                continue
        if re.match(r"^\s*(CHAPTER|BOOK|PART|SECTION|LETTER|CANTO)\b[\sIVXLCDM0-9.:-]*$",
                    stripped, re.I):
            continue
        if re.match(r"^\s*\[?(?:Transcriber|Illustration|Footnote|Note)[:\]]",
                    stripped, re.I):
            continue
        lines.append(line)
    text = "\n".join(lines)

    # Unwrap paragraphs: single newlines inside a paragraph become spaces.
    text = re.sub(r"\n{2,}", "\n\n\x00", text)
    text = text.replace("\n", " ")
    text = text.replace("\x00", "\n\n")
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"_([^_]{1,60})_", r"\1", text)   # Gutenberg italics
    return text.strip()


def read_sentences(path: Path, min_words: int = 4) -> list[str]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    return [s for s in split_sentences(clean_text(raw))
            if len(s.split()) >= min_words]


def junction_activations(sentences: list[str]) -> tuple[dict, dict]:
    """Mean class probability over sentences — the judge's own training unit."""
    j = judge()
    X = j["embedder"].encode(sentences, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False,
                             batch_size=256)
    probs = j["clf"].predict_proba(X).mean(axis=0)
    by_name = {n: float(p) for n, p in zip(j["names"], probs)}
    activation = {"N1": MEMORY_CONSTANT}
    for name, p in by_name.items():
        activation[JUNCTION_OF[name]] = float(p)
    return by_name, activation


def channel_values(activation: dict[str, float]) -> list[float]:
    """Geometric mean of a channel's two junctions, then normalise by the maximum."""
    v = np.zeros(N_TUBES)
    for i, (_tid, a, b) in enumerate(TUBES):
        v[i] = np.sqrt(max(activation[a], 0.0) * max(activation[b], 0.0))
    if v.max() > 1e-9:
        v = v / v.max()
    return [float(x) for x in v]


def profile(sentences: list[str]) -> dict:
    by_name, activation = junction_activations(sentences)
    j = judge()
    return {
        "n_sentences": len(sentences),
        "junction_probabilities": by_name,
        "junction_activations": activation,
        "channel_ids": list(TUBE_IDS),
        "conductance": channel_values(activation),
        "memory_constant": MEMORY_CONSTANT,
        "judge": {"accuracy": j["accuracy"], "majority_baseline": j["majority"],
                  "classes": j["names"], "embedder": EMBEDDER},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus", action="append", required=True,
                    metavar="NAME=PATH", help="repeatable")
    ap.add_argument("--out", required=True)
    ap.add_argument("--halves", action="store_true",
                    help="also profile odd/even sentences, for gate.py")
    a = ap.parse_args()

    out: dict = {"corpora": {}}
    for spec in a.corpus:
        name, _, p = spec.partition("=")
        path = Path(p).resolve()
        sentences = read_sentences(path)
        record = {
            "path": str(path.relative_to(ROOT)) if ROOT in path.parents else str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "full": profile(sentences),
        }
        if a.halves:
            record["half_odd"] = profile(sentences[0::2])
            record["half_even"] = profile(sentences[1::2])
        out["corpora"][name] = record
        values = [round(x, 3) for x in record["full"]["conductance"]]
        print(f"{name}: {len(sentences)} sentences  {values}", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
