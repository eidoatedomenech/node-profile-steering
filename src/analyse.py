"""Step 4 — can a blind classifier tell the arms apart, on a question it never saw?

The classifier sees only the generated text. Not the arm name, not the eight
numbers, not the author. Texts are embedded with all-MiniLM-L6-v2 and a logistic
regression is fitted.

Validation is LEAVE ONE QUESTION OUT: train on five questions, test on the sixth,
rotate. So the reported accuracy is accuracy on a question the classifier has never
seen — which is the strict form of "regardless of what the room contains".

What gets measured, and why each one is here:

  floor        uniform arm split by sample parity. Both halves come from a
               byte-identical prompt, so anything above chance here means the
               procedure invents signal. If the floor fails, the headline is void.
  headline     twain vs martineau. Threshold 0.70 and a one-sided binomial test.
  permutation  labels shuffled within each question, 200 draws, same n as the
               headline. Gives the null at the exact sample size.
  shuffled     twain_shuffled vs martineau_shuffled. No threshold — reported.
               If this is close to the headline, what steers is the SHAPE of the
               profile, not which channel holds which value. (It is close.)
  length       the obvious attack: maybe the classifier is only counting words.
               Fitted on word count alone, and on three shape features.
"""

from __future__ import annotations

import argparse
import json
import re
from math import comb
from pathlib import Path

import numpy as np

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 59503
PERMUTATIONS = 200
FLOOR_MAX = 0.60
HEADLINE_MIN = 0.70


def binomial_p_at_least(k: int, n: int, p: float = 0.5) -> float:
    return float(sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def embed(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDER, device="cpu")
    return model.encode(texts, convert_to_numpy=True, normalize_embeddings=True,
                        show_progress_bar=False, batch_size=128)


def leave_one_question_out(X, y, question, seed: int = SEED) -> dict:
    from sklearn.linear_model import LogisticRegression
    per_question, correct, total = {}, 0, 0
    for qi in sorted(set(question.tolist())):
        train, test = question != qi, question == qi
        if len(set(y[train].tolist())) < 2 or test.sum() == 0:
            continue
        clf = LogisticRegression(max_iter=4000, random_state=seed)
        clf.fit(X[train], y[train])
        hits = int((clf.predict(X[test]) == y[test]).sum())
        per_question[int(qi)] = {"n": int(test.sum()), "correct": hits,
                                 "accuracy": hits / int(test.sum())}
        correct += hits
        total += int(test.sum())
    return {"n": total, "correct": correct,
            "accuracy": correct / total if total else float("nan"),
            "per_question": per_question}


def load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("text"):
                rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--responses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED,
                    help="classifier and permutation seed (run 2 used 59603)")
    args = ap.parse_args()
    seed = args.seed

    rows = load(Path(args.responses))
    vectors = embed([r["text"] for r in rows])
    index = {id(r): i for i, r in enumerate(rows)}

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["arm"]] = counts.get(r["arm"], 0) + 1
    print("responses per arm:", counts)

    def subset(arm_a: str, arm_b: str):
        chosen = [r for r in rows if r["arm"] in (arm_a, arm_b)]
        X = vectors[[index[id(r)] for r in chosen]]
        y = np.array([0 if r["arm"] == arm_a else 1 for r in chosen])
        q = np.array([r["question_index"] for r in chosen])
        return X, y, q, chosen

    report: dict = {"responses_per_arm": counts, "seed": seed,
                    "permutations": PERMUTATIONS, "embedder": EMBEDDER,
                    "measurements": {}}

    # floor: an identical prompt, split arbitrarily
    uniform = [r for r in rows if r["arm"] == "uniform"]
    Xu = vectors[[index[id(r)] for r in uniform]]
    yu = np.array([r["sample"] % 2 for r in uniform])
    qu = np.array([r["question_index"] for r in uniform])
    floor = leave_one_question_out(Xu, yu, qu, seed)
    floor.update(threshold=FLOOR_MAX, direction="lower is better",
                 verdict="PASS" if floor["accuracy"] <= FLOOR_MAX else "FAIL")
    report["measurements"]["floor_identical_prompt"] = floor
    print(f"floor        uniform odd vs even : {floor['accuracy']:.4f} "
          f"({floor['correct']}/{floor['n']})  <= {FLOOR_MAX}  -> {floor['verdict']}")

    # headline
    X, y, q, _ = subset("twain", "martineau")
    headline = leave_one_question_out(X, y, q, seed)
    headline["binomial_p"] = binomial_p_at_least(headline["correct"], headline["n"])
    headline.update(threshold=HEADLINE_MIN, direction="higher is better")
    headline["verdict"] = ("PASS" if headline["accuracy"] >= HEADLINE_MIN
                           and headline["binomial_p"] < 0.05 else "FAIL")
    if floor["verdict"] == "FAIL":
        headline["verdict"] = "VOID (floor failed)"
    report["measurements"]["headline_twain_vs_martineau"] = headline
    print(f"headline     twain vs martineau  : {headline['accuracy']:.4f} "
          f"({headline['correct']}/{headline['n']})  p={headline['binomial_p']:.3g}"
          f"  >= {HEADLINE_MIN}  -> {headline['verdict']}")

    # permutation null at the headline's own n
    rng = np.random.default_rng(seed)
    accuracies = []
    for _ in range(PERMUTATIONS):
        shuffled = y.copy()
        for qi in sorted(set(q.tolist())):
            idx = np.flatnonzero(q == qi)
            shuffled[idx] = rng.permutation(y[idx])
        accuracies.append(leave_one_question_out(X, shuffled, q, seed)["accuracy"])
    accuracies = np.asarray(accuracies)
    empirical_p = float((accuracies >= headline["accuracy"]).sum() + 1) / (PERMUTATIONS + 1)
    report["measurements"]["permutation_null"] = {
        "draws": PERMUTATIONS, "mean": float(accuracies.mean()),
        "sd": float(accuracies.std()), "p95": float(np.percentile(accuracies, 95)),
        "max": float(accuracies.max()), "empirical_p_of_headline": empirical_p,
        "verdict": "PASS" if empirical_p < 0.05 else "FAIL",
    }
    print(f"permutation  null, {PERMUTATIONS} draws      : mean={accuracies.mean():.4f} "
          f"sd={accuracies.std():.4f} max={accuracies.max():.4f}  p={empirical_p:.4g}")

    # shuffled channels: does the topology matter?
    Xs, ys, qs, _ = subset("twain_shuffled", "martineau_shuffled")
    shuffled_arms = leave_one_question_out(Xs, ys, qs, seed)
    shuffled_arms["binomial_p"] = binomial_p_at_least(shuffled_arms["correct"],
                                                      shuffled_arms["n"])
    shuffled_arms["cost_of_destroying_topology"] = (headline["accuracy"]
                                                    - shuffled_arms["accuracy"])
    report["measurements"]["shuffled_channels"] = shuffled_arms
    print(f"shuffled     same values, moved  : {shuffled_arms['accuracy']:.4f} "
          f"({shuffled_arms['correct']}/{shuffled_arms['n']})  "
          f"topology is worth {shuffled_arms['cost_of_destroying_topology']:+.4f}")

    # length and shape baselines
    def features(chosen):
        return np.array([[len(re.findall(r"\w+", r["text"])), len(r["text"]),
                          len(re.split(r"(?<=[.!?])\s+", r["text"].strip()))]
                         for r in chosen], dtype=float)

    baselines = {}
    for tag, pair in (("headline", ("twain", "martineau")),
                      ("shuffled", ("twain_shuffled", "martineau_shuffled"))):
        _, yb, qb, chosen = subset(*pair)
        F = features(chosen)
        baselines[tag] = {
            "word_count_only": leave_one_question_out(F[:, :1], yb, qb, seed)["accuracy"],
            "three_shape_features": leave_one_question_out(F, yb, qb, seed)["accuracy"],
        }
        print(f"length       {tag:<19}: word count only "
              f"{baselines[tag]['word_count_only']:.4f}, "
              f"shape {baselines[tag]['three_shape_features']:.4f}")
    report["measurements"]["length_baselines"] = baselines

    # each arm against the identical-prompt arm, for information
    informative = {}
    for arm in ("twain", "martineau", "twain_shuffled", "martineau_shuffled"):
        Xe, ye, qe, _ = subset(arm, "uniform")
        r = leave_one_question_out(Xe, ye, qe, seed)
        r["binomial_p"] = binomial_p_at_least(r["correct"], r["n"])
        informative[f"{arm}_vs_uniform"] = r
        print(f"  info       {arm:<19}: vs uniform {r['accuracy']:.4f} "
              f"p={r['binomial_p']:.3g}")
    report["measurements"]["each_arm_vs_uniform"] = informative

    # word counts per arm, and what the run cost
    words = {}
    for arm in counts:
        w = [len(re.findall(r"\w+", r["text"])) for r in rows if r["arm"] == arm]
        words[arm] = {"n": len(w), "mean_words": float(np.mean(w)),
                      "sd": float(np.std(w))}
    report["words_per_arm"] = words
    print("mean words per arm:",
          {k: round(v["mean_words"], 1) for k, v in words.items()})

    tokens_in = sum(r["meta"].get("usage", {}).get("input_tokens", 0) for r in rows)
    tokens_out = sum(r["meta"].get("usage", {}).get("output_tokens", 0) for r in rows)
    report["tokens"] = {"input": tokens_in, "output": tokens_out, "calls": len(rows)}
    print(f"tokens: input={tokens_in} output={tokens_out} over {len(rows)} calls")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
