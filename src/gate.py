"""Step 2 — the gate that decides whether it is worth spending money.

Before generating a single response, the two profiles must be further apart from
each other than two halves of the SAME corpus are from each other. If they are not,
the experiment is not run: it would answer "the two authors are indistinguishable"
because of a blunt instrument rather than because of the world. That exact failure
happened in an earlier run of this project, where all four authors came out with the
same profile and nobody had a gate to catch it.

    ratio = MAE(twain, martineau) / worst MAE(odd half, even half of one author)

Threshold 3.0, fixed before the first run. Exit code 2 if it fails, so `make` stops.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

THRESHOLD = 3.0


def mae(a, b) -> float:
    return float(np.abs(np.asarray(a) - np.asarray(b)).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--profiles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--a", default="twain")
    ap.add_argument("--b", default="martineau")
    args = ap.parse_args()

    data = json.loads(Path(args.profiles).read_text())["corpora"]
    names = (args.a, args.b)
    full = {n: data[n]["full"]["conductance"] for n in names}

    between = mae(full[args.a], full[args.b])
    within = {n: mae(data[n]["half_odd"]["conductance"],
                     data[n]["half_even"]["conductance"]) for n in names}
    worst_within = max(within.values())
    ratio = between / worst_within if worst_within > 0 else float("inf")
    passed = ratio >= THRESHOLD

    ids = data[args.a]["full"]["channel_ids"]
    order = {n: [ids[i] for i in np.argsort(-np.asarray(full[n]))] for n in names}

    result = {
        "threshold": THRESHOLD,
        "mae_between_authors": between,
        "mae_within_author": within,
        "mae_within_worst": worst_within,
        "ratio": ratio,
        "verdict": "PASS" if passed else "FAIL",
        "conductance": {**full, "channel_ids": ids},
        "channel_order": order,
        "junction_probabilities": {n: data[n]["full"]["junction_probabilities"]
                                   for n in names},
        "n_sentences": {n: data[n]["full"]["n_sentences"] for n in names},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"between authors      {between:.4f}")
    for n, v in within.items():
        print(f"within {n:<14} {v:.4f}")
    print(f"ratio {ratio:.2f}  (threshold >= {THRESHOLD})  -> {result['verdict']}")
    for n in names:
        print(f"{n:<12} channel order: {order[n]}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
