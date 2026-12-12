"""Draw each author's node graph: six primitives, eight channels, conductance as width.

    python src/figure.py --gate results/run1/gate.json --out results/run1/brains.png

Node positions and the overall look follow the project's existing topology plots, so
the two sit side by side. Edge width and darkness both track conductance; the number
on each edge is the value that went into the prompt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt import NODES, TUBES  # noqa: E402

# Same layout as the project's earlier topology figures.
POSITIONS = {
    "N1": (0.00, 1.00),
    "N2": (-1.00, 0.45),
    "N6": (1.00, 0.45),
    "N3": (-1.00, -0.60),
    "N5": (1.00, -0.60),
    "N4": (-0.10, -1.15),
}
NODE_RADIUS = 0.22


def draw(ax, title: str, values: dict[str, float]) -> None:
    for tid, a, b in TUBES:
        v = values[tid]
        (x1, y1), (x2, y2) = POSITIONS[a], POSITIONS[b]
        ax.plot([x1, x2], [y1, y2],
                linewidth=0.8 + 6.2 * v,
                color=str(max(0.12, 0.88 - 0.78 * v)),
                solid_capstyle="round", zorder=1)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, f"{v:.2f}",
                ha="center", va="center", fontsize=8, zorder=3,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                          edgecolor="none", alpha=0.92))

    for node, (x, y) in POSITIONS.items():
        ax.add_patch(plt.Circle((x, y), NODE_RADIUS, facecolor="white",
                                edgecolor="black", linewidth=1.1, zorder=4))
        ax.text(x, y, f"{node}\n{NODES[node]}", ha="center", va="center",
                fontsize=8, zorder=5)

    ax.set_title(title, fontsize=11, pad=10)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.6, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")


def summarise(values: list[float]) -> str:
    mean = sum(values) / len(values)
    wide_open = sum(1 for v in values if v >= 0.75)
    faint = sum(1 for v in values if 0.25 <= v < 0.5)
    return f"mean {mean:.2f}   {wide_open} of 8 wide open   {faint} faint"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gate", default="results/run1/gate.json")
    ap.add_argument("--out", default="results/run1/brains.png")
    ap.add_argument("--dpi", type=int, default=160)
    args = ap.parse_args()

    gate = json.loads(Path(args.gate).read_text())
    ids = gate["conductance"]["channel_ids"]
    authors = [k for k in gate["conductance"] if k != "channel_ids"]

    fig, axes = plt.subplots(1, len(authors), figsize=(5.2 * len(authors), 5.4))
    if len(authors) == 1:
        axes = [axes]
    for ax, author in zip(axes, authors):
        values = gate["conductance"][author]
        draw(ax, f"{author.capitalize()}\n{summarise(values)}",
             dict(zip(ids, values)))

    fig.tight_layout(pad=1.6)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, facecolor="white")
    print(f"wrote {args.out}")
    for author in authors:
        print(f"  {author}: {summarise(gate['conductance'][author])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
