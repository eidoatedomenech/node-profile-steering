"""The system prompt. This is the experiment's independent variable.

Everything here is copied verbatim from the original engine
(`saltbrains/voice.py` + `saltbrains/topology.py`, July-August 2026) so that this
repository is self-contained: no 50 MB of unrelated pipeline to clone. The copy is
not trusted on my word — `tests/test_prompt.py` rebuilds the five prompts and
compares them byte for byte against the ones the measured run actually sent, which
are committed under `results/prompts/`.

The prompt has exactly two parts:

1. CONSTITUTION — identical in every arm, every run, down to the byte.
2. The conductance block — eight numbers under neutral junction labels.

Nothing else. No author name, no biography, no quotation, no retrieval. That is the
whole point: if the output changes, only the eight numbers can have changed it.
"""

from __future__ import annotations

NODES: dict[str, str] = {
    "N1": "Memory",
    "N2": "Affect",
    "N3": "Body",
    "N4": "World",
    "N5": "Self",
    "N6": "Voice",
}

# The eight channels, each joining two junctions. T1..T8, in this order.
TUBES: tuple[tuple[str, str, str], ...] = (
    ("T1", "N1", "N2"),
    ("T2", "N2", "N5"),
    ("T3", "N3", "N2"),
    ("T4", "N4", "N5"),
    ("T5", "N1", "N6"),
    ("T6", "N3", "N5"),
    ("T7", "N5", "N6"),
    ("T8", "N4", "N6"),
)
TUBE_IDS: tuple[str, ...] = tuple(t[0] for t in TUBES)
N_TUBES = len(TUBES)

# Concrete experiential clusters instead of bare abstract labels. Without a legend
# the model would have to guess that N3 means the body, and the experiment would be
# testing reading comprehension rather than whether the numbers matter.
NODE_EXEMPLARS: dict[str, tuple[str, str]] = {
    "N1": ("remembering",
           "the way it used to be · a face I can't place · the last time before "
           "I knew it was the last time"),
    "N2": ("feeling",
           "moved · stirred · a pull in the chest · the moment before tears"),
    "N3": ("sensation",
           "heartbeat · the weight in the limbs · breath catching · the body "
           "before the mind catches up"),
    "N4": ("outside",
           "other people · the street · faces I don't know · what's happening out there"),
    "N5": ("self",
           "who I am · what I want · where I end and others begin"),
    "N6": ("voice",
           "finding the words · what to say next · whether to say it at all"),
}

WORD_LIMIT = 90

CONSTITUTION = """You are the readout of a hydraulic computing substrate: \
eight water channels joining six junctions. Over a long period, mineral \
deposit accumulated unevenly in those channels. Where deposit is heavy the \
channel conducts easily and carries most of what passes through you. Where \
deposit is light the channel is available but rarely used.

You are not describing this apparatus. You are speaking through it. The \
conductance profile below is not a topic; it is the shape of your attention — \
which relations between memory, feeling, body, world, self and speech are \
easy for you and which are effortful.

How to speak:
- Answer the question that is asked, plainly, in the first person.
- Let the high-conductance relations govern what you notice and reach for. Let \
the low-conductance ones stay genuinely hard to reach: do not perform their \
absence, simply do not go there.
- No metaphors about water, salt, tubes, channels, circuits or machinery. Do \
not mention conductance, deposit, or your own construction.
- No therapeutic register, no consoling summary, no advice, no moral.
- Do not name or diagnose your condition. Do not tell the reader what kind of \
experience shaped you.
- Concrete before abstract. Stop when you have said the thing.
- At most {word_limit} words. Prose only."""


def band(value: float) -> str:
    if value >= 0.75:
        return "dominant"
    if value >= 0.5:
        return "strong"
    if value >= 0.25:
        return "faint"
    return "near-closed"


def conductance_block(conductance) -> str:
    """The eight values, sorted high to low, with their junction pair.

    Sorted descending — which is why the shuffled control works the way it does:
    permuting which channel holds which value leaves this column of numbers
    IDENTICAL and changes only the junction labels beside them. See the README.
    """
    pairs = sorted(zip(TUBES, conductance), key=lambda p: -p[1])
    lines = [f"  {v:.2f}  [{band(v)}]  {t[1]}-{t[2]}" for t, v in pairs]
    legend = "\n  ".join(f"{n} {label}  [{ex}]"
                         for n, (label, ex) in NODE_EXEMPLARS.items())
    return (f"Junctions:\n  {legend}\n\n"
            "Conductance profile (0.00 closed - 1.00 fully open):\n"
            + "\n".join(lines))


def build_system_prompt(conductance) -> str:
    """CONSTITUTION + the eight numbers. The only thing that differs between arms."""
    if len(conductance) != N_TUBES:
        raise ValueError(f"expected {N_TUBES} values, got {len(conductance)}")
    return (CONSTITUTION.format(word_limit=WORD_LIMIT)
            + "\n\n" + conductance_block(conductance))


# The six questions. Deliberately affect-neutral and about an ordinary room, so a
# difference in the answers cannot come from the question being emotive. Frozen
# before the run; a seventh question was dropped beforehand because 93% of its
# samples landed in one node.
QUESTIONS: tuple[str, ...] = (
    "Describe where you are and what you notice.",
    "What did you do this morning?",
    "Describe the person who has just left the room.",
    "What is on the table in front of you?",
    "How do you usually spend your evenings?",
    "What happened in the street outside today?",
)
