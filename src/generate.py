"""Step 3 — generate the responses. Five arms, one API call each, nothing shared.

| arm                  | the eight numbers it gets                               |
|----------------------|---------------------------------------------------------|
| `twain`              | Twain's profile                                         |
| `martineau`          | Martineau's profile                                     |
| `twain_shuffled`     | Twain's values, moved to other channels (one seeded perm) |
| `martineau_shuffled` | Martineau's values, the SAME permutation                 |
| `uniform`            | 0.50 everywhere — an identical prompt, the floor         |

Everything else is byte-identical across arms: same constitution, same junction
legend, same six questions, same model, same temperature, same word limit.

Two design points that are easy to get wrong:

* One HTTP request per response. The original 2026 run did the same. If you
  generate them inside one agent conversation instead, response 200 is conditioned
  on the previous 199 and the classifier downstream is measuring the conversation,
  not the prompt.

* An agent harness (Claude Code and friends) prepends thousands of tokens of its own
  system prompt. The independent variable here IS the system prompt, so that would
  measure whether eight numbers survive a harness. They do not: a single override
  sentence collapses this effect elsewhere in the project.

Resumable: a row already present in the output file is not requested again.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt import QUESTIONS, TUBE_IDS, build_system_prompt  # noqa: E402

API_URL = "https://api.anthropic.com/v1/messages"

# claude-sonnet-5 rejects `temperature` ("deprecated for this model", HTTP 400) and
# the sampling temperature is part of this design, so the most recent Sonnet that
# still accepts it is used. The July 2026 Sonnet is retired, which is why the number
# this repo produces is NOT comparable to that run's 82.5% — it has its own floor,
# measured by the `uniform` arm in the same run.
MODEL = "claude-sonnet-4-6"
TEMPERATURE = 0.8
MAX_TOKENS = 300

SEED_PERMUTATION = 59500
SEED_ORDER = 59502


def api_key() -> str:
    """ANTHROPIC_API_KEY, or the macOS keychain if that is where you keep it."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key.strip()
    try:
        out = subprocess.run(
            ["security", "find-generic-password", "-s", "ANTHROPIC_API_KEY", "-w"],
            capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("set ANTHROPIC_API_KEY (no key found)") from exc


def build_arms(gate_path: Path, seed: int = SEED_PERMUTATION) -> tuple[dict, list[int]]:
    gate = json.loads(gate_path.read_text())
    twain = list(gate["conductance"]["twain"])
    martineau = list(gate["conductance"]["martineau"])

    rng = random.Random(seed)
    perm = list(range(len(TUBE_IDS)))
    while True:
        rng.shuffle(perm)
        if perm != list(range(len(TUBE_IDS))):
            break

    return {
        "twain": twain,
        "martineau": martineau,
        "twain_shuffled": [twain[i] for i in perm],
        "martineau_shuffled": [martineau[i] for i in perm],
        "uniform": [0.5] * len(TUBE_IDS),
    }, perm


_lock = threading.Lock()
_stats = {"ok": 0, "failed": 0, "retried": 0}


def call(key: str, system: str, question: str) -> tuple[str | None, dict]:
    body = {"model": MODEL, "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
            "system": system, "messages": [{"role": "user", "content": question}]}
    last = ""
    for attempt in range(5):
        request = urllib.request.Request(
            API_URL, data=json.dumps(body).encode(),
            headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.load(response)
            text = "".join(b.get("text", "") for b in payload["content"]).strip()
            if text:
                with _lock:
                    _stats["ok"] += 1
                return text, {"usage": payload.get("usage", {}),
                              "stop_reason": payload.get("stop_reason"),
                              "model": payload.get("model"),
                              "attempts": attempt + 1}
            last = "empty response"
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}: {exc.read()[:200]!r}"
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
        with _lock:
            _stats["retried"] += 1
        time.sleep(2.0 * (attempt + 1))
    with _lock:
        _stats["failed"] += 1
    return None, {"error": last}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gate", required=True, help="gate.json from step 2")
    ap.add_argument("--out", required=True, help="responses.jsonl")
    ap.add_argument("--samples", type=int, default=10, help="per arm per question")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="print the prompts, call nothing")
    ap.add_argument("--seed-permutation", type=int, default=SEED_PERMUTATION,
                    help="which channels the shuffled arms use (run 2 used 59600)")
    ap.add_argument("--seed-order", type=int, default=SEED_ORDER,
                    help="order the requests are issued in (run 2 used 59602)")
    args = ap.parse_args()

    arms, perm = build_arms(Path(args.gate), args.seed_permutation)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    systems = {name: build_system_prompt(values) for name, values in arms.items()}
    prompts_dir = out_path.parent / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    for name, text in systems.items():
        (prompts_dir / f"system_{name}.txt").write_text(text, encoding="utf-8")
    (out_path.parent / "arms.json").write_text(json.dumps({
        "arms": arms, "channel_ids": list(TUBE_IDS), "permutation": perm,
        "model": MODEL, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
        "seed_permutation": args.seed_permutation, "seed_order": args.seed_order,
        "questions": list(QUESTIONS), "samples_per_cell": args.samples,
    }, indent=2) + "\n", encoding="utf-8")

    jobs = [{"arm": arm, "question_index": qi, "question": q, "sample": s}
            for arm in arms
            for qi, q in enumerate(QUESTIONS)
            for s in range(args.samples)]
    random.Random(args.seed_order).shuffle(jobs)

    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("text"):
                    done.add((row["arm"], row["question_index"], row["sample"]))
    jobs = [j for j in jobs
            if (j["arm"], j["question_index"], j["sample"]) not in done]

    print(f"arms: {list(arms)}")
    print(f"permutation: {perm}")
    print(f"to do: {len(jobs)}   already done: {len(done)}   model: {MODEL}")
    if args.dry_run:
        for name, text in systems.items():
            print(f"\n----- system prompt: {name} ({len(text)} bytes) -----\n{text}")
        return 0
    if not jobs:
        print("nothing to do")
        return 0

    key = api_key()
    handle = out_path.open("a", encoding="utf-8")
    write_lock = threading.Lock()

    def work(job):
        text, meta = call(key, systems[job["arm"]], job["question"])
        row = {**job, "text": text, "meta": meta,
               "conductance": arms[job["arm"]], "timestamp": time.time()}
        with write_lock:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(work, jobs), 1):
            if i % 25 == 0:
                print(f"  {i}/{len(jobs)}  ok={_stats['ok']} "
                      f"failed={_stats['failed']} retried={_stats['retried']}  "
                      f"{time.time() - started:.0f}s", flush=True)
    handle.close()
    print(f"done: ok={_stats['ok']} failed={_stats['failed']} "
          f"retried={_stats['retried']} in {time.time() - started:.0f}s -> {out_path}")
    return 0 if _stats["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
