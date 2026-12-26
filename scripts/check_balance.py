"""Preview a pair of training plans from the local index. No GPU or audio decoding."""

import argparse
import json
from collections import Counter

from qalta.balance import epoch, plan
from qalta.data import RATE, Corpus, stretched


def measure(rows, seed, steps):
    speeds, batches = plan(rows, seed, steps=steps)
    covered = bytearray(len(rows))
    times = Counter()
    rank_seconds = [0.0, 0.0]
    useful = padded = 0
    for j, batch in enumerate(batches):
        width = 0
        for i in batch:
            if covered[i]:
                raise ValueError("duplicate occurrence in DDP plan")
            covered[i] = 1
            row = rows[i]
            n = stretched(row, speeds[i])
            width = max(width, n)
            useful += n
            seconds = row["seconds"]
            rank_seconds[j % 2] += seconds
            source = row["source"]
            times[source if source in ("kazmed", "russian") else "ksc2"] += seconds
            if source == "kazmed" and row["switched"]:
                times["flagged"] += seconds
        if width * len(batch) > 736 * RATE:
            raise ValueError("padded cap exceeded")
        padded += len(batch) * width
    if not all(covered):
        raise ValueError("lost occurrences")
    total = sum(rank_seconds)
    return {
        "steps": steps,
        "rows": len(rows),
        "unique": len({(r["shard"], r["offset"]) for r in rows}),
        "hours": total / 3600,
        "by_rank_seconds": rank_seconds,
        "padding": 1 - useful / padded,
        "shares": {k: v / total for k, v in times.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/shards")
    parser.add_argument("--kazmed", type=float, default=0.25)
    parser.add_argument("--russian", type=float, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    rows = Corpus(args.data).training_rows()
    baseline = [r for r in rows if r["source"] != "russian"]
    treatment = epoch(rows, args.kazmed, args.russian, args.seed)
    steps = max(len(plan(arm, args.seed)[1]) // 2 for arm in (baseline, treatment))
    report = {
        "seed": args.seed,
        "baseline": measure(baseline, args.seed, steps),
        "treatment": measure(treatment, args.seed, steps),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
