"""CPU planning for matched two-rank data mixtures. No changes to the live trainer."""

import heapq
import math
import random

from .data import RATE, draw_speeds, packed_batches, stretched


def _sample(pool, target, rng):
    """Shuffle without replacement per pass. Choose the nearer endpoint at the last clip."""
    if target and not pool:
        raise ValueError("requested source missing from the training index")
    remaining = target
    while remaining > 0:
        rng.shuffle(pool)
        for row in pool:
            seconds = row["seconds"]
            if remaining <= seconds / 2:
                return
            yield row
            remaining -= seconds
            if remaining <= 0:
                return


def epoch(rows, kazmed, russian, seed):
    """Sample in original seconds. External Russian data must be tagged source=russian."""
    if not (0 <= kazmed <= 1 and 0 <= russian <= 1 - kazmed):
        raise ValueError("invalid source shares")
    pools = {"ksc2": [], "kazmed": [], "russian": []}
    for row in rows:
        if row["split"] != "train" or not 0 < row["seconds"] < math.inf:
            raise ValueError("expected positive training durations only")
        source = row["source"]
        pools[source if source in pools else "ksc2"].append(row)
    duration = math.fsum(
        r["seconds"] for name in ("ksc2", "kazmed") for r in pools[name]
    )
    if not duration:
        raise ValueError("missing base corpus")
    selected = []
    for name, share in [
        ("ksc2", 1 - kazmed - russian),
        ("kazmed", kazmed),
        ("russian", russian),
    ]:
        selected.extend(
            _sample(pools[name], duration * share, random.Random(f"{seed}:{name}"))
        )
    return selected


def plan(rows, seed, cap=736, steps=None):
    """Split large batches to match both ranks' step counts without dropping clips."""
    speeds = draw_speeds(len(rows), seed)
    batches = packed_batches(rows, speeds, cap, seed)
    target = 2 * (steps if steps is not None else (len(batches) + 1) // 2)
    if not batches or not len(batches) <= target <= len(rows):
        raise ValueError("choose a common step count that fits both arms")
    if any(stretched(row, v) > cap * RATE for row, v in zip(rows, speeds, strict=True)):
        raise ValueError("one clip exceeds the cap")
    if target > len(batches):
        heap = [(-len(b), b) for b in batches]
        heapq.heapify(heap)
        while len(heap) < target:
            _, batch = heapq.heappop(heap)
            middle = len(batch) // 2
            for part in (batch[:middle], batch[middle:]):
                heapq.heappush(heap, (-len(part), part))
        batches = [b for _, b in heap]
        random.Random(seed).shuffle(batches)
    return speeds, batches
