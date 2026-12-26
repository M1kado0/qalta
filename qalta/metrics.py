"""Corpus rates and paired clip bootstrap for the fixed dev evaluation."""

from collections import Counter

import numpy as np

from .text import edits, normalize


def _index(rows):
    by_id = {}
    for row in rows:
        key = (row["dataset"], row["mode"], row["id"])
        if key in by_id:
            raise ValueError(f"duplicate clip: {key}")
        by_id[key] = row
    if not by_id:
        raise ValueError("empty slice")
    return by_id


def score(rows, baseline=None):
    """Report percentage points. CER includes normalized inter-word spaces."""
    current = _index(rows)
    other = _index(baseline) if baseline is not None else None
    if other is not None and current.keys() != other.keys():
        raise ValueError("different clips or modes")
    counts = []
    for key, row in sorted(current.items()):
        ref, hyp = normalize(row["ref"]), normalize(row["hyp"])
        before = 0
        if other is not None:
            old = other[key]
            if (
                normalize(old["ref"]) != ref
                or old["mixed"] != row["mixed"]
                or old["language"] != row["language"]
            ):
                raise ValueError(f"changed reference or labels: {key}")
            before = edits(ref.split(), normalize(old["hyp"]).split())
        counts.append(
            (
                len(ref.split()),
                edits(ref.split(), hyp.split()),
                len(ref),
                edits(ref, hyp),
                before,
            )
        )
    words, errors, chars, char_errors, previous = np.asarray(counts).T
    if not words.sum():
        raise ValueError("no reference words")
    draws = np.random.default_rng(42).integers(len(rows), size=(2000, len(rows)))

    def rates(values, denominators):
        den = denominators[draws].sum(axis=1)
        samples = values[draws].sum(axis=1)[den > 0] * 100 / den[den > 0]
        return float(100 * values.sum() / denominators.sum()), np.percentile(
            samples, [2.5, 97.5]
        ).tolist()

    result = {
        "clips": len(rows),
        "words": int(words.sum()),
        "errors": int(errors.sum()),
    }
    result["wer"], result["wer_ci95"] = rates(errors, words)
    result["cer"], result["cer_ci95"] = rates(char_errors, chars)
    if other is not None:
        result["baseline_wer"] = float(100 * previous.sum() / words.sum())
        result["delta_wer"], result["delta_wer_ci95"] = rates(errors - previous, words)
    return result


def alignment(ref, hyp):
    """Trace a minimum edit path. Prefer diagonal moves, then deletions."""
    table = [list(range(len(hyp) + 1))]
    for i, word in enumerate(ref, 1):
        last, row = table[-1], [i]
        for j, guess in enumerate(hyp, 1):
            row.append(min(last[j - 1] + (word != guess), last[j] + 1, row[-1] + 1))
        table.append(row)
    i, j = len(ref), len(hyp)
    while i or j:
        if i and j and table[i][j] == table[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i -= 1
            j -= 1
            yield ref[i], hyp[j]
        elif i and table[i][j] == table[i - 1][j] + 1:
            i -= 1
            yield ref[i], ""
        else:
            j -= 1
            yield "", hyp[j]


def diagnose(rows, frequencies, roots):
    """Misses exclude insertions. Letter groups are proxies, not language labels."""
    counts, annotated, examples = Counter(), Counter(), Counter()
    groups = {}
    for row in rows:
        for word, guess in alignment(
            normalize(row["ref"]).split(), normalize(row["hyp"]).split()
        ):
            if not word:
                counts["ins"] += 1
                continue
            if word != guess:
                counts["sub" if guess else "del"] += 1
                examples[word, guess] += 1
            if word in roots:
                root = roots[word]
                if not root or not word.startswith(root) or word == root:
                    raise ValueError(f"expected a proper prefix for {word}")
                if word == guess:
                    annotated["correct"] += 1
                elif not guess:
                    annotated["deleted"] += 1
                else:
                    annotated["suffix" if guess.startswith(root) else "root"] += 1
            letters = "shared"
            if set(word).intersection("әғқңөұүһі"):
                letters = "kk_letters"
            elif set(word).intersection("вфцчщьъэё"):
                letters = "ru_letters"
            n = frequencies.get(word, 0)
            for group in (
                letters,
                "unseen" if not n else "rare" if n <= 5 else "frequent",
            ):
                stats = groups.setdefault(group, {"words": 0, "misses": 0})
                stats["words"] += 1
                stats["misses"] += int(word != guess)
    return {
        "edits": dict(counts),
        "groups": groups,
        "annotated": dict(annotated),
        "top_misses": [
            {"ref": w, "hyp": h, "count": n} for (w, h), n in examples.most_common(20)
        ],
    }
