"""Transcript normalisation (the KazMedSpeech kk-v1 rules) and word error counts."""

import re
import unicodedata


def normalize(text):
    text = unicodedata.normalize("NFC", text).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", text).replace("_", " ").split())


def edits(ref, hyp):
    """Levenshtein distance between two sequences."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        previous, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (r != h))
    return row[-1]


def wer(refs, hyps):
    words = errors = 0
    for ref, hyp in zip(refs, hyps):
        ref, hyp = ref.split(), hyp.split()
        words += len(ref)
        errors += edits(ref, hyp)
    return 100.0 * errors / max(words, 1)
