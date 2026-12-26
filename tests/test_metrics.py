import unittest

from qalta.metrics import diagnose, score


def clip(key, ref, hyp):
    return {
        "id": key,
        "ref": ref,
        "hyp": hyp,
        "mode": "whole",
        "dataset": "kazmed-dev",
        "mixed": True,
        "language": "Kazakh",
    }


class Scores(unittest.TestCase):
    def test_alignment_and_annotated_endings(self):
        rows = [
            clip("a", "пациенттерге", "пациенттер"),
            clip("b", "пациенттерге", "проценттерге"),
            clip("c", "дәрі", ""),
            clip("d", "ал", "ал ол"),
        ]
        result = diagnose(rows, {"дәрі": 3, "ал": 100}, {"пациенттерге": "пациент"})
        self.assertEqual(result["edits"], {"sub": 2, "del": 1, "ins": 1})
        self.assertEqual(result["annotated"], {"suffix": 1, "root": 1})
        self.assertEqual(result["groups"]["unseen"], {"words": 2, "misses": 2})
        self.assertEqual(result["groups"]["rare"], {"words": 1, "misses": 1})
        self.assertEqual(diagnose(rows, {}, {})["annotated"], {})

    def test_corpus_rates_and_matched_resampling(self):
        a = [clip("a", "ал", ""), clip("b", "а б в", "а б в")]
        b = [clip("b", "а б в", "а б в"), clip("a", "ал", "Ал!")]
        result = score(b, a)
        self.assertEqual(result["wer"], 0)
        self.assertEqual(result["baseline_wer"], 25)
        self.assertEqual(result["delta_wer"], -25)
        self.assertEqual(result["delta_wer_ci95"], [-100, 0])
        self.assertAlmostEqual(score(a)["cer"], 200 / 7)
        self.assertEqual(score(a, a)["delta_wer_ci95"], [0, 0])
        for invalid in (
            a[:1],
            a + a,
            [a[0], dict(a[1], ref="д")],
            [dict(x, mode="live") for x in a],
        ):
            with self.assertRaises(ValueError):
                score(b, invalid)
