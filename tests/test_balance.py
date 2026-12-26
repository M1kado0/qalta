import unittest
from collections import Counter

from qalta.balance import epoch, plan
from qalta.data import RATE, stretched


class Balance(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "source": "kazmed" if i < 10 else "radio",
                "seconds": 1 + i % 2,
                "split": "train",
                "id": i,
            }
            for i in range(100)
        ]

    def test_shares_by_duration_without_growing_epoch(self):
        rows = epoch(self.rows, 0.25, 0, 1234)
        self.assertEqual(rows, epoch(self.rows, 0.25, 0, 1234))
        self.assertNotEqual(rows, epoch(self.rows, 0.25, 0, 1235))
        times = Counter()
        for row in rows:
            times[row["source"]] += row["seconds"]
        self.assertAlmostEqual(times["kazmed"], 37.5, delta=1)
        self.assertAlmostEqual(sum(times.values()), 150, delta=2)
        self.assertEqual(len({r["id"] for r in rows if r["source"] == "kazmed"}), 10)
        with self.assertRaises(ValueError):
            epoch(self.rows, 0.25, 0.05, 42)
        with self.assertRaises(ValueError):
            epoch(
                self.rows + [{"source": "radio", "seconds": 1, "split": "test"}],
                0.25,
                0,
                42,
            )

    def test_russian_pool_replaces_base_seconds(self):
        pool = [
            {"source": "russian", "seconds": 1, "split": "train"} for _ in range(10)
        ]
        rows = epoch(self.rows + pool, 0.25, 0.05, 1234)
        self.assertAlmostEqual(sum(r["seconds"] for r in rows), 150, delta=2)
        self.assertAlmostEqual(
            sum(r["seconds"] for r in rows if r["source"] == "russian"), 7.5, delta=0.5
        )

    def test_matched_steps_and_packing(self):
        rows = epoch(self.rows, 0.25, 0, 7)
        speeds, batches = plan(rows, 7, cap=10, steps=14)
        self.assertEqual(len(batches), 28)
        self.assertEqual(sorted(i for b in batches for i in b), list(range(len(rows))))
        for batch in batches:
            self.assertLessEqual(
                len(batch) * max(stretched(rows[i], speeds[i]) for i in batch),
                10 * RATE,
            )
        with self.assertRaises(ValueError):
            plan(rows, 7, cap=10, steps=1)
