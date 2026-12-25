"""Training batches are packed by the length the audio has after the speed change."""

import unittest

import numpy as np

from qalta.data import RATE, Utterances, draw_speeds, packed_batches, stretched

ROWS = [{"seconds": 0.5 + (i * 37 % 245) / 10, "text": "а"} for i in range(500)]


class SilentCorpus:
    def audio(self, row):
        return np.zeros(round(row["seconds"] * RATE), np.float32)

    def tokens(self, text):
        return [1]


class PackedBatchesTest(unittest.TestCase):
    def test_every_row_once_and_padded_audio_under_the_cap(self):
        speeds = draw_speeds(len(ROWS), 1)
        plan = packed_batches(ROWS, speeds, 100, 1)
        self.assertEqual(sorted(i for batch in plan for i in batch), list(range(len(ROWS))))
        for batch in plan:
            longest = max(stretched(ROWS[i], speeds[i]) for i in batch)
            self.assertLessEqual(len(batch) * longest, 100 * RATE)

    def test_loader_stretches_by_the_speeds_used_for_packing(self):
        speeds = draw_speeds(len(ROWS), 1)
        self.assertEqual(set(speeds), {0.9, 1.0, 1.1})
        dataset = Utterances(SilentCorpus(), ROWS, True)
        dataset.speeds = speeds
        for i in range(30):
            self.assertEqual(len(dataset[i][0]), stretched(ROWS[i], speeds[i]))


if __name__ == "__main__":
    unittest.main()
