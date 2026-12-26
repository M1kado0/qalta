import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from scripts.benchmark import run


class Rescore(unittest.TestCase):
    def test_restored_news_rows_do_not_change_the_pilot_dev_plan(self):
        from types import SimpleNamespace

        from qalta.train import dev_sets

        rows = [
            {"source": "other", "split": "dev", "text": "а", "offset": i}
            for i in range(900)
        ]
        original = dev_sets(SimpleNamespace(rows=rows))
        restored = (
            rows[:100]
            + [{"source": "tv_news", "split": "dev", "text": "а"}]
            + rows[100:]
        )
        self.assertEqual(dev_sets(SimpleNamespace(rows=restored)), original)

    def test_invalid_source_steps_and_input_identity(self):
        from scripts.benchmark import identify, source_metadata

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            path.write_bytes(b"abc")
            digest = identify(path)["sha256"]
            self.assertEqual(
                digest,
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )
            self.assertIsNone(identify(None))
            for step in ("-1", "false", "1.5", '"2"', "null", "41900"):
                path.with_name("run.json").write_text(
                    '{"sha256":"' + digest + '","step":' + step + "}"
                )
                if step in ("null", "41900"):
                    self.assertEqual(
                        source_metadata(path, digest)[0],
                        None if step == "null" else 41900,
                    )
                else:
                    with self.assertRaises(ValueError):
                        source_metadata(path, digest)
            with self.assertRaises(ValueError):
                source_metadata(path, "wrong")

    def test_refuse_existing_output_before_reading_any_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            metadata = folder / "run.json"
            metadata.write_text('{"step":41900}')
            args = Namespace(
                out=folder,
                data=folder / "unavailable",
                predictions=folder / "predictions.jsonl",
            )
            with self.assertRaises(FileExistsError):
                run(args)
            self.assertEqual(metadata.read_text(), '{"step":41900}')
