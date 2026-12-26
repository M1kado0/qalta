"""Release boundaries. Tests use temporary public assets, never training audio."""

import ast
import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Release(unittest.TestCase):
    def test_checkpoint_commands_request_weights_only(self):
        for name in (
            "qalta/train.py",
            "scripts/evaluate.py",
            "scripts/export.py",
            "scripts/benchmark.py",
        ):
            with self.subTest(name=name):
                tree = ast.parse((ROOT / name).read_text())
                calls = [
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and ast.unparse(node.func) == "torch.load"
                ]
                self.assertTrue(calls)
                for call in calls:
                    options = {k.arg: k.value for k in call.keywords}
                    self.assertIs(ast.literal_eval(options["weights_only"]), True)

    def test_missing_notice_creates_no_output(self):
        from unittest.mock import patch

        from scripts.build_release import build

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "candidate"
            with (
                patch("scripts.build_release.NOTICES", Path(tmp)),
                self.assertRaises(FileNotFoundError),
            ):
                build(output)
            self.assertFalse(output.exists())

    @unittest.skipUnless(
        (ROOT / "web/model/qalta.int4").is_file()
        and (ROOT / "web/notices/LICENSE").is_file(),
        "needs local release assets",
    )
    def test_only_public_files_and_matching_checksums(self):
        from scripts.build_release import build

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "candidate"
            build(output)
            site = output / "site"
            archive = output / "qalta-0.1.0-int4.zip"
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(
                    set(z.namelist()),
                    {
                        "qalta.int4",
                        "tokens.txt",
                        "MODEL_CARD.md",
                        "LICENSE",
                        "NOTICE",
                        "SHA256SUMS",
                    },
                )
                for line in z.read("SHA256SUMS").decode().splitlines():
                    digest, name = line.split("  ")
                    self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(), digest)
                for name in ("tokens.txt", "qalta.int4"):
                    self.assertEqual(z.read(name), (site / "model" / name).read_bytes())
            self.assertEqual(
                {f.name for f in (site / "model").iterdir()},
                {"tokens.txt", "qalta.int4"},
            )
            self.assertFalse(
                any(
                    f.suffix in {".wav", ".pt", ".log", ".jsonl"}
                    for f in site.rglob("*")
                )
            )
            self.assertTrue((site / "index.html").is_file())
            self.assertEqual(
                (output / "SHA256SUMS").read_text().split()[0],
                hashlib.sha256(archive.read_bytes()).hexdigest(),
            )
            with self.assertRaises(FileExistsError):
                build(output)
