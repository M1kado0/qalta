#!/usr/bin/env python
"""Audio of a few dev clips and what the Python runner reads in them, for check.mjs to compare with.

    python web/test/fixtures.py --data data/shards --export export
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from export import Runner, decode, unpacked  # noqa: E402
from qalta.data import Corpus  # noqa: E402
from qalta.features import LogMel  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--export", type=Path, required=True, help="folder written by scripts/export.py")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "web-check")
    parser.add_argument("--clips", type=int, default=30)
    parser.add_argument("--precision", default="int4", choices=["int4", "int8", "fp32"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(args.data)
    rows = [r for r in corpus.rows if r["split"] == "dev" and r["source"] == "kazmed"][:args.clips]
    folder = tempfile.TemporaryDirectory()
    model = unpacked(args.export / "qalta.int4", Path(folder.name)) if args.precision == "int4" \
        else args.export / f"qalta.{args.precision}.onnx"
    run, logmel, clips = Runner(model), LogMel(), []
    for i, row in enumerate(rows):
        audio = np.array(corpus.audio(row), np.float32)
        features = logmel(torch.from_numpy(audio)[None], torch.tensor([len(audio)]))[0][0].numpy()
        audio.tofile(args.out / f"{i}.f32")
        clips.append({"file": f"{i}.f32", "seconds": len(audio) / 16000, "text": decode(corpus, run(features)),
                      "reference": row["text"], "mixed": bool(row["switched"])})
    (args.out / "clips.json").write_text(json.dumps(clips, ensure_ascii=False, indent=1))
    print(f"{len(clips)} clips, {sum(c['seconds'] for c in clips):.0f} s of audio in {args.out}")


if __name__ == "__main__":
    main()
