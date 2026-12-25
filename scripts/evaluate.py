#!/usr/bin/env python
"""Dev WER of a checkpoint in both modes, live chunks and whole recordings, with the averaged weights."""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qalta.data import Corpus  # noqa: E402
from qalta.features import LogMel  # noqa: E402
from qalta.model import Qalta  # noqa: E402
from qalta.train import dev_sets, report  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-seconds", type=float, default=200, help="padded audio per batch")
    parser.add_argument("--modes", nargs="+", default=["live", "whole"], choices=["live", "whole"])
    args = parser.parse_args()
    device = torch.device(args.device)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = Qalta()
    model.load_state_dict(saved["average"])
    model.to(device)
    corpus = Corpus(args.data)
    dev = dev_sets(corpus)
    print(f"step {saved['state']['step']}, {saved['state']['seconds'] / 3600:.0f} audio hours seen; "
          + ", ".join(f"{name} {len(rows)}" for name, rows in dev.items()), flush=True)
    began = time.time()
    for mode in args.modes:
        for line in report(model, corpus, dev, LogMel().to(device), device, args.max_seconds, [mode]):
            print(line, flush=True)
    print(f"took {(time.time() - began) / 60:.1f} min")


if __name__ == "__main__":
    main()
