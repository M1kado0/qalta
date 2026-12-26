"""Fixed CPU dev evaluation. Use python -m scripts.benchmark from the project root."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from qalta.data import Corpus, batches
from qalta.features import LogMel
from qalta.metrics import diagnose, score
from qalta.model import Qalta
from qalta.text import normalize
from qalta.train import dev_sets, evaluate

CAP = 200


def manifest(dev, modes):
    for mode in modes:
        for name, rows in dev.items():
            for batch in batches(rows, CAP, 0):
                for i in batch:
                    row = rows[i]
                    yield {
                        "mode": mode,
                        "dataset": name,
                        "id": f"{row['shard']}:{row['offset']}",
                        "ref": row["text"],
                        "mixed": row["switched"],
                        "language": row["language"],
                    }


def decode(checkpoint, corpus, dev, modes, path):
    model = Qalta()
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(saved["average"])
    with path.open("x") as out:
        for mode in modes:
            for name, rows in dev.items():
                refs, hyps, _ = evaluate(
                    model, corpus, rows, LogMel(), torch.device("cpu"), CAP, mode
                )
                plan = manifest({name: rows}, [mode])
                for meta, ref, hyp in zip(plan, refs, hyps, strict=True):
                    if meta["ref"] != ref:
                        raise ValueError("unexpected decode order")
                    print(json.dumps(dict(meta, hyp=hyp), ensure_ascii=False), file=out)
                out.flush()
                print(mode, name, len(refs), flush=True)
    return saved["state"]["step"]


def load(path, expected):
    with path.open() as handle:
        rows = [json.loads(line) for line in handle]
    for row, meta in zip(rows, expected, strict=True):
        if any(row[k] != v for k, v in meta.items()) or not isinstance(row["hyp"], str):
            raise ValueError(f"{path}: expected the fixed dev plan at {meta['id']}")
    return rows


def slices(rows):
    result = {}
    for row in rows:
        name = f"{row['mode']}/{row['dataset']}"
        result.setdefault(name, []).append(row)
        if row["dataset"] == "kazmed-dev":
            label = "mixed" if row["mixed"] else "non_switched"
            result.setdefault(f"{name}/{label}", []).append(row)
    return result


def tiny_baseline(path, groups):
    tiny = json.loads(path.read_text())
    by_ref = {normalize(r["ref"]): r["hyp"] for r in tiny}
    rows = groups["whole/kazmed-dev"]
    if (
        len(by_ref) != len(tiny)
        or len(rows) != len(tiny)
        or set(by_ref) != {r["ref"] for r in rows}
    ):
        raise ValueError(
            "TinyASR comparison needs unique, identical normalized references"
        )
    return slices([dict(r, hyp=by_ref[r["ref"]]) for r in rows])


def identify(path):
    if path is None:
        return None
    with path.open("rb") as source:
        return {
            "path": str(path),
            "sha256": hashlib.file_digest(source, "sha256").hexdigest(),
        }


def source_metadata(path, digest):
    source = path.with_name("run.json")
    if not source.exists():
        return None, None
    prior = json.loads(source.read_text())
    if prior["sha256"] != digest:
        raise ValueError("prediction digest differs from the source run")
    step = prior["step"]
    if step is not None and (type(step) is not int or step < 0):
        raise ValueError("expected a nonnegative integer checkpoint step or null")
    return step, prior.get("checkpoint")


def run(args):
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    corpus = Corpus(args.data)
    dev = dev_sets(corpus)
    modes = ["whole", "live"]
    expected = list(manifest(dev, modes))
    path = args.predictions or out / "predictions.jsonl"
    if args.checkpoint:
        checkpoint = identify(args.checkpoint)
        step = decode(args.checkpoint, corpus, dev, modes, path)
    digest = identify(path)["sha256"]
    if args.predictions:
        step, checkpoint = source_metadata(path, digest)
    groups = slices(load(path, expected))
    for mode in modes:
        for key, n in [
            ("kazmed-dev", 645),
            ("kazmed-dev/mixed", 310),
            ("ksc2-dev", 500),
        ]:
            if len(groups[f"{mode}/{key}"]) != n:
                raise ValueError(f"unexpected dev size: {key}")
    baseline = {}
    if args.baseline:
        baseline = slices(load(args.baseline, expected))
    elif args.tiny:
        baseline = tiny_baseline(args.tiny, groups)
    roots = json.loads(args.roots.read_text()) if args.roots else {}
    frequencies = Counter(
        w for row in corpus.training_rows() for w in row["text"].split()
    )
    metrics, errors = {}, {}
    for label, rows in groups.items():
        metrics[label] = score(rows, baseline.get(label))
        errors[label] = diagnose(rows, frequencies, roots)
        if label in baseline:
            errors[label]["baseline"] = diagnose(baseline[label], frequencies, roots)
        if sum(errors[label]["edits"].values()) != metrics[label]["errors"]:
            raise ValueError(f"edit count mismatch: {label}")
        print(
            label,
            f"WER {metrics[label]['wer']:.3f}, CER {metrics[label]['cer']:.3f}",
            flush=True,
        )
    metadata = {
        "step": step,
        "checkpoint": checkpoint,
        "step_source": "unknown"
        if step is None
        else ("source_report" if args.predictions else "checkpoint"),
        "roots": identify(args.roots),
        "baseline_input": identify(args.baseline or args.tiny),
        "predictions": str(path),
        "sha256": digest,
        "cap": CAP,
        "baseline": str(args.baseline or args.tiny or ""),
        "bootstrap_clips": 2000,
        "seed": 42,
    }
    for name, value in [
        ("metrics", metrics),
        ("error_analysis", errors),
        ("run", metadata),
    ]:
        (out / f"{name}.json").write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--predictions", type=Path)
    control = parser.add_mutually_exclusive_group()
    control.add_argument(
        "--baseline", type=Path, help="another fixed-plan predictions.jsonl"
    )
    control.add_argument(
        "--tiny", type=Path, help="TinyASR beam 1 KazMed dev JSON, whole only"
    )
    parser.add_argument("--data", type=Path, default=Path("data/shards"))
    parser.add_argument(
        "--out", type=Path, required=True, help="new directory, including for rescoring"
    )
    parser.add_argument(
        "--roots", type=Path, help="JSON mapping reviewed inflected forms to stems"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
