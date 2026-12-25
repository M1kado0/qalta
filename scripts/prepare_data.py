"""Pack KSC2 and KazMedSpeech into FLAC shards with one index and a BPE tokenizer.

KSC2 is read straight from the downloaded .tar.gz parts, so nothing is unpacked to disk
and the run may start before the last part has arrived.
"""

import argparse
import io
import re
import time
import tarfile
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm
import soundfile as sf

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qalta.data import decode  # noqa: E402
from qalta.text import normalize  # noqa: E402

RATE = 16000
SHARD_BYTES = 1_000_000_000


class Parts(io.RawIOBase):
    """The split archive as one stream; waits for a part that is still downloading."""

    def __init__(self, folder):
        self.paths = [folder / f"ISSAI_KSC2.tar.gz.parta{c}" for c in "abcdefghij"]
        self.file = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.file is None:
                if not self.paths:
                    return 0
                while not self.paths[0].exists():
                    time.sleep(20)
                self.file = open(self.paths.pop(0), "rb")
            n = self.file.readinto(buffer)
            if n:
                return n
            self.file.close()
            self.file = None


def encode(job):
    """16 kHz mono FLAC or WAV passes through untouched; everything else becomes FLAC."""
    key, data, lossless = job
    info = sf.info(io.BytesIO(data))
    ready = info.samplerate == RATE and info.channels == 1 and 0 < info.frames < 1 << 40
    if ready and (info.format == "FLAC" or not lossless):
        return key, data, info.frames / RATE
    audio = decode(data)
    out = io.BytesIO()
    sf.write(out, np.clip(audio, -1.0, 1.0), RATE, format="FLAC", subtype="PCM_16")
    return key, out.getvalue(), len(audio) / RATE


class Shards:
    def __init__(self, folder):
        self.folder, self.number, self.size, self.file = folder, -1, SHARD_BYTES, None
        self.rows = {}

    def add(self, key, data, seconds):
        if self.size >= SHARD_BYTES:
            if self.file:
                self.file.close()
            self.number, self.size = self.number + 1, 0
            self.file = open(self.folder / f"shard-{self.number:03d}.bin", "wb")
        self.rows[key] = (self.number, self.size, len(data), seconds)
        self.file.write(data)
        self.size += len(data)


def jobs_from_kazmed(folder, meta):
    for path in sorted((folder / "recorded").glob("*.parquet")):
        split = path.name.split("-")[0]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                key = f"kazmed/{split}/{len(meta)}"
                meta[key] = (row["transcription"], split, "kazmed",
                             bool(row["is_code_switched_russian"]), row["dominant_language"])
                yield key, row["audio"]["bytes"], split == "train"  # evaluation audio stays as published


def jobs_from_ksc2(folder, texts, limit):
    count = 0
    with tarfile.open(fileobj=io.BufferedReader(Parts(folder), 1 << 22), mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            stem, _, suffix = member.name.rpartition(".")
            # tv_news dev and test files carry the extension twice: 415465.flac.flac and 415465.txt.txt
            stem = re.sub(r"\.(flac|wav|txt)$", "", stem)
            if suffix == "txt":
                texts[stem] = tar.extractfile(member).read().decode("utf-8", "replace")
            elif suffix in ("flac", "wav"):
                yield stem, tar.extractfile(member).read(), stem.split("/")[1] == "Train"
                count += 1
                if limit and count >= limit:
                    return


def run(pool, jobs, shards, label):
    """Keep a bounded number of files in flight; imap would read the whole archive into memory."""
    pending, done, start = deque(), 0, time.time()

    def collect():
        nonlocal done
        try:
            shards.add(*pending.popleft().get())
        except (av.error.FFmpegError, sf.LibsndfileError) as error:
            print(f"skipped a broken file: {error}", flush=True)
        done += 1
        if done % 20000 == 0:
            print(f"{label}: {done} files, {done / (time.time() - start):.0f} per s", flush=True)

    for job in jobs:
        pending.append(pool.apply_async(encode, (job,)))
        if len(pending) >= 512:
            collect()
    while pending:
        collect()
    print(f"{label}: {done} files in {(time.time() - start) / 60:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/shards"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0, help="KSC2 files, for a smoke test")
    parser.add_argument("--skip-kazmed", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    shards, meta, texts = Shards(args.out), {}, {}
    with Pool(args.workers) as pool:
        if not args.skip_kazmed:
            run(pool, jobs_from_kazmed(args.raw / "kazmed", meta), shards, "kazmed")
        run(pool, jobs_from_ksc2(args.raw / "ksc2", texts, args.limit), shards, "ksc2")
    shards.file.close()

    rows, missing = [], 0
    for key, (shard, offset, length, seconds) in shards.rows.items():
        if key in meta:
            text, split, source, switched, language = meta[key]
        elif key in texts:
            _, split, source, _ = key.split("/", 3)  # ISSAI_KSC2/<Split>/<source>/<id>
            text, split, switched, language = texts[key], split.lower(), False, ""
        else:
            missing += 1
            continue
        rows.append(dict(shard=shard, offset=offset, length=length, seconds=seconds, text=normalize(text),
                         split=split, source=source, switched=switched, language=language))
    pq.write_table(pa.Table.from_pylist(rows), args.out / "index.parquet")

    train = [r["text"] for r in rows if r["split"] == "train" and r["text"]]
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(train), model_prefix=str(args.out / "bpe"), vocab_size=1023,
        model_type="bpe", character_coverage=0.9999, minloglevel=2)

    hours = {}
    for r in rows:
        key = (r["split"], r["source"])
        hours[key] = hours.get(key, 0) + r["seconds"] / 3600
    for key, value in sorted(hours.items()):
        print(f"{key[0]:6s} {key[1]:20s} {value:8.1f} h")
    print(f"rows {len(rows)}, audio without text {missing}, shards {shards.number + 1}")


if __name__ == "__main__":
    main()
