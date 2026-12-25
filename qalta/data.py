"""Read utterances from the audio shards and group them into batches by padded duration."""

import io
import math
import mmap
import random
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
import soundfile as sf
import torch

RATE = 16000
MIN_SECONDS, MAX_SECONDS = 0.5, 25.0


def decode(blob):
    """Audio bytes to 16 kHz mono float32."""
    try:  # the shards hold 16 kHz FLAC or WAV, which libsndfile reads many times faster than FFmpeg
        audio, rate = sf.read(io.BytesIO(blob), dtype="float32")
        if rate == RATE and audio.ndim == 1:
            return audio
    except sf.LibsndfileError:
        pass
    with av.open(io.BytesIO(blob)) as source:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        chunks = []
        for frame in source.decode(audio=0):
            chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return np.concatenate(chunks)


class Corpus:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.rows = pq.read_table(self.folder / "index.parquet").to_pylist()
        self.bpe = spm.SentencePieceProcessor(model_file=str(self.folder / "bpe.model"))
        self.maps = {}

    def tokens(self, text):
        return [i + 1 for i in self.bpe.encode(text)]  # 0 is the CTC blank

    def text(self, ids):
        return self.bpe.decode([i - 1 for i in ids])

    def audio(self, row):
        shard = row["shard"]
        if shard not in self.maps:
            with open(self.folder / f"shard-{shard:03d}.bin", "rb") as handle:
                self.maps[shard] = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        return decode(self.maps[shard][row["offset"]:row["offset"] + row["length"]])

    def training_rows(self):
        kept = []
        for row in self.rows:
            if row["split"] != "train" or not MIN_SECONDS <= row["seconds"] <= MAX_SECONDS or not row["text"]:
                continue
            if len(self.tokens(row["text"])) * 2 > row["seconds"] / 1.1 * 25:  # CTC needs room at 25 Hz
                continue
            kept.append(row)
        return kept


class Utterances(torch.utils.data.Dataset):
    def __init__(self, corpus, rows, augment):
        self.corpus, self.rows, self.augment = corpus, rows, augment
        self.speeds = None  # set per epoch when batches are packed after the speed change

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        audio = self.corpus.audio(row)
        if self.augment:
            speed = self.speeds[index] if self.speeds else random.choice((0.9, 1.0, 1.1))
            if speed != 1.0:
                audio = np.interp(np.arange(0, len(audio) - 1, speed), np.arange(len(audio)), audio)
            audio = audio * 10 ** (random.uniform(-10, 4) / 20)
        return torch.from_numpy(np.asarray(audio, np.float32)), torch.tensor(self.corpus.tokens(row["text"])), index


def collate(items):
    audio, tokens, index = zip(*items)
    samples = torch.tensor([len(a) for a in audio])
    padded = torch.nn.utils.rnn.pad_sequence(audio, batch_first=True)
    return (padded, samples, torch.cat(tokens), torch.tensor([len(t) for t in tokens]), list(index))


def draw_speeds(count, seed):
    rng = random.Random(seed)
    return [rng.choice((0.9, 1.0, 1.1)) for _ in range(count)]


def stretched(row, speed):
    """Samples left after the speed change made in Utterances."""
    samples = round(row["seconds"] * RATE)
    return samples if speed == 1 else math.ceil((samples - 1) / speed)


def packed_batches(rows, speeds, max_seconds, seed):
    """Like batches, but by the length the audio has after the speed change, so the cap holds."""
    rng = random.Random(seed)
    lengths = [stretched(r, v) for r, v in zip(rows, speeds, strict=True)]
    order = sorted(range(len(rows)), key=lambda i: lengths[i] * rng.uniform(0.99, 1.01))
    result, current, longest = [], [], 0
    for i in order:
        if current and (len(current) + 1) * max(longest, lengths[i]) > max_seconds * RATE:
            result.append(current)
            current, longest = [], 0
        current.append(i)
        longest = max(longest, lengths[i])
    if current:
        result.append(current)
    random.Random(seed).shuffle(result)
    return result


def batches(rows, max_seconds, seed):
    """Similar lengths together; count x longest stays under max_seconds; order shuffled."""
    rng = random.Random(seed)
    order = sorted(range(len(rows)), key=lambda i: rows[i]["seconds"] * rng.uniform(0.9, 1.1))
    result, current, longest = [], [], 0.0
    for i in order:
        seconds = rows[i]["seconds"]
        if current and (len(current) + 1) * max(longest, seconds) > max_seconds:
            result.append(current)
            current, longest = [], 0.0
        current.append(i)
        longest = max(longest, seconds)
    if current:
        result.append(current)
    rng.shuffle(result)
    return result
