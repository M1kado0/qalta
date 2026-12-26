"""Train Qalta with CTC. One process per GPU; checkpoints let a later session continue.

    python -m torch.distributed.run --standalone --nproc_per_node=2 -m qalta.train --data DIR --out DIR
"""

import argparse
import datetime
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .data import Corpus, Utterances, batches, collate, draw_speeds, packed_batches
from .features import LogMel
from .model import STREAM_CHUNK, STREAM_LEFT, Eden, Qalta, ScaledAdam
from .text import wer


def spec_augment(features, lens):
    """Two frequency masks and time masks over about 15% of each utterance, filled with its mean."""
    count, frames, bins = features.shape
    freq = torch.zeros(count, bins, dtype=torch.bool)
    time_ = torch.zeros(count, frames, dtype=torch.bool)
    for i, n in enumerate(lens.tolist()):  # masks are drawn on the CPU and applied in one GPU operation
        for _ in range(2):
            width = random.randint(0, 20)
            low = random.randint(0, bins - width)
            freq[i, low:low + width] = True
        for _ in range(max(1, n // 100)):
            width = random.randint(0, min(30, n // 10))
            start = random.randint(0, n - width)
            time_[i, start:start + width] = True
    valid = torch.arange(frames, device=features.device)[None] < lens[:, None]
    fill = (features * valid[..., None]).sum((1, 2)) / (lens * bins)
    mask = freq.to(features.device)[:, None, :] | time_.to(features.device)[:, :, None]
    return torch.where(mask, fill[:, None, None], features)


def host_memory():
    """A silent SIGKILL of both ranks leaves no other trace of what ran out, so step lines report it."""
    def fields(path):
        try:
            with open(path) as handle:
                return {words[0].rstrip(":"): int(words[1]) for words in map(str.split, handle)}
        except OSError:
            return {}

    free = fields("/proc/meminfo").get("MemAvailable", 0) * 1024
    group = fields("/sys/fs/cgroup/memory.stat") or fields("/sys/fs/cgroup/memory/memory.stat")
    held = group.get("anon", group.get("total_rss", 0))  # memory that cannot be dropped under pressure
    return f"RAM free {free / 2**30:.1f} GiB, held {held / 2**30:.1f} GiB"


def dev_sets(corpus):
    """All of KazMedSpeech dev, and a fixed sample of 500 recordings from the rest of the dev split."""
    dev = {"kazmed-dev": [r for r in corpus.rows if r["split"] == "dev" and r["source"] == "kazmed"]}
    # Preserve the pilot sample after restoring the missing tv_news evaluation rows.
    others = [r for r in corpus.rows if r["split"] == "dev" and r["source"] not in ("kazmed", "tv_news") and r["text"]]
    dev["ksc2-dev"] = random.Random(0).sample(others, min(500, len(others)))
    return {name: items for name, items in dev.items() if items}


@torch.no_grad()
def evaluate(model, corpus, rows, logmel, device, max_seconds, mode):
    """Greedy CTC, either chunked as in live use or over whole recordings."""
    model.eval()
    encoder = model.encoder
    saved = encoder.chunk_size, encoder.left_context_frames
    model.set_chunks(*((-1, -1) if mode == "whole" else (STREAM_CHUNK, STREAM_LEFT)))
    refs, hyps, switched = [], [], []
    loader = torch.utils.data.DataLoader(Utterances(corpus, rows, False), batch_sampler=batches(rows, max_seconds, 0),
                                         collate_fn=collate, num_workers=2)
    for audio, samples, _, _, index in loader:
        features, lens = logmel(audio.to(device), samples.to(device))
        with torch.autocast("cuda", dtype=torch.float16):
            out, out_lens = model(features, lens)
        best = out.argmax(-1).cpu()
        for row, path, n in zip(index, best, out_lens.tolist()):
            path = path[:n].unique_consecutive()
            refs.append(rows[row]["text"])
            hyps.append(corpus.text(path[path != 0].tolist()))
            switched.append(rows[row]["switched"])
    encoder.chunk_size, encoder.left_context_frames = saved
    model.train()
    return refs, hyps, [i for i, flag in enumerate(switched) if flag]


def report(model, corpus, dev, logmel, device, max_seconds, modes):
    lines = []
    for mode in modes:
        for name, rows in dev.items():
            refs, hyps, mixed = evaluate(model, corpus, rows, logmel, device, max_seconds, mode)
            lines.append(f"{name} {mode} WER {wer(refs, hyps):.1f}")
            if mixed:
                lines.append(f"{name} {mode} mixed WER {wer([refs[i] for i in mixed], [hyps[i] for i in mixed]):.1f}")
            lines.append(f"ref: {refs[0][:100]} | hyp: {hyps[0][:100]}")
    return lines


def ctc_loss(net, logmel, audio, samples, targets, target_lens):
    device = logmel.window.device
    features, lens = logmel(audio.to(device, non_blocking=True), samples.to(device))
    features = spec_augment(features, lens)
    with torch.autocast("cuda", dtype=torch.float16):
        out, out_lens = net(features, lens)
    logp = out.float().log_softmax(-1).transpose(0, 1)
    loss = F.ctc_loss(logp, targets.to(device), out_lens, target_lens.to(device),
                      reduction="sum", zero_infinity=True)
    return loss, int(out_lens.sum())


def check_memory(model, logmel, dataset, rows, max_seconds, log):
    """Fail in the first minute, not in the eighth hour: try the batches with most and longest utterances."""
    plan = batches(rows, max_seconds, 1234)
    for batch in (max(plan, key=len), max(plan, key=lambda b: max(rows[i]["seconds"] for i in b))):
        audio, samples, targets, target_lens, _ = collate([dataset[i] for i in batch])
        ctc_loss(model, logmel, audio, samples, targets, target_lens)[0].backward()
    model.zero_grad(set_to_none=True)
    log(f"memory check passed, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--hours", type=float, default=11.0, help="stop and save after this long")
    parser.add_argument("--max-seconds", type=float, default=800,
                        help="padded audio per batch per GPU for validation, the memory check and --pack-cap 0")
    parser.add_argument("--base-lr", type=float, default=0.045)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--val-minutes", type=float, default=45)
    parser.add_argument("--max-steps", type=int, default=0, help="for smoke tests")
    parser.add_argument("--repeat", type=int, default=1, help="repeat the training rows, for speed tests")
    parser.add_argument("--pack-cap", type=float, default=736,
                        help="training batch per GPU in padded seconds after the speed change; 0 packs by original length")
    args = parser.parse_args()

    ddp = "LOCAL_RANK" in os.environ
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    # cuDNN keeps convolution graphs for every new batch shape, about 8 MB of host memory per step and GPU: the run
    # was killed after ~2,750 steps. Without it memory stays flat, the results match and a step takes about as long.
    torch.backends.cudnn.enabled = False
    if ddp:
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=1))
    start = time.time()
    torch.manual_seed(42)
    random.seed(1000 + rank)
    args.out.mkdir(parents=True, exist_ok=True)

    def log(message):
        if rank == 0:
            line = f"[{(time.time() - start) / 3600:6.2f} h] {message}"
            print(line, flush=True)
            with open(args.out / "train.log", "a") as handle:
                handle.write(line + "\n")

    corpus = Corpus(args.data)
    rows = corpus.training_rows()
    hours = sum(r["seconds"] for r in rows) / 3600
    dev = dev_sets(corpus)

    rows = rows * args.repeat
    model = Qalta().to(device)
    logmel = LogMel().to(device)
    log(f"train {len(rows)} utterances, {hours:.0f} h; {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters; "
        f"{world} GPU; dev " + ", ".join(f"{k} {len(v)}" for k, v in dev.items()))
    optimizer = ScaledAdam(model.parameters(), lr=args.base_lr, clipping_scale=2.0)
    scheduler = Eden(optimizer, 7500, 3.5, warmup_start=0.1)
    # no forced growth of the scale (icefall has one): the loss is summed over hundreds of utterances,
    # and keeping the scale high made every step overflow and be skipped
    scaler = torch.amp.GradScaler("cuda", init_scale=1.0)
    average = {k: v.detach().clone() for k, v in model.state_dict().items()}
    state = {"epoch": 0, "position": 0, "step": 0, "seconds": 0.0, "world": world}

    if args.resume:  # a missing file must fail here, not start again from zero
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        average = {k: v.to(device) for k, v in saved["average"].items()}
        state = saved["state"]
        state["position"] = state["position"] * state.get("world", world) // world  # it counts batches per GPU
        state["world"] = world
        log(f"resumed at step {state['step']}, {state['seconds'] / 3600:.0f} audio hours seen")

    dataset = Utterances(corpus, rows, True)
    model.train()
    # before the DDP wrapper exists: a backward that bypasses the wrapper breaks its reducer
    check_memory(model, logmel, dataset, rows, args.max_seconds, log)
    net = model
    if ddp:
        net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True)

    def update_average():
        """Up to step 1000 the average is simply the latest weights."""
        for key, value in model.state_dict().items():
            if value.dtype.is_floating_point and state["step"] > 1000:
                average[key].mul_(0.9).add_(value, alpha=0.1)
            else:
                average[key].copy_(value)

    def save(name="last.pt"):
        if rank:
            return
        if state["step"] <= 1000:
            update_average()
        payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                   "average": average, "state": state}
        torch.save(payload, args.out / (name + ".tmp"))
        os.replace(args.out / (name + ".tmp"), args.out / name)

    def validate(modes=("live",)):
        if rank == 0 and dev:
            began = time.time()
            if state["step"] <= 1000:
                update_average()
            live = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(average)
            for line in report(model, corpus, dev, logmel, device, args.max_seconds, modes):
                log(line)
            model.load_state_dict(live)
            log(f"validation took {(time.time() - began) / 60:.1f} min")
        if ddp:
            dist.barrier()

    last_save = last_val = time.time()
    stop = False
    model.train()
    while not stop:
        # D15: a saved position indexes its original plan. Legacy P2 used A at 800 s.
        cap = state.get("pack_cap", 0) if state["position"] else args.pack_cap
        state["pack_cap"] = cap
        if cap:
            dataset.speeds = draw_speeds(len(rows), 1234 + state["epoch"])
            plan = packed_batches(rows, dataset.speeds, cap, 1234 + state["epoch"])
            log(f"epoch {state['epoch']}: {len(plan)} batches packed after the speed change, cap {cap:g} s")
        else:
            dataset.speeds = None
            plan = batches(rows, args.max_seconds, 1234 + state["epoch"])
            log(f"epoch {state['epoch']}: original plan A, cap {args.max_seconds:g} s, position {state['position']}")
        plan = plan[:len(plan) // world * world][rank::world]
        loader = torch.utils.data.DataLoader(dataset, batch_sampler=plan[state["position"]:], collate_fn=collate,
                                             num_workers=args.workers, pin_memory=True,
                                             persistent_workers=False)
        scheduler.step_epoch(state["epoch"])
        window_start, window_seconds, window_wait, losses = time.time(), 0.0, 0.0, []
        skipped = 0
        ready = time.time()
        for audio, samples, targets, target_lens, index in loader:
            window_wait += time.time() - ready
            state["step"] += 1
            state["position"] += 1
            scheduler.step_batch(state["step"])
            batch_seconds = sum(rows[i]["seconds"] for i in index)
            state["seconds"] += batch_seconds * world  # close to the sum over GPUs
            window_seconds += batch_seconds * world
            model.set_batch_count(state["seconds"] / 600)
            loss, frames = ctc_loss(net, logmel, audio, samples, targets, target_lens)
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            skipped += scaler.get_scale() < scale  # fp16 overflow: the optimizer did not move
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item() / max(1, frames))

            if state["step"] % 100 == 0:
                update_average()
            if state["step"] % 100 == 0 or state["step"] in (1, 10, 25, 50):
                elapsed = time.time() - window_start
                log(f"epoch {state['epoch']} step {state['step']} loss/frame {sum(losses) / len(losses):.3f} "
                    f"lr {optimizer.param_groups[0]['lr']:.4f} audio {state['seconds'] / 3600:.0f} h "
                    f"speed {window_seconds / elapsed:.0f}x real time, waiting for data {100 * window_wait / elapsed:.0f}%, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
                    f"scale {scaler.get_scale():g}, skipped {skipped}, {host_memory()}")
                skipped = 0
                window_start, window_seconds, window_wait, losses = time.time(), 0.0, 0.0, []
            if state["step"] % 20 == 0:
                now = time.time()
                flags = torch.tensor([now - start > args.hours * 3600, now - last_save > 1200,
                                      now - last_val > args.val_minutes * 60], dtype=torch.int, device=device)
                if ddp:
                    dist.broadcast(flags, 0)  # every rank must take the same branch
                stop, due_save, due_val = (bool(x) for x in flags)
                if due_val:
                    validate()
                    last_val = time.time()
                    window_start, window_seconds, window_wait = time.time(), 0.0, 0.0
                if due_save:
                    save()
                    last_save = time.time()
            if args.max_steps and state["step"] >= args.max_steps:
                stop = True
            if stop:
                break
            ready = time.time()
        else:
            state["epoch"] += 1
            state["position"] = 0
    save()
    validate(("live", "whole"))
    log(f"stopped at step {state['step']}, {state['seconds'] / 3600:.0f} audio hours seen")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
