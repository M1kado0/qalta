"""Export a checkpoint as a streaming ONNX graph, quantize it, and measure size and WER on dev.

    python scripts/export.py --checkpoint last.pt --data data/shards --out export [--clips 50]

The streaming graph is run chunk by chunk and compared with PyTorch in the same chunked mode.
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qalta.data import Corpus  # noqa: E402
from qalta.features import FLOOR, LogMel  # noqa: E402
from qalta.model import STREAM_CHUNK, STREAM_LEFT, Qalta  # noqa: E402  (puts the icefall files on the path)
from qalta.text import wer  # noqa: E402
from scaling_converter import convert_scaled_to_non_scaled  # noqa: E402

VAD_BYTES = 2_204_103  # silero_vad.onnx
# one chunk is 64 new feature frames plus 13 of look-ahead for the subsampling convolutions
FEED, SHIFT = 2 * STREAM_CHUNK + 13, 2 * STREAM_CHUNK
CHUNK_OUT = STREAM_CHUNK // 2  # output frames per chunk, 25 Hz


class Streaming(nn.Module):
    """One chunk in, logits and new caches out. Adapted from OnnxModel in icefall
    egs/librispeech/ASR/zipformer/export_streaming_ctc.py, Apache License 2.0."""

    def __init__(self, model):
        super().__init__()
        self.encoder, self.encoder_embed, self.ctc_output = model.encoder, model.encoder_embed, model.ctc_output

    def forward(self, x, states: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        lens = torch.tensor([FEED] * x.size(0), device=x.device)
        x, lens, new_pad = self.encoder_embed.streaming_forward(x=x, x_lens=lens, cached_left_pad=states[-2])
        processed = states[-1]
        seen = torch.arange(STREAM_LEFT, device=x.device).expand(x.size(0), STREAM_LEFT)
        seen = (processed.unsqueeze(1) <= seen).to(torch.int32).flip(1)  # masks the empty caches at the start
        mask = torch.cat([seen, torch.zeros(x.size(0), STREAM_CHUNK, dtype=torch.int32)], dim=1)
        out, _, new_states = self.encoder.streaming_forward(
            x=x.permute(1, 0, 2), x_lens=lens, states=states[:-2], src_key_padding_mask=mask)
        return self.ctc_output(out.permute(1, 0, 2)), new_states + [new_pad, processed + lens]

    def initial_states(self):
        states = self.encoder.get_init_states(1, torch.device("cpu"))
        states.append(self.encoder_embed.get_init_states(1, torch.device("cpu")))
        states.append(torch.zeros(1, dtype=torch.int64))
        return states


def export_graph(model, path):
    convert_scaled_to_non_scaled(model, inplace=True)
    wrapper = Streaming(model).eval()
    states = wrapper.initial_states()
    names = [f"state_{i}" for i in range(len(states))]
    torch.jit.script = lambda module: module  # tracing only; removed in torch 2.16
    type(wrapper.encoder).forward = type(wrapper.encoder).streaming_forward
    torch.onnx.export(wrapper, (torch.zeros(1, FEED, 80), states), str(path), input_names=["x", *names],
                      output_names=["logits", *("new_" + n for n in names)], opset_version=17, dynamo=False)


def output_frames(frames):
    """Length of the model output for this many feature frames."""
    return ((frames - 7) // 2 + 1) // 2


class Runner:
    def __init__(self, path):
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()[1:]
        self.zeros = {i.name: np.zeros(i.shape, np.int64 if "int64" in i.type else np.float32) for i in inputs}
        self.outputs = [o.name for o in self.session.get_outputs()]

    def __call__(self, features):
        """features: (frames, 80). Returns the logits of the whole utterance, chunk by chunk."""
        length = output_frames(len(features))
        chunks = math.ceil(length / CHUNK_OUT)
        total = (chunks - 1) * SHIFT + FEED
        if total > len(features):  # flush with silence
            silence = np.full((total - len(features), 80), np.log(FLOOR), np.float32)
            features = np.concatenate([features, silence])
        states, parts = dict(self.zeros), []
        for i in range(chunks):
            result = self.session.run(self.outputs, {"x": features[None, i * SHIFT:i * SHIFT + FEED], **states})
            parts.append(result[0][0])
            states = dict(zip(self.zeros, result[1:]))
        return np.concatenate(parts)[:length]


def decode(corpus, logits):
    path = torch.from_numpy(logits).argmax(-1).unique_consecutive()
    return corpus.text(path[path != 0].tolist())


def quantized_rows(array, matmul_b):
    """4-bit codes in [-7, 7] with one scale per output channel."""
    rows = np.moveaxis(array, -1 if matmul_b else 0, 0)
    shape = rows.shape
    rows = rows.reshape(shape[0], -1)
    scale = np.abs(rows).max(1, keepdims=True) / 7 + 1e-12
    return np.clip(np.round(rows / scale), -7, 7).astype(np.int8), scale.astype(np.float16), shape


def int4(fp32_path, package, simulated):
    """Write the INT4 package (graph, then 4-bit matrices and 16-bit rest) and an ONNX file with the
    same rounding applied, so that the accuracy of those weights can be measured."""
    graph, sim = onnx.load(fp32_path), onnx.load(fp32_path)
    matmul_b = {n.input[1] for n in graph.graph.node if n.op_type == "MatMul"}
    blobs, matrices, other = [], 0, 0
    for tensor, copy in zip(graph.graph.initializer, sim.graph.initializer):
        array = numpy_helper.to_array(tensor)
        if array.dtype == np.float32 and array.ndim >= 2 and array.size > 4096:
            codes, scale, shape = quantized_rows(array, tensor.name in matmul_b)
            flat = (codes.reshape(-1) + 8).astype(np.uint8)
            flat = np.append(flat, 0) if flat.size % 2 else flat
            blob = (flat[0::2] | (flat[1::2] << 4)).tobytes() + scale.tobytes()
            restored = (codes.astype(np.float32) * scale.astype(np.float32)).reshape(shape)
            restored = np.ascontiguousarray(np.moveaxis(restored, 0, -1 if tensor.name in matmul_b else 0))
            matrices += len(blob)
        else:
            blob = array.astype(np.float16).tobytes() if array.dtype == np.float32 else array.tobytes()
            restored = array.astype(np.float16).astype(np.float32) if array.dtype == np.float32 else None
            other += len(blob)
        if restored is not None:
            copy.CopyFrom(numpy_helper.from_array(restored, tensor.name))
        blobs.append(blob)
        for field in ("raw_data", "float_data", "int64_data"):
            tensor.ClearField(field)
    graph.graph.ClearField("value_info")
    head = graph.SerializeToString()
    package.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))
    onnx.save(sim, simulated)
    return {"graph": len(head), "matrices": matrices, "rest": other}


def score(refs, hyps, mixed):
    return {"wer": round(wer(refs, hyps), 1),
            "mixed_wer": round(wer([refs[i] for i in mixed], [hyps[i] for i in mixed]), 1) if mixed else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=0, help="only the first N kazmed dev clips")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = Qalta()
    model.load_state_dict(saved["average"])
    model.eval()
    model.set_chunks(STREAM_CHUNK, STREAM_LEFT)

    corpus = Corpus(args.data)
    rows = [r for r in corpus.rows if r["split"] == "dev" and r["source"] == "kazmed"]
    rows = rows[:args.clips or None]
    refs = [r["text"] for r in rows]
    mixed = [i for i, r in enumerate(rows) if r["switched"]]

    logmel = LogMel()
    features, reference = [], []
    with torch.no_grad():
        for row in rows:
            audio = torch.from_numpy(np.array(corpus.audio(row), np.float32))
            frames, lens = logmel(audio[None], torch.tensor([len(audio)]))
            features.append(frames[0].numpy())
            reference.append(model(frames, lens)[0][0].numpy())

    paths = {name: args.out / f"qalta.{name}.onnx" for name in ("fp32", "int8", "int4sim")}
    export_graph(model, paths["fp32"])
    quantize_dynamic(paths["fp32"], paths["int8"], op_types_to_quantize=["MatMul", "Gemm"],
                     weight_type=QuantType.QInt8)
    package = args.out / "qalta.int4"
    parts = int4(paths["fp32"], package, paths["int4sim"])
    tokens = args.out / "tokens.txt"
    tokens.write_text("\n".join(corpus.bpe.id_to_piece(i) for i in range(corpus.bpe.get_piece_size())))

    report = {"step": saved["state"]["step"], "audio_hours": round(saved["state"]["seconds"] / 3600),
              "clips": len(rows), "mixed_clips": len(mixed),
              "bytes": {"int4_package": package.stat().st_size, **parts, "tokens": tokens.stat().st_size,
                        "vad": VAD_BYTES, "total": package.stat().st_size + tokens.stat().st_size + VAD_BYTES,
                        "fp32_onnx": paths["fp32"].stat().st_size, "int8_onnx": paths["int8"].stat().st_size},
              "pytorch_chunked": score(refs, [decode(corpus, x) for x in reference], mixed)}
    print(json.dumps(report), flush=True)
    for name, path in paths.items():
        run = Runner(path)
        logits = [run(f) for f in features]
        report[f"{name}_streaming"] = score(refs, [decode(corpus, x) for x in logits], mixed)
        if name == "fp32":  # does the streaming graph compute what training evaluated?
            frames = sum(len(x) for x in reference)
            report["fp32_vs_pytorch"] = {
                "same_best_token": round(sum(int((a.argmax(-1) == b.argmax(-1)).sum())
                                             for a, b in zip(logits, reference)) / frames, 5),
                "mean_abs_difference": float(sum(np.abs(a - b).sum() for a, b in zip(logits, reference))
                                             / sum(a.size for a in reference)),
                "mean_abs_logit": float(sum(np.abs(a).sum() for a in reference) / sum(a.size for a in reference))}
        print(name, json.dumps(report[f"{name}_streaming"]), flush=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
