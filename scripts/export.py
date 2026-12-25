"""Export a checkpoint as a streaming ONNX graph, quantize it, and measure size and WER on dev.

    python scripts/export.py --checkpoint last.pt --data data/shards --out export [--clips 50]

The streaming graph is run chunk by chunk and compared with PyTorch in the same chunked mode.
"""

import argparse
import json
import math
import sys
import tempfile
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
from qalta.package import dequantize, pack, quantize, unpack  # noqa: E402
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


def round_weights(fp32_path, rounded_path):
    """Write the graph with its weights rounded as the package stores them: large float matrices to 4 bits
    per value with one scale per channel, the other floats to 16 bits. Returns the 4-bit ones."""
    model = onnx.load(fp32_path)
    matmul_b = {n.input[1] for n in model.graph.node if n.op_type == "MatMul"}
    four_bit = {}
    for tensor in model.graph.initializer:
        array = numpy_helper.to_array(tensor)
        if array.dtype != np.float32:
            continue
        if array.ndim >= 2 and array.size > 4096:
            axis = -1 if tensor.name in matmul_b else 0
            codes, scale = quantize(array, axis)
            four_bit[tensor.name] = (codes, scale, axis)
            array = dequantize(codes, scale, axis)
        else:
            array = array.astype(np.float16).astype(np.float32)
        tensor.CopyFrom(numpy_helper.from_array(array, tensor.name))
    onnx.save(model, rounded_path)
    return four_bit


def write_package(int8_path, four_bit, package):
    """Write the INT8 graph of the rounded weights as a package (qalta/package.py) and check that unpacking
    it gives back every tensor bit for bit. Returns the sizes of its parts."""
    model = onnx.load(int8_path)
    graph = model.graph
    arrays = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    w4 = {name for name in four_bit if name + "_quantized" in arrays}
    scales = {name + "_scale" for name in w4}
    zeros = {name for name, array in arrays.items() if name.endswith("_zero_point") and not array.any()}

    at, size = {}, 0  # where each tensor outside the graph lives in the weight buffer
    for name, array in arrays.items():
        if array.nbytes > 128 or name in scales:
            at[name], size = size, size + (array.nbytes + 7) // 8 * 8

    tensors = []
    for name, offset in at.items():
        base = name.removesuffix("_quantized")
        if name != base and base in w4:
            codes, scale, axis = four_bit[base]
            assert axis == -1 and codes.shape == arrays[name].shape, name
            tensors.append({"kind": "w4", "codes": codes, "scale": scale, "axis": axis, "at": offset,
                            "scales_at": at[base + "_scale"]})
        elif name in four_bit:
            codes, scale, axis = four_bit[name]
            tensors.append({"kind": "f4", "codes": codes, "scale": scale, "axis": axis, "at": offset})
        elif name not in scales and name not in zeros:  # those two need no data of their own
            array = arrays[name]
            half = array.dtype == np.float32 and np.array_equal(array.astype(np.float16), array)
            tensors.append({"kind": "f16" if half else "raw", "values": array, "at": offset})

    for tensor in graph.initializer:
        if tensor.name in at:
            for field in ("raw_data", "float_data", "int32_data", "int64_data"):
                tensor.ClearField(field)
            tensor.data_location = onnx.TensorProto.EXTERNAL
            for key, value in (("location", "weights"), ("offset", at[tensor.name]),
                               ("length", arrays[tensor.name].nbytes)):
                tensor.external_data.add(key=key, value=str(value))
    # short names: the graph is a noticeable part of the package
    kept, names = {v.name for v in (*graph.input, *graph.output)}, {}

    def short(name):
        return name if not name or name in kept else names.setdefault(name, f"{len(names):x}")

    for node in graph.node:
        assert not any(a.HasField("g") or len(a.graphs) for a in node.attribute), "subgraphs use outer names"
        node.name = node.doc_string = ""
        node.input[:] = [short(n) for n in node.input]
        node.output[:] = [short(n) for n in node.output]
    for tensor in graph.initializer:
        tensor.name = short(tensor.name)
    del graph.value_info[:]
    head = model.SerializeToString()
    package.write_bytes(pack(head, tensors, size))

    unpacked_head, weights = unpack(package.read_bytes())
    assert unpacked_head == head
    for name, offset in at.items():
        assert weights[offset:offset + arrays[name].nbytes] == arrays[name].tobytes(), f"{name} changed"
    return {"graph": len(head), "weights": package.stat().st_size - len(head)}


def unpacked(package, folder):
    """The graph of a package as a file onnxruntime can load, with its weights next to it."""
    graph, weights = unpack(package.read_bytes())
    (folder / "weights").write_bytes(weights)
    (folder / "model.onnx").write_bytes(graph)
    return folder / "model.onnx"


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
    four_bit = round_weights(paths["fp32"], paths["int4sim"])
    with tempfile.TemporaryDirectory() as folder:
        int8 = Path(folder) / "int8.onnx"
        quantize_dynamic(paths["int4sim"], int8, op_types_to_quantize=["MatMul", "Gemm"],
                         weight_type=QuantType.QInt8, per_channel=True)
        parts = write_package(int8, four_bit, package)
    tokens = args.out / "tokens.txt"
    tokens.write_text("\n".join(corpus.bpe.id_to_piece(i) for i in range(corpus.bpe.get_piece_size())))

    report = {"step": saved["state"]["step"], "audio_hours": round(saved["state"]["seconds"] / 3600),
              "clips": len(rows), "mixed_clips": len(mixed),
              "bytes": {"int4_package": package.stat().st_size, **parts, "tokens": tokens.stat().st_size,
                        "vad": VAD_BYTES, "total": package.stat().st_size + tokens.stat().st_size + VAD_BYTES,
                        "fp32_onnx": paths["fp32"].stat().st_size, "int8_onnx": paths["int8"].stat().st_size},
              "pytorch_chunked": score(refs, [decode(corpus, x) for x in reference], mixed)}
    print(json.dumps(report), flush=True)
    folder = tempfile.TemporaryDirectory()
    paths["int4"] = unpacked(package, Path(folder.name))  # what the browser runs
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
