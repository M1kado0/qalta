"""The 10 MB package: a graph without its weights, then the weights in 4 or 16 bits. web/package.js reads it too.

Layout: b"QLT2", header length (u32), header (JSON), graph, data of each tensor in the order of the header.
The header says for each tensor how it is stored and where it goes in the buffer the graph reads its weights from:

  w4   4-bit codes of a matrix that multiplies activations: int8 weights, float32 scales and int8 zeros come out
  f4   4-bit codes with one scale per channel: float32 comes out
  f16  float16: float32 comes out
  raw  bytes as they are

    python -m qalta.package > web/test/package.json  # a tiny package for the JavaScript test
"""

import base64
import json
import struct

import numpy as np

MAGIC = b"QLT2"


def quantize(array, axis):
    """4-bit codes in [-7, 7], in the order of the array, and one float16 scale per channel of `axis` (0 or -1)."""
    others = tuple(i for i in range(array.ndim) if i != axis % array.ndim)
    scale = np.abs(array).max(others, keepdims=True) / 7 + 1e-12
    return np.clip(np.round(array / scale), -7, 7).astype(np.int8), scale.reshape(-1).astype(np.float16)


def dequantize(codes, scale, axis):
    shape = [1] * codes.ndim
    shape[axis] = len(scale)
    return codes.astype(np.float32) * scale.astype(np.float32).reshape(shape)


def pack(graph, tensors, size):
    """graph: bytes; size: of the weight buffer. A tensor is {"kind", "at": its offset in that buffer} with
    "codes" and "scale" (w4, f4) or "values" (f16, raw), "axis" for 4-bit ones and "scales_at" for w4."""
    header, blobs = [], []
    for tensor in tensors:
        entry = {"kind": tensor["kind"], "at": tensor["at"]}
        if tensor["kind"] in ("w4", "f4"):
            codes = (tensor["codes"].reshape(-1) + 8).astype(np.uint8)
            entry.update(count=codes.size, channels=len(tensor["scale"]), last=tensor["axis"] == -1)
            codes = np.append(codes, 0).astype(np.uint8) if codes.size % 2 else codes
            blobs.append((codes[0::2] | (codes[1::2] << 4)).tobytes() + tensor["scale"].astype(np.float16).tobytes())
        else:
            values = tensor["values"].astype(np.float16) if tensor["kind"] == "f16" else tensor["values"]
            entry.update(count=values.size if tensor["kind"] == "f16" else values.nbytes)
            blobs.append(values.tobytes())
        if tensor["kind"] == "w4":
            entry["scales_at"] = tensor["scales_at"]
        header.append(entry)
    head = json.dumps({"graph": len(graph), "size": size, "tensors": header}, separators=(",", ":")).encode()
    return MAGIC + struct.pack("<I", len(head)) + head + graph + b"".join(blobs)


def unpack(package):
    """Returns the graph and the weight buffer it reads."""
    assert package[:4] == MAGIC, "not a Qalta package"
    length = struct.unpack_from("<I", package, 4)[0]
    header = json.loads(package[8:8 + length])
    at = 8 + length + header["graph"]
    graph = package[8 + length:at]
    weights = np.zeros(header["size"], np.uint8)

    def put(offset, values):
        weights[offset:offset + values.nbytes] = np.frombuffer(values.tobytes(), np.uint8)

    for entry in header["tensors"]:
        kind, count = entry["kind"], entry["count"]
        if kind in ("w4", "f4"):
            half = (count + 1) // 2
            pairs = np.frombuffer(package, np.uint8, half, at)
            codes = np.stack([pairs & 15, pairs >> 4], 1).reshape(-1)[:count].astype(np.int8) - 8
            scale = np.frombuffer(package[at + half:at + half + 2 * entry["channels"]], np.float16).astype(np.float32)
            at += half + 2 * entry["channels"]
            if kind == "w4":  # what onnxruntime.quantization makes of these weights, per channel
                put(entry["at"], np.round(codes * 127.0 / 7).astype(np.int8))
                put(entry["scales_at"], scale * np.float32(7) / np.float32(127))
            else:
                channel = np.arange(count) % entry["channels"] if entry["last"] \
                    else np.arange(count) // (count // entry["channels"])
                put(entry["at"], codes.astype(np.float32) * scale[channel])
        elif kind == "f16":
            put(entry["at"], np.frombuffer(package[at:at + 2 * count], np.float16).astype(np.float32))
            at += 2 * count
        else:
            put(entry["at"], np.frombuffer(package, np.uint8, count, at))
            at += count
    assert at == len(package), "the package is longer or shorter than its header says"
    return graph, weights.tobytes()


def _fixture():
    random = np.random.default_rng(0)
    matrix, kernel = random.standard_normal((5, 3)).astype(np.float32), random.standard_normal((2, 3, 3)).astype(np.float32)
    codes, scale = quantize(matrix, -1)
    kernel_codes, kernel_scale = quantize(kernel, 0)
    tensors = [
        {"kind": "w4", "codes": codes, "scale": scale, "axis": -1, "at": 0, "scales_at": 16},
        {"kind": "f4", "codes": kernel_codes, "scale": kernel_scale, "axis": 0, "at": 32},
        {"kind": "f4", "codes": codes, "scale": scale, "axis": -1, "at": 104},
        {"kind": "f16", "values": random.standard_normal(3).astype(np.float16).astype(np.float32), "at": 168},
        {"kind": "raw", "values": np.array([7, -1], np.int64), "at": 184},
    ]
    package = pack(b"graph", tensors, 200)
    graph, weights = unpack(package)
    print(json.dumps({"about": "python -m qalta.package", **{name: base64.b64encode(value).decode() for name, value in
                      (("package", package), ("graph", graph), ("weights", weights))}}))


if __name__ == "__main__":
    _fixture()
