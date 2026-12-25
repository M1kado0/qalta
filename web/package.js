// Unpacks the 10 MB package of qalta/package.py: the graph, and the weight buffer it reads.

const decode = (bytes) => new TextDecoder().decode(bytes);

/** A float16 given as its 16 bits. */
function half(bits) {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * (exponent ? (1 + fraction / 1024) * 2 ** (exponent - 15) : fraction * 2 ** -24);
}

/** `bytes` is the package file. Returns `{graph, weights}`, both Uint8Array. */
export function unpack(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (decode(bytes.subarray(0, 4)) !== "QLT2") throw new Error("not a Qalta package");
  const length = view.getUint32(4, true);
  const header = JSON.parse(decode(bytes.subarray(8, 8 + length)));
  let at = 8 + length + header.graph;
  const graph = bytes.slice(8 + length, at);
  const buffer = new ArrayBuffer(header.size);  // starts as zeros: the zero points need no data

  for (const { kind, at: to, count, channels, last, scales_at: scalesAt } of header.tensors) {
    if (kind === "w4" || kind === "f4") {
      const start = at;
      const code = (i) => ((bytes[start + (i >> 1)] >> (i & 1 ? 4 : 0)) & 15) - 8;
      at += Math.ceil(count / 2);
      const scale = Float32Array.from({ length: channels }, (_, c) => half(view.getUint16(at + 2 * c, true)));
      at += 2 * channels;
      if (kind === "w4") {  // int8 weights with their own scales, zero points stay zero
        const values = new Int8Array(buffer, to, count);
        for (let i = 0; i < count; i++) values[i] = Math.round(code(i) * 127 / 7);
        const scales = new Float32Array(buffer, scalesAt, channels);
        for (let c = 0; c < channels; c++) scales[c] = Math.fround(scale[c] * 7) / 127;
      } else {
        const values = new Float32Array(buffer, to, count);
        const each = count / channels;
        for (let i = 0; i < count; i++) values[i] = code(i) * scale[last ? i % channels : Math.floor(i / each)];
      }
    } else if (kind === "f16") {
      const values = new Float32Array(buffer, to, count);
      for (let i = 0; i < count; i++) values[i] = half(view.getUint16(at + 2 * i, true));
      at += 2 * count;
    } else {
      new Uint8Array(buffer, to, count).set(bytes.subarray(at, at + count));
      at += count;
    }
  }
  if (at !== bytes.length) throw new Error("the package is longer or shorter than its header says");
  return { graph, weights: new Uint8Array(buffer) };
}
