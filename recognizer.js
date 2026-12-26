// Qalta in JavaScript: the features of qalta/features.py, the streaming graph of scripts/export.py, greedy CTC.
import { unpack } from "./package.js";

export const RATE = 16000;
const WINDOW = 400, HOP = 160, FFT = 512, MELS = 80;
const FLOOR = 1.1920928955078125e-7;
const FEED = 77, SHIFT = 64, CHUNK_OUT = 16;  // one chunk: 64 new feature frames and 13 of look-ahead

const hann = Float64Array.from({ length: WINDOW }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (WINDOW - 1)));
const mel = (hz) => 1127 * Math.log1p(hz / 700);
const filters = melFilters();
const cos = Float64Array.from({ length: FFT / 2 }, (_, i) => Math.cos(-2 * Math.PI * i / FFT));
const sin = Float64Array.from({ length: FFT / 2 }, (_, i) => Math.sin(-2 * Math.PI * i / FFT));
const reversed = Uint16Array.from({ length: FFT }, (_, i) =>
  parseInt(i.toString(2).padStart(Math.log2(FFT), "0").split("").reverse().join(""), 2));

/** Triangles on the mel scale from 20 to 7600 Hz, as [first bin, weights] per filter. */
function melFilters() {
  const bins = Array.from({ length: FFT / 2 + 1 }, (_, k) => mel(k * RATE / FFT));
  const low = mel(20), high = mel(RATE / 2 - 400);
  const points = Array.from({ length: MELS + 2 }, (_, i) => low + (high - low) * i / (MELS + 1));
  return Array.from({ length: MELS }, (_, m) => {
    const weights = bins.map((f) => Math.max(0, Math.min((f - points[m]) / (points[m + 1] - points[m]),
                                                         (points[m + 2] - f) / (points[m + 2] - points[m + 1]))));
    const first = weights.findIndex((w) => w > 0);
    return [first, weights.slice(first, weights.findLastIndex((w) => w > 0) + 1)];
  });
}

function fft(re, im) {
  for (let i = 0; i < FFT; i++) {
    const j = reversed[i];
    if (j > i) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let half = 1; half < FFT; half *= 2) {
    const step = FFT / (2 * half);
    for (let start = 0; start < FFT; start += 2 * half) {
      for (let k = 0; k < half; k++) {
        const a = start + k, b = a + half;
        const x = re[b] * cos[k * step] - im[b] * sin[k * step];
        const y = re[b] * sin[k * step] + im[b] * cos[k * step];
        re[b] = re[a] - x;
        im[b] = im[a] - y;
        re[a] += x;
        im[a] += y;
      }
    }
  }
}

/** The 80 log-mel values of the 25 ms window that starts at `offset`. */
function frame(audio, offset) {
  let mean = 0;
  for (let i = 0; i < WINDOW; i++) mean += audio[offset + i];
  mean /= WINDOW;
  const re = new Float64Array(FFT), im = new Float64Array(FFT);
  let previous = audio[offset] - mean;
  for (let i = 0; i < WINDOW; i++) {
    const value = audio[offset + i] - mean;
    re[i] = (value - 0.97 * previous) * hann[i];  // pre-emphasis; the first sample is its own predecessor
    previous = value;
  }
  fft(re, im);
  return Float32Array.from(filters, ([first, weights]) => {
    let energy = 0;
    for (let i = 0; i < weights.length; i++) energy += weights[i] * (re[first + i] ** 2 + im[first + i] ** 2);
    return Math.log(Math.max(energy, FLOOR));
  });
}

function flatten(frames, count) {
  const out = new Float32Array(count * MELS).fill(Math.log(FLOOR));  // frames that are not there are silence
  for (let i = 0; i < Math.min(count, frames.length); i++) out.set(frames[i], i * MELS);
  return out;
}

/** Log-mel of a whole recording, frames x 80. */
export function logMel(audio) {
  const frames = [];
  for (let offset = 0; offset + WINDOW <= audio.length; offset += HOP) frames.push(frame(audio, offset));
  return flatten(frames, frames.length);
}

/** Text of CTC ids. tokens[i] is the sentencepiece piece with id i; the model's id is i + 1, because 0 is the blank. */
export function decodeTokens(ids, tokens) {
  let text = "";
  for (const id of ids) {
    const piece = tokens[id - 1];
    if (piece === "<s>" || piece === "</s>") continue;
    if (piece === "<unk>") {
      text += " ⁇ ";
    } else {
      const surface = piece.replaceAll("▁", " ");
      text += text === "" && surface.startsWith(" ") ? surface.slice(1) : surface;
    }
  }
  return text;
}

/** Audio goes in as it arrives, the text so far comes out. One instance per recording. */
export class Recognizer {
  constructor(model, tokens) {
    this.model = model;
    this.tokens = tokens;
    this.state = model.initialState();
    this.audio = new Float32Array(0);  // samples that do not fill a window yet
    this.frames = [];  // feature frames the next chunk starts with
    this.total = 0;  // feature frames so far
    this.chunks = 0;
    this.ids = [];
    this.previous = 0;
  }

  get text() {
    return decodeTokens(this.ids, this.tokens);
  }

  async accept(samples) {
    const audio = new Float32Array(this.audio.length + samples.length);
    audio.set(this.audio);
    audio.set(samples, this.audio.length);
    let offset = 0;
    for (; offset + WINDOW <= audio.length; offset += HOP) {
      this.frames.push(frame(audio, offset));
      this.total++;
    }
    this.audio = audio.slice(offset);
    while (this.frames.length >= FEED) await this.#step(CHUNK_OUT);
    return this.text;
  }

  /** Runs what is left, padded with silence, and returns the final text. */
  async finish() {
    const length = Math.floor((Math.floor((this.total - 7) / 2) + 1) / 2);  // model frames for this much audio
    while (this.chunks * CHUNK_OUT < length) await this.#step(Math.min(CHUNK_OUT, length - this.chunks * CHUNK_OUT));
    return this.text;
  }

  async #step(keep) {
    const { logits, state } = await this.model.step(this.state, flatten(this.frames, FEED));
    this.state = state;
    const vocabulary = logits.length / CHUNK_OUT;
    for (let t = 0; t < keep; t++) {
      let best = 0;
      for (let id = 1; id < vocabulary; id++) if (logits[t * vocabulary + id] > logits[t * vocabulary + best]) best = id;
      if (best !== this.previous && best !== 0) this.ids.push(best);
      this.previous = best;
    }
    this.frames.splice(0, SHIFT);
    this.chunks++;
  }
}

/** An ONNX Runtime session for `bytes`: a plain ONNX graph, or a package when the name ends in ".int4". */
export function session(ort, name, bytes) {
  const options = { executionProviders: ["wasm"] };
  if (!name.endsWith(".int4")) return ort.InferenceSession.create(bytes, options);
  const { graph, weights } = unpack(bytes);
  return ort.InferenceSession.create(graph, { ...options, externalData: [{ path: "weights", data: weights }] });
}

/** The exported graph behind the interface the recognizer needs. `ort` is onnxruntime-web. */
export function onnxModel(ort, session) {
  const caches = session.inputMetadata.slice(1);  // the first input is the features
  return {
    initialState: () => Object.fromEntries(caches.map(({ name, type, shape }) => {
      const size = shape.reduce((a, b) => a * b, 1);
      const data = type === "int64" ? new BigInt64Array(size) : new Float32Array(size);
      return [name, new ort.Tensor(type, data, shape)];
    })),
    async step(state, features) {
      const out = await session.run({ x: new ort.Tensor("float32", features, [1, FEED, MELS]), ...state });
      return { logits: out.logits.data, state: Object.fromEntries(caches.map(({ name }) => [name, out[`new_${name}`]])) };
    },
  };
}
