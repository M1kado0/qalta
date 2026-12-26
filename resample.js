// Microphones usually run at 44.1 or 48 kHz; the model hears 16 kHz.

/** A windowed-sinc resampler for audio that arrives in pieces. */
export class Resampler {
  constructor(from, to) {
    this.step = from / to;  // input samples per output sample
    this.cutoff = Math.min(1, to / from) * 0.95;  // as a fraction of the input Nyquist frequency
    this.half = from === to ? 0 : Math.ceil(16 / this.cutoff);  // kernel reach: 16 zero crossings each way
    this.buffer = new Float32Array(this.half);  // silence before the first sample
    this.position = this.half;  // of the next output sample, in the buffer
  }

  process(input) {
    if (!this.half) return input.slice();
    const buffer = new Float32Array(this.buffer.length + input.length);
    buffer.set(this.buffer);
    buffer.set(input, this.buffer.length);
    const out = [];
    for (; this.position + this.half < buffer.length; this.position += this.step) {
      let sum = 0;
      for (let i = Math.ceil(this.position - this.half); i <= this.position + this.half; i++) {
        const t = i - this.position;
        const x = Math.PI * this.cutoff * t;
        const window = 0.5 + 0.5 * Math.cos(Math.PI * t / this.half);
        sum += buffer[i] * this.cutoff * (x ? Math.sin(x) / x : 1) * window;
      }
      out.push(sum);
    }
    const used = Math.max(0, Math.floor(this.position) - this.half);
    this.buffer = buffer.slice(used);
    this.position -= used;
    return Float32Array.from(out);
  }

  /** The samples that were waiting for what follows them. */
  flush() {
    return this.process(new Float32Array(this.half));
  }
}
