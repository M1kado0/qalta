// Runs on the audio thread: microphone blocks in, 100 ms pieces of 16 kHz mono out.
import { Resampler } from "./resample.js";

const PIECE = 1600;

class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.resampler = new Resampler(sampleRate, 16000);
    this.pending = [];
    this.port.onmessage = () => {  // stop: send the rest, then null to say that was all
      this.add(this.resampler.flush());
      this.send();
      this.port.postMessage(null);
      this.stopped = true;
    };
  }

  add(samples) {
    for (const value of samples) this.pending.push(value);
  }

  send() {
    const samples = Float32Array.from(this.pending);
    this.pending = [];
    if (samples.length) this.port.postMessage(samples, [samples.buffer]);
  }

  process([input]) {
    if (this.stopped) return false;
    if (input[0]) this.add(this.resampler.process(input[0]));
    if (this.pending.length >= PIECE) this.send();
    return true;
  }
}

registerProcessor("capture", Capture);
