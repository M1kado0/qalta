import assert from "node:assert/strict";
import { test } from "node:test";

import { Resampler } from "../resample.js";

const tone = (hz, rate, length) => Float32Array.from({ length }, (_, n) => Math.sin(2 * Math.PI * hz * n / rate));
const rms = (values) => Math.sqrt(values.reduce((sum, v) => sum + v * v, 0) / values.length);

function resample(audio, from, piece = audio.length) {
  const resampler = new Resampler(from, 16000);
  const out = [];
  for (let start = 0; start < audio.length; start += piece) out.push(...resampler.process(audio.subarray(start, start + piece)));
  out.push(...resampler.flush());
  return Float32Array.from(out);
}

for (const rate of [48000, 44100]) {
  test(`${rate} Hz keeps speech frequencies and drops what 16 kHz cannot carry`, () => {
    const speech = resample(tone(1000, rate, rate), rate);
    assert.ok(Math.abs(speech.length - 16000) <= 1, `${speech.length} samples for one second`);
    const error = speech.slice(100, -100).map((v, i) => v - Math.sin(2 * Math.PI * 1000 * (i + 100) / 16000));
    assert.ok(rms(error) < 0.01, `1 kHz is off by ${rms(error)}`);
    assert.ok(rms(resample(tone(11000, rate, rate), rate).slice(100, -100)) < 0.01, "11 kHz must not alias");
  });
}

test("pieces of 128 samples, as the browser delivers them, give the same audio", () => {
  const audio = tone(440, 48000, 4800);
  assert.deepEqual(resample(audio, 48000, 128), resample(audio, 48000));
});

test("16 kHz audio passes through", () => {
  const audio = tone(440, 16000, 1000);
  assert.deepEqual(resample(audio, 16000), audio);
});
