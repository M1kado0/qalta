import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { decodeTokens, logMel, Recognizer } from "../recognizer.js";

const SILENCE = Math.log(1.1920928955078125e-7);

function tone(length, silentFrom = length) {
  return Float32Array.from({ length }, (_, n) => n >= silentFrom ? 0 :
    0.4 * Math.sin(2 * Math.PI * 440 * n / 16000) + 0.2 * Math.sin(2 * Math.PI * 3000 * n / 16000) +
    0.05 * ((n * 7919 % 101) / 50 - 1));
}

test("log-mel matches the features the model was trained on", () => {
  const expected = JSON.parse(readFileSync(new URL("features.json", import.meta.url)));
  const frames = logMel(tone(1600, 800));
  assert.equal(frames.length, expected.frames * 80);
  frames.forEach((value, i) => assert.ok(Math.abs(value - expected.values[i]) < 1e-3,
    `frame ${Math.floor(i / 80)} bin ${i % 80}: ${value} instead of ${expected.values[i]}`));
});

test("token ids are one above the sentencepiece ids, which join into words like sentencepiece does", () => {
  const tokens = ["<unk>", "<s>", "</s>", "▁сә", "лем", "▁әлем"];  // CTC id 0 is the blank
  assert.equal(decodeTokens([4, 5, 6], tokens), "сәлем әлем");
  assert.equal(decodeTokens([2, 4, 1, 6], tokens), "сә ⁇  әлем");
});

// a model that says what it is told: ids[chunk][frame] is the best token of an output frame
function scripted(ids, vocabulary) {
  const feeds = [];
  return {
    feeds,
    initialState: () => 0,
    async step(chunk, features) {
      feeds.push(features.slice());
      const logits = new Float32Array(16 * vocabulary);
      for (let t = 0; t < 16; t++) logits[t * vocabulary + (ids[chunk]?.[t] ?? 0)] = 1;
      return { logits, state: chunk + 1 };
    },
  };
}

test("audio that arrives in pieces is cut into the same chunks as in the Python runner", async () => {
  const tokens = ["<unk>", "<s>", "</s>", "▁a", "▁b"];
  const ids = [
    Object.assign(new Array(16).fill(0), { 14: 4, 15: 4 }),  // "a" across the chunk border: one token
    Object.assign(new Array(16).fill(0), { 0: 4, 2: 4 }),    // after a blank it is a second "a"
    Object.assign(new Array(16).fill(0), { 3: 5, 4: 4 }),    // frame 4 is past the end of the recording
  ];
  const model = scripted(ids, tokens.length + 1);
  const audio = tone(400 + 149 * 160);  // 150 feature frames: 36 output frames, three chunks
  const recognizer = new Recognizer(model, tokens);
  for (let from = 0; from < audio.length; from += 1000) await recognizer.accept(audio.subarray(from, from + 1000));
  assert.equal(model.feeds.length, 2);  // the third chunk has to wait for the end of the recording
  assert.equal(await recognizer.finish(), "a a b");

  const frames = logMel(audio);
  assert.equal(model.feeds.length, 3);
  assert.deepEqual(model.feeds[0], frames.slice(0, 77 * 80));
  assert.deepEqual(model.feeds[1], frames.slice(64 * 80, 141 * 80));
  assert.deepEqual(model.feeds[2].slice(0, 22 * 80), frames.slice(128 * 80));
  assert.ok(model.feeds[2].slice(22 * 80).every((value) => Math.abs(value - SILENCE) < 1e-6));
});
