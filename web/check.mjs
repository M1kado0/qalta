// Does the JavaScript recognizer read the same text as the Python one, and with what WER? Clips come from test/fixtures.py.
//   node check.mjs ../export/qalta.int4 ../export/tokens.txt ../data/web-check
import { readFile } from "node:fs/promises";

import * as ort from "onnxruntime-web";

import { onnxModel, RATE, Recognizer, session } from "./recognizer.js";

const [modelPath, tokensPath, folder] = process.argv.slice(2);
ort.env.wasm.numThreads = 1;
const model = onnxModel(ort, await session(ort, modelPath, new Uint8Array(await readFile(modelPath))));
const tokens = (await readFile(tokensPath, "utf8")).split("\n");
const clips = JSON.parse(await readFile(`${folder}/clips.json`, "utf8"));
const words = (text) => text.split(/\s+/).filter(Boolean);

/** Word substitutions, insertions and deletions, as qalta.text.edits counts them. */
function edits(reference, hypothesis) {
  let row = Array.from({ length: hypothesis.length + 1 }, (_, j) => j);
  for (let i = 1; i <= reference.length; i++) {
    const next = [i];
    for (let j = 1; j <= hypothesis.length; j++) {
      next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (reference[i - 1] !== hypothesis[j - 1]));
    }
    row = next;
  }
  return row[hypothesis.length];
}

const totals = { all: { words: 0, js: 0, python: 0 }, mixed: { words: 0, js: 0, python: 0 } };
let same = 0, seconds = 0, busy = 0;
for (const clip of clips) {
  const bytes = await readFile(`${folder}/${clip.file}`);
  const audio = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
  const recognizer = new Recognizer(model, tokens);
  const start = performance.now();
  for (let from = 0; from < audio.length; from += RATE / 10) await recognizer.accept(audio.subarray(from, from + RATE / 10));
  const text = await recognizer.finish();
  busy += (performance.now() - start) / 1000;
  seconds += clip.seconds;
  if (text === clip.text) same++;
  else console.log(`differs in ${clip.file}:\n  js     ${text}\n  python ${clip.text}`);
  for (const total of clip.mixed ? [totals.all, totals.mixed] : [totals.all]) {
    const reference = words(clip.reference);
    total.words += reference.length;
    total.js += edits(reference, words(text));
    total.python += edits(reference, words(clip.text));
  }
}
for (const [name, { words: count, js, python }] of Object.entries(totals)) {
  console.log(`WER, ${name}: JavaScript ${(100 * js / count).toFixed(1)}, Python ${(100 * python / count).toFixed(1)}`);
}
console.log(`same text in ${same} of ${clips.length} clips; ${seconds.toFixed(0)} s of audio in ${busy.toFixed(1)} s, ` +
  `${(seconds / busy).toFixed(1)}x real time on one WASM thread`);
