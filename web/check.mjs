// Does the JavaScript recognizer read the same text as the Python one? Clips come from test/fixtures.py.
//   node check.mjs ../export/qalta.int8.onnx ../export/tokens.txt ../data/web-check
import { readFile } from "node:fs/promises";

import * as ort from "onnxruntime-web";

import { onnxModel, RATE, Recognizer } from "./recognizer.js";

const [modelPath, tokensPath, folder] = process.argv.slice(2);
ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(await readFile(modelPath), { executionProviders: ["wasm"] });
const model = onnxModel(ort, session);
const tokens = (await readFile(tokensPath, "utf8")).split("\n");
const clips = JSON.parse(await readFile(`${folder}/clips.json`, "utf8"));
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
}
console.log(`same text in ${same} of ${clips.length} clips; ${seconds.toFixed(0)} s of audio in ${busy.toFixed(1)} s, ` +
  `${(seconds / busy).toFixed(1)}x real time on one WASM thread`);
