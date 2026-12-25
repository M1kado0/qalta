// The model, away from the thread that draws the page.
import * as ort from "./node_modules/onnxruntime-web/dist/ort.wasm.min.mjs";

import { onnxModel, RATE, Recognizer } from "./recognizer.js";

ort.env.wasm.numThreads = 1;
let model, tokens, recognizer, seconds, busy;

async function load() {
  const start = performance.now();
  const [graph, pieces] = await Promise.all(["model/qalta.int8.onnx", "model/tokens.txt"].map(async (path) => {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`${path}: ${response.status}. See web/README.md for how to get the model.`);
    return new Uint8Array(await response.arrayBuffer());
  }));
  model = onnxModel(ort, await ort.InferenceSession.create(graph, { executionProviders: ["wasm"] }));
  tokens = new TextDecoder().decode(pieces).split("\n");
  return { type: "ready", bytes: graph.length + pieces.length, loadSeconds: (performance.now() - start) / 1000 };
}

async function handle(message) {
  if (message.type === "load") {
    self.postMessage(await load());
  } else if (message.type === "start") {
    recognizer = new Recognizer(model, tokens);
    seconds = busy = 0;
  } else {
    const start = performance.now();
    const text = message.type === "audio" ? await recognizer.accept(message.samples) : await recognizer.finish();
    busy += (performance.now() - start) / 1000;
    seconds += message.type === "audio" ? message.samples.length / RATE : 0;
    self.postMessage({ type: message.type === "audio" ? "text" : "done", text, seconds, busy });
  }
}

// one message after another: the recognizer is stateful
let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  queue = queue.then(() => handle(data)).catch((error) => self.postMessage({ type: "error", message: error.message }));
};
