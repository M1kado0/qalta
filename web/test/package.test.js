import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { unpack } from "../package.js";

test("the package gives the graph and the same weights as qalta/package.py", () => {
  const fixture = JSON.parse(readFileSync(new URL("package.json", import.meta.url)));
  const [packed, graph, weights] = ["package", "graph", "weights"].map((name) => Buffer.from(fixture[name], "base64"));
  const got = unpack(new Uint8Array(packed));
  assert.deepEqual(Buffer.from(got.graph), graph);
  assert.deepEqual(Buffer.from(got.weights), weights);
});
