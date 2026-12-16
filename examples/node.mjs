// Node usage: `cd js && npm run build`, then `node examples/node.mjs` from the repo root.
// In an app: import { RustyRag } from "rustyrag-wasm";  (Node loads the WASM synchronously on import)
import { RustyRag } from "../js/dist/node.js";
import { readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const DIMS = 384, N = 5_000;
const vectors = new Float32Array(N * DIMS).map(() => Math.random() - 0.5);
const ids = Uint32Array.from({ length: N }, (_, i) => i);

const index = RustyRag.build(ids, vectors, { dims: DIMS, mode: "bq+sq8" });
console.log(index.search(vectors.subarray(0, DIMS), { k: 3 }));

const file = join(tmpdir(), "rustyrag-demo.rrag");
writeFileSync(file, index.toBytes());
const restored = RustyRag.fromBytes(readFileSync(file));
console.log("restored", restored.size, "vectors");
