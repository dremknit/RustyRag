# RustyRag

[![npm](https://img.shields.io/npm/v/rustyrag-wasm)](https://www.npmjs.com/package/rustyrag-wasm)
[![bundle](https://img.shields.io/badge/wasm-32%20KB%20gzip-blue)](#performance)
[![license](https://img.shields.io/npm/l/rustyrag-wasm)](LICENSE)

**Semantic search that runs entirely in the browser.** RustyRag is a 32 KB WebAssembly vector index for client-side RAG: sub-millisecond queries at ~99 % recall, indexes up to 56× smaller than raw floats, zero dependencies, no server.

Use it to add "search by meaning" to things that can't or shouldn't call a backend:

- offline search for a docs site or blog
- notes apps and browser extensions that keep data on the user's device
- local-first RAG next to an in-browser LLM
- Node scripts and CLIs that want a small, fast index without a database

It is built for **1k–100k embeddings** (384–1536 dims). Instead of walking a graph over raw floats, it **compresses each vector, scans the compact codes with SIMD, and re-ranks the best few precisely**. [How it works](docs/impl.md)

## Install

```bash
npm install rustyrag-wasm
```

ESM with TypeScript types. Works in browsers, bundlers (Vite, webpack 5, Rollup) and Node 18+.

## Quick start: search your own text

RustyRag indexes vectors; you bring the embedding model. Here it is end to end with [Transformers.js](https://huggingface.co/docs/transformers.js), all in the browser:

```js
import { pipeline } from "@huggingface/transformers";
import { init, RustyRag } from "rustyrag-wasm";

await init(); // loads the .wasm once

const docs = [
  "The Eiffel Tower is in Paris.",
  "Rust is a systems programming language.",
  "Photosynthesis turns light into chemical energy.",
  // ... your chunks
];

// 1. Embed (384-D, normalised)
const embed = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
const vectors = (await embed(docs, { pooling: "mean", normalize: true })).data; // Float32Array

// 2. Index: ids are positions in `docs`
const ids = docs.map((_, i) => i);
const index = RustyRag.build(ids, vectors, { dims: 384 });

// 3. Search
const q = (await embed("Which language is good for low-level code?", { pooling: "mean", normalize: true })).data;
for (const { id, score } of index.search(q, { k: 3 })) {
  console.log(score.toFixed(3), docs[id]);
}
```

RustyRag stores only numeric IDs, so map them back to your documents yourself (an array, a `Map`, IndexedDB…).

## Save and restore

```js
const bytes = index.toBytes();               // Uint8Array: put it in IndexedDB, OPFS, a file…
const restored = RustyRag.fromBytes(bytes);  // validated; a corrupted snapshot throws, never crashes
```

Restoring 20k vectors takes about 1–2 ms, so you can embed once and reload instantly on every visit. For large indexes, keep the index in a Web Worker so the page stays responsive. [`examples/worker`](examples/worker) is a complete Web Worker + IndexedDB recipe.

## Performance

20,000 real Wikipedia passages (768-D, `embeddinggemma-300m`), 100 held-out queries, Recall@10 against exact search. Median of 3 runs, Apple-silicon Mac, Node, single thread.

| Engine | WASM (gzip) | Index RAM | Build | Load | p50 query | p99 query | Recall@10 |
|---|---|---|---|---|---|---|---|
| **RustyRag** BQ+SQ8 | **32 KB** | 16.6 MB | **0.35 s** | **1.3 ms** | 0.29 ms | 0.38 ms | 98.9 % |
| **RustyRag** PQ4+SQ8 + IVF | **32 KB** | 17.3 MB | 1.2 s | 1.7 ms | **0.20 ms** | 0.32 ms | 93.2 % |
| **RustyRag** PQ4 (d=8) | **32 KB** | **1.0 MB** | 0.41 s | 0.1 ms | 0.12 ms | **0.16 ms** | 57.5 % |
| [EdgeVec](https://www.npmjs.com/package/edgevec) 0.9.0, HNSW + BQ | 223 KB | 58.6 MB | 36.0 s | — | 1.18 ms | 1.44 ms | 99.7 % |
| [voy-search](https://www.npmjs.com/package/voy-search) 0.6.3, k-d tree | 73 KB | 58.6 MB | 5.1 s | 1,318 ms | 14.3 ms | 15.1 ms | **100 %** |

At about the same recall, RustyRag answers queries **4× faster** than EdgeVec, builds the index **100× faster** and uses **3.5× less memory**. To be fair to the others: EdgeVec's npm build runs without SIMD, and Voy returns exact results. Absolute times depend on the machine; the ratios are the claim. Method and caveats: [How it works → Benchmarks](docs/impl.md#benchmarks).

## Choosing a mode

| You want | Options | Bytes / vector (768-D) |
|---|---|---|
| Best recall (default) | `{ mode: "bq+sq8" }` | 872 |
| Lowest latency, ≥ 20k vectors | `{ mode: "pq4+sq8", ivf: true }`, then search with `nprobe` ≈ 25–35 % of `index.ivfClusters` | ~920 |
| Smallest index | `{ mode: "pq4", pq4Subdim: 8 }` (~58 % recall) or `4` (~73 %) | 52 / 100 |
| No training at all | `{ mode: "bq" }` (~65 % recall) | 100 |

Raw f32 takes 3,072 B per vector. In the SQ8 modes, `oversample` trades speed for recall (default 16, or 32 above 10k vectors). Keep `rotate: true` (the default) for transformer embeddings.

## API

```ts
await init(wasm?)   // browser: load the module once (idempotent); optional in Node

// Create
RustyRag.build(ids, vectors, { dims, mode?, rotate?, pq4Subdim?, ivf? })   // the easy path
RustyRag.create({ dims, mode?, rotate?, pq4Subdim? })                      // empty index
RustyRag.fromBytes(bytes)

// Write
index.addBatch(ids, vectors)          // bulk insert; PQ4 modes train on the first batch
index.add(id, vector)
index.remove(id) → boolean            // marks as deleted
index.compact()                       // physically drop deleted vectors
index.buildIvf(clusters = 0)          // 0 = √N clusters

// Read
index.search(query, { k?, oversample?, nprobe?, slotFilter? }) → { id, score }[]
index.searchBatch(queries, { k?, oversample?, nprobe? }) → { id, score }[][]
index.toBytes() → Uint8Array

// Advanced (build() does these for you)
index.fitMean(sample) · index.setMean(mean) · index.trainPq4(sample, subdim?) · index.reserve(n)

// Info
index.size · dims · mode · rotated · hasIvf · ivfClusters · memoryBytes
index.free()                          // release WASM memory now (also works with `using`)
```

- `vectors` is a flat `Float32Array` (n × dims) or an array of arrays. IDs are `u32`.
- Results come best first; `score` approximates cosine similarity.
- Errors throw `RustyRagError`.
- **Filtering:** `slotFilter` is a `Uint32Array` bitset over insertion order (bit `i` = the i-th vector added). Rebuild it after `compact()`.
- If you use `create()` in a BQ mode, call `fitMean()` on a sample before inserting.

## Limits

- Requires **WebAssembly SIMD**: Chrome/Edge 91+, Firefox 89+, Safari 16.4+, Node 18+.
- Search is approximate.
- No metadata store: map IDs to your documents yourself.
- Single-threaded; run it in a Web Worker for big indexes. WASM memory grows but never shrinks.
- Best up to ~100k vectors. Beyond that, use an HNSW index or a server.

More detail in [How it works](docs/impl.md#limits).

## Building from source

Requirements: Rust with the `wasm32-unknown-unknown` target, `wasm-pack` and Node 18+. The smallest binary also needs nightly Rust with `rust-src`.

```bash
cargo test && wasm-pack test --node --release   # Rust + SIMD kernel tests

cd js && npm install
npm run build              # -> js/dist  (add `-- --stable` for stable Rust)
npm test
```

Run the benchmarks:

```bash
wasm-pack build --target nodejs --release --out-dir pkg-node
cd bench
pip install -r requirements.txt && python fetch_embeddings.py   # downloads the embeddings into bench/data
npm install && OVERSAMPLE=32 NPROBE=32 RUNS=3 npm run bench:20k
```

## Contributing

Issues and pull requests are welcome. Good places to start are on the [roadmap](docs/impl.md#roadmap): ID-based filters, better-balanced IVF clusters and fuzz tests for the snapshot loader.

## License

[MIT](LICENSE)
