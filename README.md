# RustyRag

[![npm](https://img.shields.io/npm/v/rustyrag-wasm)](https://www.npmjs.com/package/rustyrag-wasm)
[![license](https://img.shields.io/npm/l/rustyrag-wasm)](https://github.com/dremknit/RustyRag/blob/master/LICENSE)

**Tiny (32 KB) WebAssembly vector search for client-side RAG.** Sub-millisecond queries at ~99 % recall, indexes 3.5–56× smaller than raw f32, zero dependencies.

Written in Rust and built for 1k–100k embeddings (384–1536 dims) in a browser tab, a Web Worker or Node, with no server. Instead of walking a graph over raw floats, it **compresses, scans with SIMD, and re-ranks**:

- A **randomised FWHT rotation** spreads out the outlier channels in transformer embeddings, so cheap quantisers keep working.
- **1-bit (BQ) or 4-bit FastScan (PQ4) codes** give a fast first pass, then an **8-bit (SQ8) re-rank** refines the top candidates.
- Optional **√N IVF** lets a search scan only part of the index.
- **Binary snapshots** are validated on load and reload in milliseconds.

## Install

```bash
npm install rustyrag-wasm
```

ESM, with TypeScript types included. Works in browsers, bundlers (Vite, webpack 5, Rollup) and Node 18+.

## Usage

```js
import { init, RustyRag } from "rustyrag-wasm";

await init(); // browser: fetch + compile the .wasm once (Node: optional, loads on import)

// ids: u32 ids; vectors: flat Float32Array (n × dims) or an array of arrays
const index = RustyRag.build(ids, vectors, { dims: 768 });

const hits = index.search(queryEmbedding, { k: 10 });
// → [{ id: 42, score: 0.83 }, ...]  best first, score ≈ cosine similarity

const bytes = index.toBytes();               // save to IndexedDB, OPFS, a file…
const restored = RustyRag.fromBytes(bytes);  // a corrupted snapshot throws, never crashes
```

For large indexes, run the index in a worker to keep the UI thread free. See [`examples/worker`](https://github.com/dremknit/RustyRag/tree/master/examples/worker) for a complete Web Worker + IndexedDB recipe: with 20k vectors, a later visit restores the saved index in ~12 ms.

## Performance

20,000 real 768-D embeddings (Wikipedia, `embeddinggemma-300m`), 100 queries, Recall@10 against exact search. Each figure is the median of 3 runs on an Apple-silicon Mac (Node 23, single thread).

| Engine | WASM (gzip) | Index RAM | Build | Load | p50 query | p95 query | p99 query | Recall@10 |
|---|---|---|---|---|---|---|---|---|
| **RustyRag** BQ+SQ8 | **32 KB** | 16.6 MB | **0.35 s** | **1.3 ms** | 0.29 ms | 0.31 ms | 0.38 ms | 98.9 % |
| **RustyRag** PQ4+SQ8 + IVF | **32 KB** | 17.3 MB | 1.2 s | 1.7 ms | **0.20 ms** | **0.22 ms** | 0.32 ms | 93.2 % |
| **RustyRag** PQ4 (d=8) | **32 KB** | **1.0 MB** | 0.41 s | 0.1 ms | 0.12 ms | 0.12 ms | **0.16 ms** | 57.5 % |
| [EdgeVec](https://www.npmjs.com/package/edgevec) 0.9.0, HNSW + BQ | 223 KB | 58.6 MB | 36.0 s | — | 1.18 ms | 1.26 ms | 1.44 ms | 99.7 % |
| [voy-search](https://www.npmjs.com/package/voy-search) 0.6.3, k-d tree | 73 KB | 58.6 MB | 5.1 s | 1,318 ms | 14.3 ms | 14.9 ms | 15.1 ms | **100 %** |

At about the same recall, RustyRag answers queries 4× faster than EdgeVec, builds the index 100× faster and uses 3.5× less memory. Caveats: EdgeVec's npm build runs without SIMD, and Voy returns exact results. Absolute times depend on the machine; the ratios are the claim. Full method: [docs/impl.md §9](https://github.com/dremknit/RustyRag/blob/master/docs/impl.md#9-benchmarks).

## Choosing a mode

| Need | Options | Bytes / vector (768-D) |
|---|---|---|
| Best recall (default) | `{ mode: "bq+sq8" }` | 872 |
| Lowest latency, ≥ 20k vectors | `{ mode: "pq4+sq8", ivf: true }`, search with `nprobe` ≈ 25–35 % of `index.ivfClusters` | ~920 |
| Hard memory cap | `{ mode: "pq4", pq4Subdim: 8 }` (~58 % recall) or `4` (~73 %) | 52 / 100 |
| No training | `{ mode: "bq" }` (~65 % recall) | 100 |

For comparison, raw f32 takes 3,072 B per vector. In the SQ8 modes, `oversample` trades speed for recall: the default is 16, or 32 above 10k vectors. Keep `rotate: true` (the default) for transformer embeddings.

## API

```ts
await init(wasm?)                                   // browser: load the module (idempotent)

RustyRag.create({ dims, mode?, rotate?, pq4Subdim? })
RustyRag.build(ids, vectors, { dims, mode?, rotate?, pq4Subdim?, ivf? })
RustyRag.fromBytes(bytes)

index.addBatch(ids, vectors)        // bulk insert; PQ4 modes train on the first batch
index.add(id, vector)
index.remove(id) → boolean          // tombstone
index.compact()                     // physically drop removed vectors
index.buildIvf(clusters = 0)        // 0 = √N
index.search(query, { k?, oversample?, nprobe?, slotFilter? }) → Hit[]
index.searchBatch(queries, { k?, oversample?, nprobe? }) → Hit[][]
index.toBytes() → Uint8Array
index.size · dims · mode · hasIvf · ivfClusters · memoryBytes
index.free()                        // release WASM memory (also supports `using`)
```

Errors throw `RustyRagError`. `slotFilter` is a `Uint32Array` bitset over insertion slots (bit `i` = the i-th vector added) for metadata filtering.

## Limits

- Requires **WebAssembly SIMD**: Chrome/Edge 91+, Firefox 89+, Safari 16.4+, Node 18+.
- Search is approximate.
- IDs are `u32`. There is no metadata store: map the IDs to your documents yourself.
- Runs single-threaded. WASM memory grows but never shrinks.
- The sweet spot is ≤ ~100k vectors. Beyond that, use an HNSW index or a server.

## How it works

[docs/impl.md](https://github.com/dremknit/RustyRag/blob/master/docs/impl.md) walks through the implementation layer by layer and covers the snapshot format, memory model, benchmarks and roadmap.

## Building from source

Requirements: Rust with the `wasm32-unknown-unknown` target, `wasm-pack` and Node 18+. The smallest binary also needs nightly Rust with `rust-src`.

```bash
cargo test && wasm-pack test --node --release   # Rust + SIMD kernel tests

cd js && npm install
npm run build              # → js/dist  (add `-- --stable` for stable Rust)
npm test
```

To run the benchmarks:

```bash
wasm-pack build --target nodejs --release --out-dir pkg-node
cd bench
pip install -r requirements.txt && python fetch_embeddings.py   # downloads the embeddings into bench/data
npm install && OVERSAMPLE=32 NPROBE=32 RUNS=3 npm run bench:20k
```

## License

[MIT](https://github.com/dremknit/RustyRag/blob/master/LICENSE) © Subhajit Gorai
