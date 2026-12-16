# How RustyRag works

RustyRag is a nearest-neighbour search engine for embedding vectors, built to run **inside the browser** (or Node) with no server. It is written in Rust, has one dependency (`wasm-bindgen`), and compiles to a **32 KB gzipped** WebAssembly module.

This page explains the idea, the pipeline, how it was measured, and where it stops being the right tool.

---

## The idea in one line

> At browser scale, **compress hard, scan sequentially with SIMD, and re-rank a few candidates**, instead of walking a graph or tree over raw floats.

Most vector search libraries use HNSW, a graph index designed for millions of vectors on a server. Client-side RAG is a different job: usually **1k–100k chunks**, 384–1536 dimensions, on a laptop or phone you don't control. At that size:

- A graph's advantage (about log N hops instead of N comparisons) is small.
- Its costs are large: raw f32 vectors plus graph edges in memory, random memory access, and builds that take tens of seconds.
- A tight, sequential SIMD scan over a few MB of compressed codes fits in cache and finishes in a fraction of a millisecond.

RustyRag is built around that trade-off. It is a **search kernel**, not a database: it stores numeric IDs and vectors, and you keep your documents and metadata wherever you like.

---

## The pipeline

```text
 insert                                         search(q)
   |                                               |
 normalise → rotate (FWHT)                normalise → rotate (FWHT)
   |                                               |
 ┌─┴──────────────┬──────────────┐        [optional] pick the nearest clusters (IVF)
 1-bit code     4-bit code     8-bit code          |
 (BQ)           (PQ4)          (SQ8)      Stage 1: scan BQ or PQ4 codes with SIMD
                                                   → keep the best k × oversample
                                                   |
                                          Stage 2: re-score those with SQ8 → top k
```

### 1. Rotate to spread out outliers

Transformer embeddings have a few "outlier" dimensions with much larger values than the rest. Coarse quantisers handle that badly: one channel dominates and the others lose precision.

Before encoding anything, RustyRag applies a **randomised Fast Walsh–Hadamard Transform** (random sign flips, a Hadamard transform, a random permutation, and a second pass). It is an orthogonal rotation, so **dot products are preserved exactly**, but each outlier's energy is spread across all dimensions. It costs about 13k additions per 768-D vector and only an 8-byte seed is stored (a dense random rotation would need a 2.4 MB matrix).

### 2. A cheap first pass over compact codes

Two first-stage encodings are available:

- **BQ (1 bit per dimension).** Each dimension becomes one bit (above or below the data mean). Hamming distance between bit strings estimates the angle between vectors (SimHash). 768-D fits in 96 bytes, 32× smaller than f32.
- **PQ4 (4 bits per small group of dimensions).** Product quantisation with 16 centroids per sub-space. Because 16 entries fit exactly in one 128-bit SIMD register, one `swizzle` instruction does 16 table lookups at once ("FastScan"). This gives 32–64× compression.

The first pass keeps the best `k × oversample` candidates in a bounded heap.

### 3. Re-rank a few candidates precisely

In the `+sq8` modes, each vector also gets an **8-bit code** (one signed byte per dimension, plus a scale). Only the few hundred candidates from stage 1 are re-scored with an integer SIMD dot product. That recovers almost all the recall of exact search (98.9 % Recall@10 on real data) **without ever storing f32 vectors**.

### 4. Optional: scan only part of the index (IVF)

For larger indexes, `buildIvf()` groups vectors into about √N clusters with spherical k-means. A search scores the cluster centres, then scans only the `nprobe` nearest clusters. √N clusters balances the two costs: scoring centres and scanning lists. Vectors added after the build go to a small "tail" that every search also scans, so nothing is missed.

### 5. Filters and deletes

Deleted vectors are marked in a bitset, and filters use the same bitset format. Both are applied **64 vectors at a time**, and in PQ4 mode an entire 16-vector block is skipped when none of it is allowed. Because filtering happens before scoring, a selective filter never starves the top-k. `compact()` removes deleted vectors for good.

### 6. Snapshots

`toBytes()` writes a compact binary snapshot; `fromBytes()` loads it with no parsing or re-training. Loading 20k vectors takes about 1–2 ms. Every size and offset is bounds-checked, so a truncated or corrupted snapshot throws a normal error instead of crashing the page. The test suite checks every possible truncation and thousands of random byte corruptions.

Everything is deterministic (fixed seeds), so the same input always gives a byte-identical index.

---

## Benchmarks

**Setup:** 20,000 Wikipedia passages embedded with `google/embeddinggemma-300m` (768-D), plus 100 held-out queries that are *not* in the corpus. Ground truth is exact f32 search. Each RustyRag row is the median of 3 runs on an Apple-silicon Mac, Node, single thread. The harness is in [`bench/`](../bench) and can be re-run.

| Engine | Index RAM | Build | Load | p50 query | Recall@10 |
|---|---|---|---|---|---|
| **RustyRag** BQ+SQ8 | 16.6 MB | 0.35 s | 1.3 ms | 0.29 ms | 98.9 % |
| **RustyRag** PQ4+SQ8 + IVF | 17.3 MB | 1.2 s | 1.7 ms | 0.20 ms | 93.2 % |
| **RustyRag** BQ | 1.9 MB | 0.30 s | 0.2 ms | 0.15 ms | 66.3 % |
| **RustyRag** PQ4 (d=8) | 1.0 MB | 0.41 s | 0.1 ms | 0.12 ms | 57.5 % |
| EdgeVec 0.9 HNSW, f32 | 58.6 MB | 36.0 s | — | 0.79 ms | 96.9 % |
| EdgeVec 0.9 HNSW + BQ, rescored | 58.6 MB | 36.0 s | — | 1.18 ms | 99.7 % |
| voy-search 0.6 (k-d tree) | 58.6 MB + | 5.1 s | 1,318 ms | 15.2 ms | 100 % |

At about the same recall as EdgeVec's rescored mode, RustyRag is **~4× faster per query, ~100× faster to build, and uses ~3.5× less memory**.

**Reading these numbers fairly:**

- EdgeVec's npm build runs **without SIMD**. A SIMD build would narrow the latency gap; the memory and build-time gaps come from storing f32 and building a graph, so they would remain.
- Voy is **exact**, so its 100 % recall is the cost of exactness, not a flaw.
- Absolute times depend on the machine. The ratios are the claim.
- At 10k vectors, the picture is the same: BQ+SQ8 reaches 98.6 % recall at 0.15 ms p50 in 8.3 MB.

### Memory per vector (768-D)

| Mode | Bytes / vector | vs raw f32 (3,072 B) |
|---|---|---|
| `bq+sq8` | 872 | 3.5× smaller |
| `pq4+sq8` | ~920 | 3.3× smaller |
| `bq` | 100 | 31× smaller |
| `pq4` (d=4) | 100 | 31× smaller |
| `pq4` (d=8) | 52 | 59× smaller |

---

## Choosing settings

- **Default to `bq+sq8`.** Best recall and the fastest builds.
- **Above ~20k vectors and need lower latency?** Use `pq4+sq8` with `ivf: true`, and set `nprobe` to about 25–35 % of `index.ivfClusters`. Recall depends on the *fraction* of clusters probed, so raise `nprobe` as the index grows.
- **Tight memory budget?** Use `pq4`, and accept lower recall (~58–73 %). It works well as a pre-filter in front of a second stage of your own.
- **`oversample`** trades speed for recall in the SQ8 modes. The default is 16 up to 10k vectors and 32 above.
- Keep **`rotate: true`** for transformer embeddings.
- After many deletes, call `compact()`, and occasionally `buildIvf()` again to re-cluster.

---

## Limits

- Needs **WebAssembly SIMD**: Chrome/Edge 91+, Firefox 89+, Safari 16.4+, Node 18+.
- Search is **approximate**.
- IDs are `u32`; there is no metadata store. `remove(id)` is a linear scan.
- Filters address **insertion slots**, not IDs, and must be rebuilt after `compact()`.
- With IVF, a very selective filter can return fewer than `k` results, because only probed clusters are scanned.
- **Single-threaded** by design (WASM threads need cross-origin isolation headers). Run it in a Web Worker instead; queries take well under a millisecond.
- WASM memory grows but never shrinks. Building copies the input once (about 61 MB for 20k × 768), so very large inserts should be split into batches.
- Past roughly **100k–500k vectors**, a graph index (HNSW) or a server will serve you better.

## Roadmap

- Win back IVF query latency at 20k+ vectors (better-balanced clusters).
- Residual IVF-PQ, the biggest available recall gain for pure PQ4.
- 8-bit IVF centroids to make cluster probing 4× cheaper.
- Filters by ID instead of insertion slot.
- Fuzz testing of the snapshot loader, and CI.

Contributions are welcome. Issues and pull requests are open on [GitHub](https://github.com/dremknit/RustyRag).
