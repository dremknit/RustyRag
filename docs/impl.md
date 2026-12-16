# RustyRag — Implementation, Status & Benchmarks

> This file walks the codebase **bottom-up**, from bit-level primitives to the JS API. It then covers status, memory, benchmarks, limitations, and a Q&A for defending the project.

---

## Table of contents

1. [What RustyRag is (and is not)](#1-what-rustyrag-is-and-is-not)
2. [Where the project stands](#2-where-the-project-stands)
3. [Repository map and public API](#3-repository-map-and-public-api)
4. [Architecture and data model](#4-architecture-and-data-model)
5. [Bottom-up walkthrough](#5-bottom-up-walkthrough)
6. [End-to-end traces](#6-end-to-end-traces)
7. [The RRAG v2 snapshot format](#7-the-rrag-v2-snapshot-format)
8. [Memory model, verified against measurements](#8-memory-model-verified-against-measurements)
9. [Benchmarks](#9-benchmarks)
10. [Choosing a mode and tuning](#10-choosing-a-mode-and-tuning)
11. [Known limitations and verified defects](#11-known-limitations-and-verified-defects)
12. [Roadmap](#12-roadmap)
13. [Defending the project: Q&A](#13-defending-the-project-qa)

---

## 1. What RustyRag is (and is not)

**RustyRag** is a ~3.2 k-line Rust crate compiled to a **32.1 KiB (gzip) WebAssembly module** that provides **approximate nearest-neighbour search over embedding vectors inside a browser or Node process**. It is built for the client-side RAG regime: 1 k–50 k chunks and 384–1536 dimensions, on hardware you don't control.

Its thesis, in one line: **at browser scale, compress hard, scan sequentially with SIMD, and re-rank a few candidates**, rather than walking a graph or tree over raw floats.

The four techniques it combines:

| Technique | Purpose | File |
|---|---|---|
| Randomised dyadic FWHT rotation | Spread outlier energy so cheap quantisers work | `fwht.rs` |
| BQ / PQ4-FastScan / SQ8 quantisation | 4×–64× compression; integer SIMD scoring | `quantise.rs`, `pq4.rs`, `distance.rs` |
| √N IVF in CSR layout | Scan only a fraction of the data at larger N | `ivf.rs` |
| u64 bitsets | Tombstones + pre-filters, 64 slots per op | `bitset.rs` |

**Scope — what it does:** add (single/batch), delete (tombstone), compact, build/rebuild IVF, top-k search (plain, bitset-filtered, batch), binary snapshot save/load, memory reporting.

**Non-goals (by design):** string IDs, metadata storage or query DSLs, persistence (the caller stores the `Uint8Array`, e.g. in IndexedDB), multithreading, exact search, and corpora of millions of vectors. It is a **search kernel**, not a vector database.

---

## 2. Where the project stands

| Aspect | State (as of these docs) |
|---|---|
| Version | `0.3.0` (`Cargo.toml`) |
| Code | 8 modules, 3,361 lines in `src/` (engine 1,623 · pq4 464 · ivf 407 · lib 210 · distance 210 · bitset 184 · fwht 175 · quantise 88), plus `tests/web.rs` (116) |
| Tests | 9 native tests (`cargo test`) + 6 WASM SIMD-vs-scalar tests (`wasm-pack test --node`, debug and `--release`), **all passing** |
| Builds | Web (`pkg/`) and Node (`pkg-node/`) bundles built; nightly minimal build = **81,409 B raw / 32,864 B gzip / 27,663 B brotli** (`logs/size/size_4.log`) |
| Benchmarks | Real Gemma 768-D Wikipedia embeddings (10 k, 20 k) vs EdgeVec and voy-search; synthetic 5 k / 20 k suites; logs in `logs/run/` |
| Git | The v0.3 rewrite is **uncommitted** on `master`: the v0.1 tree (`src/index/hnsw.rs`, `cache.rs`, `storage/idb.rs`, `utils/error.rs`, …) shows as deleted and the new flat modules as untracked |
| Packaging | npm package **`rustyrag-wasm`** in `js/` (the name `rustyrag` is taken on npm by an unrelated project): a TypeScript wrapper (`RustyRag` class, named modes, `Hit[]` results, `RustyRagError`), separate browser and Node entries chosen through `exports` conditions, a build script (nightly wasm-pack → tsc → `dist/`), and 16 API tests run against the built package. Examples: a browser page, a Web Worker + IndexedDB recipe, a Node script. README rewritten around the real-data results. The packed tarball is 47.6 kB, verified by installing it into a fresh project (typechecks under NodeNext and Bundler resolution) and in headless Chrome. |
| Not done | `npm publish` itself, coverage-guided fuzzing, id-based filters (see `to-do.txt` and §12) |

**Evolution:**

```text
v0.1  HNSW graph + LRU cache + IndexedDB (web-sys) + raw f32      -> heavy, slow build, large binary
v0.2  dropped HNSW/cache/IDB/serde; 16-B aligned BQ + SQ8 arenas;
      mean-centred BQ; compact(); RRAG v1 snapshots
v0.3  + dyadic FWHT, PQ4 FastScan, sqrt(N) IVF-CSR, bitset filters,
      batch reordering, RRAG v2 validated snapshots, size work (50.5 KB -> 31.3 KiB gz)
      hardening pass: snapshot-loader fixes + tests, SIMD kernel tests,
      ~45 % lower build-time memory, 2x faster IVF builds (-> 32.1 KiB gz)
```

---

## 3. Repository map and public API

```text
rusty-rag/
├── Cargo.toml            # single dep wasm-bindgen 0.2; release: O3, fat LTO, cgu=1, panic=abort, strip; wasm-opt flags
├── .cargo/config.toml    # -C target-feature=+simd128 for wasm32-unknown-unknown
├── src/
│   ├── quantise.rs       # L0: strides, normalise, BQ/SQ8 encode + reconstruct
│   ├── bitset.rs         # L0: u64 bitset, filter AND, set-bit iteration
│   ├── fwht.rs           # L1: OrthogonalRotator (R = H D2 P H D1)
│   ├── distance.rs       # L2: SIMD128 kernels + scalar fallbacks
│   ├── pq4.rs            # L3: PQ4 codebook, u8 LUT, transposed block arena
│   ├── ivf.rs            # L4: spherical k-means, CSR, cluster FastScan blocks, compact remap
│   ├── engine.rs         # L5: IndexCore: modes, add/remove/compact/search/snapshot
│   └── lib.rs            # L6: #[wasm_bindgen] CompactIndex facade
├── bench/                # bench.mjs (Node harness), fetch_embeddings.py, data/*.f32
├── pkg/, pkg-node/       # wasm-pack outputs (gitignored)
├── logs/                 # size + benchmark run logs (gitignored)
└── docs/                 # this write-up
```

**JS API (`CompactIndex`):**

| Method | Notes |
|---|---|
| `new CompactIndex(dims, mode, use_fwht, pq4_subdim)` | mode 0=BQ, 1=PQ4, 2=BQ+SQ8, 3=PQ4+SQ8; `pq4_subdim` 0 → 4 |
| `fit_mean(Float32Array)` / `set_mean(Float32Array)` | before inserting; used by BQ thresholds |
| `train_pq4(Float32Array, subdim)` | optional: `add_batch` auto-trains on its first batch |
| `reserve(n)` | pre-size arenas |
| `add(id, Float32Array)` / `add_batch(Uint32Array, Float32Array)` | PQ modes need a trained codebook for `add` |
| `remove(id) -> bool` | tombstones **all** slots with that id; O(N) |
| `compact()` | reclaim tombstones in place; remaps IVF |
| `build_ivf(num_clusters) -> clusters` | 0 → clamp(round(√N), 4, 256) |
| `search(q, k, oversample, nprobe) -> SearchResult` | `nprobe` 0 → max(4, ⌈C/8⌉); `oversample` used only in SQ8 modes |
| `search_filtered(q, k, os, np, Uint32Array)` | bit *s* = slot *s* allowed |
| `search_batch(flatQ, k, os, np) -> BatchSearchResult` | `ids`/`scores` flattened + `counts` per query |
| `to_bytes() -> Uint8Array` / `CompactIndex.from_bytes(bytes)` | RRAG v2 |
| `len, dims, mode, has_fwht, has_mean, has_ivf, ivf_clusters, memory_bytes` | introspection |

---

## 4. Architecture and data model

```text
           add / add_batch                                   search(q)
                 |                                               |
     normalize -> FWHT rotate                         normalize -> FWHT rotate
                 |                                               |
   +-------------+--------------+                 [IVF?] probe top-nprobe centroids (f32 dot)
   |             |              |                                |
 BQ bits     PQ4 nibbles     SQ8 i8+scale            Stage 1: Hamming (BQ) or FastScan (PQ4)
 bq_data    pq4_arena|tail   sq8_data/scales         over probed CSR lists + tail, or flat bitset scan
   |             |              |                    -> bounded heap of cand_k = k*os (SQ8) or k
   +------ slot i (row) --------+                                |
   ids[i]  alive bit i                               [SQ8?] Stage 2: dot_i8 re-rank -> top-k
                                                                 |
         build_ivf: reconstruct -> spherical k-means -> CSR + cluster-packed PQ4 blocks
```

### `IndexCore` fields and their invariants

| Field | Type | Invariant |
|---|---|---|
| `dims` | `usize` | > 0 |
| `mode` | `QuantMode` | fixed at construction |
| `bq_len`, `sq8_len` | `usize` | `bq_stride(dims)`, `sq8_stride(dims)`: multiples of 16 |
| `rotator` | `Option<OrthogonalRotator>` | `Some` iff FWHT enabled; regenerable from the seed |
| `mean` | `Option<Vec<f32>>` | length `dims`, in rotated space; only set while the index is empty |
| `ids` | `Vec<u32>` | length = **slot count** (`count`), dead slots included |
| `alive` | `Bitset` | `len == count`; `ones == live count` |
| `bq_data` | `Vec<u8>` | `count * bq_len` if mode uses BQ, else empty |
| `pq4_codebook` | `Option<Pq4Codebook>` | `Some` once trained (PQ modes) |
| `pq4_arena` | `Pq4BlockArena` | codes for **all slots** when IVF is `None`; cleared once IVF is built |
| `pq4_tail` | `Pq4BlockArena` | codes for slots `ivf.indexed_slots..count` when IVF is `Some` |
| `sq8_scales`, `sq8_data` | `Vec<f32>`, `Vec<i8>` | `count` and `count * sq8_len` if mode uses SQ8 |
| `ivf` | `Option<IvfCsrIndex>` | lists only slots that were live at build time, all `< indexed_slots` |

**Slot space vs ID space:** everything internal is indexed by slot. IDs are mapped only when results are emitted (`self.ids[slot]`). Filters are in slot space.

---

## 5. Bottom-up walkthrough

### 5.1 Layer 0a — `quantise.rs` (strides, normalisation, BQ/SQ8)

```rust
pub const fn bq_stride(dims: usize) -> usize { ((dims + 127) / 128) * 16 }   // bits padded to 128
pub const fn sq8_stride(dims: usize) -> usize { ((dims + 15) / 16) * 16 }    // bytes padded to 16
```

- **Why these strides:** every vector starts on a 16-byte boundary and its tail is zero, so SIMD kernels process whole 16-byte chunks with no remainder loop. Padding zeros are neutral: in BQ both query and database have 0 bits there, so XOR = 0; in SQ8, 0 × anything = 0.
- `normalize_into`: sum of squares → if ≤ 1e-12, fill zeros and return false; else multiply by `1/sqrt`.
- `quantise_bq_into(vec, mean, out)`: zero the output, set bit `i` (LSB-first in byte `i>>3`) when `x_i >= mean_i` (or ≥ 0). Two loop variants avoid a per-element `Option` check.
- `quantise_sq8_into`: `max_abs` → `scale = max_abs/127` → `round(x·127/max_abs)` clamped to ±127 → returns `scale` (0 for zero vectors). Symmetric, per vector.
- `reconstruct_bq_into` (bits → ±1/√D) and `dequantise_sq8_into` (i8 × scale) exist **only so `build_ivf` can cluster without stored f32**.

### 5.2 Layer 0b — `bitset.rs`

`Bitset { words: Vec<u64>, len, ones }`, with `ones` cached so `len()` of the index (live count) is O(1).

- `push(bool)` appends; `set(idx, val)` returns whether it changed and keeps `ones` in sync; `get` out-of-range → false.
- `from_parts(words, len)` (snapshot load) **masks bits beyond `len`** in the last word and recomputes `ones`, so corrupted high bits can't create phantom slots.
- `reset_all_ones(count)` (after compact) writes full words plus a partial last word `(1 << rem) - 1`.
- `active_word(w, filter)` = `words[w] & (filter[2w] | filter[2w+1] << 32)`, with missing filter words treated as 0. `is_active(slot, filter)` is the per-slot version used inside IVF lists.
- `for_each_bit(mask, base, f)`: the `trailing_zeros` + `mask &= mask - 1` loop.

### 5.3 Layer 1 — `fwht.rs` (`OrthogonalRotator`)

Construction (`new(dims, seed)`):
1. **Dyadic blocks:** repeatedly take `block_len = 1 << (BITS-1-leading_zeros(rem))`, the largest power of two ≤ remainder, storing `(offset, len, 1/sqrt(len))`. 768 → [(0,512),(512,256)].
2. **Signs:** `signs1[i]`, `signs2[i]` = ±1 from the low bit of successive `splitmix64` outputs.
3. **Permutation:** Fisher–Yates over `0..dims` with `splitmix64`.

`rotate_into(input, scratch, out)`:
```text
scratch = input ⊙ signs1            ; D1
per block: FWHT + scale 1/√len      ; H_block
out[i] = scratch[perm[i]] ⊙ signs2  ; P then D2
per block: FWHT + scale 1/√len      ; H_block
```
No allocation: the caller owns `scratch`/`out`. Only `seed` is persisted; `from_bytes` rebuilds an identical rotator.

### 5.4 Layer 2 — `distance.rs` (kernels)

Four kernels, each with a SIMD version (`cfg(all(target_arch="wasm32", target_feature="simd128"))`) and a scalar fallback producing the same integer results:

| Kernel | Inputs | Output | Used for |
|---|---|---|---|
| `hamming_distance(a,b)` | two BQ codes (len % 16 == 0) | `u32` differing bits | BQ first pass |
| `dot_i8(a,b)` | two SQ8 codes | `i32` | SQ8 re-rank |
| `dot_f32(a,b)` | f32 slices (any length) | `f32` | IVF centroids |
| `pq4_fastscan_block16(block, lut, pair_count, out)` | one 16-vector block + u8 LUT | `[u32;16]` LUT sums | PQ4 first pass |

The 64-pair `u16` → `u32` flush is the overflow guard.

### 5.5 Layer 3 — `pq4.rs` (codebook, LUT, block arena)

**Layout** (`compute_layout(dims, subdim)`): `M = ceil(dims/sd)`, at least 2, rounded up to even, so `pair_count = M/2` bytes per vector. 768-D: sd=4 → M=192 → 96 B; sd=8 → M=96 → 48 B.

**Training** (`train(rotated_flat, dims, subdim, max_samples=2048, iters=10, seed)`):
- deterministic strided sample of up to 2048 vectors (`sample_indices(total, max)`, also used by `IndexCore::train_pq4` to pick the rows to rotate);
- per sub-space: copy the sub-vectors into a contiguous `sub_vecs` buffer (zero-padded past `dims`) → k-means++ (D² roulette via `xorshift64`) → 10 Lloyd iterations → reseed empty clusters.
- Buffers (`sub_vecs`, `min_dist`, `sums`, `counts`) are allocated once and reused across all M sub-spaces.

**Encoding** (`encode_into`): for each pair `p`, find the nearest of 16 centroids in sub-spaces `2p` and `2p+1` (squared L2; padded dims contribute `c²`), then pack `(hi << 4) | lo`.

**Query LUT** (`build_query_lut`): `raw[m][k] = q^(m)·c_{m,k}`, track per-sub-space `min` and global `max_span`, `scale = max_span/255`, `lut_u8 = round((raw - min)/scale)`, `bias = Σ min`. `decode_score(sum) = bias + sum·scale`. Cost: 16·D multiply-adds (12 k at 768-D).

**`Pq4BlockArena`** (transposed storage): `push_codes` writes byte `p` of vector `count` to `blocks[block·stride + p·16 + lane]`, zero-extending by one whole block when a new block starts (`lane == 0`). `extract_codes` performs the inverse gather (used by `compact` and `build_ivf`). `block_slice(b)` hands the kernel exactly `pair_count·16` bytes.

### 5.6 Layer 4 — `ivf.rs` (`IvfCsrIndex`)

`build(dims, requested, live_slots, reconstruct, indexed_slots, pq4_codes, seed)`, where `reconstruct: FnMut(i, &mut [f32])` writes live vector `i`'s approximate rotated form into a caller buffer. The caller never builds an N×D matrix.
1. Validate sizes with `checked_mul`.
2. `k = requested or clamp(round(√n), 4, 256)`, then clamp to `[1, n]`.
3. Strided training sample: `train_n = min(n, 32k, 2048)` (`TRAIN_PER_CLUSTER`, `MAX_TRAIN`). Only these rows are reconstructed into a `train_n × D` buffer.
4. **Spherical k-means++** with distance `max(0, 1 − dot)`, then **at most 5 Lloyd iterations** (`MAX_LLOYD_ITERS`), stopping early when no training point changes cluster. The summed centroids are normalised, and empty clusters are reseeded. The training buffer is then dropped.
5. **Assign every live vector** (reconstructed one at a time into a single reused `D`-length buffer) to its best centroid → `cluster_sizes` → prefix sum → `offsets[k+1]` → cursor scatter → `slots[n]` (counting-sort CSR). `pos_to_live_idx` records which input row went to each CSR position.
6. If PQ4: `blk_offsets[c+1] = blk_offsets[c] + ceil(len_c/16)`, then copy each member's code into **cluster-contiguous transposed blocks**. Lane = local index within the cluster.

`probe_clusters(q, nprobe, out)`: score all C centroids (`dot_f32`) and maintain a **sorted top-p buffer**: skip if not better than the current p-th; else `partition_point` + `insert` (and `pop` when full). This is O(C·p) in the worst case and O(C) typically, and it avoids instantiating `select_nth_unstable` + `sort`.

`primary_cluster(q)`: argmax centroid (for batch ordering).

`remap_after_compact(old_to_new, new_indexed)`: for each cluster, keep the members whose `old_to_new[slot] != u32::MAX`, rewriting slot numbers, and re-pack that cluster's FastScan blocks from the surviving lanes. **k-means is not re-run.** The centroids stay valid because removing points doesn't move the true data distribution much. Rebuild IVF if heavy churn has degraded the clusters.

### 5.7 Layer 5 — `engine.rs` (`IndexCore`)

#### Construction and pre-training
- `new(dims, mode, use_fwht, pq4_subdim)`: validates `1 ≤ dims ≤ 65,536` (`MAX_DIMS`), picks `sd` (0 → 4), and creates the rotator with `DEFAULT_FWHT_SEED`.
- `fit_mean(vectors)`: preprocesses every vector (normalise + rotate), accumulates in **f64**, and stores the mean in rotated space. Requires an empty index, because existing BQ codes would be inconsistent with a new threshold.
- `train_pq4(sample, subdim)`: picks the ≤ 2048 strided rows **first**, preprocesses only those into a new f32 buffer (≤ 6 MB at 768-D), and calls `Pq4Codebook::train(…, PQ4_TRAIN_SAMPLES = 2048, PQ4_TRAIN_ITERS = 10, seed)`. The codebook is byte-identical to the old rotate-everything version. It creates fresh arenas with the right `pair_count`. Empty index only.

#### Insert
- `add_batch(ids, vectors)`: checked length test → auto `train_pq4(vectors)` if a PQ mode has no codebook → `reserve(n)` → **one set of scratch buffers** → per vector `preprocess_fast` + `push_preprocessed`.
- `push_preprocessed(id, v, pq_tmp)`: push id and alive bit; if BQ: grow `bq_data` by one stride and encode; if PQ4: encode, then push into `pq4_tail` if IVF exists or into `pq4_arena` otherwise; if SQ8: grow `sq8_data`, encode, push the scale.

#### Delete and compact
- `remove(id)`: linear scan of `ids`; clear the alive bit of every live match.
- `compact()`: early-out if nothing is dead. Otherwise, one pass `read → write`:
  - `old_to_new[read] = write`; count `new_indexed` (live slots below the old `indexed_slots`);
  - move `ids`, the BQ stride and the SQ8 stride/scale left with `copy_within`;
  - PQ4 without IVF: rebuild `pq4_arena` by extract + push; with IVF: rebuild `pq4_tail` from tail slots only (indexed codes live in the IVF blocks);
  - truncate + `shrink_to_fit`, `alive.reset_all_ones(write)`, `ivf.remap_after_compact(old_to_new, new_indexed)`.

  The invariant "IVF lists cover exactly the live slots `< indexed_slots`, and the tail covers `indexed_slots..count`" is preserved because compaction keeps relative order.

#### Build IVF
`build_ivf(num_clusters)`:
1. Gather live slots via bitset iteration.
2. For each live slot, recover its **PQ4 code** (from the old IVF blocks via a slot → (cluster, lane) table if an IVF already exists; from `pq4_tail` for tail slots; from `pq4_arena` otherwise) into a compact `flat_pq4` buffer (`pair_count` bytes per vector; no f32 copy).
3. Pass a `reconstruct` closure that rebuilds an approximate rotated vector on demand from the **best available code**: SQ8 if present (dequantise + renormalise), else PQ4 (centroid concat + renormalise), else BQ (±1/√D).
4. `IvfCsrIndex::build(…, reconstruct, indexed_slots = total_slots, …)`.
5. In PQ modes: **clear `pq4_arena`** and reset `pq4_tail` (their codes now live in cluster blocks).

Calling `build_ivf` again later re-clusters everything, including the tail.

#### Search
`search(q, k, oversample, nprobe, filter)`:
1. Length check; if `k == 0` or the index is empty → empty result.
2. Preprocess `q` (normalise + rotate) → `search_preprocessed`.

`search_preprocessed`:
- `k_clamped = min(k, live)`; `cand_k = min(k_clamped·max(os,1), live)` in SQ8 modes, else `k_clamped`.
- If IVF: `eff_probe = nprobe or max(4, ⌈C/8⌉)` (capped at C) → `probe_clusters`.
- Dispatch to `search_pq4_path` or `search_bq_path`.

`search_bq_path`:
- Encode the query to BQ with the same mean.
- `push_slot(slot)`: Hamming → bounded **max-heap** of `(dist, slot)` of size `cand_k`.
- IVF: iterate probed CSR lists (per-slot `is_active`), then the tail `indexed_slots..count`. Flat: word-level `active_word` + `for_each_bit`.
- No SQ8: `into_sorted_vec` → ids + `cos_unit_pi(dist·π/D)` scores. SQ8: pass the candidate slots to `rescore_sq8`.

`search_pq4_path`:
- Build the u8 LUT once.
- Heap stores `(!score, slot)`, so the max-heap top is the lowest score.
- IVF: per probed cluster, per 16-lane block: build a **16-bit active mask** from `is_active` → **skip the block if 0** → FastScan → iterate the mask bits to push candidates. Then the same for `pq4_tail` blocks.
- Flat: per 64-bit `active_word`, split it into four 16-bit masks → each nonzero mask runs FastScan on block `(w<<2)|sub` → push. (Slot = block·16 + lane, because the flat arena is in slot order.)
- No SQ8: `decode_score(!inv)`. SQ8: `rescore_sq8`.

`rescore_sq8(rot_q, candidates, k)`:
- Quantise the query to SQ8 (symmetric).
- For each candidate: `dot_i8 · q_scale · scale[slot]` → `f32_to_desc_key` → bounded heap of `(key, id)` of size k.
- `into_sorted_vec` → best first; `desc_key_to_f32` decodes the scores exactly.

`search_batch(queries, k, os, np)`: preprocess all queries; if IVF exists, order them by `(primary_cluster, qi)` using `BinaryHeap::from(order).into_sorted_vec()`; run each with **no filter**; scatter back into original order; flatten with `counts`.

#### Score semantics by mode

| Mode | Returned score |
|---|---|
| BQ | $\cos(\pi d_H / D)$, the SimHash angle estimate |
| PQ4 | $\text{bias} + \text{scale}\cdot\sum$ LUT ≈ $q\cdot\hat u$ |
| BQ+SQ8 / PQ4+SQ8 | $s_q s_u \sum q_i u_i$ ≈ cosine |

All are approximations of cosine on unit vectors, but they are not calibrated identically across modes.

### 5.8 Layer 6 — `lib.rs`

A thin facade. `CompactIndex { inner: IndexCore }` forwards each method, converting `&'static str` errors with `JsValue::from_str`. `SearchResult` / `BatchSearchResult` own `Vec`s and expose cloning getters. Nothing else crosses the boundary.

---

## 6. End-to-end traces

### 6.1 `add_batch` in PQ4+SQ8 with FWHT (20 k × 768)
1. JS passes `Uint32Array(20k)` + `Float32Array(15.36 M)`; wasm-bindgen copies 61 MB into WASM memory.
2. There is no codebook yet, so `train_pq4(all vectors)` picks 2048 strided rows, preprocesses only those into a temporary 6 MB buffer, and trains 192 sub-spaces × 16 centroids (~0.3 G flops).
3. `reserve(20k)`: `pq4_arena` reserves 1250 blocks × 1536 B, `sq8_data` 15.36 MB, `sq8_scales` 80 KB, plus `ids`/`alive`.
4. Per vector: normalise → rotate (2 FWHT passes) → PQ4 encode (192 × 16 distance evals) → push into the transposed arena → SQ8 encode → push.
5. Result: 1.92 MB of PQ4 blocks + 15.36 MB SQ8 + 80 KB scales + 80 KB ids + 2.5 KB alive + 48 KB codebook.

### 6.2 `build_ivf(0)` on that index
1. Live = 20 k. For each live slot, extract its PQ4 code from `pq4_arena` into `flat_pq4` (1.92 MB). No f32 copy of the data is made.
2. `k = round(√20000) = 141`; `train_n = min(20000, 4512, 2048) = 2048`. The 2048 training rows are reconstructed (dequantise SQ8 + renormalise) into a 6 MB buffer.
3. k-means++ (141 picks over 2048 points), ≤ 5 Lloyd iterations with early stop, drop the buffer, then assign all 20 k, each reconstructed on the fly into one 3 KB buffer → CSR (`offsets[142]`, `slots[20k]`).
4. Cluster-contiguous PQ4 blocks (≈ 1250 + ~70 padding blocks).
5. `pq4_arena.clear()`; `pq4_tail` reset. `indexed_slots = 20000`.

### 6.3 `search(q, 10, 32, 32)` on that index
1. Normalise + rotate q (~13 k flops).
2. `k_clamped = 10`, `cand_k = 320`.
3. Probe: 141 × 768-D f32 dots (433 KB read) → top 32 clusters, sorted.
4. Build the u8 LUT (192 × 16 = 3 KB) once.
5. For 32 clusters (~4.5 k vectors if lists were even, ~300 blocks; more in practice, since nearby lists tend to be the large ones, §9.6): 16-bit active mask → FastScan (96 pair iterations) → push into the 320-slot heap with O(1) rejections.
6. Tail: empty.
7. `rescore_sq8`: quantise q, then 320 × `dot_i8` (48 SIMD iterations each) → top-10 heap → decode.
8. Measured p50 **0.20 ms**, recall **93.2 %** (real data, 20 k, `run_5`; it was 0.19 ms / 92.3 % before the IVF training change, §9.6).

### 6.4 `search_filtered` on a flat BQ index
Per 64-slot word: `alive & (f[2w] | f[2w+1]<<32)`. A zero word is skipped in one compare; otherwise only the set bits are visited via `trailing_zeros`. Hamming runs only for eligible slots, so the cost scales with the number of allowed slots, not N.

### 6.5 Delete → compact → snapshot → reload (from the engine test)
`remove(i)` for 79 IDs clears 79 bits (live 401 → 322, counting the tail vector) → `compact()` shifts SQ8 rows left, rebuilds `pq4_tail`, remaps CSR and re-packs cluster blocks → `memory_bytes()` drops → `to_bytes()` → `from_bytes()` validates and rebuilds the rotator from the seed → the same top-1 (id 42) is found.

---

## 7. The RRAG v2 snapshot format

Little-endian, written sequentially by `to_bytes`, read by `ByteReader` with bounds checks.

```text
Header (32 B): "RRAG" | u32 version=2 | u32 dims | u32 count | u32 flags | u32 live_count | u64 fwht_seed
  flags bits 0-1 = QuantMode; bit2 MEAN; bit3 FWHT; bit4 PQ4_TRAINED; bit5 IVF
[MEAN]      dims × f32
IDS         count × u32
ALIVE       ceil(count/64) × u64
[BQ]        count × bq_stride bytes                         (mode uses BQ)
[PQ4]       u32 subdim | u32 num_subspaces | centroids (num_sub·16·subdim f32)
            u32 arena_count | arena blocks | u32 tail_count | tail blocks
[SQ8]       count × f32 scales | count × sq8_stride i8      (mode uses SQ8)
[IVF]       u32 C | u32 indexed_slots | u32 slots_len | u32 pq4_blocks_len
            centroids (C·dims f32) | offsets (C+1) u32 | slots u32
            [cluster_block_offsets (C+1) u32 | pq4_blocks]  (if pq4_blocks_len > 0)
EOF         (any trailing byte → error)
```

Two loader defects were found and fixed (§11).

---

## 8. Memory model, verified against measurements

Per-slot costs ($B$ = `bq_stride`, $S$ = `sq8_stride`, $P$ = `pair_count`): `ids` 4 B + `alive` 1/8 B; BQ $B$; PQ4 $P$ (rounded up to whole 16-vector blocks); SQ8 $S$ + 4 B scale. Fixed: mean $4D$, codebook $64D$ (always, since $M\cdot sd \approx D$), IVF $4CD$ + $4N$ + $4(C+1)$ (+ padded cluster blocks).

**Exact recomputation vs. the benchmark's `memory_bytes()`** (bench "MB" = MiB = 2²⁰ bytes):

| Config (768-D) | Computed bytes | MiB | Measured |
|---|---|---|---|
| 10 k BQ (+mean) | 960,000 + 40,000 + 1,256 + 3,072 = 1,004,328 | 0.958 | 0.96 ✓ |
| 10 k PQ4 d=8 | 480,000 + 40,000 + 1,256 + 49,152 = 570,408 | 0.544 | 0.54 ✓ |
| 10 k PQ4 d=4 | 960,000 + 40,000 + 1,256 + 49,152 = 1,050,408 | 1.002 | 1.00 ✓ |
| 10 k BQ+SQ8 (+mean) | 960,000 + 7,680,000 + 40,000 + 40,000 + 1,256 + 3,072 = 8,724,328 | 8.320 | 8.32 ✓ |
| 20 k BQ+SQ8 (+mean) | 17,445,576 | 16.637 | 16.64 ✓ |
| 20 k PQ4 d=8 | 1,091,656 | 1.041 | 1.04 ✓ |
| raw f32 10 k / 20 k | 30,720,000 / 61,440,000 | 29.30 / 58.59 | — |

**Projection** (formula only, not measured) at 100 k × 1536-D: PQ4 d=8 ≈ 10 MB (≈ 60×), BQ ≈ 20 MB (≈ 31×), PQ4+SQ8 or BQ+SQ8 ≈ 174 MB (≈ 3.5×), vs 614 MB raw f32. The README's 100 k × 1536 table consists of these projections.

---

## 9. Benchmarks

### 9.1 Methodology (`bench/bench.mjs`)
- **Data:** `dejanai/200k-wiki-data-embeddings-gemma` (`google/embeddinggemma-300m`, 768-D), streamed by `fetch_embeddings.py`, L2-normalised to `<f4` binaries. 20,000 corpus rows + 200 **held-out** query rows (rows 20000+, so no query is in the corpus and there is no self-match inflation). The bench uses the first N corpus rows and 100 queries.
- **Ground truth:** exact f32 dot-product top-10 in JS. **Recall@10** = mean over queries of hits/10.
- **Per engine:** build (construct + `fit_mean` for BQ modes + `add_batch` + optional `build_ivf`), **snapshot → reload** (load time = `from_bytes`), 5 warm-up queries, 100 timed single queries (p50/p95 of `performance.now()` deltas, including the JS→WASM query copy), one 100-query `search_batch`.
- **JIT warm-up:** before any timed RustyRag config, the harness runs an untimed `build_ivf` on 512 vectors (PQ4+SQ8 and BQ), so k-means is already optimised. `WARMUP_IVF=0` restores the old, cold behaviour.
- **Repetition and knobs:** `RUNS=n` repeats each RustyRag config n times and reports medians; `ORDER=reverse` reverses the config order; `ENGINES=rusty` skips EdgeVec/Voy; `PKG=dir` points at another build (used for old-vs-new comparisons).
- **RAM:** RustyRag = `memory_bytes()` (payload, §S8.1); EdgeVec = its `getMemoryPressure().usedBytes`; Voy = an *estimate* `N·D·4` ("+" because the tree is extra).
- **Competitors:** EdgeVec (HNSW, npm build reports the `scalar` SIMD backend, default `l2` metric, one instance built with BQ enabled and queried three ways); voy-search 0.6.x (kd-tree, JSON serialisation), loaded through a manual `WebAssembly.Instance` because its bundler-targeted entry doesn't run in plain Node.
- **Machine:** the author's Apple-silicon Mac, Node, single thread. Absolute numbers are machine-specific; the ratios are the claim.

All RustyRag rows below come from the current nightly SIMD build (32.1 KiB gz), with the IVF warm-up on and medians of 3 runs (`RUNS=3`). The previous single-run numbers are in `logs/run/run_4.log`, and the old-vs-new comparison is §9.6.

### 9.2 Real data, 10 k × 768 (`OVERSAMPLE=16`, `NPROBE=32`, C = 100) — `logs/run/run_5.log`

| Engine | WASM gz | RAM | Snapshot | Build ms | Load ms | p50 ms | p95 ms | Batch 100q | R@10 |
|---|---|---|---|---|---|---|---|---|---|
| RustyRag BQ + FWHT | 32.1 KiB | 0.96 MB | 0.96 MB | 151.6 | 0.11 | 0.08 | 0.11 | 8.6 | 64.5 % |
| RustyRag PQ4(d=8) + FWHT | 32.1 KiB | **0.54 MB** | **0.54 MB** | 289.1 | 0.09 | **0.07** | **0.07** | **6.7** | 57.9 % |
| RustyRag PQ4(d=4) + FWHT | 32.1 KiB | 1.00 MB | 1.00 MB | 409.4 | 0.11 | 0.11 | 0.11 | 10.6 | 72.9 % |
| RustyRag PQ4(d=4) + FWHT + IVF | 32.1 KiB | 1.41 MB | 1.41 MB | 708.0 | 0.18 | 0.09 | 0.10 | 10.0 | 71.4 % |
| **RustyRag BQ+SQ8 + FWHT** | 32.1 KiB | 8.32 MB | 8.32 MB | **173.0** | 0.61 | 0.15 | 0.16 | 15.0 | **98.6 %** |
| RustyRag PQ4+SQ8 + FWHT + IVF | 32.1 KiB | 8.76 MB | 8.76 MB | 720.0 | 0.82 | 0.13 | 0.14 | 13.5 | 94.1 % |
| EdgeVec HNSW (F32) | 222.7 KiB (scalar) | 29.30 MB | — | 15,347.8 | — | 0.74 | 0.94 | — | 96.9 % |
| EdgeVec HNSW + BQ | 222.7 KiB | 29.30 MB | — | 15,347.8 | — | 0.18 | 0.23 | — | 62.4 % |
| EdgeVec HNSW + BQ rescored | 222.7 KiB | 29.30 MB | — | 15,347.8 | — | 0.61 | 0.69 | — | 98.7 % |
| voy-search (kd-tree) | 72.8 KiB | 29.30 MB+ | 115.81 MB | 2,703.5 | 697.41 | 6.91 | 7.10 | — | 100.0 % |

**Headline (BQ+SQ8, 98.6 %) vs EdgeVec BQ-rescored (98.7 %):** 4.1× faster p50, 4.3× faster p95, 89× faster build, 3.5× less RAM, 6.9× smaller binary, at equal recall within 0.1 pt.
**vs Voy (100 %):** 46× faster p50, 44× faster p95, 16× faster build, 14× smaller snapshot, ~1,140× faster load, at −1.4 pt recall.
**Compact tier:** BQ + FWHT beats EdgeVec HNSW+BQ on recall (64.5 vs 62.4 %) and latency (0.08 vs 0.18 ms) in 0.96 MB vs 29.3 MB.

### 9.3 Real data, 20 k × 768 (`OVERSAMPLE=32`, `NPROBE=32`, C = 141) — `logs/run/run_5.log`

| Engine | RAM | Snapshot | Build ms | Load ms | p50 ms | p95 ms | Batch 100q | R@10 |
|---|---|---|---|---|---|---|---|---|
| RustyRag BQ + FWHT | 1.91 MB | 1.91 MB | 303.6 | 0.23 | 0.15 | 0.17 | 15.9 | 66.3 % |
| RustyRag PQ4(d=8) + FWHT | **1.04 MB** | **1.04 MB** | 412.0 | 0.12 | 0.12 | 0.12 | **11.6** | 57.5 % |
| RustyRag PQ4(d=4) + FWHT | 1.96 MB | 1.96 MB | 573.6 | 0.20 | 0.19 | 0.19 | 18.7 | 72.9 % |
| RustyRag PQ4(d=4) + FWHT + IVF | 2.55 MB | 2.55 MB | 1,173.3 | 0.27 | **0.12** | **0.14** | 14.0 | 70.1 % |
| **RustyRag BQ+SQ8 + FWHT** | 16.64 MB | 16.64 MB | **348.3** | 1.34 | 0.29 | 0.31 | 29.0 | **98.9 %** |
| **RustyRag PQ4+SQ8 + FWHT + IVF** | 17.28 MB | 17.28 MB | 1,193.7 | 1.65 | 0.20 | 0.22 | 21.0 | 93.2 % |
| EdgeVec HNSW (F32) | 58.59 MB | — | 35,978.5 | — | 0.79 | 0.99 | — | 96.9 % |
| EdgeVec HNSW + BQ | 58.59 MB | — | 35,978.5 | — | 0.19 | 0.28 | — | 61.2 % |
| EdgeVec HNSW + BQ rescored | 58.59 MB | — | 35,978.5 | — | 1.18 | 1.26 | — | 99.7 % |
| voy-search (kd-tree) | 58.59 MB+ | 233.33 MB | 5,072.8 | 1,317.65 | 15.16 | 31.24 | — | 100.0 % |

- **BQ+SQ8 (98.9 %)** vs EdgeVec BQ-rescored (99.7 %): 4.1× faster p50, 4.1× faster p95, 103× faster build, 3.5× less RAM, at −0.8 pt recall. vs EdgeVec F32 (96.9 %): 2.7× faster *and* +2.0 pt recall. vs Voy: 52× faster p50, 980× faster load, 14× smaller snapshot.
- **IVF crossover:** PQ4+SQ8+IVF is 1.45× faster than flat BQ+SQ8 (0.20 vs 0.29 ms), but at 93.2 % vs 98.9 % recall, because `nprobe=32` covers only 22.7 % of 141 clusters. It is a speed/recall trade, not a free win. (In `run_4` the ratio was 1.74×, 0.19 vs 0.33 ms; part of the change is run-to-run noise on flat BQ+SQ8, and part is the cheaper IVF training, §9.6.) Raising `nprobe` toward 45–48 should recover recall (an estimate, not re-measured).
- **Scaling:** flat BQ+SQ8 p50 goes 0.15 → 0.29 ms as N doubles (linear, as expected); IVF goes 0.13 → 0.20 ms (sub-linear).

### 9.4 Synthetic suite and the "size work cost nothing" proof

Synthetic generator: 64 clusters, isotropic noise ±0.45, a common bias, and outlier channels (+5.0 on dim 0, −4.0 on dim 1). Ground-truth neighbours are near-ties, which is a deliberately hard regime for coarse codes.

| Suite / engine (run 3, 31.3 KiB build) | RAM | Build ms | Load ms | p50 | p95 | Batch | R@10 |
|---|---|---|---|---|---|---|---|
| 20 k os=8 np=16 · BQ+SQ8 | 16.64 MB | 450.5 | 2.56 | 0.19 | 0.22 | 18.8 | 59.3 % |
| 20 k os=8 np=16 · PQ4+SQ8+IVF | 17.27 MB | 2,576.1 | 2.24 | 0.10 | 0.12 | 11.5 | 49.6 % |
| 20 k os=32 np=32 · BQ+SQ8 | 16.64 MB | 506.5 | 2.34 | 0.32 | 0.39 | 30.8 | 94.8 % |
| 20 k os=32 np=32 · PQ4+SQ8+IVF | 17.27 MB | 2,725.2 | 4.16 | 0.21 | 0.35 | 19.2 | 94.8 % |
| 20 k os=32 · voy-search | 58.59 MB+ / 232 MB snap | 5,176.3 | 1,332.13 | 14.05 | 14.91 | — | 100 % |
| 5 k os=32 np=32 · BQ+SQ8 | 4.16 MB | 113.9 | 0.36 | 0.14 | 0.21 | 13.8 | 95.2 % |
| 5 k os=32 np=32 · PQ4+SQ8+IVF | 4.46 MB | 821.4 | 0.34 | 0.12 | 0.14 | 12.7 | 95.2 % |
| 5 k os=32 · voy-search | 14.65 MB+ / 56 MB snap | 961.7 | 322.72 | 3.54 | 3.74 | — | 100 % |

**WASM size progression** (`logs/size/`): 50,470 → 46,946 → 37,985 → 32,080 B gzip (−36.4 %); raw 114,144 → 93,171 → 79,989 B; brotli 39,074 → 31,839 → 26,990 B. The hardening pass then added 784 B: **32,864 B gzip / 81,409 B raw / 27,663 B brotli** (`size_4.log`; still −34.9 % vs the baseline). The suite in this section ran on the 32,080 B build; the hardening pass doesn't change synthetic results for non-IVF configs, since snapshots are byte-identical.

**Zero-regression proof:** across 15 RustyRag configurations × 3 suites, run 2 (no qsort/libm) and run 3 (build-std) produced **identical Recall@10, RAM and snapshot sizes** to run 1. That is expected given deterministic seeds and unchanged arithmetic. Median p50 changed by 0.0 %. Run 2 was *faster* in places (20 k os=32 BQ+SQ8: p50 0.33 → 0.30 ms, p95 0.42 → 0.37 ms) because the bounded top-k heap replaced a full sort of 320 candidates.

**Why synthetic recall is lower:** each synthetic cluster holds ~312 near-identical points, with rank 1 vs rank 10 separated by under 0.01 cosine. Real embeddings have meaningful neighbourhood structure, so the same code paths reach 98.9 %.

### 9.5 Reading the numbers critically (things to say before someone else does)
1. **EdgeVec ran its scalar build.** Its npm WASM reports `getSimdBackend() === "scalar"`. A SIMD build would narrow the latency gap. RAM and build-time gaps are structural (f32 storage, HNSW insertion) and would remain.
2. **Voy is exact.** Its 100 % recall comes from being effectively a linear scan over f32. The fair framing is the "cost of exactness" in a browser.
3. **A harness bug was found and fixed.** Setting EdgeVec's metric to `"cosine"` produced 0.0–1.9 % recall (`run_4.log`, first table). An 8-D probe showed that the default `l2` (equivalent on unit vectors) orders correctly. Running three EdgeVec variants in separate instances also tripled heap and build time, so one instance is queried three ways. Both fixes favour EdgeVec.
4. **IVF build times looked inconsistent, and the cause is now confirmed.** In `run_4`, `PQ4+IVF` (3.4 s at 10 k, 6.9 s at 20 k) was 2.6–2.7× slower than `PQ4+SQ8+IVF` (1.3 s / 2.5 s), despite identical k-means work. Earlier notes blamed PQ4 reconstruction (only ~15 M float copies). The real cause is V8 tiering: the **first** config to call `build_ivf` runs its long k-means loop on baseline (Liftoff) code, because V8 can't switch a running WASM call to optimised code. With the order reversed, the *other* config became the slow one (9.4 s vs 5.0 s on the old build). A 512-vector warm-up `build_ivf` made both 5.0 s. The harness now warms up by default, so all IVF build numbers above are warm.
5. **Noise.** §9.2–9.3 report medians of 3 runs, and §9.6 means of 2 interleaved rounds. The earlier `run_1..4` tables were single runs: p95 outliers such as 0.97 ms for flat PQ4 d=4 at 20 k were GC/JIT jitter (it is 0.19 ms in `run_5`). Run-to-run variation of single numbers is typically within ~10 %, and EdgeVec/Voy move by similar amounts between runs with no code change. No confidence intervals were computed.
6. **"Load" includes copying the snapshot into WASM memory** and decoding it. It is not memory-mapping.

### 9.6 Hardening pass: old vs new, same machine, both SIMD

Method: the pre-change tree and the current tree were each built with the same stable toolchain and `+simd128`; each `.wasm` was checked byte-identical to a rebuild with SIMD forced on. Runs used `ENGINES=rusty RUNS=5` with the IVF warm-up on for both, and old/new runs were interleaved over 2 rounds. Each cell is the mean of the 2 rounds, each a median of 5.

| Config | N | Build ms old → new | p50 ms old → new | Batch ms old → new | R@10 old → new |
|---|---|---|---|---|---|
| BQ | 10 k | 193 → 192 | 0.090 → 0.090 | 9.0 → 8.9 | 64.5 → 64.5 % |
| PQ4(d=8) | 10 k | 411 → **353** | 0.075 → 0.075 | 7.4 → 7.5 | 57.9 → 57.9 % |
| PQ4(d=4) | 10 k | 511 → **450** | 0.110 → 0.110 | 11.2 → 11.2 | 72.9 → 72.9 % |
| PQ4(d=4)+IVF | 10 k | 1,375 → **752** | 0.090 → 0.095 | 10.2 → 10.6 | 71.2 → 71.4 % |
| BQ+SQ8 | 10 k | 215 → 215 | 0.150 → 0.155 | 15.4 → 15.1 | 98.6 → 98.6 % |
| PQ4+SQ8+IVF | 10 k | 1,383 → **767** | 0.130 → 0.130 | 13.5 → 14.3 | 93.6 → **94.1 %** |
| BQ | 20 k | 387 → 390 | 0.160 → 0.160 | 16.3 → 16.4 | 66.3 → 66.3 % |
| PQ4(d=8) | 20 k | 661 → **527** | 0.120 → 0.120 | 12.3 → 12.4 | 57.5 → 57.5 % |
| PQ4(d=4) | 20 k | 778 → **645** | 0.190 → 0.190 | 19.2 → 19.4 | 72.9 → 72.9 % |
| PQ4(d=4)+IVF | 20 k | 2,524 → **1,256** | 0.110 → **0.130** ▲ | 12.9 → **14.9** ▲ | 70.2 → 70.1 % |
| BQ+SQ8 | 20 k | 430 → 434 | 0.300 → 0.305 | 29.8 → 30.1 | 98.9 → 98.9 % |
| PQ4+SQ8+IVF | 20 k | 2,542 → **1,280** | 0.185 → **0.210** ▲ | 19.6 → **22.1** ▲ | 92.3 → **93.2 %** |

RAM and snapshot sizes are unchanged (±0.01 MB in IVF configs, from the different cluster layout).

How to read it:
- **Flat (non-IVF) configs:** search results and latency are unchanged, because their snapshots are byte-identical. PQ4 builds are 12–20 % faster because only the 2,048 training rows are rotated.
- **IVF builds** are 1.8–2.0× faster: the training sample is 2,048 instead of 8,192 points, with ≤ 5 iterations and early stop.
- **The regression:** at 20 k, IVF query latency is **12–18 % worse** (p50 +0.02–0.025 ms, batch +2–2.5 ms), consistently in every round. At 10 k it is within ~5 %. Cause: with ~15 training points per centroid, the clusters are less balanced, so 32 probed lists hold more vectors. That also explains why recall moved *up* slightly. This was accepted as a trade for 2× faster IVF builds, and it is the first thing to tune (§12).
- **Memory:** peak memory during builds is roughly halved.

---

## 10. Choosing a mode and tuning

| Need | Mode | Settings |
|---|---|---|
| Best recall, fast builds, ≤ ~20 k | **2 · BQ+SQ8**, FWHT on, `fit_mean` | `oversample` 16 (10 k) → 32 (20 k) |
| Lowest latency at ≥ 20 k | **3 · PQ4+SQ8** + `build_ivf(0)` | raise `nprobe` with C (keep `nprobe/C` ≳ 30 %) |
| Hard RAM cap (~1 MB per 10 k) | **1 · PQ4**, `pq4_subdim` 8 (64×) or 4 (32×, +15 pt recall) | — |
| Zero training, instant | **0 · BQ** + mean + FWHT | — |

- `use_fwht`: keep it **on** for transformer embeddings (outlier channels). Its cost is ~13 k flops per vector.
- `oversample` only affects SQ8 modes; `nprobe` only affects IVF indexes; `0` means auto for both `nprobe` and `num_clusters`.
- After heavy deletes, `compact()` (cheap) and occasionally `build_ivf` again to re-cluster and absorb the tail.

---

## 11. Known limitations and verified defects

**Defects found while preparing these docs, now fixed:**

| # | Defect | Evidence (old code) | Severity | Fix | Regression test |
|---|---|---|---|---|---|
| 1 | PQ4 snapshot wouldn't reload when `dims % (2·subdim) != 0` (e.g. 100/4, 100/8, 1000/8, 6/4) | round-trip: `Err("corrupted PQ4 metadata")`; 384/768 worked | functional (failed safely) | validate `compute_layout(dims, sd) == (sd, num_sub)` | `snapshot_roundtrip_unusual_dims_all_modes` |
| 2 | `from_bytes` allocated the rotator from the header's `dims` before any size check | a 32-byte header with `dims = u32::MAX` + FWHT requested ~16 GB (abort on wasm32); random byte flips in `dims` did the same | robustness: crafted or corrupted snapshot kills the instance | `dims ≤ 65,536` in `new` and `from_bytes`; rotator built last | `hostile_header_dims_rejected`, `corrupted_snapshots_never_panic` |

**Design limitations:**
- `remove(id)` is O(N) (no id→slot map); duplicate IDs are allowed.
- Filters are in **slot** space and must be rebuilt after `compact()`; `search_batch` has no filter.
- With IVF, filtered or heavily-deleted queries can return **fewer than k** results (only probed lists are scanned); `cand_k` is based on the live count, not the filtered count.
- `fit_mean` / `set_mean` / `train_pq4` require an empty index; the codebook and mean are never retrained.
- Build-time transient memory is dominated by wasm-bindgen's N·D·4 input copy (61 MB at 20 k × 768); training adds ≤ ~6 MB per step. Chunk very large `add_batch` calls.
- The IVF build takes ~1.2 s at 20 k; the final assignment of all N points (N·C·D flops) now dominates it. Cheaper training made 20 k IVF queries 12–18 % slower (§9.6). The centroid probe is f32 and reads as many bytes as the code scan.
- No coverage-guided fuzzing (random corruption and truncation tests exist); engine-level tests run with scalar kernels natively (SIMD kernels are tested separately in `tests/web.rs`).
- Requires WASM SIMD (Safari ≥ 16.4).
- Single-threaded; WASM memory never shrinks.

---

## 12. Roadmap

Ordered by value per unit of effort:

Done in the hardening pass: ~~loader defect fixes + malformed-snapshot tests~~, ~~`wasm-bindgen-test` SIMD-vs-scalar suite~~, ~~faster IVF builds (2×, not the hoped-for 4–5×)~~, ~~build-time memory (sampled PQ4 rotation, streamed IVF reconstruction)~~, ~~benchmark JIT warm-up, medians and order control~~.

1. **Win back the 20 k IVF query latency** (§9.6): try `MAX_TRAIN` 4096 and/or more Lloyd iterations, or a balance-aware assignment (cap list length); accept a setting only if query p50 matches the pre-change build at equal or better recall. Then speed up the now-dominant final assignment (SQ8/f16 centroids, or triangle-inequality pruning).
2. **`cargo fuzz` target** for `IndexCore::from_bytes`, plus strict flag-consistency checks.
3. **Residual IVF-PQ:** encode $u - c_{\text{cluster}}$ instead of $u$, and fold $q\cdot c$ into a per-cluster LUT bias. This is the biggest available recall win for pure PQ4.
4. **Quantised IVF centroids** (SQ8) to cut the probe's 433 KB f32 read by 4×.
5. **Packaging:** ~~TypeScript wrapper, Web-Worker recipe, IndexedDB persistence example, README refresh~~ (done: `js/`, `examples/`). Remaining: `npm publish`, CI that runs `cargo test`, `wasm-pack test` and `js` tests, and **id-based filters** (a Rust helper that builds the slot bitset from a set of ids, so users don't have to track insertion slots).
6. **Optional:** an id→slot map behind a flag; a scalar fallback build plus feature detection for older Safari.

---

## 13. Defending the project: Q&A

**Q1. Why not just use HNSW like everyone else?**
At 1 k–50 k vectors, HNSW's ~log N hop advantage is small, while its costs are large: random memory access, graph memory on top of f32 vectors, and slow builds (16–37 s for EdgeVec here). A sequential SIMD scan over 1–2 MB of cache-resident codes is faster (0.1–0.3 ms) and builds in ~0.2–0.4 s. Past ~100 k–500 k vectors HNSW would win, and the project says so.

**Q2. Why do kd-trees fail here?**
In 768-D, a tree of depth ~14 splits on at most ~14 coordinates. The neighbour radius (~0.6) dwarfs per-coordinate spreads (~0.04), so backtracking visits nearly every leaf, which is a linear scan with overhead. Voy's latency doubling from 10 k to 20 k (6.9 → 14 ms) confirms it.

**Q3. Is the FWHT rotation actually lossless?**
Yes, mathematically. Each factor (±1 diagonals, a permutation, normalised Hadamard blocks) is orthogonal, so $R^\top R = I$ and dot products are preserved exactly. The unit test checks preservation to < 1e-3 at 100/384/768-D. Loss happens only in the later quantisation, and the rotation *reduces* that loss.

**Q4. Why two FWHT passes and a permutation?**
For non-power-of-two D, the Hadamard is applied per dyadic block (768 = 512 + 256), which only mixes within blocks. The permutation scatters each block's outputs across all blocks, and the second pass mixes again, so an outlier anywhere spreads everywhere.

**Q5. Why not a dense random rotation?**
590 k multiply-adds per vector and 2.4 MB of matrix at 768-D (9.4 MB at 1536-D) to store or ship, vs ~13 k add/subs and an 8-byte seed.

**Q6. How does a 1-bit code estimate cosine?**
SimHash: the probability that a random hyperplane separates two vectors is θ/π, so Hamming/D estimates θ/π, and the score is cos(π·Hamming/D). The rotation makes the coordinate axes behave like random hyperplanes, and mean-centring prevents constant bits on anisotropic data.

**Q7. Why K = 16 in PQ?**
So a sub-space's LUT is exactly 16 bytes, one SIMD register, and `i8x16.swizzle` performs 16 lookups (for 16 vectors) per instruction. With K = 256, lookups are memory gathers that SIMD can't accelerate.

**Q8. Doesn't quantising the LUT to u8 break ranking?**
It adds a small rounding error (variance ≈ M·scale²/12). The mapping is affine with *the same* bias and scale for every vector, so ranking by the integer sum equals ranking by the de-quantised score. Coarse-stage errors are then corrected by SQ8 re-ranking in modes 2/3.

**Q9. Can the u16 accumulators overflow?**
No. Each lane gains at most 510 per pair, and the kernel flushes to u32 every 64 pairs (64 × 510 = 32,640 < 65,535), for any dimension.

**Q10. Why is SQ8 re-ranking good enough without f32?**
After rotation, the per-vector SQ8 step is ~0.0011 at 768-D, giving a dot-product error std of ~4.5e-4, which is small next to real neighbour gaps. Measured: 98.6–98.9 % R@10 on real data with no f32 stored.

**Q11. What does oversample do, and how do you pick it?**
Stage 1 keeps k·os candidates for SQ8 re-ranking. Recall rises steeply with os (synthetic: 59 % at 8 → 95 % at 32). On real data, 16 is enough at 10 k and 32 at 20 k. The extra latency is ≤ ~0.1 ms (320 SQ8 dots).

**Q12. Why √N clusters?**
A query costs ~C centroid scores plus nprobe·N/C list entries. Balancing the two terms gives C ∝ √N, which is the √-decomposition trade-off. With constants, $C^* = \sqrt{\text{nprobe}\cdot N\cdot b/(4D)}$.

**Q13. Why did IVF recall drop from 10 k to 20 k?**
`nprobe` stayed at 32 while C grew from 100 to 141, so the probed fraction fell from 32 % to 22.7 %. Recall depends on the fraction probed. Scale `nprobe` with C.

**Q14. Why CSR instead of `Vec<Vec<u32>>`?**
Two contiguous allocations instead of C, no pointer indirection, sequential streaming, and direct serialisation. PQ4 blocks are also stored cluster-contiguously, so a probe streams one region.

**Q15. Is `search_batch` really Mo's algorithm?**
No. It borrows Mo's idea of reordering known queries for state reuse (here, cache reuse of cluster lists). At 10–20 k there is no measurable throughput gain, because the working set already fits in cache. Today its real benefit is one JS↔WASM call instead of 100.

**Q16. How do bitset filters stay fast?**
`alive & filter` is computed 64 slots at a time; zero words are skipped with one compare; set bits are enumerated with `trailing_zeros` + `x &= x−1`; in the flat PQ4 path, an all-zero 16-bit slice skips the whole FastScan block. It is pre-filtering, so selective filters don't starve the top-k.

**Q17. How do vectors added after `build_ivf` get found?**
They are appended past `indexed_slots` (and into `pq4_tail` for PQ4), and every search scans that tail linearly. Calling `build_ivf` again folds them into clusters.

**Q18. How does `compact()` avoid re-running k-means?**
It builds `old_to_new`, shifts live rows left (`copy_within`), and remaps each CSR list through the table, re-packing each cluster's FastScan blocks from the surviving lanes. Centroids are unchanged (§5.7).

**Q19. "Zero-parse" loading — really?**
It means no text parsing, no graph or tree reconstruction and no re-quantisation. It is a linear, validated copy of length-prefixed arenas (O(bytes); 0.1–2.5 ms here), not memory-mapping. Voy parses 116–233 MB of JSON in 0.65–1.3 s.

**Q20. What happens if someone loads a corrupted snapshot?**
Magic, version, header sanity, checked arithmetic on every size, bounds checks before every allocation, IVF offset/slot/block validation and a trailing-bytes check all return a normal JS exception. Two gaps found during review (the rotator was allocated before the checks; some valid odd-dims snapshots were rejected) are fixed. Regression tests cover them, along with every truncation of a snapshot and 2,000 random byte corruptions per mode (§11).

**Q21. Why `panic = "abort"`, and isn't that dangerous?**
It removes unwinding machinery (size), but any panic kills the instance. That is why inputs are validated with `Result` and checked arithmetic rather than relying on panics.

**Q22. Where is `unsafe` used, and why is it sound?**
In two places. (1) SIMD loads, which are sound because strides are multiples of 16 by construction and WASM `v128.load` permits unaligned access. (2) `i8 ↔ u8` slice reinterpretation, which is sound because both types have the same layout and every bit pattern is valid.

**Q23. How did you get the binary to 31 KiB without losing speed?**
Measure with `twiggy` on the pre-`wasm-opt` artefact; remove `core::fmt` (static-string errors, no `unwrap` on slice conversions, `Debug` only in tests); collapse generic instantiations (one heap type, no quicksort); replace `cos` with a range-limited polynomial; rebuild `std` with `panic=immediate-abort`. The core crate stays at `opt-level=3`. Recall, RAM and snapshot bytes were identical before and after, and latency was unchanged or better (§9.4).

**Q24. Isn't the EdgeVec comparison unfair?**
Partly, and the docs say so: EdgeVec's npm build is scalar, and it's a full DB (HNSW, hybrid search, persistence). Its RAM (f32 storage) and build time (HNSW insertion) gaps are structural, not SIMD-related. The harness fixes actually *helped* EdgeVec (§9.5).

**Q25. What's actually novel?**
None of FWHT rotation, PQ FastScan, IVF or SimHash is new. The contribution is the systems integration for the browser: an unpadded two-pass dyadic FWHT feeding 4-bit FastScan, SQ8 re-ranking, CSR IVF with cluster-packed blocks, and bitset pre-filtering, in a single-dependency 31 KiB WASM module, with validated binary snapshots and a measured, reproducible benchmark against real embeddings.

**Q26. Why does pure PQ4 recall plateau around 57–73 %?**
16 centroids per 4- or 8-D sub-space are coarse, and the codes quantise the full vector rather than its residual from a cluster centre. Residual IVF-PQ is the known fix (§12.4). In practice, modes 2/3 add SQ8 re-ranking.

**Q27. What would break first at 200 k vectors?**
Build-time transient memory (the N·D·4 input copy per `add_batch`, so chunk the batches), IVF build time (the final assignment costs ∝ N·C·D), flat-scan latency (linear), and the f32 centroid probe. At that scale, HNSW or a disk/IVF-PQ hybrid becomes appropriate.

**Q28. Why is everything single-threaded?**
WASM threads require `SharedArrayBuffer` and cross-origin isolation headers, which hurts embeddability. The recommended deployment is the whole index inside a Web Worker. Queries at 0.1–0.3 ms don't need parallelism.

**Q29. Why is the index deterministic, and why does that matter?**
Fixed seeds for the rotator, PQ training and IVF training mean the same input gives byte-identical snapshots. That enabled the exact zero-regression check across builds and makes bugs reproducible.

**Q30. How do I know the SIMD kernels are correct if native tests run the scalar versions?**
`tests/web.rs` runs inside Node's WASM engine (`wasm-pack test --node`, debug and release) and compares every SIMD kernel against `distance::scalar` on deterministic random inputs. Integer kernels must match exactly, and `dot_f32` within 1e-5·√len. The cases cover the boundaries where SIMD bugs hide: lengths around 16-byte chunks, the dot-product remainder, −128 extremes, and the FastScan u16 → u32 flush at 63/64/65/127/128/129 pairs with a worst-case all-255 LUT. One test asserts that SIMD is actually compiled in. Deliberately breaking the flush interval makes the suite fail.
