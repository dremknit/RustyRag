// Ergonomic wrapper over the wasm-bindgen `CompactIndex`.
// Environment-specific loading lives in browser.ts / node.ts; this file never touches I/O.

import { CompactIndex } from "./wasm/rusty_rag.js";

/** Quantisation mode. Coarse stage, then optional SQ8 re-rank. */
export type Mode = "bq" | "pq4" | "bq+sq8" | "pq4+sq8";

const MODE_ID: Record<Mode, number> = { bq: 0, pq4: 1, "bq+sq8": 2, "pq4+sq8": 3 };
const MODE_NAME: readonly Mode[] = ["bq", "pq4", "bq+sq8", "pq4+sq8"];

export interface IndexOptions {
  /** Vector dimensionality (1..=65536). */
  dims: number;
  /**
   * - `"bq+sq8"` (default): best recall (~99 % R@10 on real embeddings), fast build.
   * - `"pq4+sq8"`: pair with `buildIvf()` for the lowest latency at ≥ 20k vectors.
   * - `"pq4"`: smallest index (32×–64× smaller than f32).
   * - `"bq"`: no training, 32× smaller, lowest recall.
   */
  mode?: Mode;
  /** Randomised FWHT rotation before quantising. Keep on for transformer embeddings. Default `true`. */
  rotate?: boolean;
  /** PQ4 sub-space width: 4 (default, better recall) or 8 (2× smaller). */
  pq4Subdim?: 4 | 8;
}

export interface BuildOptions extends IndexOptions {
  /**
   * Build an IVF partition after inserting: `true` = auto (√N clusters), a number = cluster count.
   * Default `false`.
   */
  ivf?: boolean | number;
}

export interface SearchOptions {
  /** Number of results. Default 10. */
  k?: number;
  /**
   * SQ8 modes only: candidates re-ranked = k × oversample.
   * Default: 16 up to 10k vectors, 32 above.
   */
  oversample?: number;
  /** IVF only: clusters probed. 0 = auto (max(4, ⌈C/8⌉)). Keep nprobe/C ≳ 25 % for good recall. */
  nprobe?: number;
  /**
   * Advanced: pre-filter as a slot bitset (bit i = i-th inserted vector, in insertion order,
   * counting removed ones until `compact()`). Rebuild it after `compact()`.
   */
  slotFilter?: Uint32Array;
}

export interface Hit {
  id: number;
  /** Approximate cosine similarity (higher is closer). */
  score: number;
}

/** Thrown for invalid input, corrupted snapshots, or use before `init()`. */
export class RustyRagError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RustyRagError";
  }
}

let ready = false;
/** @internal called by the environment entry once the WASM module is instantiated. */
export function markReady(): void {
  ready = true;
}
/** True once the WASM module is loaded. */
export function isReady(): boolean {
  return ready;
}

function assertReady(): void {
  if (!ready) {
    throw new RustyRagError("RustyRag is not initialised: `await init()` first.");
  }
}

function wrap<T>(fn: () => T): T {
  try {
    return fn();
  } catch (e) {
    if (e instanceof Error) throw e;
    throw new RustyRagError(String(e));
  }
}

/** One flat Float32Array (n × dims), or an array of vectors. */
export type Vectors = Float32Array | ArrayLike<number>[];

function flatten(vectors: Vectors, dims: number): Float32Array {
  if (vectors instanceof Float32Array) return vectors;
  const out = new Float32Array(vectors.length * dims);
  for (let i = 0; i < vectors.length; i++) {
    const v = vectors[i];
    if (v.length !== dims) {
      throw new RustyRagError(`vector ${i} has length ${v.length}, expected ${dims}`);
    }
    out.set(v, i * dims);
  }
  return out;
}

function toF32(v: ArrayLike<number>): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

function toU32(ids: ArrayLike<number>): Uint32Array {
  return ids instanceof Uint32Array ? ids : Uint32Array.from(ids);
}

function zip(ids: Uint32Array, scores: Float32Array, from: number, to: number): Hit[] {
  const hits: Hit[] = new Array(to - from);
  for (let i = from; i < to; i++) hits[i - from] = { id: ids[i], score: scores[i] };
  return hits;
}

/**
 * A client-side vector index. Vectors are L2-normalised internally; scores are cosine similarities.
 * IDs are unsigned 32-bit integers chosen by you (keep your own id → document map).
 */
export class RustyRag {
  #inner: CompactIndex;

  private constructor(inner: CompactIndex) {
    this.#inner = inner;
  }

  /** Create an empty index. */
  static create(options: IndexOptions): RustyRag {
    assertReady();
    const mode = options.mode ?? "bq+sq8";
    if (!(mode in MODE_ID)) throw new RustyRagError(`unknown mode "${mode}"`);
    return new RustyRag(
      wrap(
        () =>
          new CompactIndex(options.dims, MODE_ID[mode], options.rotate ?? true, options.pq4Subdim ?? 4),
      ),
    );
  }

  /**
   * One call from vectors to a ready index: create, fit the BQ mean (BQ modes),
   * insert everything, and optionally build IVF.
   */
  static build(ids: ArrayLike<number>, vectors: Vectors, options: BuildOptions): RustyRag {
    const index = RustyRag.create(options);
    try {
      const flat = flatten(vectors, options.dims);
      if (index.mode === "bq" || index.mode === "bq+sq8") index.fitMean(flat);
      index.addBatch(ids, flat);
      if (options.ivf) index.buildIvf(options.ivf === true ? 0 : options.ivf);
      return index;
    } catch (e) {
      index.free();
      throw e;
    }
  }

  /** Restore an index from `toBytes()` output. Validates the snapshot; throws on corruption. */
  static fromBytes(bytes: Uint8Array): RustyRag {
    assertReady();
    return new RustyRag(wrap(() => CompactIndex.from_bytes(bytes)));
  }

  /** Insert many vectors at once (much faster than repeated `add`). */
  addBatch(ids: ArrayLike<number>, vectors: Vectors): void {
    const flat = flatten(vectors, this.dims);
    wrap(() => this.#inner.add_batch(toU32(ids), flat));
  }

  add(id: number, vector: ArrayLike<number>): void {
    wrap(() => this.#inner.add(id, toF32(vector)));
  }

  /** Tombstone the first live vector with this id. O(N). Returns false if not found. */
  remove(id: number): boolean {
    return this.#inner.remove(id);
  }

  /** Physically drop removed vectors and shrink memory. Invalidates slot filters. */
  compact(): void {
    this.#inner.compact();
  }

  /**
   * Partition the index into clusters so searches scan only `nprobe` of them.
   * Worth it from ~20k vectors. Vectors added later go to an unclustered tail until the next call.
   * @returns number of clusters built.
   */
  buildIvf(clusters = 0): number {
    return wrap(() => this.#inner.build_ivf(clusters));
  }

  /** BQ modes: centre the sign threshold on the data mean. Empty index only. `build()` does this for you. */
  fitMean(sample: Vectors): void {
    const flat = flatten(sample, this.dims);
    wrap(() => this.#inner.fit_mean(flat));
  }

  /** Provide a precomputed mean (length = dims). Empty index only. */
  setMean(mean: ArrayLike<number>): void {
    wrap(() => this.#inner.set_mean(toF32(mean)));
  }

  /** PQ4 modes: train the codebook on a sample. Optional: the first `addBatch` trains automatically. */
  trainPq4(sample: Vectors, subdim: 4 | 8 = 4): void {
    const flat = flatten(sample, this.dims);
    wrap(() => this.#inner.train_pq4(flat, subdim));
  }

  /** Pre-allocate room for `additional` vectors. */
  reserve(additional: number): void {
    this.#inner.reserve(additional);
  }

  #params(o: SearchOptions): [number, number, number] {
    const k = o.k ?? 10;
    const oversample = o.oversample ?? (this.size <= 10_000 ? 16 : 32);
    return [k, oversample, o.nprobe ?? 0];
  }

  /** Top-k nearest neighbours by cosine similarity, best first. */
  search(query: ArrayLike<number>, options: SearchOptions = {}): Hit[] {
    const [k, os, np] = this.#params(options);
    const q = toF32(query);
    const filter = options.slotFilter;
    const r = wrap(() =>
      filter
        ? this.#inner.search_filtered(q, k, os, np, filter)
        : this.#inner.search(q, k, os, np),
    );
    try {
      const ids = r.ids;
      return zip(ids, r.scores, 0, ids.length);
    } finally {
      r.free();
    }
  }

  /** Search many queries in one call (one JS↔WASM crossing). Same order as the input. */
  searchBatch(queries: Vectors, options: Omit<SearchOptions, "slotFilter"> = {}): Hit[][] {
    const [k, os, np] = this.#params(options);
    const flat = flatten(queries, this.dims);
    const r = wrap(() => this.#inner.search_batch(flat, k, os, np));
    try {
      const ids = r.ids;
      const scores = r.scores;
      const counts = r.counts;
      const out: Hit[][] = new Array(counts.length);
      let off = 0;
      for (let i = 0; i < counts.length; i++) {
        out[i] = zip(ids, scores, off, off + counts[i]);
        off += counts[i];
      }
      return out;
    } finally {
      r.free();
    }
  }

  /** Serialise to a compact binary snapshot (store it in IndexedDB, OPFS, a file, …). */
  toBytes(): Uint8Array {
    return this.#inner.to_bytes();
  }

  /** Live (non-removed) vectors. */
  get size(): number {
    return this.#inner.len();
  }
  get dims(): number {
    return this.#inner.dims();
  }
  get mode(): Mode {
    return MODE_NAME[this.#inner.mode()];
  }
  get rotated(): boolean {
    return this.#inner.has_fwht();
  }
  get hasIvf(): boolean {
    return this.#inner.has_ivf();
  }
  get ivfClusters(): number {
    return this.#inner.ivf_clusters();
  }
  /** Bytes held by the index payload (codes, ids, codebooks, IVF). */
  get memoryBytes(): number {
    return this.#inner.memory_bytes();
  }

  /** The underlying wasm-bindgen object, for APIs this wrapper doesn't cover. */
  get raw(): CompactIndex {
    return this.#inner;
  }

  /** Release WASM memory now (otherwise it is released when garbage-collected). */
  free(): void {
    this.#inner.free();
  }
}

export interface RustyRag {
  [Symbol.dispose](): void;
}
if (typeof Symbol.dispose === "symbol") {
  (RustyRag.prototype as unknown as Record<symbol, unknown>)[Symbol.dispose] = RustyRag.prototype.free;
}
