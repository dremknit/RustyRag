import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { pathToFileURL } from "node:url";
import { performance } from "node:perf_hooks";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const PKG_DIR = path.resolve(process.env.PKG ?? "../pkg-node");
const { CompactIndex } = require(path.join(PKG_DIR, "rusty_rag.js"));

const DATA_PATH = process.env.DATA ?? "";
const N = Number(process.env.N ?? 20000);
const DIMS_ENV = Number(process.env.DIMS ?? 768);
const QUERIES = Number(process.env.QUERIES ?? 100);
const K = Number(process.env.K ?? 10);
const OVERSAMPLE = Number(process.env.OVERSAMPLE ?? 16);
const NPROBE = Number(process.env.NPROBE ?? 32);
const WARMUP = 5;
// repeats each rustyrag config RUNS times and reports medians (recall is deterministic)
const RUNS = Math.max(1, Number(process.env.RUNS ?? 1));
/*
 * runs one tiny untimed build_ivf first so v8 has tiered up the kmeans code before
 * timed builds; v8 cannot swap a running wasm call to optimized code, so without
 * this the first config that calls build_ivf runs its whole kmeans on baseline code
 * WARMUP_IVF=0 gives the old (cold) behaviour
 */
const WARMUP_IVF = process.env.WARMUP_IVF !== "0";
// ORDER=reverse runs the rustyrag configs in reverse (to expose order effects)
const ORDER = process.env.ORDER ?? "forward";
// ENGINES=rusty skips EdgeVec / voy search
const ENGINES = process.env.ENGINES ?? "all";

const MODE_BQ = 0;
const MODE_PQ4 = 1;
const MODE_BQ_SQ8 = 2;
const MODE_PQ4_SQ8 = 3;

function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
}

function generateSyntheticDataset(n, qCount, dims, clusters = 64) {
  const rng = makeRng(42);
  const bias = new Float32Array(dims);
  for (let d = 0; d < dims; d++) bias[d] = (rng() - 0.3) * 0.5;

  const centroids = Array.from({ length: clusters }, () => {
    const c = new Float32Array(dims);
    for (let d = 0; d < dims; d++) c[d] = rng() * 2 - 1 + bias[d];
    c[0] += 5.0;
    c[1] -= 4.0;
    return c;
  });

  const makeVectors = (count) => {
    const flat = new Float32Array(count * dims);
    for (let i = 0; i < count; i++) {
      const c = centroids[i % clusters];
      let normSq = 0;
      const base = i * dims;
      for (let d = 0; d < dims; d++) {
        const v = c[d] + (rng() * 2 - 1) * 0.45;
        flat[base + d] = v;
        normSq += v * v;
      }
      const inv = 1 / Math.sqrt(normSq);
      for (let d = 0; d < dims; d++) flat[base + d] *= inv;
    }
    return flat;
  };

  const flat = makeVectors(n);
  const flatQueries = makeVectors(qCount);
  const ids = Uint32Array.from({ length: n }, (_, i) => i);
  const queries = Array.from({ length: qCount }, (_, q) =>
    flatQueries.subarray(q * dims, (q + 1) * dims),
  );
  return {
    source: "synthetic (clustered + outliers)",
    dims,
    ids,
    flat,
    queries,
    flatQueries,
  };
}

function loadDataset() {
  if (!DATA_PATH) {
    return generateSyntheticDataset(N, QUERIES, DIMS_ENV);
  }

  const corpusPath = path.resolve(DATA_PATH);
  const queryPath = corpusPath.replace(/\.f32$/, ".queries.f32");
  const metaPath = corpusPath.replace(/\.f32$/, ".meta.json");

  let dims = DIMS_ENV;
  let datasetName = path.basename(corpusPath);
  if (fs.existsSync(metaPath)) {
    const meta = JSON.parse(fs.readFileSync(metaPath, "utf8"));
    dims = meta.dims;
    datasetName = meta.dataset;
  }

  const readF32 = (p, maxVecs) => {
    const buf = fs.readFileSync(p);
    const totalVecs = Math.floor(buf.byteLength / (4 * dims));
    const count = Math.min(maxVecs, totalVecs);
    const f32 = new Float32Array(count * dims);
    new Uint8Array(f32.buffer).set(buf.subarray(0, count * dims * 4));
    return { f32, count };
  };

  const { f32: flat, count: actualN } = readF32(corpusPath, N);
  if (actualN < N) {
    console.warn(
      `Warning: requested N=${N}, file only has ${actualN} vectors.`,
    );
  }
  const ids = Uint32Array.from({ length: actualN }, (_, i) => i);

  let flatQueries;
  let actualQ;
  if (fs.existsSync(queryPath)) {
    const qData = readF32(queryPath, QUERIES);
    flatQueries = qData.f32;
    actualQ = qData.count;
  } else {
    actualQ = Math.min(QUERIES, actualN);
    flatQueries = new Float32Array(actualQ * dims);
    for (let q = 0; q < actualQ; q++) {
      const idx = (q * 17) % actualN;
      flatQueries.set(flat.subarray(idx * dims, (idx + 1) * dims), q * dims);
    }
  }

  const queries = Array.from({ length: actualQ }, (_, q) =>
    flatQueries.subarray(q * dims, (q + 1) * dims),
  );

  return {
    source: `${datasetName} (held-out queries)`,
    dims,
    ids,
    flat,
    queries,
    flatQueries,
  };
}

function exactTopK(flat, n, dims, query, k) {
  const scores = new Array(n);
  for (let i = 0; i < n; i++) {
    let dot = 0;
    const base = i * dims;
    for (let d = 0; d < dims; d++) dot += flat[base + d] * query[d];
    scores[i] = [dot, i];
  }
  scores.sort((a, b) => b[0] - a[0]);
  return new Set(scores.slice(0, k).map((x) => x[1]));
}

function percentile(sorted, p) {
  const idx = Math.min(sorted.length - 1, Math.floor(sorted.length * p));
  return sorted[idx];
}

function mb(bytes) {
  return (bytes / (1024 * 1024)).toFixed(2) + " MB";
}

function kb(bytes) {
  return (bytes / 1024).toFixed(1) + " KB";
}

function wasmSizeInfo(wasmPath) {
  if (!wasmPath || !fs.existsSync(wasmPath)) return "-";
  const raw = fs.readFileSync(wasmPath);
  const gz = zlib.gzipSync(raw, { level: 9 });
  return `${kb(gz.byteLength)} gz`;
}

function findFileRecursive(dir, filename) {
  if (!fs.existsSync(dir)) return null;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isFile() && entry.name === filename) return full;
    if (entry.isDirectory()) {
      const hit = findFileRecursive(full, filename);
      if (hit) return hit;
    }
  }
  return null;
}

function benchRustyRag({
  label,
  mode,
  fwht,
  subdim,
  useMean,
  useIvf,
  dims,
  ids,
  flat,
  queries,
  flatQueries,
  truth,
  wasmTag,
}) {
  const t0 = performance.now();
  const idx = new CompactIndex(dims, mode, fwht, subdim);
  if (useMean) idx.fit_mean(flat);
  idx.add_batch(ids, flat);
  if (useIvf) idx.build_ivf(0);
  const buildMs = performance.now() - t0;

  const snap = idx.to_bytes();
  idx.free?.();

  const tLoad = performance.now();
  const reloaded = CompactIndex.from_bytes(snap);
  const loadMs = performance.now() - tLoad;

  for (let w = 0; w < Math.min(WARMUP, queries.length); w++) {
    const r = reloaded.search(queries[w], K, OVERSAMPLE, useIvf ? NPROBE : 0);
    r.free?.();
  }

  const latencies = [];
  let recallSum = 0;
  for (let q = 0; q < queries.length; q++) {
    const ts = performance.now();
    const res = reloaded.search(queries[q], K, OVERSAMPLE, useIvf ? NPROBE : 0);
    latencies.push(performance.now() - ts);

    const got = res.ids;
    let hits = 0;
    for (let i = 0; i < got.length; i++) {
      if (truth[q].has(got[i])) hits++;
    }
    recallSum += hits / K;
    res.free?.();
  }
  latencies.sort((a, b) => a - b);

  const tb = performance.now();
  const bRes = reloaded.search_batch(
    flatQueries,
    K,
    OVERSAMPLE,
    useIvf ? NPROBE : 0,
  );
  const batchMs = performance.now() - tb;
  bRes.free?.();

  const ramBytes = reloaded.memory_bytes();
  reloaded.free?.();

  return {
    label,
    wasmTag,
    ramBytes,
    snapBytes: snap.byteLength,
    buildMs,
    loadMs,
    p50: percentile(latencies, 0.5),
    p95: percentile(latencies, 0.95),
    p99: percentile(latencies, 0.99),
    batchMs,
    recall: recallSum / queries.length,
  };
}

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function benchRustyRagRuns(cfg) {
  const runs = Array.from({ length: RUNS }, () => benchRustyRag(cfg));
  const r = runs[0];
  const med = (k) => median(runs.map((x) => x[k]));
  return {
    Engine: r.label,
    WASM: r.wasmTag,
    "RAM / Index": mb(r.ramBytes),
    Snapshot: mb(r.snapBytes),
    "Build (ms)": med("buildMs").toFixed(1),
    "Load (ms)": med("loadMs").toFixed(2),
    "p50 (ms)": med("p50").toFixed(2),
    "p95 (ms)": med("p95").toFixed(2),
    "p99 (ms)": med("p99").toFixed(2),
    "Batch (ms)": med("batchMs").toFixed(1),
    "Recall@10": (med("recall") * 100).toFixed(1) + "%",
  };
}

function warmUpIvf(dims, flat, n) {
  const m = Math.min(512, n);
  for (const mode of [MODE_PQ4_SQ8, MODE_BQ]) {
    const idx = new CompactIndex(dims, mode, true, 4);
    idx.add_batch(
      Uint32Array.from({ length: m }, (_, i) => i),
      flat.subarray(0, m * dims),
    );
    idx.build_ivf(0);
    idx.free?.();
  }
}

async function benchEdgeVec(dims, n, flat, queries, truth) {
  const pkgDir = path.resolve("node_modules/edgevec");
  if (!fs.existsSync(pkgDir)) return [];

  let mod;
  try {
    mod = await import("edgevec");
  } catch (err) {
    console.error("Failed to import edgevec:", err.message);
    return [];
  }

  const wasmPath = findFileRecursive(pkgDir, "edgevec_bg.wasm");
  if (!wasmPath) {
    console.error(
      "Could not locate edgevec_bg.wasm inside node_modules/edgevec",
    );
    return [];
  }

  const wasmBytes = fs.readFileSync(wasmPath);
  if (typeof mod.initSync === "function") {
    mod.initSync({ module: wasmBytes });
  } else if (typeof mod.default === "function") {
    await mod.default(wasmBytes);
  }

  const { EdgeVec, EdgeVecConfig } = mod;
  const simdBackend =
    typeof mod.getSimdBackend === "function" ? mod.getSimdBackend() : "unknown";
  const wasmTag = `${wasmSizeInfo(wasmPath)} (${simdBackend})`;

  // default metric = l2 (monotonically equivalent to cosine on l2 normalized vectors)
  const config = new EdgeVecConfig(dims);

  const t0 = performance.now();
  const db = new EdgeVec(config);
  config.free?.();

  const hasBq = typeof db.enableBQ === "function";
  if (hasBq) db.enableBQ();

  // insertBatchFlat avoids n js->wasm boundary calls; ids are 1 indexed (id - 1 => doc index)
  let idToIdx = null;
  if (typeof db.insertBatchFlat === "function") {
    const ret = db.insertBatchFlat(flat, n);
    if (ret && ret.length === n) {
      idToIdx = new Map();
      for (let i = 0; i < n; i++) idToIdx.set(Number(ret[i]), i);
    }
  } else {
    idToIdx = new Map();
    for (let i = 0; i < n; i++) {
      const assignedId = db.insert(flat.subarray(i * dims, (i + 1) * dims));
      idToIdx.set(Number(assignedId), i);
    }
  }
  const buildMs = performance.now() - t0;

  let snapBytes = 0;
  let loadMs = null;
  let active = db;
  if (
    typeof db.toBytes === "function" &&
    typeof EdgeVec.fromBytes === "function"
  ) {
    const snap = db.toBytes();
    snapBytes = snap.byteLength;
    const tLoad = performance.now();
    active = EdgeVec.fromBytes(snap);
    loadMs = performance.now() - tLoad;
    db.free?.();
  }

  let ramLabel = mb(n * dims * 4) + "+ (f32+hnsw)";
  if (typeof active.getMemoryPressure === "function") {
    const p = active.getMemoryPressure();
    if (p?.usedBytes) ramLabel = mb(p.usedBytes) + " (reported)";
  }

  const measureSearch = (label, runSearch) => {
    for (let w = 0; w < Math.min(WARMUP, queries.length); w++) {
      runSearch(queries[w]);
    }

    const latencies = [];
    let recallSum = 0;
    for (let q = 0; q < queries.length; q++) {
      const ts = performance.now();
      const results = runSearch(queries[q]);
      latencies.push(performance.now() - ts);

      let hits = 0;
      for (const item of results) {
        const rawId = Number(item.id ?? item.vectorId ?? item[0]);
        const docIdx = idToIdx ? idToIdx.get(rawId) : rawId - 1;
        if (docIdx !== undefined && truth[q].has(docIdx)) hits++;
      }
      recallSum += hits / K;
    }
    latencies.sort((a, b) => a - b);

    return {
      Engine: label,
      WASM: wasmTag,
      "RAM / Index": ramLabel,
      Snapshot: snapBytes ? mb(snapBytes) : "-",
      "Build (ms)": buildMs.toFixed(1),
      "Load (ms)": loadMs !== null ? loadMs.toFixed(2) : "-",
      "p50 (ms)": percentile(latencies, 0.5).toFixed(2),
      "p95 (ms)": percentile(latencies, 0.95).toFixed(2),
      "p99 (ms)": percentile(latencies, 0.99).toFixed(2),
      "Batch (ms)": "-",
      "Recall@10": ((recallSum / queries.length) * 100).toFixed(1) + "%",
    };
  };

  const out = [measureSearch("EdgeVec HNSW (F32)", (q) => active.search(q, K))];
  if (hasBq && typeof active.searchBQ === "function") {
    out.push(measureSearch("EdgeVec HNSW + BQ", (q) => active.searchBQ(q, K)));
  }
  if (hasBq && typeof active.searchBQRescored === "function") {
    out.push(
      measureSearch("EdgeVec HNSW + BQ Rescored", (q) =>
        active.searchBQRescored(q, K, OVERSAMPLE),
      ),
    );
  }

  active.free?.();
  return out;
}

async function benchVoy(dims, n, flat, queries, truth) {
  const voyDir = path.resolve("node_modules/voy-search");
  if (!fs.existsSync(voyDir)) return null;

  let Voy;
  const wasmPath = path.join(voyDir, "voy_search_bg.wasm");
  try {
    const bg = await import(
      pathToFileURL(path.join(voyDir, "voy_search_bg.js")).href
    );
    const wasmBytes = fs.readFileSync(wasmPath);
    const wasmModule = new WebAssembly.Module(wasmBytes);
    const instance = new WebAssembly.Instance(wasmModule, {
      "./voy_search_bg.js": bg,
    });
    bg.__wbg_set_wasm(instance.exports);
    Voy = bg.Voy;
  } catch (err) {
    console.error("Failed to load voy-search:", err.message);
    return null;
  }

  const embeddings = new Array(n);
  for (let i = 0; i < n; i++) {
    embeddings[i] = {
      id: String(i),
      title: "",
      url: "",
      embeddings: Array.from(flat.subarray(i * dims, (i + 1) * dims)),
    };
  }

  const t0 = performance.now();
  const idx = new Voy({ embeddings });
  const buildMs = performance.now() - t0;

  const serialized = idx.serialize();
  const snapBytes = Buffer.byteLength(serialized, "utf8");
  idx.free?.();

  const tLoad = performance.now();
  const reloaded = Voy.deserialize(serialized);
  const loadMs = performance.now() - tLoad;

  for (let w = 0; w < Math.min(WARMUP, queries.length); w++) {
    reloaded.search(queries[w], K);
  }

  const latencies = [];
  let recallSum = 0;
  for (let q = 0; q < queries.length; q++) {
    const ts = performance.now();
    const res = reloaded.search(queries[q], K);
    latencies.push(performance.now() - ts);

    let hits = 0;
    for (const item of res.neighbors) {
      if (truth[q].has(Number(item.id))) hits++;
    }
    recallSum += hits / K;
  }
  latencies.sort((a, b) => a - b);
  reloaded.free?.();

  return {
    Engine: "voy-search (k-d tree)",
    WASM: wasmSizeInfo(wasmPath),
    "RAM / Index": mb(n * dims * 4) + "+ (f32)",
    Snapshot: mb(snapBytes),
    "Build (ms)": buildMs.toFixed(1),
    "Load (ms)": loadMs.toFixed(2),
    "p50 (ms)": percentile(latencies, 0.5).toFixed(2),
    "p95 (ms)": percentile(latencies, 0.95).toFixed(2),
    "p99 (ms)": percentile(latencies, 0.99).toFixed(2),
    "Batch (ms)": "-",
    "Recall@10": ((recallSum / queries.length) * 100).toFixed(1) + "%",
  };
}

// main
const { source, dims, ids, flat, queries, flatQueries } = loadDataset();
const actualN = ids.length;
const rustyWasmTag = wasmSizeInfo(path.join(PKG_DIR, "rusty_rag_bg.wasm"));

console.log(
  `Source: ${source}\nDataset: ${actualN} x ${dims}d | Queries: ${queries.length} | Top-${K} | oversample=${OVERSAMPLE}, nprobe=${NPROBE}\n` +
    `Pkg: ${PKG_DIR} | runs=${RUNS} (medians) | warmup_ivf=${WARMUP_IVF} | order=${ORDER} | engines=${ENGINES}\n`,
);

const truth = queries.map((q) => exactTopK(flat, actualN, dims, q, K));

const configs = [
  {
    label: "RustyRag BQ + FWHT",
    mode: MODE_BQ,
    fwht: true,
    subdim: 0,
    useMean: true,
    useIvf: false,
  },
  {
    label: "RustyRag PQ4(d=8) + FWHT",
    mode: MODE_PQ4,
    fwht: true,
    subdim: 8,
    useMean: false,
    useIvf: false,
  },
  {
    label: "RustyRag PQ4(d=4) + FWHT",
    mode: MODE_PQ4,
    fwht: true,
    subdim: 4,
    useMean: false,
    useIvf: false,
  },
  {
    label: "RustyRag PQ4(d=4) + FWHT + IVF",
    mode: MODE_PQ4,
    fwht: true,
    subdim: 4,
    useMean: false,
    useIvf: true,
  },
  {
    label: "RustyRag BQ+SQ8 + FWHT",
    mode: MODE_BQ_SQ8,
    fwht: true,
    subdim: 0,
    useMean: true,
    useIvf: false,
  },
  {
    label: "RustyRag PQ4+SQ8 + FWHT + IVF",
    mode: MODE_PQ4_SQ8,
    fwht: true,
    subdim: 4,
    useMean: false,
    useIvf: true,
  },
];

if (WARMUP_IVF) warmUpIvf(dims, flat, actualN);
if (ORDER === "reverse") configs.reverse();

const rows = configs.map((cfg) =>
  benchRustyRagRuns({
    ...cfg,
    dims,
    ids,
    flat,
    queries,
    flatQueries,
    truth,
    wasmTag: rustyWasmTag,
  }),
);

if (ENGINES !== "rusty") {
  const edgeRows = await benchEdgeVec(dims, actualN, flat, queries, truth);
  rows.push(...edgeRows);

  const voyRow = await benchVoy(dims, actualN, flat, queries, truth);
  if (voyRow) rows.push(voyRow);
}

console.table(rows);
