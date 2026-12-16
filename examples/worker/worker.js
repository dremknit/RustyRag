// Worker side: owns the index, persists snapshots to IndexedDB.
import { init, RustyRag } from "../../js/dist/browser.js"; // in an app: from "rustyrag-wasm"

const DIMS = 384;
let index;
let name;

// --- IndexedDB: one object store, snapshot bytes keyed by index name -----------------------
function db() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open("rustyrag", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("snapshots");
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}
async function idb(mode, fn) {
  const conn = await db();
  return new Promise((resolve, reject) => {
    const tx = conn.transaction("snapshots", mode);
    const req = fn(tx.objectStore("snapshots"));
    tx.oncomplete = () => resolve(req.result);
    tx.onerror = () => reject(tx.error);
  });
}
const loadSnapshot = (key) => idb("readonly", (s) => s.get(key));
const saveSnapshot = (key, bytes) => idb("readwrite", (s) => s.put(bytes, key));

// --- Stand-in corpus: replace with your embeddings -------------------------------------------
function demoCorpus(n = 20_000) {
  const vectors = new Float32Array(n * DIMS).map(() => Math.random() - 0.5);
  return { ids: Uint32Array.from({ length: n }, (_, i) => i), vectors };
}

const ops = {
  async open(key) {
    await init();
    name = key;
    const t = performance.now();
    const bytes = await loadSnapshot(key);
    if (bytes) {
      index = RustyRag.fromBytes(bytes); // validated; throws on a corrupted snapshot
      return { source: "restored from IndexedDB", size: index.size, ms: performance.now() - t };
    }
    const { ids, vectors } = demoCorpus();
    index = RustyRag.build(ids, vectors, { dims: DIMS, mode: "pq4+sq8", ivf: true });
    await saveSnapshot(key, index.toBytes());
    return { source: "built and saved", size: index.size, ms: performance.now() - t };
  },
  search(query, options) {
    return index.search(query, options);
  },
  async addBatch(ids, vectors) {
    index.addBatch(ids, vectors);
    await saveSnapshot(name, index.toBytes());
    return index.size;
  },
};

self.onmessage = async ({ data: { id, op, args } }) => {
  try {
    self.postMessage({ id, result: await ops[op](...args) });
  } catch (e) {
    self.postMessage({ id, error: String(e?.message ?? e) });
  }
};
