// Runs against the built package through its public name (package self-reference),
// i.e. exactly what `import ... from "rustyrag-wasm"` resolves to in Node.
import { test } from "node:test";
import assert from "node:assert/strict";
import { init, isReady, RustyRag, RustyRagError } from "rustyrag-wasm";

const DIMS = 64;

function rng(seed) {
  let s = BigInt(seed) | 1n;
  return () => {
    s ^= s << 13n; s &= 0xffffffffffffffffn;
    s ^= s >> 7n;
    s ^= s << 17n; s &= 0xffffffffffffffffn;
    return Number(s % 1000000n) / 1000000 - 0.5;
  };
}

// 2,000 vectors in 20 clusters, ids 1000..2999 (cluster = (id - 1000) % 20).
// Noise is comparable to the centre spread, like real embeddings. Much tighter clusters
// (near-duplicates) make 4-bit PQ codes tie within a cluster, so self-match order becomes arbitrary.
function dataset(n = 2000, dims = DIMS) {
  const r = rng(42);
  const centres = Array.from({ length: 20 }, () => Array.from({ length: dims }, r));
  const flat = new Float32Array(n * dims);
  for (let i = 0; i < n; i++) {
    const c = centres[i % 20];
    for (let d = 0; d < dims; d++) flat[i * dims + d] = c[d] + 1.0 * r();
  }
  const ids = Uint32Array.from({ length: n }, (_, i) => 1000 + i);
  return { ids, flat, row: (i) => flat.subarray(i * dims, (i + 1) * dims) };
}

const data = dataset();

test("node entry is initialised on import; init() is a no-op", async () => {
  assert.equal(isReady(), true);
  await init();
});

for (const mode of ["bq", "pq4", "bq+sq8", "pq4+sq8"]) {
  for (const ivf of [false, true]) {
    test(`${mode}${ivf ? " + ivf" : ""}: a stored vector finds itself first`, () => {
      const index = RustyRag.build(data.ids, data.flat, { dims: DIMS, mode, ivf });
      assert.equal(index.size, 2000);
      assert.equal(index.mode, mode);
      assert.equal(index.hasIvf, ivf);
      let selfHits = 0;
      for (const i of [0, 7, 333, 1500, 1999]) {
        const hits = index.search(data.row(i), { k: 5, nprobe: ivf ? 16 : 0 });
        assert.equal(hits.length, 5);
        for (let j = 1; j < hits.length; j++) assert.ok(hits[j - 1].score >= hits[j].score);
        if (hits[0].id === data.ids[i]) selfHits++;
        for (const h of hits) assert.equal((h.id - 1000) % 20, i % 20, "neighbour from another cluster");
      }
      // Coarse-only modes may tie with a near-duplicate; SQ8 modes must be exact here.
      assert.ok(selfHits >= (mode.endsWith("sq8") ? 5 : 4), `self hits ${selfHits}/5`);
      index.free();
    });
  }
}

test("array-of-vectors input equals flat Float32Array input", () => {
  const a = RustyRag.build(data.ids, data.flat, { dims: DIMS });
  const rows = Array.from({ length: 2000 }, (_, i) => Array.from(data.row(i)));
  const b = RustyRag.build(Array.from(data.ids), rows, { dims: DIMS });
  assert.deepEqual(b.toBytes(), a.toBytes());
  a.free();
  b.free();
});

test("searchBatch matches individual searches, in input order", () => {
  const index = RustyRag.build(data.ids, data.flat, { dims: DIMS, mode: "pq4+sq8", ivf: true });
  const qs = [5, 900, 42, 1777].map((i) => data.row(i));
  const batch = index.searchBatch(qs, { k: 10, nprobe: 8 });
  assert.equal(batch.length, 4);
  qs.forEach((q, i) => assert.deepEqual(batch[i], index.search(q, { k: 10, nprobe: 8 })));
  index.free();
});

test("snapshot round-trip gives identical results and bytes", () => {
  const index = RustyRag.build(data.ids, data.flat, { dims: DIMS, mode: "bq+sq8", ivf: 12 });
  const bytes = index.toBytes();
  const restored = RustyRag.fromBytes(bytes);
  assert.equal(restored.ivfClusters, 12);
  assert.deepEqual(restored.toBytes(), bytes);
  assert.deepEqual(restored.search(data.row(3)), index.search(data.row(3)));
  index.free();
  restored.free();
});

test("remove + compact drop vectors from results", () => {
  const index = RustyRag.build(data.ids, data.flat, { dims: DIMS, mode: "bq+sq8" });
  const target = data.ids[10];
  assert.equal(index.search(data.row(10), { k: 1 })[0].id, target);
  assert.equal(index.remove(target), true);
  assert.equal(index.remove(target), false);
  assert.equal(index.size, 1999);
  assert.notEqual(index.search(data.row(10), { k: 1 })[0].id, target);
  index.compact();
  assert.equal(index.size, 1999);
  assert.notEqual(index.search(data.row(10), { k: 1 })[0].id, target);
  index.free();
});

test("slotFilter restricts results to allowed slots", () => {
  const index = RustyRag.build(data.ids, data.flat, { dims: DIMS, mode: "bq+sq8" });
  const filter = new Uint32Array(Math.ceil(2000 / 32));
  for (let slot = 0; slot < 2000; slot += 2) filter[slot >> 5] |= 1 << (slot & 31); // even slots
  const hits = index.search(data.row(11), { k: 10, slotFilter: filter });
  assert.equal(hits.length, 10);
  for (const h of hits) assert.equal((h.id - 1000) % 2, 0);
  index.free();
});

test("errors are RustyRagError with a readable message", () => {
  const index = RustyRag.create({ dims: DIMS });
  assert.throws(() => index.add(1, new Float32Array(DIMS + 1)), RustyRagError);
  assert.throws(() => index.addBatch([1, 2], [[1, 2], [3, 4]]), /expected 64/);
  assert.throws(() => RustyRag.create({ dims: 0 }), RustyRagError);
  assert.throws(() => RustyRag.create({ dims: DIMS, mode: "hnsw" }), /unknown mode/);
  const bytes = RustyRag.build(data.ids, data.flat, { dims: DIMS }).toBytes();
  assert.throws(() => RustyRag.fromBytes(bytes.subarray(0, bytes.length - 1)), RustyRagError);
  index.free();
});

test("free() and Symbol.dispose (`using`) release the index", () => {
  if (typeof Symbol.dispose === "symbol") {
    const disposable = RustyRag.create({ dims: DIMS });
    disposable.add(1, data.row(0));
    assert.equal(disposable.size, 1);
    disposable[Symbol.dispose]();
    assert.throws(() => disposable.size);
  }
  const index = RustyRag.create({ dims: DIMS });
  index.free();
  assert.throws(() => index.size);
});
