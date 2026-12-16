// Main-thread side: a tiny promise-based RPC over postMessage.
export class SearchClient {
  #worker;
  #next = 0;
  #pending = new Map();

  constructor(workerUrl) {
    this.#worker = new Worker(workerUrl, { type: "module" });
    this.#worker.onmessage = ({ data }) => {
      const p = this.#pending.get(data.id);
      this.#pending.delete(data.id);
      data.error ? p.reject(new Error(data.error)) : p.resolve(data.result);
    };
    // A worker that fails to load (bad URL, syntax error, no WASM SIMD) fails every pending call.
    this.#worker.onerror = (e) => {
      e.preventDefault?.();
      for (const p of this.#pending.values()) p.reject(new Error(e.message || "worker failed to load"));
      this.#pending.clear();
    };
  }

  #call(op, args, transfer = []) {
    const id = this.#next++;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject });
      this.#worker.postMessage({ id, op, args }, transfer);
    });
  }

  /** Restore `name` from IndexedDB, or build it and save it. */
  open(name) {
    return this.#call("open", [name]);
  }

  /** Copies the query; pass a fresh Float32Array per call if you want to transfer instead. */
  search(query, options) {
    return this.#call("search", [query, options]);
  }

  /** Add vectors, then persist the updated snapshot. */
  addBatch(ids, vectors) {
    return this.#call("addBatch", [ids, vectors]);
  }
}
