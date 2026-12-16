// Node.js entry: the WASM module is loaded synchronously at import time, so `init()` is optional.

import { readFileSync } from "node:fs";
import { initSync } from "./wasm/rusty_rag.js";
import { markReady } from "./core.js";

export * from "./core.js";

initSync({ module: readFileSync(new URL("./wasm/rusty_rag_bg.wasm", import.meta.url)) });
markReady();

/** No-op in Node (already initialised on import); kept for code shared with the browser. */
export function init(): Promise<void> {
  return Promise.resolve();
}
