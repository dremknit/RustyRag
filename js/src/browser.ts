// Browser / bundler entry. The WASM file is located next to this module via
// `new URL("rusty_rag_bg.wasm", import.meta.url)` (works with Vite, webpack 5, Rollup, native ESM).

import wasmInit, { type InitInput } from "./wasm/rusty_rag.js";
import { isReady, markReady, RustyRagError } from "./core.js";

export * from "./core.js";

let pending: Promise<void> | undefined;

/**
 * Load and compile the WebAssembly module. Call once before using `RustyRag`; repeated calls are free.
 * @param wasm optional custom source: URL, Response, bytes or a compiled `WebAssembly.Module`.
 */
export function init(wasm?: InitInput | Promise<InitInput>): Promise<void> {
  if (isReady()) return Promise.resolve();
  pending ??= wasmInit(wasm === undefined ? undefined : { module_or_path: wasm }).then(
    () => markReady(),
    (e: unknown) => {
      pending = undefined;
      if (e instanceof WebAssembly.CompileError) {
        throw new RustyRagError(
          "RustyRag needs WebAssembly SIMD (Chrome/Edge 91+, Firefox 89+, Safari 16.4+): " + e.message,
        );
      }
      throw e;
    },
  );
  return pending;
}
