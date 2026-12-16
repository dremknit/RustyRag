// Builds the publishable package into js/dist:
//   1. nightly size-optimised wasm-pack build (--target web) -> js/src/wasm (gitignored)
//   2. tsc src -> dist
//   3. copy the wasm glue + binary into dist/wasm, and README/LICENSE into js/
// Flags: --skip-wasm (reuse js/src/wasm), --stable (no nightly toolchain; ~7 % larger binary)
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const js = join(dirname(fileURLToPath(import.meta.url)), "..");
const root = join(js, "..");
const wasmDir = join(js, "src", "wasm");
const args = new Set(process.argv.slice(2));
const run = (cmd, argv, opts = {}) => execFileSync(cmd, argv, { stdio: "inherit", ...opts });

if (!args.has("--skip-wasm")) {
  rmSync(wasmDir, { recursive: true, force: true });
  const stable = args.has("--stable");
  const env = { ...process.env };
  const extra = [];
  if (!stable) {
    env.RUSTUP_TOOLCHAIN = "nightly";
    env.CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS =
      "-C target-feature=+simd128 -Z location-detail=none -Z unstable-options -C panic=immediate-abort";
    extra.push("--", "-Z", "build-std=std,panic_abort");
  }
  run("wasm-pack", ["build", "--target", "web", "--release", "--out-dir", wasmDir, ".", ...extra], {
    cwd: root,
    env,
  });
  // wasm-pack writes its own package scaffolding; we only ship the glue + binary.
  for (const f of ["package.json", "README.md", ".gitignore", "LICENSE"]) {
    rmSync(join(wasmDir, f), { force: true });
  }
}
if (!existsSync(join(wasmDir, "rusty_rag_bg.wasm"))) {
  throw new Error("js/src/wasm is missing: run without --skip-wasm first");
}

rmSync(join(js, "dist"), { recursive: true, force: true });
run(process.execPath, [join(js, "node_modules", "typescript", "bin", "tsc"), "-p", js]);
mkdirSync(join(js, "dist", "wasm"), { recursive: true });
for (const f of ["rusty_rag.js", "rusty_rag.d.ts", "rusty_rag_bg.wasm", "rusty_rag_bg.wasm.d.ts"]) {
  cpSync(join(wasmDir, f), join(js, "dist", "wasm", f));
}
cpSync(join(root, "README.md"), join(js, "README.md"));
cpSync(join(root, "LICENSE"), join(js, "LICENSE"));

const wasm = join(js, "dist", "wasm", "rusty_rag_bg.wasm");
console.log(
  `\nrustyrag-wasm built: wasm ${statSync(wasm).size} B raw, ${gzipSync(readFileSync(wasm), { level: 9 }).length} B gzip`,
);
