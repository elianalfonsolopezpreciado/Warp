// Benchmarks:
//   1. Compile throughput (Warp source -> WGSL), pure CPU.
//   2. GPU execution: Warp-generated WGSL vs hand-written WGSL (parity check).
//
//   npm run build && node benchmark/bench.mjs
//
// Results are written to docs/evidence/benchmark-results.json.
import { writeFileSync, mkdirSync } from "node:fs";
import { bootDevice } from "../examples/_gpu.mjs";
import { compile } from "../dist/compiler/index.js";
import { Warp } from "../dist/runtime/index.js";

const SRC = "kernel add(a, b, out) { out[id] = a[id] + b[id]; }";

// Hand-written reference WGSL — the baseline a developer would write by hand.
const HAND_WGSL = `
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn add(@builtin(global_invocation_id) gid: vec3<u32>) {
  out[gid.x] = a[gid.x] + b[gid.x];
}`;

function bench(fn, iters) {
  // warmup
  for (let i = 0; i < Math.min(iters, 50); i++) fn();
  const t0 = performance.now();
  for (let i = 0; i < iters; i++) fn();
  return (performance.now() - t0) / iters;
}

async function timeGpu(prog, N, iters) {
  const a = Float32Array.from({ length: N }, (_, i) => i);
  const b = Float32Array.from({ length: N }, (_, i) => i);
  // warmup + correctness
  const { out } = await prog.run("add", { a, b, out: { length: N } }, { count: N });
  for (let i = 0; i < 8; i++) if (out[i] !== a[i] + b[i]) throw new Error("incorrect result");
  const t0 = performance.now();
  for (let i = 0; i < iters; i++) {
    await prog.run("add", { a, b, out: { length: N } }, { count: N });
  }
  return (performance.now() - t0) / iters;
}

const results = { timestamp: new Date().toISOString(), node: process.version, benchmarks: {} };

// --- 1. Compile throughput --------------------------------------------------
const compileMs = bench(() => compile(SRC), 2000);
results.benchmarks.compile = {
  description: "Warp source -> WGSL + reflection",
  msPerCompile: +compileMs.toFixed(4),
  compilesPerSecond: Math.round(1000 / compileMs),
};
console.log(`compile: ${compileMs.toFixed(4)} ms  (${results.benchmarks.compile.compilesPerSecond}/s)`);

// --- 2. GPU execution parity ------------------------------------------------
try {
  const device = await bootDevice();
  const warp = await Warp.create({ device });
  const N = 1 << 20; // 1M elements
  const iters = 200;

  const warpProg = warp.compile(SRC);
  const handProg = warp.load(HAND_WGSL, warpProg.reflection);

  const warpMs = await timeGpu(warpProg, N, iters);
  const handMs = await timeGpu(handProg, N, iters);

  results.benchmarks.gpu = {
    description: `vector-add, ${N} f32 elements, ${iters} iters`,
    elements: N,
    warpMsPerDispatch: +warpMs.toFixed(4),
    handWrittenMsPerDispatch: +handMs.toFixed(4),
    overheadPercent: +(((warpMs - handMs) / handMs) * 100).toFixed(2),
    warpThroughputGElemPerSec: +((N / warpMs) * 1e3 / 1e9).toFixed(3),
  };
  console.log(`gpu warp: ${warpMs.toFixed(4)} ms/dispatch`);
  console.log(`gpu hand: ${handMs.toFixed(4)} ms/dispatch`);
  console.log(`overhead vs hand-written WGSL: ${results.benchmarks.gpu.overheadPercent}%`);
} catch (e) {
  results.benchmarks.gpu = { skipped: true, reason: e.message };
  console.log("gpu benchmark skipped:", e.message);
}

mkdirSync("docs/evidence", { recursive: true });
writeFileSync("docs/evidence/benchmark-results.json", JSON.stringify(results, null, 2));
console.log("\nwrote docs/evidence/benchmark-results.json");
process.exit(0);
