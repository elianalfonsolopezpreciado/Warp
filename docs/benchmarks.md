# Benchmarks

Warp's core performance claim: **generated WGSL is equivalent to hand-written
WGSL**, because the backend emits the same code a careful developer would. The
benchmark verifies this directly.

## Method

[`benchmark/bench.mjs`](../benchmark/bench.mjs):

1. **Compile throughput** — compile `kernel add(a,b,out){...}` to WGSL+reflection
   many times (CPU only), report ms/compile.
2. **GPU parity** — run vector-add over 2²⁰ (1,048,576) `f32` elements, comparing
   Warp-generated WGSL against a hand-written reference WGSL shader, dispatched
   through the identical runtime path. Results are checked for numerical
   correctness before timing.

Reproduce:

```bash
npm run build && node benchmark/bench.mjs
# writes docs/evidence/benchmark-results.json
```

## Latest results

Hardware: AMD GPU via D3D12 / Dawn, Node v24, Windows 11. (See
[`docs/evidence/benchmark-results.json`](evidence/benchmark-results.json) for the
machine-readable record.)

| Benchmark | Result |
| --- | --- |
| Compile (source → WGSL + reflection) | **0.0127 ms** (~78,970 compiles/sec) |
| GPU dispatch, Warp-generated WGSL | 110.10 ms / dispatch |
| GPU dispatch, hand-written WGSL | 110.24 ms / dispatch |
| **Overhead vs hand-written WGSL** | **−0.13%** (within measurement noise) |

### Interpretation

- **Zero-cost abstraction.** Warp's WGSL is performance-indistinguishable from
  hand-written WGSL — the abstraction is free.
- The per-dispatch time here includes buffer allocation and readback (the simple
  `run()` path recreates buffers each call), so it measures the *whole* call, not
  just kernel execution. Both columns pay the same cost, which is what makes the
  comparison fair. Persistent buffers (roadmap) will lower absolute latency.
- Compilation is fast enough to do at app startup or even per-frame.

## Comparisons to other stacks

A like-for-like wall-clock comparison against CUDA/Triton/Taichi is **not**
apples-to-apples: they target different hardware/runtimes (NVIDIA, native) and
can't run in the browser. The meaningful baseline for a WebGPU-targeting tool is
**hand-written WGSL**, which is exactly what the benchmark uses. Cross-stack
throughput studies are tracked on the [roadmap](roadmap.md).

## Caveats

- Numbers are hardware- and driver-dependent; run the benchmark on your own
  machine.
- Dawn's software/host path differs from a browser's; treat absolute numbers as
  indicative and the **relative** Warp-vs-hand result as the headline.
