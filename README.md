# Warp

**A GPU-first language and compiler. Write simple kernels, get validated WGSL and a WebGPU runtime — no CUDA, WGSL, GLSL, SPIR-V, or Vulkan knowledge required.**

[![CI](https://github.com/elianalfonsolopezpreciado/Warp/actions/workflows/ci.yml/badge.svg)](https://github.com/elianalfonsolopezpreciado/Warp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Node](https://img.shields.io/badge/node-%3E%3D18-brightgreen.svg)](https://nodejs.org)

```
kernel add(a, b, out) {
    out[id] = a[id] + b[id];
}
```

```bash
warp build add.warp        # → add.wgsl (validated WGSL) + reflection
```

That's the whole idea: you write a kernel in a small, readable language inspired by Rust, TypeScript, and Python; Warp compiles it to **valid WGSL** and hands your JavaScript/TypeScript app a runtime that wires up buffers, dispatches, and reads results back — so you never touch `@group`, `@binding`, storage qualifiers, or bind-group layouts.

---

## Why Warp?

Running compute on the GPU from a web app today means learning WGSL, hand-managing storage buffers and bind groups, and writing a lot of boilerplate JS. Warp removes that:

| You write | Warp figures out |
| --- | --- |
| `out[id] = a[id] + b[id]` | `a`, `b` are `read` buffers; `out` is `read_write` |
| `id` | `@builtin(global_invocation_id)` injection + flattening |
| `factor: f32` | a uniform buffer with std140 layout |
| nothing | bind-group layout, dispatch size, readback |

Generated WGSL is **byte-for-byte equivalent in performance to hand-written WGSL** (see [Benchmarks](#benchmarks): −0.13% overhead, within noise).

## Install

```bash
npm install -g warp-gpu      # the `warp` CLI
# or, as a library in your project:
npm install warp-gpu
```

Requires Node ≥ 18. The runtime targets **WebGPU** — it runs in any WebGPU-capable browser, and in Node with a WebGPU implementation such as [`@kmamal/gpu`](https://www.npmjs.com/package/@kmamal/gpu) (Dawn).

## Quick start

### 1. Compile a kernel

```bash
echo 'kernel add(a, b, out) { out[id] = a[id] + b[id]; }' > add.warp
warp build add.warp --emit-reflection
# ✓ compiled add.warp (0.45ms)
#   kernels: add
#   output:  add.wgsl
```

### 2. Run it from JavaScript / TypeScript

```ts
import { Warp } from "warp-gpu/runtime";

const warp = await Warp.create();            // requests a WebGPU device
const prog = warp.compile(`
  kernel add(a, b, out) { out[id] = a[id] + b[id]; }
`);

const { out } = await prog.run("add", {
  a: new Float32Array([1, 2, 3, 4]),
  b: new Float32Array([10, 20, 30, 40]),
  out: { length: 4 },                        // allocate an output buffer
}, { count: 4 });

console.log(out); // Float32Array [11, 22, 33, 44]
```

### 3. Or run the included examples on your GPU

```bash
git clone https://github.com/elianalfonsolopezpreciado/Warp.git
cd Warp && npm install && npm run build
node examples/node-demo.mjs
```

```
vector-add  out[0..4] = [ 0, 101, 202, 303, 404 ]
saxpy       out[0..4] = [ 1, 3.5, 6, 8.5, 11 ]
mandelbrot:
                  .@@@@.
            ..+@@@@@@@@@@@@@@@.
   @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@.
            ..+@@@@@@@@@@@@@@@.
                  .@@@@.
✓ all kernels executed on the GPU
```

## The language at a glance

```rust
// Reusable helper functions with `fn` (pass-by-value, callable from kernels).
fn relu(x: f32) -> f32 { return max(x, 0.0); }

kernel activate(input, output) {
    output[id] = relu(input[id]);
}

// Scalar params become a uniform buffer automatically.
kernel saxpy(x, y, out, alpha: f32) {
    out[id] = alpha * x[id] + y[id];
}

// Control flow, builtin math, explicit casts, and 2-D dispatch.
@workgroup_size(8, 8)
kernel mandelbrot(out: array<u32>, width: u32, height: u32, max_iter: u32) {
    let px = global_id.x;
    let py = global_id.y;
    if (px < width && py < height) {
        let x0 = float(px) / float(width) * 3.5 - 2.5;
        let y0 = float(py) / float(height) * 2.0 - 1.0;
        var x = 0.0; var y = 0.0; var iter = 0u;
        while (x*x + y*y <= 4.0 && iter < max_iter) {
            let xt = x*x - y*y + x0;
            y = 2.0*x*y + y0; x = xt; iter += 1u;
        }
        out[py * width + px] = iter;
    }
}
```

See the full [**Language Reference**](docs/language-reference.md).

## CLI

```
warp build <file.warp>   Compile to WGSL   (-o out.wgsl, --emit-reflection)
warp run   <file.warp>   Compile + load on WebGPU
warp test  [dir]         Run .warp files with // expect- directives
warp doctor              Diagnose environment & WebGPU availability
warp version             Print version
```

## How it works

```
 .warp ──▶ Lexer ──▶ Parser ──▶ AST ──▶ Checker ──▶ WGSL backend ──▶ .wgsl + reflection
                                          │                                   │
                            buffer access analysis              WebGPU runtime wires it up
                            (read vs read_write),               (buffers, bind groups,
                            type inference, scopes              dispatch, readback)
```

Read the [**Compiler Internals**](docs/compiler-internals.md) and [**Architecture**](docs/architecture.md) docs for the full pipeline, and [**Research**](docs/research/README.md) for how Warp compares to CUDA, Triton, Taichi, Mojo, WGSL, and friends.

## Benchmarks

Measured on this repo's CI-equivalent hardware (AMD GPU, D3D12/Dawn), vector-add over 1,048,576 `f32` elements:

| Metric | Value |
| --- | --- |
| Compile (source → WGSL) | ~0.013 ms (**~79,000 compiles/sec**) |
| Warp-generated WGSL dispatch | parity with hand-written WGSL |
| Overhead vs hand-written WGSL | **−0.13%** (within noise) |

Reproduce: `npm run build && node benchmark/bench.mjs` (writes `docs/evidence/benchmark-results.json`).

## Project status

Warp is an **early but real** MVP (v0.1). It compiles a meaningful subset of a GPU compute language to validated WGSL and executes it on real hardware, with a full test suite (compiler unit tests, snapshot tests, semantic tests, **real-GPU execution tests**, and **Dawn WGSL-validation tests**). See the [Roadmap](docs/roadmap.md) for what's next (SPIR-V backend, user functions, more types, optimizer passes).

## Documentation

- [Getting Started](docs/getting-started.md)
- [Language Reference](docs/language-reference.md)
- [Compiler Internals](docs/compiler-internals.md)
- [Runtime Internals](docs/runtime-internals.md)
- [Architecture](docs/architecture.md)
- [Research & Comparisons](docs/research/README.md)
- [Benchmarks](docs/benchmarks.md)
- [FAQ](docs/faq.md)
- [Roadmap](docs/roadmap.md)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

## License

[MIT](LICENSE) © Elian Alfonso Lopez Preciado
