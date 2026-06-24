# Research & Technical Decisions

This document surveys the GPU-compute landscape that informed Warp's design,
and records the decisions that followed.

## The landscape

| Tech | Layer | Target | Host language | Web-deployable | Learning curve |
| --- | --- | --- | --- | --- | --- |
| **CUDA** | language + runtime | NVIDIA only | C/C++ | ✗ | high |
| **OpenCL** | language + runtime | cross-vendor | C | ✗ (mostly) | high |
| **Vulkan Compute** | API | cross-vendor | C/C++/Rust | ✗ | very high |
| **WebGPU** | API | cross-vendor, web | JS/TS/Rust | ✓ | medium |
| **WGSL** | shader language | WebGPU | — | ✓ | medium |
| **SPIR-V** | IR / bytecode | Vulkan/OpenCL | — | partial | n/a (IR) |
| **Mojo** | language | CPU+GPU | Mojo | ✗ | medium |
| **Halide** | DSL (C++) | CPU/GPU | C++ | ✗ | high |
| **TVM** | compiler stack | many | Python | partial | high |
| **Taichi** | embedded DSL | CPU/GPU | Python | ✗ | low-medium |
| **Triton** | embedded DSL | NVIDIA (mainly) | Python | ✗ | medium |
| **Rust GPU** | compiler backend | SPIR-V | Rust | partial | high |
| **Naga** | IR + translator | WGSL/SPIR-V/... | Rust | ✓ (lib) | n/a (lib) |
| **wgpu** | API impl | WebGPU | Rust | ✓ | medium |
| **Warp (this)** | language + compiler + runtime | WebGPU | JS/TS | **✓** | **low** |

### Per-technology notes

- **CUDA** — the gold standard for performance and tooling, but NVIDIA-only and
  not deployable to the web. The mental model (grids, blocks, threads, shared
  memory) is powerful but heavy for newcomers.
- **OpenCL** — cross-vendor but verbose host code and uneven vendor support; has
  lost momentum to vendor-specific and web stacks.
- **Vulkan Compute** — maximum control, maximum boilerplate. Pipelines, descriptor
  sets, memory barriers — far too much for "add two arrays."
- **WebGPU + WGSL** — the modern, portable, web-native compute API. Good design,
  but you still hand-manage buffers, bind groups, and write WGSL with explicit
  `@group`/`@binding` and storage qualifiers. **This is Warp's substrate and the
  pain it removes.**
- **SPIR-V** — a stable binary IR; a great *target*, not something humans write.
- **Mojo** — ambitious Python-superset for AI; closed-ish, not web-deployable.
- **Halide / TVM** — schedule/compute separation is brilliant for performance
  engineering, but the conceptual overhead is high and neither targets the web.
- **Taichi** — excellent ergonomics (decorate a Python function, run on GPU);
  a strong inspiration for "make the simple case trivial." Not web-deployable.
- **Triton** — block-level GPU programming in Python; superb for fused ML
  kernels, but NVIDIA-centric and not for the browser.
- **Rust GPU / Naga / wgpu** — the Rust WebGPU ecosystem. **Naga** (the WGSL
  front/back end used by Firefox and wgpu) validated Warp's output during
  development. Warp deliberately sits *above* this layer.

## Decisions

### D1 — Compile to WGSL, run on WebGPU

WebGPU is the only modern compute API that is genuinely cross-vendor **and**
web-deployable. Targeting WGSL means Warp kernels run in browsers and in Node
(via Dawn) unchanged. SPIR-V is on the roadmap as a second backend (WGSL → SPIR-V
is well-trodden via Naga/Tint).

### D2 — Implement in TypeScript, ship one npm package

The audience already lives in JS/TS, and the runtime must be JS/TS for WebGPU.
One language, one `npm install`, one testable process. (Rust + WASM was
considered; rejected for v0.x as it adds an FFI/build boundary without changing
the output.)

### D3 — Infer storage access instead of asking for it

The single biggest WGSL annoyance is `var<storage, read|read_write>` plus
matching bind-group layouts. Warp infers `read` vs `read_write` from whether a
buffer is written, and generates the layout. Users write `out[id] = ...` and
nothing else.

### D4 — A reflection object as the compiler↔runtime contract

Rather than re-parsing WGSL at runtime, the compiler emits a typed `Reflection`
describing bindings. This keeps the runtime simple and the boundary explicit, and
makes `warp build` output portable.

### D5 — Validate against a real WGSL compiler in tests

Generated code is only "valid" if a real implementation accepts it. Warp's test
suite compiles representative kernels through **Dawn** (`@kmamal/gpu`) and runs
them on hardware. (During development this caught the `__`-prefixed identifier
rule — see [compiler internals](../compiler-internals.md).)

### D6 — Small language, fully implemented

v0.1 deliberately ships a compact language (kernels, scalars/vectors/arrays,
control flow, builtin math) that works **end to end** rather than a large surface
that only half-compiles. Generics, user functions, shared memory, and more types
are sequenced on the [roadmap](../roadmap.md).

## What Warp is *not* (yet)

- Not a CUDA replacement for HPC/datacenter NVIDIA workloads.
- Not an auto-scheduler (no Halide/TVM-style cost models).
- Not a tensor/autograd framework — it's the layer you'd build one on.

## References

- WebGPU spec — https://www.w3.org/TR/webgpu/
- WGSL spec — https://www.w3.org/TR/WGSL/
- Naga — https://github.com/gfx-rs/wgpu/tree/trunk/naga
- Dawn — https://dawn.googlesource.com/dawn
- Triton — https://github.com/triton-lang/triton
- Taichi — https://github.com/taichi-dev/taichi
