# FAQ

### What is Warp, in one sentence?

A small language that compiles GPU compute kernels to validated WGSL plus a
WebGPU runtime, so you can run parallel compute from JS/TS without learning WGSL,
CUDA, or Vulkan.

### Do I need to know WGSL?

No. You write Warp; the compiler emits WGSL and the runtime wires up buffers,
bind groups, dispatch, and readback. You can inspect the WGSL with
`warp build --emit-reflection` if you're curious.

### Where does it run?

Anywhere WebGPU runs: modern browsers, and Node via a WebGPU implementation like
[`@kmamal/gpu`](https://www.npmjs.com/package/@kmamal/gpu) (Dawn).

### Does it support NVIDIA/CUDA?

Indirectly — WebGPU runs on NVIDIA, AMD, Intel, and Apple GPUs through the
platform driver (Vulkan/Metal/D3D12). Warp does not emit CUDA. A SPIR-V backend
is on the roadmap.

### How does `id` work?

`id` is the flattened global invocation index (`global_invocation_id.x`). For
2-D/3-D kernels use `global_id.x/.y/.z` and dispatch with an explicit
`{ workgroups: [x, y, z] }` grid.

### How does Warp know a buffer is an output?

Static analysis: if a kernel writes to a buffer, it's `read_write` (an output and
returned from `run()`); otherwise it's `read`. You never write storage
qualifiers.

### How do I pass scalars like width/height?

Declare them with a type: `kernel k(out, width: u32) { ... }`. Scalars are packed
into a uniform buffer automatically; pass them as numbers: `run("k", { out, width }, ...)`.

### Is the generated code fast?

Yes — it's equivalent to hand-written WGSL (−0.13% in our
[benchmark](benchmarks.md), i.e. within noise).

### What types are supported?

`f32`, `i32`, `u32`, `bool`, `vec2..4` of each, and `array<T>`. More (matrices,
structs, textures) are on the [roadmap](roadmap.md).

### Can I define helper functions?

Not yet in v0.1 — kernels only. User-defined functions are a near-term roadmap
item.

### Why TypeScript instead of Rust?

The runtime must be JS/TS (WebGPU lives there), and the users already write JS/TS.
One language and one `npm install` beats an FFI boundary for this audience. See
[Research → D2](research/README.md#decisions).

### How do I report a bug?

Open an issue: https://github.com/elianalfonsolopezpreciado/Warp/issues — include
the `.warp` source and what you expected.

### Is it production-ready?

It's an honest **v0.1 MVP**: real compiler, real runtime, real GPU tests. Use it
for experiments and small workloads today; track the [roadmap](roadmap.md) for
the path to 1.0.
