# Runtime Internals

The runtime ([`src/runtime/index.ts`](../src/runtime/index.ts)) turns
`WGSL + Reflection` into callable kernels on a `GPUDevice`.

## Device resolution

```ts
const warp = await Warp.create();              // navigator.gpu
const warp = await Warp.create({ device });    // inject (Node / tests)
```

`Warp.create()` requests an adapter and device from `navigator.gpu`, or uses an
injected `GPUDevice`. A clear `WarpRuntimeError` is thrown when WebGPU is
unavailable.

## Programs and pipelines

`warp.compile(src)` (or `warp.load(wgsl, reflection)`) returns a `WarpProgram`
that holds **one** `GPUShaderModule` and lazily creates+caches a
`GPUComputePipeline` per kernel (`layout: "auto"`).

## Dispatch (`program.run`)

```ts
const { out } = await prog.run("add", {
  a, b, out: { length: N },
}, { count: N });
```

Steps:

1. **Storage buffers** — for each storage binding in the reflection, create a
   `GPUBuffer`. Inputs (`read`) are uploaded with `mappedAtCreation`. Writable
   buffers (`read_write`) get `COPY_SRC` so results can be read back; they may be
   seeded with data or allocated from `{ length }`.
2. **Uniforms** — scalar parameters are packed into one buffer using
   [std140-compatible](#std140-packing) alignment, in declaration order.
3. **Bind group** — built from `pipeline.getBindGroupLayout(0)` and the entries
   above; bindings come straight from the reflection.
4. **Dispatch** — `dispatchWorkgroups(...)`. Size comes from `{ count }`
   (`ceil(count / workgroupSize.x)`) or an explicit `{ workgroups }` grid.
5. **Readback** — each writable buffer is copied to a `MAP_READ` staging buffer,
   mapped, copied out into a typed array, and returned keyed by parameter name.
6. **Cleanup** — transient buffers are destroyed.

## std140 packing

Uniform fields are aligned per type before writing little-endian:

| Type | align | size |
| --- | --- | --- |
| `f32`/`i32`/`u32` | 4 | 4 |
| `vec2<T>` | 8 | 8 |
| `vec3<T>` | 16 | 12 |
| `vec4<T>` | 16 | 16 |

The struct's total size is rounded up to a multiple of 16, matching WGSL's
uniform layout rules.

## Element types

| reflection element | typed array |
| --- | --- |
| `f32` | `Float32Array` |
| `i32` | `Int32Array` |
| `u32` | `Uint32Array` |

## Error handling

- Missing buffer argument → `WarpRuntimeError("missing argument for buffer ...")`.
- Unknown kernel name → lists available kernels.
- Unknown dispatch size → asks for `{ count }` or `{ workgroups }`.

## Performance notes

`run()` currently allocates buffers per call for a simple, safe API. For hot
loops you can reuse a `WarpProgram` (pipelines are cached); persistent
buffer handles are on the [roadmap](roadmap.md). Even so, generated WGSL matches
hand-written WGSL within noise — see [benchmarks](benchmarks.md).
