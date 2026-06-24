# Getting Started

## Prerequisites

- **Node.js ≥ 18**
- A **WebGPU** target to *run* kernels:
  - any WebGPU-capable browser, **or**
  - Node with a WebGPU implementation such as [`@kmamal/gpu`](https://www.npmjs.com/package/@kmamal/gpu).

You can *compile* kernels (`warp build`) with no GPU at all.

## Install

```bash
npm install -g warp-gpu     # global CLI
npm install warp-gpu        # as a project dependency
```

## Your first kernel

Create `add.warp`:

```rust
kernel add(a, b, out) {
    out[id] = a[id] + b[id];
}
```

Compile it:

```bash
warp build add.warp --emit-reflection
```

You get `add.wgsl` (validated WGSL) and `add.reflection.json` (the binding
layout the runtime uses).

Check your environment any time:

```bash
warp doctor
```

## Running on the GPU

### In the browser

```ts
import { Warp } from "warp-gpu/runtime";

const warp = await Warp.create();   // uses navigator.gpu
const prog = warp.compile(await (await fetch("/add.warp")).text());
const { out } = await prog.run("add", {
  a: new Float32Array([1, 2, 3]),
  b: new Float32Array([10, 20, 30]),
  out: { length: 3 },
}, { count: 3 });
```

### In Node

Install a WebGPU implementation and pass the device in:

```bash
npm install --save-dev @kmamal/gpu
```

```ts
import webgpu from "@kmamal/gpu";
import { Warp } from "warp-gpu/runtime";

// expose WebGPU global classes (browser-equivalent environment)
for (const k of Object.keys(webgpu)) {
  if (k.startsWith("GPU") || k.startsWith("WGSL")) globalThis[k] = webgpu[k];
}
const gpu = webgpu.create([]);
const device = await (await gpu.requestAdapter()).requestDevice();

const warp = await Warp.create({ device });
// ... compile and run as above
```

See [`examples/node-demo.mjs`](../examples/node-demo.mjs) for a complete,
runnable program.

## Dispatch sizing

- `{ count: N }` — 1-D dispatch; Warp computes
  `workgroups = ceil(N / workgroupSize.x)`.
- `{ workgroups: [x, y, z] }` — explicit grid, for 2-D/3-D kernels (e.g.
  Mandelbrot, Game of Life).

## Outputs

A buffer parameter that the kernel writes to is returned from `run()` as a typed
array (`Float32Array`, `Int32Array`, or `Uint32Array` depending on the element
type). Provide writable buffers either as initial data or as `{ length }` to
allocate.

## Next steps

- [Language Reference](language-reference.md)
- [Examples](../examples/README.md)
- [FAQ](faq.md)
