# Examples

Each folder contains a `.warp` kernel. They double as fixtures for
`warp test examples` (they carry `// expect-wgsl:` directives) and are all
verified to produce **Dawn-valid WGSL**.

| Example | What it shows |
| --- | --- |
| [`vector-add`](vector-add/add.warp) | the basics; auto read/read_write buffers |
| [`saxpy`](saxpy/saxpy.warp) | scalar uniforms (`alpha: f32`) |
| [`relu`](relu/relu.warp) | builtin math (`max`); NN building block |
| [`activation`](activation/activation.warp) | **user-defined `fn` helpers** (relu/sigmoid/lerp) |
| [`grayscale`](grayscale/grayscale.warp) | image processing; strided indexing + guard |
| [`mandelbrot`](mandelbrot/mandelbrot.warp) | 2-D dispatch, `while`, casts |
| [`game-of-life`](game-of-life/life.warp) | 2-D dispatch, nested loops, toroidal wrap |

## Run them on your GPU

```bash
# from the repo root
npm install
npm run build
node examples/node-demo.mjs
```

Expected output (abridged):

```
vector-add  out[0..4] = [ 0, 101, 202, 303, 404 ]
saxpy       out[0..4] = [ 1, 3.5, 6, 8.5, 11 ]
mandelbrot:
   ... ASCII render of the set ...
✓ all kernels executed on the GPU
```

## Compile any example to WGSL

```bash
warp build examples/mandelbrot/mandelbrot.warp --emit-reflection
```

## Validate / test the kernels

```bash
warp test examples
```

> `node-demo.mjs` uses [`@kmamal/gpu`](https://www.npmjs.com/package/@kmamal/gpu)
> to obtain a WebGPU device in Node. In a browser you'd just call
> `await Warp.create()` — no helper needed.
