# Architecture

Warp is a single TypeScript package, `warp-gpu`, with three public surfaces:

```
warp-gpu
├── /compiler   pure functions, no GPU, no I/O  →  source ⇒ WGSL + reflection
├── /runtime    WebGPU orchestration            →  WGSL + reflection ⇒ results
└── warp (CLI)  thin wrapper over both
```

## Why TypeScript, and why one package

Warp targets developers running GPU compute **from web apps**. Their host
language is JavaScript/TypeScript and their GPU API is **WebGPU/WGSL**.

- The runtime *must* be JS/TS — WebGPU lives in the browser (and in Node via
  Dawn bindings).
- Keeping the compiler in the same language removes an FFI boundary, makes the
  whole pipeline testable in one process, and ships as a single
  `npm install warp-gpu`.

This is the inverse of the esbuild/SWC lesson: match the host ecosystem of your
**output**.

## Compilation pipeline

```
source ─▶ tokenize ─▶ parse ─▶ check ─▶ generateWgsl ─▶ { wgsl, reflection }
         (lexer.ts) (parser)  (checker)  (codegen-wgsl)
```

| Phase | File | Responsibility |
| --- | --- | --- |
| Lexer | [`lexer.ts`](../src/compiler/lexer.ts) | source → `Token[]`, tracks line/col spans |
| Parser | [`parser.ts`](../src/compiler/parser.ts) | recursive descent + precedence climbing → AST |
| Checker | [`checker.ts`](../src/compiler/checker.ts) | scopes, type inference, **buffer access analysis** |
| Backend | [`codegen-wgsl.ts`](../src/compiler/codegen-wgsl.ts) | AST → WGSL + `Reflection` |
| Diagnostics | [`diagnostics.ts`](../src/compiler/diagnostics.ts) | rustc-style, source-mapped errors |

Each phase reports problems as structured [`Diagnostic`](../src/compiler/diagnostics.ts)
objects (with stable codes like `W0223`) rather than throwing strings, so the
CLI can render caret-annotated snippets and library callers can inspect failures.

## The reflection contract

The backend emits, alongside WGSL, a [`Reflection`](../src/compiler/codegen-wgsl.ts)
describing the binding layout: which storage buffers exist, their access mode and
element type, and the uniform struct fields. This JSON is the **contract** the
runtime uses to wire everything up — it is what lets users ignore `@group` /
`@binding` entirely. `warp build --emit-reflection` writes it to disk.

## Runtime

[`runtime/index.ts`](../src/runtime/index.ts) consumes WGSL + reflection:

1. `Warp.create()` resolves a `GPUDevice` (from `navigator.gpu` or injected).
2. `compile()`/`load()` build a `WarpProgram` (one shader module, cached pipelines).
3. `run()` creates buffers from the reflection, packs uniforms with std140
   alignment, builds the bind group, dispatches, copies writable buffers to
   mappable staging buffers, and returns them as typed arrays.

## Testing strategy

- **Unit/snapshot** tests for lexer, parser, codegen (no GPU).
- **Semantic** tests asserting specific diagnostic codes.
- **Dawn validation** tests: every representative kernel's WGSL is compiled by
  the real WGSL compiler (`@kmamal/gpu`) and must report zero errors.
- **Real-GPU execution** tests: kernels run on hardware and results are checked
  numerically.

GPU-dependent tests **self-skip** when no device is available, so the suite is
green on headless machines while still proving correctness where a GPU exists.

## Design principles

1. **Zero-cost output** — generated WGSL must match hand-written WGSL in
   performance (verified in [benchmarks](benchmarks.md)).
2. **No hidden state** — the reflection fully describes the GPU contract.
3. **Errors point at source** — every diagnostic carries a span.
4. **Small surface, real depth** — a compact language, fully implemented end to
   end, beats a large one that only half-works.
