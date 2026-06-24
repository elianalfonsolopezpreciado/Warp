# Roadmap

Warp follows [semantic versioning](https://semver.org). This is a direction, not
a dated promise.

## v0.1 — MVP ✅ (current)

- [x] Lexer, parser, AST, semantic checker, WGSL backend
- [x] Buffer access analysis (auto `read`/`read_write`)
- [x] Scalar uniforms with std140 packing
- [x] Builtin values (`id`, `global_id`, ...) and math functions
- [x] Control flow: `if`/`else`, `for`, `while`
- [x] WebGPU runtime (buffers, bind groups, dispatch, readback)
- [x] CLI: `build`, `run`, `test`, `doctor`, `version`
- [x] Test suite incl. **real-GPU execution** + **Dawn WGSL validation**
- [x] Examples, docs, CI, benchmarks

## v0.2 — Language depth

- [x] User-defined functions (`fn helper(x: f32) -> f32 { ... }`)
- [ ] `let`/`const` module-level constants
- [ ] More types: matrices (`mat2..4`), array length intrinsic
- [ ] `break` / `continue`
- [ ] Better numeric literal inference (auto i32↔f32 in mixed expressions)
- [ ] Unused-variable / dead-code warnings

## v0.3 — Performance & memory

- [ ] Persistent buffer handles (avoid per-call allocation)
- [ ] Workgroup shared memory (`workgroup` address space)
- [ ] Barriers / synchronization primitives
- [ ] Pipeline + buffer caching APIs
- [ ] Optimizer passes (constant folding, CSE) on a MIR

## v0.4 — Backends & interop

- [ ] **SPIR-V** backend (via Naga/Tint pipeline)
- [ ] Source maps for runtime stack traces
- [ ] Typed TS bindings generated from reflection
- [ ] Texture / image types

## v0.5 — Developer experience

- [ ] Language server (LSP): completion, hover, diagnostics
- [ ] VS Code extension with syntax highlighting
- [ ] `warp fmt` formatter
- [ ] Playground (browser-based compile + run)

## Toward 1.0

- [ ] Generics / type parameters for kernels
- [ ] Modules and imports
- [ ] Stable language spec + conformance suite
- [ ] Cross-stack benchmark study (vs Triton/Taichi where comparable)

## Non-goals

- Replacing CUDA for datacenter NVIDIA HPC.
- Auto-scheduling à la Halide/TVM (may revisit as an opt-in layer).
- Being a full tensor/autograd framework (Warp is a layer *under* that).

Have a need that isn't here? Open an issue or a discussion.
