# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and this project adheres to
[Semantic Versioning](https://semver.org/).

## [0.2.0] — 2026-06-23

### Added

- **User-defined functions** (`fn name(params) -> Type { ... }`): pass-by-value
  helpers callable from kernels and other functions. Untyped function params
  default to `f32`; `void` functions omit the return type. Emitted before
  kernels (define-before-use). Verified end-to-end on the GPU and through Dawn.
- New diagnostics: `W0212` (duplicate/reserved function name), `W0236` (builtin
  value used inside a function), `W0237` (function argument type mismatch).
- New example: `activation` (ReLU/sigmoid/lerp helpers).
- 9 new tests (46 total).

### Changed

- `Module` AST now carries `functions` alongside `kernels`.

## [0.1.0] — 2026-06-23

The first public release: a real, end-to-end GPU-first language compiler.

### Added

**Compiler**
- Hand-written lexer with spans, numeric suffixes (`u`/`i`/`f`), and comments.
- Recursive-descent parser with precedence climbing and error recovery.
- Semantic checker: lexical scopes, type inference, condition/arity checks, and
  **buffer access analysis** (automatic `read` vs `read_write`).
- WGSL backend emitting validated WGSL plus a typed `Reflection` contract.
- rustc-style, source-mapped diagnostics with stable codes.
- Language: kernels, scalar/vector/array types, `let`/`var`, `if`/`else`,
  `for`, `while`, builtin math functions, casts, `@workgroup_size`.

**Runtime**
- WebGPU runtime: device resolution, buffer creation, std140 uniform packing,
  bind-group construction, dispatch, and readback.
- Works in the browser and in Node (with an injected/Dawn device).

**CLI**
- `warp build`, `warp run`, `warp test`, `warp doctor`, `warp version`.

**Quality**
- Test suite: lexer/parser/codegen unit + snapshot tests, semantic tests,
  **real-GPU execution tests**, and **Dawn WGSL-validation tests** (37 tests).
- Benchmark proving parity with hand-written WGSL (−0.13% overhead).
- Six runnable examples (vector-add, saxpy, relu, grayscale, mandelbrot,
  game-of-life), all producing Dawn-valid WGSL.
- GitHub Actions CI (build, lint, typecheck, test).
- Full documentation set and research/comparison write-up.

[0.2.0]: https://github.com/elianalfonsolopezpreciado/Warp/releases/tag/v0.2.0
[0.1.0]: https://github.com/elianalfonsolopezpreciado/Warp/releases/tag/v0.1.0
