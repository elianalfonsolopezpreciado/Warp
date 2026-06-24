# Contributing to Warp

Thanks for your interest! Warp is an early project and contributions are very
welcome — bug reports, kernels that don't compile, docs, and code.

## Development setup

```bash
git clone https://github.com/elianalfonsolopezpreciado/Warp.git
cd Warp
npm install
npm run build
npm test
```

To run GPU tests in Node, install a WebGPU implementation:

```bash
npm install --save-dev @kmamal/gpu
```

GPU-dependent tests **skip themselves** if no device is available, so the suite
stays green on headless machines.

## Project layout

```
src/compiler/   lexer, parser, AST, checker, WGSL backend, diagnostics
src/runtime/    WebGPU runtime
src/cli/        the `warp` command
test/           vitest suites (unit, snapshot, semantic, GPU)
examples/       .warp kernels + runnable demo
benchmark/      performance harness
docs/           documentation + evidence
```

## Before you commit

```bash
npm run format       # prettier
npm run lint         # eslint
npm run typecheck    # tsc --noEmit
npm test             # vitest
```

CI runs all of these on every push and PR. Please keep the suite green.

## Adding a language feature

A feature usually touches several phases — wire it through all of them and add
tests at each level:

1. **Lexer** ([`token.ts`](src/compiler/token.ts), [`lexer.ts`](src/compiler/lexer.ts)) — new tokens.
2. **AST** ([`ast.ts`](src/compiler/ast.ts)) — new node types.
3. **Parser** ([`parser.ts`](src/compiler/parser.ts)) — parse them.
4. **Checker** ([`checker.ts`](src/compiler/checker.ts)) — type/scope rules + diagnostics.
5. **Backend** ([`codegen-wgsl.ts`](src/compiler/codegen-wgsl.ts)) — emit WGSL + reflection.
6. **Tests** — unit/snapshot tests, and a `// expect-wgsl:` example if user-facing.

Every kernel added to `test/codegen.test.ts`'s validation set is compiled by the
real WGSL validator — new syntax must produce **Dawn-valid** WGSL.

## Diagnostics

Use stable codes (`W01xx` lexer/parser, `W02xx` checker) and include a `help:`
line where it aids the user. Always attach a precise `Span`.

## Commit messages & PRs

- Keep commits focused and atomic.
- Describe *why*, not just *what*.
- Reference issues where relevant.

## Code of conduct

Be kind and constructive. We're here to build something useful together.
