# Compiler Internals

This document walks the compiler phase by phase using the vector-add kernel.

```rust
kernel add(a, b, out) { out[id] = a[id] + b[id]; }
```

## 1. Lexer ([`lexer.ts`](../src/compiler/lexer.ts))

A hand-written single-pass scanner produces tokens, each with a `Span`
(`start`, `end`, `line`, `column`). It handles:

- identifiers/keywords, integer and float literals (with `u`/`i`/`f` suffixes),
- single- and multi-character operators (`==`, `+=`, `->`, ...),
- `//` line and `/* */` block comments (skipped),
- precise unexpected-character diagnostics.

```
kernel · add · ( · a · , · b · , · out · ) · { · out · [ · id · ] · = · ...
```

## 2. Parser ([`parser.ts`](../src/compiler/parser.ts))

Recursive descent with **precedence climbing** for binary expressions. Untyped
parameters default to `array<f32>`. Errors are collected and the parser
**synchronizes** at kernel/brace boundaries to report multiple problems per run.

The AST ([`ast.ts`](../src/compiler/ast.ts)) for the body of `add`:

```
KernelDecl add
  params: [a: array<f32>, b: array<f32>, out: array<f32>]
  body:
    AssignStmt "="
      target: IndexExpr( Identifier out, Identifier id )
      value:  BinaryExpr "+"
                IndexExpr( a, id )
                IndexExpr( b, id )
```

## 3. Checker ([`checker.ts`](../src/compiler/checker.ts))

The semantic pass:

- builds **lexical scopes** (params + nested blocks) and reports undefined
  identifiers (`W0230`);
- **infers a type for every expression** (stored in a `Map<Expr, Type>` for the
  backend);
- validates conditions are `bool`, indexing targets are arrays, member access is
  on vectors, builtin-function arity, and assignment to immutable bindings;
- performs **buffer access analysis** — the key trick.

### Buffer access analysis

The checker walks every assignment target. If the base identifier of an
`IndexExpr` (or member chain) resolves to an `array` parameter, that parameter is
marked `read_write`. Parameters never written stay `read`. For `add`:

```
out[id] = ...   ⇒  out  : read_write
a[id], b[id]    ⇒  a, b : read
```

This is why users never write storage qualifiers.

## 4. WGSL backend ([`codegen-wgsl.ts`](../src/compiler/codegen-wgsl.ts))

The emitter lowers the checked AST to WGSL and a `Reflection`:

- array params → `var<storage, read|read_write>` bindings, in declaration order;
- scalar params → one `uniform` struct (`<Kernel>Params`) at the next binding;
- builtin values → internal `wp_*` names, with only the referenced
  `@builtin(...)` inputs injected into the entry signature (WGSL reserves `__`,
  hence the `wp_` prefix — a real bug the Dawn validator caught during
  development);
- expressions are emitted with conservative parenthesization to preserve
  precedence.

Output:

```wgsl
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn add(
  @builtin(global_invocation_id) wp_gid: vec3<u32>
) {
  out[wp_gid.x] = a[wp_gid.x] + b[wp_gid.x];
}
```

## Diagnostics ([`diagnostics.ts`](../src/compiler/diagnostics.ts))

Every phase emits structured `Diagnostic`s with stable codes. The CLI renders
them rustc-style:

```
error[W0223]: cannot assign to immutable binding 'x'
  --> demo.warp:1:29
   |
 1 | kernel k(out) { let x = 1.0; x = 2.0; out[id] = x; }
   |                              ^
   |
   = help: declare it with 'var' instead of 'let'
```

| Range | Phase |
| --- | --- |
| `W01xx` | lexer / parser |
| `W02xx` | checker |

## Source maps

Spans flow from tokens into AST nodes and into diagnostics, giving accurate
line/column reporting. Emitting WGSL source maps for runtime stack traces is on
the [roadmap](roadmap.md).
