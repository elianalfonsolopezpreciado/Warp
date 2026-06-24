# Warp Language Reference

Warp is a small language for writing GPU compute kernels. It is designed to be
read at a glance by anyone familiar with Rust, TypeScript, or Python, and to map
cleanly onto WGSL.

- [Kernels](#kernels)
- [Functions](#functions)
- [Parameters and buffers](#parameters-and-buffers)
- [Types](#types)
- [Builtin values](#builtin-values)
- [Variables](#variables-let-and-var)
- [Expressions and operators](#expressions-and-operators)
- [Control flow](#control-flow)
- [Builtin functions](#builtin-functions)
- [Attributes](#attributes)
- [Comments](#comments)
- [Grammar](#grammar)

## Kernels

A kernel is a function that runs once per GPU invocation. It is the only
top-level declaration in Warp today.

```rust
kernel add(a, b, out) {
    out[id] = a[id] + b[id];
}
```

Kernels have no return value; they produce results by writing to buffers.

## Functions

Use `fn` to define reusable, pass-by-value helpers callable from kernels and
from other functions:

```rust
fn relu(x: f32) -> f32 {
    return max(x, 0.0);
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    return a + (b - a) * t;
}

kernel activate(input, output) {
    output[id] = relu(lerp(input[id], 1.0, 0.5));
}
```

Rules:

- Parameters are **pass-by-value scalars/vectors** (not storage buffers).
  An **untyped** function parameter defaults to `f32` (kernels default to
  `array<f32>`).
- The return type is declared with `-> Type`; omit it for a `void` function.
- Builtin values like `id` are **not** available inside functions — pass them in
  as parameters (`W0236`).
- Functions must be declared **before** they are used (WGSL define-before-use).
- Argument count and types are checked (`W0235`, `W0237`).

## Parameters and buffers

Each parameter is either a **buffer** (an `array<...>`) or a **scalar**.

```rust
kernel saxpy(x, y, out, alpha: f32) { ... }
//           ^^^^^^^^^^^             buffers (array<f32> by default)
//                       ^^^^^^^^^^  scalar uniform
```

- An **untyped** parameter defaults to `array<f32>` — the most common GPU case.
- Buffers map to `var<storage>` bindings. Warp performs **buffer access
  analysis**: a buffer you write to becomes `read_write`, otherwise `read`. You
  never write storage qualifiers yourself.
- Scalar parameters are packed into a single `uniform` struct, laid out with
  std140-compatible alignment. You pass them as plain numbers at dispatch time.

## Types

| Warp | WGSL | Notes |
| --- | --- | --- |
| `f32`, `i32`, `u32`, `bool` | same | scalars |
| `vec2f`..`vec4f` | `vec2<f32>`..`vec4<f32>` | float vectors |
| `vec2i`..`vec4i` | `vec2<i32>`..`vec4<i32>` | int vectors |
| `vec2u`..`vec4u` | `vec2<u32>`..`vec4<u32>` | unsigned vectors |
| `array<T>` | `array<T>` | runtime-sized storage buffer |

Numeric literals may carry a suffix: `1u` (`u32`), `1i` (`i32`), `1.0` / `1f`
(`f32`). Use `u` suffixes when indexing or comparing against `u32` builtins like
`id`.

## Builtin values

These are available inside any kernel body:

| Name | Type | Meaning (WGSL) |
| --- | --- | --- |
| `id` | `u32` | flattened global index, `global_invocation_id.x` |
| `global_id` | `vec3u` | `global_invocation_id` |
| `local_id` | `vec3u` | `local_invocation_id` |
| `workgroup_id` | `vec3u` | `workgroup_id` |
| `num_workgroups` | `vec3u` | `num_workgroups` |

Only the builtins you actually reference are injected into the generated entry
point, keeping the WGSL minimal.

## Variables: `let` and `var`

```rust
let v = x[id];      // immutable
var acc = 0.0;      // mutable
acc += v;
let typed: u32 = 0u; // optional explicit type
```

Assigning to a `let` binding is a compile error (`W0223`). Use `var` for
mutable locals (loop counters, accumulators).

## Expressions and operators

Arithmetic: `+ - * / %` · Comparison: `== != < > <= >=` · Logical: `&& || !` ·
Unary: `-x`, `!cond`.

Precedence (high → low): unary → `* / %` → `+ -` → comparison → `&&` → `||`.
Indexing `a[i]` and member access `v.x` bind tightest.

```rust
out[id] = (a[id] + b[id]) * 0.5;
let lum = 0.299 * r + 0.587 * g + 0.114 * b;
let inside = px < width && py < height;
```

Vector components use member access / swizzles: `v.x`, `v.y`, `v.z`, `v.w`.

## Control flow

```rust
if (cond) { ... } else if (other) { ... } else { ... }

for (var i = 0u; i < n; i += 1u) { ... }

while (cond) { ... }
```

Conditions must be `bool`. `for` headers are `(init; condition; update)` like C.

## Builtin functions

Math: `sqrt sin cos tan exp log abs floor ceil round sign fract` (1 arg);
`min max pow mod step dot distance` (2 args); `clamp mix smoothstep` (3 args);
`length normalize` (vectors).

Casts: `float(x)`, `int(x)`, `uint(x)` → `f32(x)`, `i32(x)`, `u32(x)`.

```rust
out[id] = clamp(sqrt(abs(x[id])), 0.0, 1.0);
let i = int(global_id.x);
```

Unknown functions and wrong argument counts are compile errors (`W0234`,
`W0235`).

## Attributes

```rust
@workgroup_size(8, 8)        // x, y[, z]; defaults to (64, 1, 1)
kernel mandelbrot(...) { ... }
```

## Comments

```rust
// line comment
/* block
   comment */
```

## Grammar

```ebnf
module      = { kernel } ;
kernel      = { attribute } "kernel" ident "(" [ params ] ")" block ;
attribute   = "@" ident "(" int { "," int } ")" ;
params      = param { "," param } ;
param       = ident [ ":" type ] ;
type        = "array" "<" scalar_or_vec ">" | scalar_or_vec ;
block       = "{" { stmt } "}" ;
stmt        = let | assign | if | for | while | return | expr ";" ;
let         = ("let" | "var") ident [ ":" type ] "=" expr ";" ;
assign      = lvalue ("=" | "+=" | "-=" | "*=" | "/=") expr ";" ;
if          = "if" expr block [ "else" (if | block) ] ;
for         = "for" "(" let expr ";" assign ")" block ;
while       = "while" expr block ;
expr        = binary ;
```

See [`src/compiler/parser.ts`](../src/compiler/parser.ts) for the authoritative grammar.
