/**
 * Public API surface of the Warp compiler.
 *
 * @example
 * ```ts
 * import { compile } from "warp-gpu/compiler";
 * const { wgsl, reflection } = compile(`
 *   kernel add(a, b, out) { out[id] = a[id] + b[id]; }
 * `);
 * ```
 */
export { compile, compileToWgsl, type CompileResult, type CompileOptions } from "./compile.js";
export { tokenize } from "./lexer.js";
export { parse } from "./parser.js";
export { check } from "./checker.js";
export { generateWgsl } from "./codegen-wgsl.js";
export type {
  Reflection,
  KernelReflection,
  StorageBindingReflection,
  UniformBindingReflection,
  WgslOutput,
} from "./codegen-wgsl.js";
export { WarpError, formatDiagnostic, formatAll, type Diagnostic } from "./diagnostics.js";
export type * from "./ast.js";
export type { Token, TokenKind, Span } from "./token.js";
export { BUILTIN_FUNCTIONS, BUILTIN_VALUES, typeToString, type Type } from "./checker.js";
