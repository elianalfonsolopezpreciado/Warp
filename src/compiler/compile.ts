/**
 * Top-level compilation pipeline: source → tokens → AST → checked AST → WGSL.
 *
 * This is the single entry point most users (and the CLI) call.
 */
import { tokenize } from "./lexer.js";
import { parse } from "./parser.js";
import { check } from "./checker.js";
import { generateWgsl, type Reflection } from "./codegen-wgsl.js";
import type { Module } from "./ast.js";
import type { Diagnostic } from "./diagnostics.js";

export interface CompileOptions {
  fileName?: string;
}

export interface CompileResult {
  wgsl: string;
  reflection: Reflection;
  module: Module;
  warnings: Diagnostic[];
}

/**
 * Compile Warp source to WGSL. Throws {@link WarpError} on any error diagnostic.
 */
export function compile(source: string, options: CompileOptions = {}): CompileResult {
  const fileName = options.fileName ?? "<anonymous>";
  const tokens = tokenize(source, fileName);
  const module = parse(tokens, source, fileName);
  const checked = check(module, source, fileName);
  const { wgsl, reflection } = generateWgsl(module);
  return {
    wgsl,
    reflection,
    module,
    warnings: checked.diagnostics.items.filter((d) => d.severity === "warning"),
  };
}

/** Compile only to WGSL string — convenience for the common case. */
export function compileToWgsl(source: string, options: CompileOptions = {}): string {
  return compile(source, options).wgsl;
}
