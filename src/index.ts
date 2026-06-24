/**
 * Warp — GPU-first language and compiler.
 *
 * Re-exports the compiler and runtime public APIs.
 *
 * @packageDocumentation
 */
export * from "./compiler/index.js";
export {
  Warp,
  WarpProgram,
  WarpRuntimeError,
  type KernelArgs,
  type BufferArg,
  type DispatchOptions,
  type RunResult,
  type TypedArray,
  type WarpCreateOptions,
} from "./runtime/index.js";

export const VERSION = "0.1.0";
