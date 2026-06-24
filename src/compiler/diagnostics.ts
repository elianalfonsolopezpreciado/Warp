/**
 * Diagnostics: structured, source-mapped error reporting.
 *
 * Every phase of the compiler reports problems as {@link Diagnostic}s instead of
 * throwing ad-hoc strings. This lets the CLI render rustc-style, caret-annotated
 * messages and lets programmatic callers inspect failures.
 */
import type { Span } from "./token.js";

export type Severity = "error" | "warning";

export interface Diagnostic {
  severity: Severity;
  /** Stable machine-readable code, e.g. `W0001`, for documentation links. */
  code: string;
  message: string;
  span: Span;
  /** Optional follow-up hint shown beneath the snippet. */
  help?: string;
}

/** A compiler error that carries one or more structured diagnostics. */
export class WarpError extends Error {
  constructor(
    public readonly diagnostics: Diagnostic[],
    public readonly source: string,
    public readonly fileName: string,
  ) {
    super(diagnostics[0]?.message ?? "Warp compilation failed");
    this.name = "WarpError";
  }
}

/** Accumulates diagnostics during a compilation pass. */
export class DiagnosticBag {
  readonly items: Diagnostic[] = [];

  error(code: string, message: string, span: Span, help?: string): void {
    this.items.push({ severity: "error", code, message, span, ...(help ? { help } : {}) });
  }

  warn(code: string, message: string, span: Span, help?: string): void {
    this.items.push({ severity: "warning", code, message, span, ...(help ? { help } : {}) });
  }

  get hasErrors(): boolean {
    return this.items.some((d) => d.severity === "error");
  }
}

const RED = "\x1b[31m";
const YELLOW = "\x1b[33m";
const BLUE = "\x1b[34m";
const BOLD = "\x1b[1m";
const DIM = "\x1b[2m";
const RESET = "\x1b[0m";

/**
 * Render a diagnostic as a colorized, caret-annotated snippet:
 *
 * ```
 * error[W0201]: unknown type `f64`
 *   --> add.warp:1:18
 *    |
 *  1 | kernel add(a: f64) {
 *    |               ^^^ unknown type
 * ```
 */
export function formatDiagnostic(
  d: Diagnostic,
  source: string,
  fileName: string,
  color = true,
): string {
  const c = (code: string, s: string) => (color ? code + s + RESET : s);
  const lines = source.split(/\r?\n/);
  const lineText = lines[d.span.line - 1] ?? "";
  const gutter = String(d.span.line);
  const pad = " ".repeat(gutter.length);
  const sev =
    d.severity === "error"
      ? c(RED + BOLD, `error[${d.code}]`)
      : c(YELLOW + BOLD, `warning[${d.code}]`);
  const caretColor = d.severity === "error" ? RED : YELLOW;
  const width = Math.max(1, d.span.end - d.span.start);
  const caret =
    " ".repeat(Math.max(0, d.span.column - 1)) + c(caretColor + BOLD, "^".repeat(width));

  const out: string[] = [];
  out.push(`${sev}${c(BOLD, ": " + d.message)}`);
  out.push(c(BLUE, `${pad}--> `) + `${fileName}:${d.span.line}:${d.span.column}`);
  out.push(c(BLUE, `${pad} |`));
  out.push(c(BLUE, `${gutter} |`) + ` ${lineText}`);
  out.push(c(BLUE, `${pad} |`) + ` ${caret}`);
  if (d.help) {
    out.push(c(BLUE, `${pad} |`));
    out.push(`${pad} ${c(DIM, "= help: " + d.help)}`);
  }
  return out.join("\n");
}

export function formatAll(
  diagnostics: Diagnostic[],
  source: string,
  fileName: string,
  color = true,
): string {
  return diagnostics.map((d) => formatDiagnostic(d, source, fileName, color)).join("\n\n");
}
