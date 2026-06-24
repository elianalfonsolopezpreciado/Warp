import { describe, it, expect } from "vitest";
import { tokenize } from "../src/compiler/lexer.js";

describe("lexer", () => {
  it("tokenizes a simple kernel", () => {
    const toks = tokenize("kernel add(a, b) { }");
    const kinds = toks.map((t) => t.kind);
    expect(kinds).toEqual([
      "kernel",
      "ident",
      "lparen",
      "ident",
      "comma",
      "ident",
      "rparen",
      "lbrace",
      "rbrace",
      "eof",
    ]);
  });

  it("recognizes numbers as int vs float", () => {
    const toks = tokenize("1 2.0 3e2 4.5e-1");
    expect(toks.slice(0, 4).map((t) => t.kind)).toEqual(["int", "float", "float", "float"]);
  });

  it("recognizes multi-char operators", () => {
    const toks = tokenize("== != <= >= && || += -> ");
    expect(toks.slice(0, 8).map((t) => t.kind)).toEqual([
      "eqeq",
      "neq",
      "le",
      "ge",
      "andand",
      "oror",
      "pluseq",
      "arrow",
    ]);
  });

  it("skips line and block comments", () => {
    const toks = tokenize("a // comment\n/* block */ b");
    expect(toks.map((t) => t.value).filter((v) => v === "a" || v === "b")).toEqual(["a", "b"]);
  });

  it("tracks line and column for spans", () => {
    const toks = tokenize("a\n  b");
    const b = toks.find((t) => t.value === "b")!;
    expect(b.span.line).toBe(2);
    expect(b.span.column).toBe(3);
  });

  it("reports unexpected characters", () => {
    expect(() => tokenize("kernel add$()")).toThrow(/unexpected character/);
  });
});
