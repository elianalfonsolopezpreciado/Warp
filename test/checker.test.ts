import { describe, it, expect } from "vitest";
import { compile } from "../src/compiler/compile.js";
import { WarpError } from "../src/compiler/diagnostics.js";

function errCode(src: string): string | undefined {
  try {
    compile(src);
  } catch (e) {
    if (e instanceof WarpError) return e.diagnostics[0]?.code;
    throw e;
  }
  return undefined;
}

describe("semantic checker", () => {
  it("rejects undefined identifiers", () => {
    expect(errCode("kernel k(out) { out[id] = missing; }")).toBe("W0230");
  });

  it("rejects unknown functions", () => {
    expect(errCode("kernel k(out) { out[id] = frobnicate(1.0); }")).toBe("W0234");
  });

  it("rejects wrong arity", () => {
    expect(errCode("kernel k(out) { out[id] = max(1.0); }")).toBe("W0235");
  });

  it("rejects assignment to immutable let bindings", () => {
    expect(errCode("kernel k(out) { let x = 1.0; x = 2.0; out[id] = x; }")).toBe("W0223");
  });

  it("allows assignment to var bindings", () => {
    expect(errCode("kernel k(out) { var x = 1.0; x = 2.0; out[id] = x; }")).toBeUndefined();
  });

  it("rejects duplicate kernels", () => {
    expect(errCode("kernel k(out){out[id]=1.0;} kernel k(out){out[id]=2.0;}")).toBe("W0210");
  });

  it("rejects non-bool conditions", () => {
    expect(errCode("kernel k(out, n: f32) { if (n) { out[id] = 1.0; } }")).toBe("W0222");
  });

  it("rejects indexing a scalar", () => {
    expect(errCode("kernel k(out, n: u32) { out[id] = n[0]; }")).toBe("W0232");
  });

  it("accepts a correct program with no diagnostics", () => {
    const r = compile("kernel add(a, b, out) { out[id] = a[id] + b[id]; }");
    expect(r.warnings).toEqual([]);
  });
});
