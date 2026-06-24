import { describe, it, expect } from "vitest";
import { tokenize } from "../src/compiler/lexer.js";
import { parse } from "../src/compiler/parser.js";

function ast(src: string) {
  return parse(tokenize(src), src);
}

describe("parser", () => {
  it("parses a kernel with untyped params (defaulting to array<f32>)", () => {
    const m = ast("kernel add(a, b, out) { out[id] = a[id] + b[id]; }");
    expect(m.kernels).toHaveLength(1);
    const k = m.kernels[0]!;
    expect(k.name).toBe("add");
    expect(k.params.map((p) => p.name)).toEqual(["a", "b", "out"]);
    expect(k.params[0]!.type.kind).toBe("ArrayType");
  });

  it("parses typed params and vector types", () => {
    const m = ast("kernel k(a: array<f32>, n: u32, v: vec3f) { }");
    const k = m.kernels[0]!;
    expect(k.params[1]!.type.kind).toBe("ScalarType");
    expect(k.params[2]!.type).toMatchObject({ kind: "VectorType", element: "f32", size: 3 });
  });

  it("respects operator precedence", () => {
    const m = ast("kernel k(out) { out[0] = 1 + 2 * 3; }");
    const stmt = m.kernels[0]!.body.statements[0]!;
    expect(stmt.kind).toBe("AssignStmt");
    if (stmt.kind === "AssignStmt" && stmt.value.kind === "BinaryExpr") {
      expect(stmt.value.op).toBe("+");
      // right side must be the multiplication
      expect(stmt.value.right.kind).toBe("BinaryExpr");
    }
  });

  it("parses @workgroup_size attribute", () => {
    const m = ast("@workgroup_size(128) kernel k(out) { out[id] = 1.0; }");
    expect(m.kernels[0]!.workgroupSize).toEqual([128, 1, 1]);
  });

  it("parses control flow", () => {
    const m = ast(`kernel k(out) {
      for (var i = 0; i < 10; i += 1) {
        if (i > 5) { out[i] = 1.0; } else { out[i] = 0.0; }
      }
    }`);
    const forStmt = m.kernels[0]!.body.statements[0]!;
    expect(forStmt.kind).toBe("ForStmt");
  });

  it("reports a helpful error on missing semicolon", () => {
    expect(() => ast("kernel k(out) { out[0] = 1.0 }")).toThrow(/expected ';'/);
  });
});
