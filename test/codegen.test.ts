import { describe, it, expect } from "vitest";
import { compile } from "../src/compiler/compile.js";
import { validateWgsl } from "./gpu-harness.js";

describe("WGSL codegen", () => {
  it("generates a vector-add kernel (snapshot)", () => {
    const { wgsl } = compile("kernel add(a, b, out) { out[id] = a[id] + b[id]; }");
    expect(wgsl).toMatchSnapshot();
  });

  it("marks written buffers as read_write and read-only as read", () => {
    const { reflection } = compile("kernel add(a, b, out) { out[id] = a[id] + b[id]; }");
    const k = reflection.kernels[0]!;
    const byName = Object.fromEntries(k.storage.map((s) => [s.name, s.access]));
    expect(byName).toEqual({ a: "read", b: "read", out: "read_write" });
  });

  it("packs scalar params into a uniform struct", () => {
    const { wgsl, reflection } = compile(
      "kernel scale(data, factor: f32, n: u32) { if (id < n) { data[id] = data[id] * factor; } }",
    );
    expect(wgsl).toContain("struct ScaleParams");
    expect(wgsl).toContain("var<uniform> wp_params");
    expect(reflection.kernels[0]!.uniform!.fields.map((f) => f.name)).toEqual(["factor", "n"]);
  });

  it("only injects builtins that are used", () => {
    const { wgsl } = compile("kernel k(out) { out[workgroup_id.x] = 1.0; }");
    expect(wgsl).toContain("@builtin(workgroup_id)");
    expect(wgsl).not.toContain("global_invocation_id");
  });

  it("lowers control flow and builtin functions", () => {
    const { wgsl } = compile(`kernel relu(x, out) {
      let v = x[id];
      out[id] = max(v, 0.0);
    }`);
    expect(wgsl).toContain("max(v, 0.0)");
  });

  // --- real WGSL validation through Dawn ----------------------------------
  const cases: Record<string, string> = {
    "vector add": "kernel add(a, b, out) { out[id] = a[id] + b[id]; }",
    saxpy: "kernel saxpy(x, y, out, alpha: f32) { out[id] = alpha * x[id] + y[id]; }",
    relu: "kernel relu(x, out) { out[id] = max(x[id], 0.0); }",
    "scale with guard":
      "kernel scale(data, factor: f32, n: u32) { if (id < n) { data[id] = data[id] * factor; } }",
    loop: "kernel sum(a, out, n: u32) { var acc = 0.0; for (var i = 0u; i < n; i += 1u) { acc += a[i]; } out[id] = acc; }",
    "math builtins":
      "kernel m(x, out) { out[id] = sqrt(abs(sin(x[id]))) + clamp(x[id], 0.0, 1.0); }",
  };

  for (const [name, src] of Object.entries(cases)) {
    it(`produces Dawn-valid WGSL: ${name}`, async () => {
      const { wgsl } = compile(src);
      const errors = await validateWgsl(wgsl);
      if (errors[0] === "__skip__") return; // no GPU available
      expect(errors).toEqual([]);
    });
  }
});
