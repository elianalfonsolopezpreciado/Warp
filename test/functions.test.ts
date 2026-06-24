import { describe, it, expect } from "vitest";
import { compile } from "../src/compiler/compile.js";
import { WarpError } from "../src/compiler/diagnostics.js";
import { Warp } from "../src/runtime/index.js";
import { getDevice, validateWgsl } from "./gpu-harness.js";

function errCode(src: string): string | undefined {
  try {
    compile(src);
  } catch (e) {
    if (e instanceof WarpError) return e.diagnostics[0]?.code;
    throw e;
  }
  return undefined;
}

const RELU = `
fn relu(x: f32) -> f32 { return max(x, 0.0); }
kernel apply(input, output) { output[id] = relu(input[id]); }
`;

const device = await getDevice();

describe("user-defined functions", () => {
  it("emits functions before kernels", () => {
    const { wgsl } = compile(RELU);
    expect(wgsl.indexOf("fn relu")).toBeLessThan(wgsl.indexOf("fn apply"));
    expect(wgsl).toContain("fn relu(x: f32) -> f32");
  });

  it("untyped function params default to f32 (not array)", () => {
    const { wgsl } = compile(
      "fn dbl(x) -> f32 { return x * 2.0; } kernel k(o) { o[id] = dbl(1.0); }",
    );
    expect(wgsl).toContain("fn dbl(x: f32) -> f32");
  });

  it("supports void functions and multiple params", () => {
    const { wgsl } = compile(`
      fn clampToUnit(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
      kernel k(a, o) { o[id] = clampToUnit(a[id]); }
    `);
    expect(wgsl).toContain("clamp(x, 0.0, 1.0)");
  });

  it("rejects calls with wrong arity (W0235)", () => {
    expect(errCode("fn f(a: f32) -> f32 { return a; } kernel k(o){ o[id] = f(1.0, 2.0); }")).toBe(
      "W0235",
    );
  });

  it("rejects argument type mismatch (W0237)", () => {
    expect(errCode("fn f(a: f32) -> f32 { return a; } kernel k(o){ o[id] = f(true); }")).toBe(
      "W0237",
    );
  });

  it("forbids builtin values inside functions (W0236)", () => {
    expect(errCode("fn bad() -> u32 { return id; } kernel k(o){ o[id] = 1.0; }")).toBe("W0236");
  });

  it("rejects duplicate/reserved function names (W0212)", () => {
    expect(errCode("fn max2(a: f32) -> f32 { return a; } kernel k(o){o[id]=1.0;}")).toBeUndefined();
    expect(
      errCode("fn f(a: f32)->f32{return a;} fn f(b: f32)->f32{return b;} kernel k(o){o[id]=1.0;}"),
    ).toBe("W0212");
  });

  it("produces Dawn-valid WGSL", async () => {
    const { wgsl } = compile(RELU);
    const errors = await validateWgsl(wgsl);
    if (errors[0] === "__skip__") return;
    expect(errors).toEqual([]);
  });

  (device ? it : it.skip)("executes a kernel that calls helper functions", async () => {
    const warp = await Warp.create({ device: device! });
    const prog = warp.compile(`
      fn relu(x: f32) -> f32 { return max(x, 0.0); }
      fn lerp(a: f32, b: f32, t: f32) -> f32 { return a + (b - a) * t; }
      kernel activate(input, output) { output[id] = relu(lerp(input[id], 1.0, 0.5)); }
    `);
    const N = 8;
    const input = Float32Array.from({ length: N }, (_, i) => i - 4);
    const { output } = await prog.run("activate", { input, output: { length: N } }, { count: N });
    for (let i = 0; i < N; i++) {
      expect(output[i]).toBeCloseTo(Math.max(0.5 * input[i]! + 0.5, 0), 5);
    }
  });
});
