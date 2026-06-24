import { describe, it, expect } from "vitest";
import { Warp } from "../src/runtime/index.js";
import { getDevice } from "./gpu-harness.js";

const device = await getDevice();
const maybe = device ? describe : describe.skip;

maybe("runtime (real GPU)", () => {
  it("executes vector addition", async () => {
    const warp = await Warp.create({ device: device! });
    const prog = warp.compile("kernel add(a, b, out) { out[id] = a[id] + b[id]; }");
    const N = 1024;
    const a = Float32Array.from({ length: N }, (_, i) => i);
    const b = Float32Array.from({ length: N }, (_, i) => i * 2);
    const { out } = await prog.run("add", { a, b, out: { length: N } }, { count: N });
    for (let i = 0; i < N; i++) expect(out[i]).toBe(a[i]! + b[i]!);
  });

  it("supports scalar uniforms (saxpy)", async () => {
    const warp = await Warp.create({ device: device! });
    const prog = warp.compile(
      "kernel saxpy(x, y, out, alpha: f32) { out[id] = alpha * x[id] + y[id]; }",
    );
    const N = 256;
    const x = Float32Array.from({ length: N }, (_, i) => i);
    const y = Float32Array.from({ length: N }, () => 1);
    const alpha = 3;
    const { out } = await prog.run("saxpy", { x, y, out: { length: N }, alpha }, { count: N });
    for (let i = 0; i < N; i++) expect(out[i]).toBeCloseTo(alpha * x[i]! + y[i]!, 4);
  });

  it("computes in-place with read_write buffers", async () => {
    const warp = await Warp.create({ device: device! });
    const prog = warp.compile("kernel dbl(data) { data[id] = data[id] * 2.0; }");
    const N = 64;
    const data = Float32Array.from({ length: N }, (_, i) => i);
    const { data: out } = await prog.run("dbl", { data }, { count: N });
    for (let i = 0; i < N; i++) expect(out[i]).toBe(i * 2);
  });

  it("handles integer buffers and guards (u32)", async () => {
    const warp = await Warp.create({ device: device! });
    const prog = warp.compile(
      "kernel fill(out: array<u32>, n: u32) { if (id < n) { out[id] = id * id; } }",
    );
    const N = 100;
    const { out } = await prog.run("fill", { out: { length: N }, n: N }, { count: N });
    for (let i = 0; i < N; i++) expect(out[i]).toBe(i * i);
  });

  it("throws a clear error for a missing kernel", async () => {
    const warp = await Warp.create({ device: device! });
    const prog = warp.compile("kernel add(a, b, out) { out[id] = a[id] + b[id]; }");
    await expect(prog.run("nope", {}, { count: 1 })).rejects.toThrow(/not found/);
  });
});
