// End-to-end demo: compile several Warp kernels and run them on a real GPU.
//
//   npm run build      # produce dist/
//   node examples/node-demo.mjs
//
// In the browser, replace `bootDevice()` with the default `Warp.create()`.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { bootDevice } from "./_gpu.mjs";
import { Warp } from "../dist/runtime/index.js";

const here = dirname(fileURLToPath(import.meta.url));
const read = (rel) => readFileSync(join(here, rel), "utf8");

const device = await bootDevice();
const warp = await Warp.create({ device });

// 1) Vector addition --------------------------------------------------------
{
  const prog = warp.compile(read("vector-add/add.warp"));
  const N = 16;
  const a = Float32Array.from({ length: N }, (_, i) => i);
  const b = Float32Array.from({ length: N }, (_, i) => i * 100);
  const { out } = await prog.run("add", { a, b, out: { length: N } }, { count: N });
  console.log("vector-add  out[0..4] =", Array.from(out.slice(0, 5)));
}

// 2) SAXPY (scalar uniform) -------------------------------------------------
{
  const prog = warp.compile(read("saxpy/saxpy.warp"));
  const N = 16;
  const x = Float32Array.from({ length: N }, (_, i) => i);
  const y = Float32Array.from({ length: N }, () => 1);
  const { out } = await prog.run("saxpy", { x, y, out: { length: N }, alpha: 2.5 }, { count: N });
  console.log("saxpy       out[0..4] =", Array.from(out.slice(0, 5)));
}

// 3) Mandelbrot (2-D dispatch) ----------------------------------------------
{
  const prog = warp.compile(read("mandelbrot/mandelbrot.warp"));
  const width = 64;
  const height = 32;
  const { out } = await prog.run(
    "mandelbrot",
    { out: { length: width * height }, width, height, max_iter: 100 },
    { workgroups: [Math.ceil(width / 8), Math.ceil(height / 8), 1] },
  );
  // ASCII preview
  const ramp = " .:-=+*#%@";
  let art = "";
  for (let y = 0; y < height; y += 2) {
    for (let x = 0; x < width; x++) {
      const it = out[y * width + x];
      art += it >= 100 ? "@" : ramp[Math.min(ramp.length - 1, Math.floor((it / 100) * ramp.length))];
    }
    art += "\n";
  }
  console.log("mandelbrot:\n" + art);
}

console.log("✓ all kernels executed on the GPU");
process.exit(0);
