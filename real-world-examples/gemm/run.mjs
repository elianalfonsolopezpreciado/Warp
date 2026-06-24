import { Warp } from "../../dist/runtime/index.js";
import { readFileSync } from "node:fs";

async function run() {
    let warp;
    try {
        warp = await Warp.create();
    } catch (e) {
        console.error("WebGPU not available, skipping real execution.");
        return;
    }

    const source = readFileSync("./real-world-examples/gemm/gemm.warp", "utf8");
    const prog = warp.compile(source);

    const M = 1024;
    const N = 1024;
    const K = 1024;

    const A = new Float32Array(M * K).fill(1.0);
    const B = new Float32Array(K * N).fill(1.0);
    const C = { length: M * N };

    console.log(`Running GEMM ${M}x${K}x${N}...`);
    const start = performance.now();
    const result = await prog.run("gemm", { A, B, C, M, N, K }, { count: M * N });
    const end = performance.now();

    console.log(`GEMM took ${end - start}ms`);
    console.log(`Result[0]: ${result.C[0]} (Expected: ${K})`);

    if (result.C[0] === K) {
        console.log("✓ GEMM correct");
    } else {
        console.log("✗ GEMM incorrect");
    }
}

run();
