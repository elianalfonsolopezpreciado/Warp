/**
 * Shared WebGPU test harness.
 *
 * Boots a real Dawn-backed device (via `@kmamal/gpu`) so that:
 *  - generated WGSL is validated by the *actual* WGSL compiler used by wgpu, and
 *  - kernels execute on real hardware and results are checked numerically.
 *
 * If no device can be created (e.g. headless CI without a GPU), `device` is
 * `null` and GPU-dependent tests skip themselves rather than fail.
 */
let cached: { device: GPUDevice | null } | undefined;

export async function getDevice(): Promise<GPUDevice | null> {
  if (cached) return cached.device;
  try {
    const mod = await import("@kmamal/gpu");
    const webgpu = (mod as { default: Record<string, unknown> }).default;
    for (const key of Object.keys(webgpu)) {
      if (key.startsWith("GPU") || key.startsWith("WGSL")) {
        (globalThis as Record<string, unknown>)[key] = webgpu[key];
      }
    }
    const gpu = (webgpu.create as (args: string[]) => GPU)([]);
    const adapter = await gpu.requestAdapter();
    const device = adapter ? await adapter.requestDevice() : null;
    cached = { device };
    return device;
  } catch {
    cached = { device: null };
    return null;
  }
}

/** Compile WGSL through Dawn and return any error messages (empty = valid). */
export async function validateWgsl(wgsl: string): Promise<string[]> {
  const device = await getDevice();
  if (!device) return ["__skip__"];
  const errors: string[] = [];
  device.pushErrorScope("validation");
  const module = device.createShaderModule({ code: wgsl });
  const info = await module.getCompilationInfo();
  for (const m of info.messages) {
    if (m.type === "error") errors.push(`${m.lineNum}:${m.linePos} ${m.message}`);
  }
  const scoped = await device.popErrorScope();
  if (scoped) errors.push(scoped.message);
  return errors;
}
