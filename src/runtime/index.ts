/**
 * Warp WebGPU runtime.
 *
 * Turns a compiled Warp program into something you can call. The runtime owns
 * buffer creation, the bind-group layout (derived from the compiler's
 * {@link Reflection}), pipeline compilation, dispatch, and reading results back.
 *
 * @example
 * ```ts
 * import { Warp } from "warp-gpu/runtime";
 *
 * const warp = await Warp.create();
 * const prog = warp.compile(`kernel add(a, b, out) { out[id] = a[id] + b[id]; }`);
 * const { out } = await prog.run("add", {
 *   a: new Float32Array([1, 2, 3]),
 *   b: new Float32Array([10, 20, 30]),
 *   out: { length: 3 },
 * }, { count: 3 });
 * // out -> Float32Array [11, 22, 33]
 * ```
 */
import { compile } from "../compiler/compile.js";
import type {
  KernelReflection,
  Reflection,
  StorageBindingReflection,
} from "../compiler/codegen-wgsl.js";

export type TypedArray = Float32Array | Int32Array | Uint32Array;

/** A buffer argument: either input data or an output allocation. */
export type BufferArg = TypedArray | { length: number };

export type KernelArgs = Record<string, BufferArg | number>;

export interface DispatchOptions {
  /** 1-D element count; workgroups are derived as ceil(count / workgroupSizeX). */
  count?: number;
  /** Explicit workgroup grid, overrides `count`. */
  workgroups?: number | [number, number, number];
}

export type RunResult = Record<string, TypedArray>;

type TypedArrayCtor = Float32ArrayConstructor | Int32ArrayConstructor | Uint32ArrayConstructor;

const ELEMENT_CTORS: Record<string, TypedArrayCtor> = {
  f32: Float32Array,
  i32: Int32Array,
  u32: Uint32Array,
};

function ctorFor(elementType: string): TypedArrayCtor {
  const c = ELEMENT_CTORS[elementType];
  if (!c) throw new WarpRuntimeError(`unsupported buffer element type '${elementType}'`);
  return c;
}

export class WarpRuntimeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "WarpRuntimeError";
  }
}

/** Resolve a WebGPU device from the environment or an injected one. */
async function resolveDevice(explicit?: GPUDevice): Promise<GPUDevice> {
  if (explicit) return explicit;
  const gpu: GPU | undefined = (globalThis as { navigator?: { gpu?: GPU } }).navigator?.gpu;
  if (!gpu) {
    throw new WarpRuntimeError(
      "WebGPU is not available in this environment. Provide a device via Warp.create({ device }), " +
        "run in a WebGPU-capable browser, or install a Node WebGPU implementation.",
    );
  }
  const adapter = await gpu.requestAdapter();
  if (!adapter) throw new WarpRuntimeError("No GPU adapter found.");
  return adapter.requestDevice();
}

export interface WarpCreateOptions {
  device?: GPUDevice;
}

/** A compiled, runnable Warp program bound to a device. */
export class WarpProgram {
  private pipelines = new Map<string, GPUComputePipeline>();
  private shaderModule: GPUShaderModule;

  constructor(
    private readonly device: GPUDevice,
    readonly wgsl: string,
    readonly reflection: Reflection,
  ) {
    this.shaderModule = device.createShaderModule({ code: wgsl });
  }

  private kernel(name: string): KernelReflection {
    const k = this.reflection.kernels.find((x) => x.name === name);
    if (!k) {
      const names = this.reflection.kernels.map((x) => x.name).join(", ");
      throw new WarpRuntimeError(
        `kernel '${name}' not found. Available kernels: ${names || "(none)"}`,
      );
    }
    return k;
  }

  private pipeline(kernel: KernelReflection): GPUComputePipeline {
    let p = this.pipelines.get(kernel.name);
    if (!p) {
      p = this.device.createComputePipeline({
        layout: "auto",
        compute: { module: this.shaderModule, entryPoint: kernel.entryPoint },
      });
      this.pipelines.set(kernel.name, p);
    }
    return p;
  }

  /** Execute a kernel and return its writable buffers as typed arrays. */
  async run(name: string, args: KernelArgs, opts: DispatchOptions = {}): Promise<RunResult> {
    const kernel = this.kernel(name);
    const device = this.device;
    const pipeline = this.pipeline(kernel);

    const entries: GPUBindGroupEntry[] = [];
    const outputs: { name: string; gpu: GPUBuffer; bytes: number; elementType: string }[] = [];
    const cleanup: GPUBuffer[] = [];

    // storage buffers
    for (const s of kernel.storage) {
      const arg = args[s.name];
      if (arg === undefined) {
        throw new WarpRuntimeError(`missing argument for buffer '${s.name}'`);
      }
      const { buffer, byteLength } = this.makeStorageBuffer(s, arg as BufferArg);
      cleanup.push(buffer);
      entries.push({ binding: s.binding, resource: { buffer } });
      if (s.access === "read_write") {
        outputs.push({ name: s.name, gpu: buffer, bytes: byteLength, elementType: s.elementType });
      }
    }

    // uniform scalars
    if (kernel.uniform) {
      const uniformBuffer = this.makeUniformBuffer(kernel, args);
      cleanup.push(uniformBuffer);
      entries.push({ binding: kernel.uniform.binding, resource: { buffer: uniformBuffer } });
    }

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries,
    });

    const [gx, gy, gz] = this.resolveWorkgroups(kernel, opts);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(gx, gy, gz);
    pass.end();

    // copy outputs to mappable staging buffers
    const staging = outputs.map((o) => {
      const s = device.createBuffer({
        size: o.bytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      encoder.copyBufferToBuffer(o.gpu, 0, s, 0, o.bytes);
      return s;
    });

    device.queue.submit([encoder.finish()]);

    const result: RunResult = {};
    for (let i = 0; i < outputs.length; i++) {
      const o = outputs[i]!;
      const s = staging[i]!;
      await s.mapAsync(GPUMapMode.READ);
      const Ctor = ctorFor(o.elementType);
      // copy out of the mapped range before unmapping
      const view = new Ctor(s.getMappedRange().slice(0));
      result[o.name] = view;
      s.unmap();
      s.destroy();
    }

    for (const b of cleanup) b.destroy();
    return result;
  }

  private makeStorageBuffer(
    s: StorageBindingReflection,
    arg: BufferArg,
  ): { buffer: GPUBuffer; byteLength: number } {
    const device = this.device;
    let data: TypedArray | undefined;
    let length: number;
    if (ArrayBuffer.isView(arg)) {
      data = arg as TypedArray;
      length = data.length;
    } else {
      length = (arg as { length: number }).length;
    }
    const Ctor = ctorFor(s.elementType);
    const byteLength = Math.max(4, length * Ctor.BYTES_PER_ELEMENT);
    const usage =
      s.access === "read_write"
        ? GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
        : GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const buffer = device.createBuffer({
      size: byteLength,
      usage,
      mappedAtCreation: data !== undefined,
    });
    if (data) {
      new Ctor(buffer.getMappedRange()).set(data as unknown as ArrayLike<number>);
      buffer.unmap();
    }
    return { buffer, byteLength };
  }

  /** Pack scalar uniform fields with std140-compatible alignment. */
  private makeUniformBuffer(kernel: KernelReflection, args: KernelArgs): GPUBuffer {
    const fields = kernel.uniform!.fields;
    // compute layout
    let offset = 0;
    const layout = fields.map((f) => {
      const { align, size } = this.std140(f.type);
      offset = Math.ceil(offset / align) * align;
      const entry = { name: f.name, type: f.type, offset, size };
      offset += size;
      return entry;
    });
    const totalSize = Math.max(16, Math.ceil(offset / 16) * 16);
    const ab = new ArrayBuffer(totalSize);
    const dvF = new DataView(ab);
    for (const f of layout) {
      const value = args[f.name];
      if (typeof value !== "number") {
        throw new WarpRuntimeError(`scalar argument '${f.name}' must be a number`);
      }
      if (f.type === "f32") dvF.setFloat32(f.offset, value, true);
      else if (f.type === "i32") dvF.setInt32(f.offset, value, true);
      else if (f.type === "u32") dvF.setUint32(f.offset, value, true);
      else throw new WarpRuntimeError(`unsupported uniform field type '${f.type}'`);
    }
    const buffer = this.device.createBuffer({
      size: totalSize,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(ab));
    buffer.unmap();
    return buffer;
  }

  private std140(type: string): { align: number; size: number } {
    switch (type) {
      case "f32":
      case "i32":
      case "u32":
        return { align: 4, size: 4 };
      case "vec2<f32>":
      case "vec2<i32>":
      case "vec2<u32>":
        return { align: 8, size: 8 };
      case "vec3<f32>":
      case "vec3<i32>":
      case "vec3<u32>":
        return { align: 16, size: 12 };
      case "vec4<f32>":
      case "vec4<i32>":
      case "vec4<u32>":
        return { align: 16, size: 16 };
      default:
        throw new WarpRuntimeError(`unsupported uniform type '${type}'`);
    }
  }

  private resolveWorkgroups(
    kernel: KernelReflection,
    opts: DispatchOptions,
  ): [number, number, number] {
    if (opts.workgroups !== undefined) {
      return typeof opts.workgroups === "number" ? [opts.workgroups, 1, 1] : opts.workgroups;
    }
    if (opts.count !== undefined) {
      const wgx = kernel.workgroupSize[0];
      return [Math.ceil(opts.count / wgx), 1, 1];
    }
    throw new WarpRuntimeError(
      "dispatch size unknown: pass { count } (1-D element count) or { workgroups }",
    );
  }
}

/** Entry point. `await Warp.create()` requests a device, then `compile`/`run`. */
export class Warp {
  private constructor(readonly device: GPUDevice) {}

  static async create(opts: WarpCreateOptions = {}): Promise<Warp> {
    const device = await resolveDevice(opts.device);
    return new Warp(device);
  }

  /** Compile Warp source and bind it to this device. */
  compile(source: string, fileName = "<anonymous>"): WarpProgram {
    const { wgsl, reflection } = compile(source, { fileName });
    return new WarpProgram(this.device, wgsl, reflection);
  }

  /** Load already-compiled WGSL + reflection (e.g. produced by `warp build`). */
  load(wgsl: string, reflection: Reflection): WarpProgram {
    return new WarpProgram(this.device, wgsl, reflection);
  }
}
