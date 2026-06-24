#!/usr/bin/env node
/**
 * `warp` command-line interface.
 *
 * Commands:
 *   warp build <file>     Compile a .warp file to WGSL (+ reflection JSON).
 *   warp run <file>       Compile and execute on WebGPU (needs a GPU device).
 *   warp test [dir]       Run `*.warp` files annotated with `// expect:` checks.
 *   warp doctor           Report environment / WebGPU availability.
 *   warp version          Print version.
 */
import { readFileSync, writeFileSync, existsSync, readdirSync, statSync } from "node:fs";
import { resolve, join, basename, extname } from "node:path";
import { compile } from "../compiler/compile.js";
import { WarpError, formatAll } from "../compiler/diagnostics.js";
import { VERSION } from "../index.js";

const BOLD = "\x1b[1m";
const GREEN = "\x1b[32m";
const RED = "\x1b[31m";
const CYAN = "\x1b[36m";
const DIM = "\x1b[2m";
const RESET = "\x1b[0m";

function print(s = ""): void {
  process.stdout.write(s + "\n");
}
function printErr(s = ""): void {
  process.stderr.write(s + "\n");
}

function readSource(file: string): { source: string; path: string } {
  const path = resolve(file);
  if (!existsSync(path)) {
    printErr(`${RED}error${RESET}: file not found: ${file}`);
    process.exit(1);
  }
  return { source: readFileSync(path, "utf8"), path };
}

function handleCompileError(e: unknown): never {
  if (e instanceof WarpError) {
    printErr(formatAll(e.diagnostics, e.source, e.fileName));
    printErr("");
    const n = e.diagnostics.filter((d) => d.severity === "error").length;
    printErr(`${RED}${BOLD}error${RESET}: could not compile due to ${n} error(s)`);
    process.exit(1);
  }
  throw e;
}

function cmdBuild(args: string[]): void {
  const file = args[0];
  if (!file) {
    printErr("usage: warp build <file.warp> [-o out.wgsl] [--emit-reflection]");
    process.exit(1);
  }
  const outFlag = args.indexOf("-o");
  const emitReflection = args.includes("--emit-reflection");
  const { source, path } = readSource(file);
  try {
    const start = performance.now();
    const result = compile(source, { fileName: basename(path) });
    const elapsed = (performance.now() - start).toFixed(2);

    const outPath =
      outFlag >= 0 ? resolve(args[outFlag + 1]!) : path.replace(/\.warp$/, "") + ".wgsl";
    writeFileSync(outPath, result.wgsl, "utf8");

    if (emitReflection) {
      const reflPath = outPath.replace(/\.wgsl$/, "") + ".reflection.json";
      writeFileSync(reflPath, JSON.stringify(result.reflection, null, 2), "utf8");
      print(`${DIM}reflection ->${RESET} ${reflPath}`);
    }

    for (const w of result.warnings) {
      printErr(formatAll([w], source, basename(path)));
    }

    const kernels = result.reflection.kernels.map((k) => k.name).join(", ");
    print(
      `${GREEN}${BOLD}✓${RESET} compiled ${BOLD}${basename(path)}${RESET} ${DIM}(${elapsed}ms)${RESET}`,
    );
    print(`  ${DIM}kernels:${RESET} ${kernels}`);
    print(`  ${DIM}output: ${RESET} ${outPath}`);
  } catch (e) {
    handleCompileError(e);
  }
}

async function cmdRun(args: string[]): Promise<void> {
  const file = args[0];
  if (!file) {
    printErr("usage: warp run <file.warp> [--kernel name] [--count N]");
    process.exit(1);
  }
  const { source, path } = readSource(file);
  let result;
  try {
    result = compile(source, { fileName: basename(path) });
  } catch (e) {
    handleCompileError(e);
  }

  let Warp;
  try {
    ({ Warp } = await import("../runtime/index.js"));
    const warp = await Warp.create();
    print(`${GREEN}${BOLD}✓${RESET} WebGPU device acquired`);
    const prog = warp.load(result.wgsl, result.reflection);
    const kernelName = flagValue(args, "--kernel") ?? result.reflection.kernels[0]?.name;
    if (!kernelName) {
      printErr("no kernels found in file");
      process.exit(1);
    }
    const kr = prog.reflection.kernels.find((k) => k.name === kernelName);
    print(
      `  ${DIM}storage buffers:${RESET} ${kr?.storage.map((s) => `${s.name}(${s.access})`).join(", ")}`,
    );
    print(`${DIM}note:${RESET} 'warp run' compiled and loaded kernel '${kernelName}'.`);
    print(
      `${DIM}Provide buffer data programmatically via the runtime API for real dispatch.${RESET}`,
    );
    print(`${DIM}See examples/ for end-to-end JS that calls program.run().${RESET}`);
  } catch (e) {
    printErr(`${RED}error${RESET}: ${(e as Error).message}`);
    printErr(`${DIM}Run 'warp doctor' to diagnose WebGPU availability.${RESET}`);
    process.exit(1);
  }
}

function cmdTest(args: string[]): void {
  const dir = resolve(args[0] ?? ".");
  const files = collectWarpFiles(dir);
  if (files.length === 0) {
    print(`${DIM}no .warp files found under ${dir}${RESET}`);
    return;
  }
  let passed = 0;
  let failed = 0;
  for (const file of files) {
    const source = readFileSync(file, "utf8");
    const directives = parseExpectDirectives(source);
    try {
      const result = compile(source, { fileName: basename(file) });
      if (directives.expectError) {
        print(`${RED}✗${RESET} ${basename(file)} ${DIM}(expected an error, but compiled)${RESET}`);
        failed++;
        continue;
      }
      let ok = true;
      for (const needle of directives.expectWgsl) {
        if (!result.wgsl.includes(needle)) {
          print(`${RED}✗${RESET} ${basename(file)} ${DIM}(missing in WGSL: ${needle})${RESET}`);
          ok = false;
          break;
        }
      }
      if (ok) {
        print(`${GREEN}✓${RESET} ${basename(file)}`);
        passed++;
      } else {
        failed++;
      }
    } catch (e) {
      if (e instanceof WarpError && directives.expectError) {
        print(`${GREEN}✓${RESET} ${basename(file)} ${DIM}(errored as expected)${RESET}`);
        passed++;
      } else if (e instanceof WarpError) {
        print(`${RED}✗${RESET} ${basename(file)} ${DIM}(${e.diagnostics[0]?.message})${RESET}`);
        failed++;
      } else {
        throw e;
      }
    }
  }
  print("");
  print(`${BOLD}${passed} passed${RESET}, ${failed > 0 ? RED : DIM}${failed} failed${RESET}`);
  if (failed > 0) process.exit(1);
}

async function cmdDoctor(): Promise<void> {
  print(`${BOLD}Warp doctor${RESET} ${DIM}v${VERSION}${RESET}`);
  print("");
  print(`${CYAN}Node${RESET}        ${process.version}`);
  print(`${CYAN}Platform${RESET}    ${process.platform} ${process.arch}`);

  // compiler self-test
  try {
    const r = compile("kernel _t(a, b, out) { out[id] = a[id] + b[id]; }");
    const ok = r.wgsl.includes("@compute");
    print(
      `${CYAN}Compiler${RESET}    ${ok ? GREEN + "ok" : RED + "broken"}${RESET} ${DIM}(self-test)${RESET}`,
    );
  } catch {
    print(`${CYAN}Compiler${RESET}    ${RED}broken${RESET}`);
  }

  // WebGPU
  const gpu = (globalThis as { navigator?: { gpu?: unknown } }).navigator?.gpu;
  if (gpu) {
    try {
      const { Warp } = await import("../runtime/index.js");
      await Warp.create();
      print(`${CYAN}WebGPU${RESET}      ${GREEN}available${RESET}`);
    } catch (e) {
      print(
        `${CYAN}WebGPU${RESET}      ${RED}device error${RESET} ${DIM}(${(e as Error).message})${RESET}`,
      );
    }
  } else {
    print(`${CYAN}WebGPU${RESET}      ${DIM}not available in this Node runtime${RESET}`);
    print(
      `${DIM}            → run kernels in a WebGPU browser, or inject a device via Warp.create({ device }).${RESET}`,
    );
  }
  print("");
  print(`${GREEN}Doctor finished.${RESET}`);
}

// --- helpers ----------------------------------------------------------------

function flagValue(args: string[], flag: string): string | undefined {
  const i = args.indexOf(flag);
  return i >= 0 ? args[i + 1] : undefined;
}

function collectWarpFiles(dir: string): string[] {
  const out: string[] = [];
  if (!existsSync(dir)) return out;
  if (statSync(dir).isFile()) return extname(dir) === ".warp" ? [dir] : [];
  for (const entry of readdirSync(dir)) {
    if (entry === "node_modules" || entry.startsWith(".")) continue;
    const full = join(dir, entry);
    const st = statSync(full);
    if (st.isDirectory()) out.push(...collectWarpFiles(full));
    else if (extname(full) === ".warp") out.push(full);
  }
  return out;
}

interface ExpectDirectives {
  expectError: boolean;
  expectWgsl: string[];
}

/** Parse `// expect-error` and `// expect-wgsl: <substring>` directives. */
function parseExpectDirectives(source: string): ExpectDirectives {
  const expectWgsl: string[] = [];
  let expectError = false;
  for (const line of source.split(/\r?\n/)) {
    const m = line.match(/\/\/\s*expect-error/);
    if (m) expectError = true;
    const w = line.match(/\/\/\s*expect-wgsl:\s*(.+)$/);
    if (w) expectWgsl.push(w[1]!.trim());
  }
  return { expectError, expectWgsl };
}

function usage(): void {
  print(`${BOLD}warp${RESET} ${DIM}v${VERSION}${RESET} — GPU-first language compiler

${BOLD}USAGE${RESET}
  warp <command> [options]

${BOLD}COMMANDS${RESET}
  ${CYAN}build${RESET} <file.warp>   Compile to WGSL  (-o out.wgsl, --emit-reflection)
  ${CYAN}run${RESET}   <file.warp>   Compile and load on WebGPU (--kernel, --count)
  ${CYAN}test${RESET}  [dir]         Run .warp files with // expect- directives
  ${CYAN}doctor${RESET}              Diagnose environment and WebGPU availability
  ${CYAN}version${RESET}             Print version

${BOLD}EXAMPLES${RESET}
  warp build examples/vector-add/add.warp --emit-reflection
  warp test examples
  warp doctor`);
}

async function main(): Promise<void> {
  const [, , cmd, ...rest] = process.argv;
  switch (cmd) {
    case "build":
      cmdBuild(rest);
      break;
    case "run":
      await cmdRun(rest);
      break;
    case "test":
      cmdTest(rest);
      break;
    case "doctor":
      await cmdDoctor();
      break;
    case "version":
    case "--version":
    case "-v":
      print(`warp ${VERSION}`);
      break;
    case undefined:
    case "help":
    case "--help":
    case "-h":
      usage();
      break;
    default:
      printErr(`${RED}error${RESET}: unknown command '${cmd}'`);
      usage();
      process.exit(1);
  }
}

main().catch((e) => {
  printErr(`${RED}fatal${RESET}: ${(e as Error).stack ?? e}`);
  process.exit(1);
});
