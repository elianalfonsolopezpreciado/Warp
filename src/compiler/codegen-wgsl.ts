/**
 * WGSL backend.
 *
 * Lowers a checked Warp {@link Module} to WGSL compute shader source, plus a
 * {@link Reflection} object that records the binding layout. The reflection is
 * the contract the runtime uses to wire up buffers — users never write
 * `@group`/`@binding` themselves.
 *
 * Binding scheme (group 0):
 *  - each `array<...>` parameter gets its own storage buffer, in declaration
 *    order, with `read` or `read_write` access from the checker's analysis;
 *  - all scalar/vector parameters are packed into a single `uniform` struct at
 *    the binding directly after the storage buffers (omitted if none exist).
 */
import type {
  Block,
  Expr,
  FnDecl,
  KernelDecl,
  Module,
  ScalarTypeName,
  Stmt,
  TypeNode,
} from "./ast.js";
import { BUILTIN_FUNCTIONS, BUILTIN_VALUES } from "./checker.js";

export interface StorageBindingReflection {
  kind: "storage";
  name: string;
  binding: number;
  access: "read" | "read_write";
  /** WGSL element type, e.g. `f32`. */
  elementType: string;
}

export interface UniformFieldReflection {
  name: string;
  /** WGSL scalar/vector type, e.g. `u32`, `vec3<f32>`. */
  type: string;
}

export interface UniformBindingReflection {
  kind: "uniform";
  binding: number;
  fields: UniformFieldReflection[];
}

export interface KernelReflection {
  name: string;
  entryPoint: string;
  workgroupSize: [number, number, number];
  storage: StorageBindingReflection[];
  uniform?: UniformBindingReflection;
  /** Ordered parameter roles, for ergonomic dispatch APIs. */
  params: { name: string; role: "buffer" | "scalar"; type: string }[];
}

export interface Reflection {
  kernels: KernelReflection[];
}

export interface WgslOutput {
  wgsl: string;
  reflection: Reflection;
}

const BUILTIN_PARAM_INJECTION: Record<string, { wgslName: string; builtin: string }> = {
  wp_gid: { wgslName: "wp_gid", builtin: "global_invocation_id" },
  wp_lid: { wgslName: "wp_lid", builtin: "local_invocation_id" },
  wp_wid: { wgslName: "wp_wid", builtin: "workgroup_id" },
  wp_nwg: { wgslName: "wp_nwg", builtin: "num_workgroups" },
};

function scalarToWgsl(name: ScalarTypeName): string {
  return name; // f32/i32/u32/bool map 1:1
}

function typeNodeToWgsl(node: TypeNode): string {
  switch (node.kind) {
    case "ScalarType":
      return scalarToWgsl(node.name);
    case "VectorType":
      return `vec${node.size}<${node.element}>`;
    case "ArrayType":
      return typeNodeToWgsl(node.element);
  }
}

class Emitter {
  private out: string[] = [];
  private indent = 0;
  /** scalar param name -> uniform field access path */
  private scalarParams = new Set<string>();
  /** builtin values and uniform packing only apply inside kernel bodies */
  private inKernelBody = false;

  emitModule(module: Module): WgslOutput {
    const reflections: KernelReflection[] = [];
    // User functions are emitted first so kernels (and later functions) can call
    // them — WGSL requires define-before-use.
    for (const fn of module.functions) {
      this.emitFn(fn);
      this.line("");
    }
    for (const kernel of module.kernels) {
      reflections.push(this.emitKernel(kernel));
      this.line("");
    }
    return {
      wgsl: this.out.join("\n").trimEnd() + "\n",
      reflection: { kernels: reflections },
    };
  }

  private emitFn(fn: FnDecl): void {
    const params = fn.params.map((p) => `${p.name}: ${typeNodeToWgsl(p.type)}`).join(", ");
    const ret = fn.returnType ? ` -> ${typeNodeToWgsl(fn.returnType)}` : "";
    this.line(`fn ${fn.name}(${params})${ret} {`);
    this.indent++;
    this.inKernelBody = false; // builtins/uniforms are not in scope here
    this.emitBlockBody(fn.body);
    this.indent--;
    this.line("}");
  }

  private emitKernel(kernel: KernelDecl): KernelReflection {
    this.scalarParams = new Set();
    const arrayParams = kernel.params.filter((p) => p.type.kind === "ArrayType");
    const scalarParamList = kernel.params.filter((p) => p.type.kind !== "ArrayType");

    const storage: StorageBindingReflection[] = [];
    let binding = 0;
    for (const p of arrayParams) {
      const access = p.access ?? "read";
      const elementType = typeNodeToWgsl(
        (p.type as Extract<TypeNode, { kind: "ArrayType" }>).element,
      );
      this.line(
        `@group(0) @binding(${binding}) var<storage, ${access}> ${p.name}: array<${elementType}>;`,
      );
      storage.push({ kind: "storage", name: p.name, binding, access, elementType });
      binding++;
    }

    let uniform: UniformBindingReflection | undefined;
    if (scalarParamList.length > 0) {
      const fields: UniformFieldReflection[] = scalarParamList.map((p) => ({
        name: p.name,
        type: typeNodeToWgsl(p.type),
      }));
      const structName = `${this.capitalize(kernel.name)}Params`;
      this.line("");
      this.line(`struct ${structName} {`);
      for (const f of fields) this.line(`  ${f.name}: ${f.type},`);
      this.line("}");
      this.line(`@group(0) @binding(${binding}) var<uniform> wp_params: ${structName};`);
      for (const p of scalarParamList) this.scalarParams.add(p.name);
      uniform = { kind: "uniform", binding, fields };
    }

    this.line("");
    // determine which @builtin inputs we must inject
    const injected = this.collectBuiltinParams(kernel.body);
    const wg = kernel.workgroupSize;
    this.line(`@compute @workgroup_size(${wg[0]}, ${wg[1]}, ${wg[2]})`);
    if (injected.length === 0) {
      this.line(`fn ${kernel.name}() {`);
    } else {
      this.line(`fn ${kernel.name}(`);
      injected.forEach((b, i) => {
        const comma = i < injected.length - 1 ? "," : "";
        this.line(`  @builtin(${b.builtin}) ${b.wgslName}: vec3<u32>${comma}`);
      });
      this.line(`) {`);
    }
    this.indent++;
    this.inKernelBody = true;
    this.emitBlockBody(kernel.body);
    this.inKernelBody = false;
    this.indent--;
    this.line("}");

    return {
      name: kernel.name,
      entryPoint: kernel.name,
      workgroupSize: wg,
      storage,
      ...(uniform ? { uniform } : {}),
      params: kernel.params.map((p) => ({
        name: p.name,
        role: p.type.kind === "ArrayType" ? ("buffer" as const) : ("scalar" as const),
        type: typeNodeToWgsl(p.type),
      })),
    };
  }

  private collectBuiltinParams(block: Block): { wgslName: string; builtin: string }[] {
    const used = new Set<string>();
    const visitExpr = (e: Expr): void => {
      switch (e.kind) {
        case "Identifier": {
          const b = BUILTIN_VALUES[e.name];
          if (b) {
            const match = b.wgsl.match(/^(wp_\w+)/);
            if (match) used.add(match[1]!);
          }
          break;
        }
        case "BinaryExpr":
          visitExpr(e.left);
          visitExpr(e.right);
          break;
        case "UnaryExpr":
          visitExpr(e.operand);
          break;
        case "IndexExpr":
          visitExpr(e.target);
          visitExpr(e.index);
          break;
        case "MemberExpr":
          visitExpr(e.target);
          break;
        case "CallExpr":
          e.args.forEach(visitExpr);
          break;
        default:
          break;
      }
    };
    const visitStmt = (s: Stmt): void => {
      switch (s.kind) {
        case "LetStmt":
          visitExpr(s.init);
          break;
        case "AssignStmt":
          visitExpr(s.target);
          visitExpr(s.value);
          break;
        case "IfStmt":
          visitExpr(s.condition);
          s.then.statements.forEach(visitStmt);
          if (s.else) {
            if (s.else.kind === "Block") s.else.statements.forEach(visitStmt);
            else visitStmt(s.else);
          }
          break;
        case "ForStmt":
          visitStmt(s.init);
          visitExpr(s.condition);
          visitStmt(s.update);
          s.body.statements.forEach(visitStmt);
          break;
        case "WhileStmt":
          visitExpr(s.condition);
          s.body.statements.forEach(visitStmt);
          break;
        case "ReturnStmt":
          if (s.value) visitExpr(s.value);
          break;
        case "ExprStmt":
          visitExpr(s.expr);
          break;
      }
    };
    block.statements.forEach(visitStmt);

    // Always inject in canonical order so output is deterministic.
    const order = ["wp_gid", "wp_lid", "wp_wid", "wp_nwg"];
    return order.filter((n) => used.has(n)).map((n) => BUILTIN_PARAM_INJECTION[n]!);
  }

  private emitBlockBody(block: Block): void {
    for (const stmt of block.statements) this.emitStmt(stmt);
  }

  private emitStmt(stmt: Stmt): void {
    switch (stmt.kind) {
      case "LetStmt": {
        const keyword = stmt.mutable ? "var" : "let";
        const typeAnn = stmt.declaredType ? `: ${typeNodeToWgsl(stmt.declaredType)}` : "";
        this.line(`${keyword} ${stmt.name}${typeAnn} = ${this.emitExpr(stmt.init)};`);
        break;
      }
      case "AssignStmt": {
        this.line(`${this.emitExpr(stmt.target)} ${stmt.op} ${this.emitExpr(stmt.value)};`);
        break;
      }
      case "IfStmt": {
        this.line(`if (${this.emitExpr(stmt.condition)}) {`);
        this.indent++;
        this.emitBlockBody(stmt.then);
        this.indent--;
        if (stmt.else) {
          if (stmt.else.kind === "Block") {
            this.line(`} else {`);
            this.indent++;
            this.emitBlockBody(stmt.else);
            this.indent--;
            this.line(`}`);
          } else {
            // else-if
            this.line(`} else {`);
            this.indent++;
            this.emitStmt(stmt.else);
            this.indent--;
            this.line(`}`);
          }
        } else {
          this.line(`}`);
        }
        break;
      }
      case "ForStmt": {
        const init = `${stmt.init.mutable ? "var" : "var"} ${stmt.init.name} = ${this.emitExpr(stmt.init.init)}`;
        const cond = this.emitExpr(stmt.condition);
        const upd = `${this.emitExpr(stmt.update.target)} ${stmt.update.op} ${this.emitExpr(stmt.update.value)}`;
        this.line(`for (${init}; ${cond}; ${upd}) {`);
        this.indent++;
        this.emitBlockBody(stmt.body);
        this.indent--;
        this.line(`}`);
        break;
      }
      case "WhileStmt": {
        this.line(`while (${this.emitExpr(stmt.condition)}) {`);
        this.indent++;
        this.emitBlockBody(stmt.body);
        this.indent--;
        this.line(`}`);
        break;
      }
      case "ReturnStmt": {
        this.line(stmt.value ? `return ${this.emitExpr(stmt.value)};` : `return;`);
        break;
      }
      case "ExprStmt": {
        this.line(`${this.emitExpr(stmt.expr)};`);
        break;
      }
    }
  }

  private emitExpr(expr: Expr): string {
    switch (expr.kind) {
      case "IntLiteral":
        return expr.value;
      case "FloatLiteral": {
        // Already a valid WGSL float if it has a '.', exponent, or 'f' suffix.
        const v = expr.value;
        if (v.includes(".") || v.includes("e") || v.includes("E") || v.endsWith("f")) return v;
        return `${v}.0`;
      }
      case "BoolLiteral":
        return expr.value ? "true" : "false";
      case "Identifier": {
        if (this.inKernelBody) {
          if (this.scalarParams.has(expr.name)) return `wp_params.${expr.name}`;
          const b = BUILTIN_VALUES[expr.name];
          if (b) return b.wgsl;
        }
        return expr.name;
      }
      case "UnaryExpr":
        return `${expr.op}${this.parenthesize(expr.operand)}`;
      case "BinaryExpr":
        return `${this.parenthesize(expr.left)} ${expr.op} ${this.parenthesize(expr.right)}`;
      case "IndexExpr":
        return `${this.emitExpr(expr.target)}[${this.emitExpr(expr.index)}]`;
      case "MemberExpr":
        return `${this.emitExpr(expr.target)}.${expr.property}`;
      case "CallExpr": {
        const fn = BUILTIN_FUNCTIONS[expr.callee];
        const name = fn?.wgsl ?? expr.callee;
        return `${name}(${expr.args.map((a) => this.emitExpr(a)).join(", ")})`;
      }
    }
  }

  /** Wrap binary/unary subexpressions in parens to preserve precedence safely. */
  private parenthesize(expr: Expr): string {
    if (expr.kind === "BinaryExpr" || expr.kind === "UnaryExpr") {
      return `(${this.emitExpr(expr)})`;
    }
    return this.emitExpr(expr);
  }

  private capitalize(s: string): string {
    return s.charAt(0).toUpperCase() + s.slice(1);
  }

  private line(text: string): void {
    if (text === "") {
      this.out.push("");
    } else {
      this.out.push("  ".repeat(this.indent) + text);
    }
  }
}

export function generateWgsl(module: Module): WgslOutput {
  return new Emitter().emitModule(module);
}
