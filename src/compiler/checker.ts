/**
 * Semantic analysis for Warp.
 *
 * The checker walks each kernel and:
 *  - builds lexical scopes and reports undefined identifiers,
 *  - rejects assignment to immutable (`let`) bindings,
 *  - infers a {@link Type} for every expression (used by codegen),
 *  - performs *buffer access analysis*: an `array<...>` parameter that is ever
 *    written through becomes `read_write` storage, otherwise `read`. This is the
 *    analysis that lets users ignore WGSL storage qualifiers entirely.
 *  - validates builtin function calls and argument counts.
 *
 * Results are returned as a {@link CheckResult}; the AST is annotated in place
 * (`Param.access`).
 */
import type {
  Block,
  Expr,
  FnDecl,
  KernelDecl,
  Module,
  Param,
  ScalarTypeName,
  Stmt,
  TypeNode,
} from "./ast.js";
import { DiagnosticBag, WarpError } from "./diagnostics.js";
import type { Span } from "./token.js";

export type Type =
  | { kind: "scalar"; name: ScalarTypeName }
  | { kind: "vector"; element: ScalarTypeName; size: 2 | 3 | 4 }
  | { kind: "array"; element: Type }
  | { kind: "void" }
  | { kind: "error" };

export interface BuiltinFn {
  /** Number of arguments accepted (fixed arity). */
  arity: number;
  /** WGSL name to emit (defaults to the same name). */
  wgsl?: string;
}

/** Builtin functions available inside a kernel, mapped to their WGSL form. */
export const BUILTIN_FUNCTIONS: Record<string, BuiltinFn> = {
  sqrt: { arity: 1 },
  sin: { arity: 1 },
  cos: { arity: 1 },
  tan: { arity: 1 },
  exp: { arity: 1 },
  log: { arity: 1 },
  abs: { arity: 1 },
  floor: { arity: 1 },
  ceil: { arity: 1 },
  round: { arity: 1 },
  sign: { arity: 1 },
  fract: { arity: 1 },
  min: { arity: 2 },
  max: { arity: 2 },
  pow: { arity: 2 },
  mod: { arity: 2 },
  step: { arity: 2 },
  dot: { arity: 2 },
  distance: { arity: 2 },
  clamp: { arity: 3 },
  mix: { arity: 3 },
  smoothstep: { arity: 3 },
  length: { arity: 1 },
  normalize: { arity: 1 },
  // explicit casts
  float: { arity: 1, wgsl: "f32" },
  int: { arity: 1, wgsl: "i32" },
  uint: { arity: 1, wgsl: "u32" },
};

/** Builtin read-only values, all `u32`/`vec3u`, mapped to WGSL expressions. */
export const BUILTIN_VALUES: Record<string, { type: Type; wgsl: string }> = {
  // flattened global index — the common 1-D dispatch convenience.
  // NOTE: WGSL reserves identifiers starting with `__`, so internal names use `wp_`.
  id: { type: { kind: "scalar", name: "u32" }, wgsl: "wp_gid.x" },
  global_id: { type: { kind: "vector", element: "u32", size: 3 }, wgsl: "wp_gid" },
  local_id: { type: { kind: "vector", element: "u32", size: 3 }, wgsl: "wp_lid" },
  workgroup_id: { type: { kind: "vector", element: "u32", size: 3 }, wgsl: "wp_wid" },
  num_workgroups: { type: { kind: "vector", element: "u32", size: 3 }, wgsl: "wp_nwg" },
};

export interface CheckResult {
  module: Module;
  /** Inferred type per expression node, for codegen. */
  types: Map<Expr, Type>;
  /** Builtin value names referenced anywhere (drives parameter injection). */
  usedBuiltins: Set<string>;
  diagnostics: DiagnosticBag;
}

interface VarInfo {
  type: Type;
  mutable: boolean;
  isParamArray: boolean;
  baseParam?: string;
}

interface Scope {
  vars: Map<string, VarInfo>;
  parent?: Scope;
}

function typeNodeToType(node: TypeNode): Type {
  switch (node.kind) {
    case "ScalarType":
      return { kind: "scalar", name: node.name };
    case "VectorType":
      return { kind: "vector", element: node.element, size: node.size };
    case "ArrayType":
      return { kind: "array", element: typeNodeToType(node.element) };
  }
}

function typeEquals(a: Type, b: Type): boolean {
  if (a.kind !== b.kind) return false;
  if (a.kind === "scalar" && b.kind === "scalar") return a.name === b.name;
  if (a.kind === "vector" && b.kind === "vector")
    return a.element === b.element && a.size === b.size;
  if (a.kind === "array" && b.kind === "array") return typeEquals(a.element, b.element);
  return a.kind === b.kind;
}

export function typeToString(t: Type): string {
  switch (t.kind) {
    case "scalar":
      return t.name;
    case "vector":
      return `vec${t.size}<${t.element}>`;
    case "array":
      return `array<${typeToString(t.element)}>`;
    case "void":
      return "void";
    case "error":
      return "<error>";
  }
}

interface FnSignature {
  params: Type[];
  returnType: Type;
}

class Checker {
  private diags = new DiagnosticBag();
  private types = new Map<Expr, Type>();
  private usedBuiltins = new Set<string>();
  /** param name -> access, mutated during analysis */
  private paramAccess = new Map<string, "read" | "read_write">();
  /** user-defined function signatures, registered before bodies are checked */
  private functions = new Map<string, FnSignature>();
  /** builtin values (`id`, ...) are only available inside kernel bodies */
  private builtinsAllowed = true;

  check(module: Module): CheckResult {
    // Pass 1: register all function signatures so calls can be forward/mutually
    // referenced during checking.
    const seenFns = new Set<string>();
    for (const fn of module.functions) {
      if (seenFns.has(fn.name) || BUILTIN_FUNCTIONS[fn.name]) {
        this.diags.error("W0212", `duplicate or reserved function name '${fn.name}'`, fn.span);
      }
      seenFns.add(fn.name);
      this.functions.set(fn.name, {
        params: fn.params.map((p) => typeNodeToType(p.type)),
        returnType: fn.returnType ? typeNodeToType(fn.returnType) : { kind: "void" },
      });
    }

    // Pass 2: check function bodies (builtins not available here).
    for (const fn of module.functions) this.checkFunction(fn);

    const seen = new Set<string>();
    for (const kernel of module.kernels) {
      if (seen.has(kernel.name)) {
        this.diags.error("W0210", `duplicate kernel '${kernel.name}'`, kernel.span);
      }
      seen.add(kernel.name);
      this.checkKernel(kernel);
    }
    return {
      module,
      types: this.types,
      usedBuiltins: this.usedBuiltins,
      diagnostics: this.diags,
    };
  }

  private checkFunction(fn: FnDecl): void {
    this.builtinsAllowed = false;
    const scope: Scope = { vars: new Map() };
    const seenParams = new Set<string>();
    for (const p of fn.params) {
      if (seenParams.has(p.name)) {
        this.diags.error("W0211", `duplicate parameter '${p.name}'`, p.span);
      }
      seenParams.add(p.name);
      const type = typeNodeToType(p.type);
      // function params are immutable bindings (pass-by-value)
      scope.vars.set(p.name, { type, mutable: false, isParamArray: type.kind === "array" });
    }
    this.checkBlock(fn.body, scope);
    this.builtinsAllowed = true;
  }

  private checkKernel(kernel: KernelDecl): void {
    this.paramAccess = new Map();
    const scope: Scope = { vars: new Map() };
    const seenParams = new Set<string>();
    for (const p of kernel.params) {
      if (seenParams.has(p.name)) {
        this.diags.error("W0211", `duplicate parameter '${p.name}'`, p.span);
      }
      seenParams.add(p.name);
      const type = typeNodeToType(p.type);
      const isArray = type.kind === "array";
      if (isArray) this.paramAccess.set(p.name, "read");
      scope.vars.set(p.name, { type, mutable: isArray, isParamArray: isArray, baseParam: p.name });
    }

    this.checkBlock(kernel.body, scope);

    // write the discovered access back onto the params
    for (const p of kernel.params) {
      const access = this.paramAccess.get(p.name);
      if (access) (p as Param).access = access;
    }
  }

  private checkBlock(block: Block, parent: Scope): void {
    const scope: Scope = { vars: new Map(), parent };
    for (const stmt of block.statements) this.checkStmt(stmt, scope);
  }

  private checkStmt(stmt: Stmt, scope: Scope): void {
    switch (stmt.kind) {
      case "LetStmt": {
        const initType = this.inferExpr(stmt.init, scope);
        let type = initType;
        if (stmt.declaredType) {
          const declared = typeNodeToType(stmt.declaredType);
          if (initType.kind !== "error" && !typeEquals(declared, initType)) {
            this.diags.error(
              "W0220",
              `type mismatch: '${stmt.name}' is declared ${typeToString(declared)} but initialized with ${typeToString(initType)}`,
              stmt.span,
            );
          }
          type = declared;
        }
        scope.vars.set(stmt.name, { type, mutable: stmt.mutable, isParamArray: false });
        break;
      }
      case "AssignStmt": {
        const targetType = this.inferExpr(stmt.target, scope);
        const valueType = this.inferExpr(stmt.value, scope);
        this.checkAssignable(stmt.target, scope);
        if (
          targetType.kind !== "error" &&
          valueType.kind !== "error" &&
          !typeEquals(targetType, valueType)
        ) {
          this.diags.error(
            "W0221",
            `cannot assign ${typeToString(valueType)} to ${typeToString(targetType)}`,
            stmt.span,
          );
        }
        break;
      }
      case "IfStmt": {
        this.expectBool(stmt.condition, scope);
        this.checkBlock(stmt.then, scope);
        if (stmt.else) {
          if (stmt.else.kind === "Block") this.checkBlock(stmt.else, scope);
          else this.checkStmt(stmt.else, scope);
        }
        break;
      }
      case "ForStmt": {
        const forScope: Scope = { vars: new Map(), parent: scope };
        this.checkStmt(stmt.init, forScope);
        this.expectBool(stmt.condition, forScope);
        this.checkStmt(stmt.update, forScope);
        this.checkBlock(stmt.body, forScope);
        break;
      }
      case "WhileStmt": {
        this.expectBool(stmt.condition, scope);
        this.checkBlock(stmt.body, scope);
        break;
      }
      case "ReturnStmt": {
        if (stmt.value) this.inferExpr(stmt.value, scope);
        break;
      }
      case "ExprStmt": {
        this.inferExpr(stmt.expr, scope);
        break;
      }
    }
  }

  private expectBool(expr: Expr, scope: Scope): void {
    const t = this.inferExpr(expr, scope);
    if (t.kind !== "error" && !(t.kind === "scalar" && t.name === "bool")) {
      this.diags.error("W0222", `condition must be bool, found ${typeToString(t)}`, expr.span);
    }
  }

  /** Mark the base buffer of an assignment target as written. */
  private checkAssignable(target: Expr, scope: Scope): void {
    if (target.kind === "Identifier") {
      const v = this.lookup(scope, target.name);
      if (v && !v.mutable) {
        this.diags.error(
          "W0223",
          `cannot assign to immutable binding '${target.name}'`,
          target.span,
          "declare it with 'var' instead of 'let'",
        );
      }
    } else if (target.kind === "IndexExpr") {
      const base = this.baseIdentifier(target.target);
      if (base) {
        const v = this.lookup(scope, base);
        if (v?.isParamArray && v.baseParam) {
          this.paramAccess.set(v.baseParam, "read_write");
        }
      }
      this.checkAssignable(target.target, scope);
    } else if (target.kind === "MemberExpr") {
      this.checkAssignable(target.target, scope);
    }
  }

  private baseIdentifier(expr: Expr): string | undefined {
    let cur: Expr = expr;
    while (cur.kind === "IndexExpr" || cur.kind === "MemberExpr") {
      cur = cur.target;
    }
    return cur.kind === "Identifier" ? cur.name : undefined;
  }

  // --- type inference -----------------------------------------------------

  private inferExpr(expr: Expr, scope: Scope): Type {
    const t = this.inferExprInner(expr, scope);
    this.types.set(expr, t);
    return t;
  }

  private inferExprInner(expr: Expr, scope: Scope): Type {
    switch (expr.kind) {
      case "IntLiteral":
        return { kind: "scalar", name: expr.value.endsWith("u") ? "u32" : "i32" };
      case "FloatLiteral":
        return { kind: "scalar", name: "f32" };
      case "BoolLiteral":
        return { kind: "scalar", name: "bool" };
      case "Identifier": {
        const v = this.lookup(scope, expr.name);
        if (v) return v.type;
        const builtin = BUILTIN_VALUES[expr.name];
        if (builtin) {
          if (!this.builtinsAllowed) {
            this.diags.error(
              "W0236",
              `builtin value '${expr.name}' is only available inside a kernel, not a function`,
              expr.span,
              "pass it in as a function parameter instead",
            );
            return { kind: "error" };
          }
          this.usedBuiltins.add(expr.name);
          return builtin.type;
        }
        this.diags.error("W0230", `cannot find '${expr.name}' in this scope`, expr.span);
        return { kind: "error" };
      }
      case "UnaryExpr": {
        const t = this.inferExpr(expr.operand, scope);
        if (expr.op === "!" && !(t.kind === "scalar" && t.name === "bool") && t.kind !== "error") {
          this.diags.error("W0231", `'!' expects bool, found ${typeToString(t)}`, expr.span);
        }
        return t;
      }
      case "BinaryExpr": {
        const l = this.inferExpr(expr.left, scope);
        const r = this.inferExpr(expr.right, scope);
        const isCmp = ["==", "!=", "<", ">", "<=", ">="].includes(expr.op);
        const isLogic = expr.op === "&&" || expr.op === "||";
        if (isLogic) return { kind: "scalar", name: "bool" };
        if (isCmp) return { kind: "scalar", name: "bool" };
        if (l.kind === "error" || r.kind === "error") return { kind: "error" };
        // arithmetic: vector op scalar broadcasts to vector
        if (l.kind === "vector") return l;
        if (r.kind === "vector") return r;
        return l;
      }
      case "IndexExpr": {
        const target = this.inferExpr(expr.target, scope);
        this.inferExpr(expr.index, scope);
        if (target.kind === "array") return target.element;
        if (target.kind !== "error") {
          this.diags.error("W0232", `cannot index into ${typeToString(target)}`, expr.span);
        }
        return { kind: "error" };
      }
      case "MemberExpr": {
        const target = this.inferExpr(expr.target, scope);
        if (target.kind === "vector") {
          const len = expr.property.length;
          if (len === 1) return { kind: "scalar", name: target.element };
          if (len >= 2 && len <= 4)
            return { kind: "vector", element: target.element, size: len as 2 | 3 | 4 };
        }
        if (target.kind !== "error") {
          this.diags.error(
            "W0233",
            `type ${typeToString(target)} has no member '${expr.property}'`,
            expr.span,
          );
        }
        return { kind: "error" };
      }
      case "CallExpr": {
        const fn = BUILTIN_FUNCTIONS[expr.callee];
        const argTypes = expr.args.map((a) => this.inferExpr(a, scope));
        if (!fn) {
          // user-defined function?
          const userFn = this.functions.get(expr.callee);
          if (userFn) {
            if (expr.args.length !== userFn.params.length) {
              this.diags.error(
                "W0235",
                `'${expr.callee}' expects ${userFn.params.length} argument(s), got ${expr.args.length}`,
                expr.span,
              );
            } else {
              userFn.params.forEach((pType, i) => {
                const aType = argTypes[i]!;
                if (aType.kind !== "error" && pType.kind !== "error" && !typeEquals(pType, aType)) {
                  this.diags.error(
                    "W0237",
                    `argument ${i + 1} of '${expr.callee}' expects ${typeToString(pType)}, got ${typeToString(aType)}`,
                    expr.args[i]!.span,
                  );
                }
              });
            }
            return userFn.returnType;
          }
          this.diags.error(
            "W0234",
            `unknown function '${expr.callee}'`,
            expr.span,
            "see the language reference for the list of builtin functions",
          );
          return { kind: "error" };
        }
        if (expr.args.length !== fn.arity) {
          this.diags.error(
            "W0235",
            `'${expr.callee}' expects ${fn.arity} argument(s), got ${expr.args.length}`,
            expr.span,
          );
        }
        // casts produce their target scalar; reductions collapse vectors
        if (expr.callee === "float") return { kind: "scalar", name: "f32" };
        if (expr.callee === "int") return { kind: "scalar", name: "i32" };
        if (expr.callee === "uint") return { kind: "scalar", name: "u32" };
        if (expr.callee === "length" || expr.callee === "distance" || expr.callee === "dot") {
          return { kind: "scalar", name: "f32" };
        }
        return argTypes[0] ?? { kind: "scalar", name: "f32" };
      }
    }
  }

  private lookup(scope: Scope, name: string): VarInfo | undefined {
    let cur: Scope | undefined = scope;
    while (cur) {
      const v = cur.vars.get(name);
      if (v) return v;
      cur = cur.parent;
    }
    return undefined;
  }
}

export function check(module: Module, source: string, fileName = "<anonymous>"): CheckResult {
  const checker = new Checker();
  const result = checker.check(module);
  if (result.diagnostics.hasErrors) {
    throw new WarpError(result.diagnostics.items, source, fileName);
  }
  return result;
}

export { type Span };
