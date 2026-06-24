/**
 * Abstract Syntax Tree node definitions for Warp.
 *
 * The AST is intentionally close to the surface syntax. Type resolution and
 * read/write analysis live in the checker, which annotates nodes in place.
 */
import type { Span } from "./token.js";

export interface Node {
  span: Span;
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type ScalarTypeName = "f32" | "i32" | "u32" | "bool";

export interface ScalarType extends Node {
  kind: "ScalarType";
  name: ScalarTypeName;
}

export interface VectorType extends Node {
  kind: "VectorType";
  /** Component scalar, e.g. `f32`. */
  element: ScalarTypeName;
  /** Number of lanes: 2, 3 or 4. */
  size: 2 | 3 | 4;
}

export interface ArrayType extends Node {
  kind: "ArrayType";
  element: ScalarType | VectorType;
}

export type TypeNode = ScalarType | VectorType | ArrayType;

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

export type BinaryOp =
  | "+"
  | "-"
  | "*"
  | "/"
  | "%"
  | "=="
  | "!="
  | "<"
  | ">"
  | "<="
  | ">="
  | "&&"
  | "||";

export interface IntLiteral extends Node {
  kind: "IntLiteral";
  value: string;
}
export interface FloatLiteral extends Node {
  kind: "FloatLiteral";
  value: string;
}
export interface BoolLiteral extends Node {
  kind: "BoolLiteral";
  value: boolean;
}
export interface Identifier extends Node {
  kind: "Identifier";
  name: string;
}
export interface BinaryExpr extends Node {
  kind: "BinaryExpr";
  op: BinaryOp;
  left: Expr;
  right: Expr;
}
export interface UnaryExpr extends Node {
  kind: "UnaryExpr";
  op: "-" | "!";
  operand: Expr;
}
export interface IndexExpr extends Node {
  kind: "IndexExpr";
  target: Expr;
  index: Expr;
}
export interface MemberExpr extends Node {
  kind: "MemberExpr";
  target: Expr;
  /** Swizzle/component, e.g. `x`, `y`, `z`, `w`. */
  property: string;
}
export interface CallExpr extends Node {
  kind: "CallExpr";
  callee: string;
  args: Expr[];
}

export type Expr =
  | IntLiteral
  | FloatLiteral
  | BoolLiteral
  | Identifier
  | BinaryExpr
  | UnaryExpr
  | IndexExpr
  | MemberExpr
  | CallExpr;

// ---------------------------------------------------------------------------
// Statements
// ---------------------------------------------------------------------------

export interface LetStmt extends Node {
  kind: "LetStmt";
  mutable: boolean;
  name: string;
  /** Optional explicit type annotation. */
  declaredType?: TypeNode;
  init: Expr;
}
export interface AssignStmt extends Node {
  kind: "AssignStmt";
  op: "=" | "+=" | "-=" | "*=" | "/=";
  target: Expr; // Identifier | IndexExpr | MemberExpr
  value: Expr;
}
export interface IfStmt extends Node {
  kind: "IfStmt";
  condition: Expr;
  then: Block;
  else?: Block | IfStmt;
}
export interface ForStmt extends Node {
  kind: "ForStmt";
  init: LetStmt;
  condition: Expr;
  update: AssignStmt;
  body: Block;
}
export interface WhileStmt extends Node {
  kind: "WhileStmt";
  condition: Expr;
  body: Block;
}
export interface ReturnStmt extends Node {
  kind: "ReturnStmt";
  value?: Expr;
}
export interface ExprStmt extends Node {
  kind: "ExprStmt";
  expr: Expr;
}

export type Stmt = LetStmt | AssignStmt | IfStmt | ForStmt | WhileStmt | ReturnStmt | ExprStmt;

export interface Block extends Node {
  kind: "Block";
  statements: Stmt[];
}

// ---------------------------------------------------------------------------
// Declarations
// ---------------------------------------------------------------------------

export type Access = "read" | "read_write";

export interface Param extends Node {
  kind: "Param";
  name: string;
  /** Default-resolved type for untyped params is `array<f32>`. */
  type: TypeNode;
  /** Buffer access, filled in by the checker for array params. */
  access?: Access;
}

export interface KernelDecl extends Node {
  kind: "KernelDecl";
  name: string;
  params: Param[];
  body: Block;
  /** Workgroup size from `@workgroup_size(x[, y, z])`; defaults to [64,1,1]. */
  workgroupSize: [number, number, number];
}

/**
 * A user-defined helper function, callable from kernels and other functions.
 *
 * Unlike kernels, function parameters are pass-by-value scalars/vectors (no
 * storage buffers), untyped params default to `f32`, and a function may return
 * a value via `-> Type`.
 */
export interface FnDecl extends Node {
  kind: "FnDecl";
  name: string;
  params: Param[];
  /** Return type, or `undefined` for a `void` function. */
  returnType?: TypeNode;
  body: Block;
}

export interface Module extends Node {
  kind: "Module";
  functions: FnDecl[];
  kernels: KernelDecl[];
}
