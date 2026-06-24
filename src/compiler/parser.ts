/**
 * The Warp parser: a hand-written recursive-descent parser with precedence
 * climbing for binary expressions. Consumes the token stream from the lexer
 * and produces a {@link Module} AST. Syntax errors are collected as
 * {@link Diagnostic}s and thrown as a {@link WarpError}.
 */
import type {
  Access,
  ArrayType,
  AssignStmt,
  BinaryOp,
  Block,
  Expr,
  FnDecl,
  KernelDecl,
  LetStmt,
  Module,
  Param,
  ScalarTypeName,
  Stmt,
  TypeNode,
} from "./ast.js";
import { DiagnosticBag, WarpError } from "./diagnostics.js";
import type { Span, Token, TokenKind } from "./token.js";

const SCALAR_NAMES = new Set(["f32", "i32", "u32", "bool"]);
const VECTOR_NAMES: Record<string, { element: ScalarTypeName; size: 2 | 3 | 4 }> = {
  vec2f: { element: "f32", size: 2 },
  vec3f: { element: "f32", size: 3 },
  vec4f: { element: "f32", size: 4 },
  vec2i: { element: "i32", size: 2 },
  vec3i: { element: "i32", size: 3 },
  vec4i: { element: "i32", size: 4 },
  vec2u: { element: "u32", size: 2 },
  vec3u: { element: "u32", size: 3 },
  vec4u: { element: "u32", size: 4 },
};

/** Binary operator precedence (higher binds tighter). */
const PRECEDENCE: Partial<Record<TokenKind, number>> = {
  oror: 1,
  andand: 2,
  eqeq: 3,
  neq: 3,
  lt: 4,
  gt: 4,
  le: 4,
  ge: 4,
  plus: 5,
  minus: 5,
  star: 6,
  slash: 6,
  percent: 6,
};

const BINOP_TEXT: Partial<Record<TokenKind, BinaryOp>> = {
  oror: "||",
  andand: "&&",
  eqeq: "==",
  neq: "!=",
  lt: "<",
  gt: ">",
  le: "<=",
  ge: ">=",
  plus: "+",
  minus: "-",
  star: "*",
  slash: "/",
  percent: "%",
};

class ParseError extends Error {}

class Parser {
  private pos = 0;
  private diags = new DiagnosticBag();

  constructor(
    private readonly tokens: Token[],
    private readonly source: string,
    private readonly fileName: string,
  ) {}

  parse(): Module {
    const kernels: KernelDecl[] = [];
    const functions: FnDecl[] = [];
    const start = this.peek().span;
    while (!this.isAtEnd()) {
      try {
        if (this.check("fn")) {
          functions.push(this.parseFn());
        } else {
          kernels.push(this.parseKernel());
        }
      } catch (e) {
        if (e instanceof ParseError) {
          this.synchronize();
        } else {
          throw e;
        }
      }
    }
    if (this.diags.hasErrors) {
      throw new WarpError(this.diags.items, this.source, this.fileName);
    }
    return { kind: "Module", functions, kernels, span: this.spanFrom(start) };
  }

  // --- declarations -------------------------------------------------------

  private parseKernel(): KernelDecl {
    const workgroupSize: [number, number, number] = [64, 1, 1];
    // optional attributes: @workgroup_size(...)
    while (this.check("at")) {
      this.advance();
      const name = this.expect("ident", "attribute name").value;
      if (name === "workgroup_size") {
        this.expect("lparen", "'(' after @workgroup_size");
        const dims: number[] = [];
        do {
          dims.push(parseInt(this.expect("int", "workgroup dimension").value, 10));
        } while (this.match("comma"));
        this.expect("rparen", "')' to close @workgroup_size");
        workgroupSize[0] = dims[0] ?? 64;
        workgroupSize[1] = dims[1] ?? 1;
        workgroupSize[2] = dims[2] ?? 1;
      } else {
        this.error(
          `unknown attribute '@${name}'`,
          this.previous().span,
          "supported attributes: @workgroup_size",
        );
      }
    }

    const kw = this.expect("kernel", "'kernel' keyword");
    const name = this.expect("ident", "kernel name").value;
    this.expect("lparen", "'(' after kernel name");
    const params: Param[] = [];
    if (!this.check("rparen")) {
      do {
        params.push(this.parseParam("buffer"));
      } while (this.match("comma"));
    }
    this.expect("rparen", "')' to close parameter list");
    const body = this.parseBlock();
    return { kind: "KernelDecl", name, params, body, workgroupSize, span: this.spanFrom(kw.span) };
  }

  private parseFn(): FnDecl {
    const kw = this.expect("fn", "'fn' keyword");
    const name = this.expect("ident", "function name").value;
    this.expect("lparen", "'(' after function name");
    const params: Param[] = [];
    if (!this.check("rparen")) {
      do {
        params.push(this.parseParam("scalar"));
      } while (this.match("comma"));
    }
    this.expect("rparen", "')' to close parameter list");
    let returnType: TypeNode | undefined;
    if (this.match("arrow")) returnType = this.parseType();
    const body = this.parseBlock();
    return {
      kind: "FnDecl",
      name,
      params,
      body,
      span: this.spanFrom(kw.span),
      ...(returnType ? { returnType } : {}),
    };
  }

  /**
   * Parse a parameter. Untyped kernel params default to `array<f32>` (a storage
   * buffer); untyped function params default to scalar `f32` (pass-by-value).
   */
  private parseParam(defaultKind: "buffer" | "scalar"): Param {
    const nameTok = this.expect("ident", "parameter name");
    let type: TypeNode;
    if (this.match("colon")) {
      type = this.parseType();
    } else if (defaultKind === "buffer") {
      type = {
        kind: "ArrayType",
        element: { kind: "ScalarType", name: "f32", span: nameTok.span },
        span: nameTok.span,
      };
    } else {
      type = { kind: "ScalarType", name: "f32", span: nameTok.span };
    }
    return { kind: "Param", name: nameTok.value, type, span: this.spanFrom(nameTok.span) };
  }

  private parseType(): TypeNode {
    const tok = this.expect("ident", "type name");
    const text = tok.value;
    if (text === "array") {
      this.expect("lt", "'<' after array");
      const element = this.parseScalarOrVector(this.expect("ident", "array element type"));
      this.expect("gt", "'>' to close array<...>");
      const arr: ArrayType = { kind: "ArrayType", element, span: this.spanFrom(tok.span) };
      return arr;
    }
    return this.parseScalarOrVector(tok);
  }

  private parseScalarOrVector(tok: Token): ArrayType["element"] {
    const text = tok.value;
    if (SCALAR_NAMES.has(text)) {
      return { kind: "ScalarType", name: text as ScalarTypeName, span: tok.span };
    }
    const vec = VECTOR_NAMES[text];
    if (vec) {
      return { kind: "VectorType", element: vec.element, size: vec.size, span: tok.span };
    }
    this.error(
      `unknown type '${text}'`,
      tok.span,
      "known types: f32, i32, u32, bool, vec2f..vec4u, array<...>",
    );
    return { kind: "ScalarType", name: "f32", span: tok.span };
  }

  // --- statements ---------------------------------------------------------

  private parseBlock(): Block {
    const open = this.expect("lbrace", "'{'");
    const statements: Stmt[] = [];
    while (!this.check("rbrace") && !this.isAtEnd()) {
      statements.push(this.parseStmt());
    }
    this.expect("rbrace", "'}'");
    return { kind: "Block", statements, span: this.spanFrom(open.span) };
  }

  private parseStmt(): Stmt {
    if (this.check("let") || this.check("var")) return this.parseLet();
    if (this.check("if")) return this.parseIf();
    if (this.check("for")) return this.parseFor();
    if (this.check("while")) return this.parseWhile();
    if (this.check("return")) return this.parseReturn();
    return this.parseAssignOrExpr();
  }

  private parseLet(): LetStmt {
    const kw = this.advance(); // let | var
    const mutable = kw.kind === "var";
    const name = this.expect("ident", "variable name").value;
    let declaredType: TypeNode | undefined;
    if (this.match("colon")) declaredType = this.parseType();
    this.expect("eq", "'=' in let binding");
    const init = this.parseExpr();
    this.expect("semicolon", "';' after let binding");
    return {
      kind: "LetStmt",
      mutable,
      name,
      init,
      span: this.spanFrom(kw.span),
      ...(declaredType ? { declaredType } : {}),
    };
  }

  private parseIf(): Stmt {
    const kw = this.advance();
    const condition = this.parseExpr();
    const then = this.parseBlock();
    let elseBranch: Block | Stmt | undefined;
    if (this.match("else")) {
      elseBranch = this.check("if") ? this.parseIf() : this.parseBlock();
    }
    return {
      kind: "IfStmt",
      condition,
      then,
      span: this.spanFrom(kw.span),
      ...(elseBranch ? { else: elseBranch as Block } : {}),
    };
  }

  private parseFor(): Stmt {
    const kw = this.advance();
    this.expect("lparen", "'(' after for");
    const init = this.parseLet();
    const condition = this.parseExpr();
    this.expect("semicolon", "';' after for-condition");
    const update = this.parseAssign(this.parseUnary());
    this.expect("rparen", "')' to close for header");
    const body = this.parseBlock();
    return { kind: "ForStmt", init, condition, update, body, span: this.spanFrom(kw.span) };
  }

  private parseWhile(): Stmt {
    const kw = this.advance();
    const condition = this.parseExpr();
    const body = this.parseBlock();
    return { kind: "WhileStmt", condition, body, span: this.spanFrom(kw.span) };
  }

  private parseReturn(): Stmt {
    const kw = this.advance();
    let value: Expr | undefined;
    if (!this.check("semicolon")) value = this.parseExpr();
    this.expect("semicolon", "';' after return");
    return { kind: "ReturnStmt", span: this.spanFrom(kw.span), ...(value ? { value } : {}) };
  }

  private parseAssignOrExpr(): Stmt {
    const expr = this.parseExpr();
    if (this.checkAny("eq", "pluseq", "minuseq", "stareq", "slasheq")) {
      const stmt = this.parseAssign(expr);
      this.expect("semicolon", "';' after assignment");
      return stmt;
    }
    this.expect("semicolon", "';' after expression");
    return { kind: "ExprStmt", expr, span: expr.span };
  }

  private parseAssign(target: Expr): AssignStmt {
    const opTok = this.advance();
    const opMap: Record<string, AssignStmt["op"]> = {
      eq: "=",
      pluseq: "+=",
      minuseq: "-=",
      stareq: "*=",
      slasheq: "/=",
    };
    const op = opMap[opTok.kind]!;
    const value = this.parseExpr();
    return { kind: "AssignStmt", op, target, value, span: this.spanFrom(target.span) };
  }

  // --- expressions --------------------------------------------------------

  private parseExpr(): Expr {
    return this.parseBinary(0);
  }

  private parseBinary(minPrec: number): Expr {
    let left = this.parseUnary();
    for (;;) {
      const kind = this.peek().kind;
      const prec = PRECEDENCE[kind];
      if (prec === undefined || prec < minPrec) break;
      this.advance();
      const op = BINOP_TEXT[kind]!;
      const right = this.parseBinary(prec + 1);
      left = { kind: "BinaryExpr", op, left, right, span: this.merge(left.span, right.span) };
    }
    return left;
  }

  private parseUnary(): Expr {
    if (this.check("minus") || this.check("bang")) {
      const opTok = this.advance();
      const operand = this.parseUnary();
      return {
        kind: "UnaryExpr",
        op: opTok.kind === "minus" ? "-" : "!",
        operand,
        span: this.spanFrom(opTok.span),
      };
    }
    return this.parsePostfix();
  }

  private parsePostfix(): Expr {
    let expr = this.parsePrimary();
    for (;;) {
      if (this.match("lbracket")) {
        const index = this.parseExpr();
        const close = this.expect("rbracket", "']' to close index");
        expr = { kind: "IndexExpr", target: expr, index, span: this.merge(expr.span, close.span) };
      } else if (this.match("dot")) {
        const prop = this.expect("ident", "member name after '.'");
        expr = {
          kind: "MemberExpr",
          target: expr,
          property: prop.value,
          span: this.merge(expr.span, prop.span),
        };
      } else {
        break;
      }
    }
    return expr;
  }

  private parsePrimary(): Expr {
    const tok = this.peek();
    switch (tok.kind) {
      case "int":
        this.advance();
        return { kind: "IntLiteral", value: tok.value, span: tok.span };
      case "float":
        this.advance();
        return { kind: "FloatLiteral", value: tok.value, span: tok.span };
      case "true":
      case "false":
        this.advance();
        return { kind: "BoolLiteral", value: tok.kind === "true", span: tok.span };
      case "lparen": {
        this.advance();
        const inner = this.parseExpr();
        this.expect("rparen", "')'");
        return inner;
      }
      case "ident": {
        this.advance();
        if (this.match("lparen")) {
          const args: Expr[] = [];
          if (!this.check("rparen")) {
            do {
              args.push(this.parseExpr());
            } while (this.match("comma"));
          }
          const close = this.expect("rparen", "')' to close call");
          return {
            kind: "CallExpr",
            callee: tok.value,
            args,
            span: this.merge(tok.span, close.span),
          };
        }
        return { kind: "Identifier", name: tok.value, span: tok.span };
      }
      default:
        this.error(`expected an expression, found '${tok.value || tok.kind}'`, tok.span);
        throw new ParseError();
    }
  }

  // --- helpers ------------------------------------------------------------

  private peek(): Token {
    return this.tokens[this.pos]!;
  }
  private previous(): Token {
    return this.tokens[this.pos - 1]!;
  }
  private isAtEnd(): boolean {
    return this.peek().kind === "eof";
  }
  private advance(): Token {
    const t = this.tokens[this.pos]!;
    if (!this.isAtEnd()) this.pos++;
    return t;
  }
  private check(kind: TokenKind): boolean {
    return this.peek().kind === kind;
  }
  private checkAny(...kinds: TokenKind[]): boolean {
    return kinds.includes(this.peek().kind);
  }
  private match(kind: TokenKind): boolean {
    if (this.check(kind)) {
      this.advance();
      return true;
    }
    return false;
  }
  private expect(kind: TokenKind, what: string): Token {
    if (this.check(kind)) return this.advance();
    const tok = this.peek();
    this.error(`expected ${what}, found '${tok.value || tok.kind}'`, tok.span);
    throw new ParseError();
  }
  private error(message: string, span: Span, help?: string): void {
    this.diags.error("W0102", message, span, help);
  }
  private spanFrom(start: Span): Span {
    return this.merge(start, this.previous().span);
  }
  private merge(a: Span, b: Span): Span {
    return { start: a.start, end: b.end, line: a.line, column: a.column };
  }

  /** Recover from a parse error by skipping to the next kernel/brace boundary. */
  private synchronize(): void {
    while (!this.isAtEnd()) {
      if (this.previous().kind === "rbrace") return;
      if (this.check("kernel") || this.check("at")) return;
      this.advance();
    }
  }
}

export function parse(tokens: Token[], source: string, fileName = "<anonymous>"): Module {
  return new Parser(tokens, source, fileName).parse();
}

export type { Access };
