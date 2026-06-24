/**
 * The Warp lexer: turns source text into a stream of {@link Token}s.
 *
 * It is a hand-written, single-pass scanner. Whitespace and comments
 * (`//` line, `/* *\/` block) are skipped. Numbers, identifiers/keywords,
 * multi-character operators, and punctuation are recognized. Unknown
 * characters raise a {@link WarpError} with a precise span.
 */
import { KEYWORDS, type Span, type Token, type TokenKind } from "./token.js";
import { DiagnosticBag, WarpError } from "./diagnostics.js";

export function tokenize(source: string, fileName = "<anonymous>"): Token[] {
  const tokens: Token[] = [];
  const diags = new DiagnosticBag();
  let pos = 0;
  let line = 1;
  let lineStart = 0;

  const col = (at: number) => at - lineStart + 1;
  const spanFrom = (start: number, startLine: number, startCol: number): Span => ({
    start,
    end: pos,
    line: startLine,
    column: startCol,
  });

  const isDigit = (ch: string) => ch >= "0" && ch <= "9";
  const isIdentStart = (ch: string) =>
    (ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_";
  const isIdentCont = (ch: string) => isIdentStart(ch) || isDigit(ch);

  const push = (
    kind: TokenKind,
    value: string,
    start: number,
    startLine: number,
    startCol: number,
  ) => {
    tokens.push({ kind, value, span: spanFrom(start, startLine, startCol) });
  };

  while (pos < source.length) {
    const ch = source[pos]!;

    // newline
    if (ch === "\n") {
      pos++;
      line++;
      lineStart = pos;
      continue;
    }
    // other whitespace
    if (ch === " " || ch === "\t" || ch === "\r") {
      pos++;
      continue;
    }
    // line comment
    if (ch === "/" && source[pos + 1] === "/") {
      while (pos < source.length && source[pos] !== "\n") pos++;
      continue;
    }
    // block comment
    if (ch === "/" && source[pos + 1] === "*") {
      pos += 2;
      while (pos < source.length && !(source[pos] === "*" && source[pos + 1] === "/")) {
        if (source[pos] === "\n") {
          line++;
          lineStart = pos + 1;
        }
        pos++;
      }
      pos += 2; // consume */
      continue;
    }

    const start = pos;
    const startLine = line;
    const startCol = col(pos);

    // numbers: int or float (with optional fraction and 'f'/'u'/'i' suffix is normalized away)
    if (isDigit(ch)) {
      while (pos < source.length && isDigit(source[pos]!)) pos++;
      let isFloat = false;
      if (source[pos] === "." && isDigit(source[pos + 1] ?? "")) {
        isFloat = true;
        pos++; // dot
        while (pos < source.length && isDigit(source[pos]!)) pos++;
      }
      // exponent
      if (source[pos] === "e" || source[pos] === "E") {
        isFloat = true;
        pos++;
        if (source[pos] === "+" || source[pos] === "-") pos++;
        while (pos < source.length && isDigit(source[pos]!)) pos++;
      }
      // type suffix: u (u32), i (i32), f (f32). `f` makes the literal a float.
      const suffix = source[pos];
      if (suffix === "u" || suffix === "i" || suffix === "f") {
        if (suffix === "f") isFloat = true;
        pos++;
      }
      const value = source.slice(start, pos);
      push(isFloat ? "float" : "int", value, start, startLine, startCol);
      continue;
    }

    // identifiers & keywords
    if (isIdentStart(ch)) {
      while (pos < source.length && isIdentCont(source[pos]!)) pos++;
      const value = source.slice(start, pos);
      const kw = KEYWORDS[value];
      push(kw ?? "ident", value, start, startLine, startCol);
      continue;
    }

    // multi-character operators
    const two = source.slice(pos, pos + 2);
    const twoMap: Record<string, TokenKind> = {
      "->": "arrow",
      "==": "eqeq",
      "!=": "neq",
      "<=": "le",
      ">=": "ge",
      "&&": "andand",
      "||": "oror",
      "+=": "pluseq",
      "-=": "minuseq",
      "*=": "stareq",
      "/=": "slasheq",
    };
    if (twoMap[two]) {
      pos += 2;
      push(twoMap[two]!, two, start, startLine, startCol);
      continue;
    }

    const oneMap: Record<string, TokenKind> = {
      "(": "lparen",
      ")": "rparen",
      "{": "lbrace",
      "}": "rbrace",
      "[": "lbracket",
      "]": "rbracket",
      "<": "lt",
      ">": "gt",
      ",": "comma",
      ":": "colon",
      ";": "semicolon",
      ".": "dot",
      "@": "at",
      "+": "plus",
      "-": "minus",
      "*": "star",
      "/": "slash",
      "%": "percent",
      "=": "eq",
      "!": "bang",
    };
    if (oneMap[ch]) {
      pos++;
      push(oneMap[ch]!, ch, start, startLine, startCol);
      continue;
    }

    // unknown character
    pos++;
    diags.error(
      "W0101",
      `unexpected character ${JSON.stringify(ch)}`,
      spanFrom(start, startLine, startCol),
    );
  }

  tokens.push({
    kind: "eof",
    value: "",
    span: { start: pos, end: pos, line, column: col(pos) },
  });

  if (diags.hasErrors) throw new WarpError(diags.items, source, fileName);
  return tokens;
}
