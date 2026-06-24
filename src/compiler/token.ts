/**
 * Token definitions for the Warp lexer.
 *
 * Warp source is tokenized into a flat stream of {@link Token}s, each carrying a
 * {@link Span} so that later phases (parser, checker, codegen) can produce
 * diagnostics that point back at the exact source location.
 */

export type TokenKind =
  // literals & identifiers
  | "ident"
  | "int"
  | "float"
  // keywords
  | "kernel"
  | "fn"
  | "let"
  | "var"
  | "if"
  | "else"
  | "for"
  | "while"
  | "return"
  | "true"
  | "false"
  // punctuation
  | "lparen"
  | "rparen"
  | "lbrace"
  | "rbrace"
  | "lbracket"
  | "rbracket"
  | "lt"
  | "gt"
  | "comma"
  | "colon"
  | "semicolon"
  | "dot"
  | "arrow"
  | "at"
  // operators
  | "plus"
  | "minus"
  | "star"
  | "slash"
  | "percent"
  | "eq"
  | "eqeq"
  | "neq"
  | "le"
  | "ge"
  | "andand"
  | "oror"
  | "bang"
  | "pluseq"
  | "minuseq"
  | "stareq"
  | "slasheq"
  // misc
  | "eof";

/** A half-open source range `[start, end)` measured in UTF-16 code units. */
export interface Span {
  /** Absolute offset of the first character. */
  start: number;
  /** Absolute offset one past the last character. */
  end: number;
  /** 1-based line number of `start`. */
  line: number;
  /** 1-based column number of `start`. */
  column: number;
}

export interface Token {
  kind: TokenKind;
  /** The exact source text of the token. */
  value: string;
  span: Span;
}

export const KEYWORDS: Record<string, TokenKind> = {
  kernel: "kernel",
  fn: "fn",
  let: "let",
  var: "var",
  if: "if",
  else: "else",
  for: "for",
  while: "while",
  return: "return",
  true: "true",
  false: "false",
};
