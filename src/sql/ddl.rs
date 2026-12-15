//! `CREATE SEMANTIC INDEX / TYPE / PREDICATE` statements, and the semantic
//! `ALTER TABLE` / `REFRESH` ones.
//!
//! The grammar only — hand-written token-level parsers with no sqlparser
//! `DataType` involvement. `PREDICATE` remains a not-implemented stub.
//!
//! Recognizing these statements is not this module's job: [`crate::sql::statement`]
//! owns the parser and dispatches to [`parse_semantic_ddl`] once the leading
//! `CREATE SEMANTIC` has been consumed. That module also records why this is
//! not a `Dialect::parse_statement` hook.

use std::hash::{DefaultHasher, Hash, Hasher};

use datafusion::error::DataFusionError;
use datafusion::sql::sqlparser::dialect::GenericDialect;
use datafusion::sql::sqlparser::parser::Parser;
use datafusion::sql::sqlparser::tokenizer::Token;

use crate::types::registry::OnExists;
use crate::types::{FieldSpec, FieldType, OrderedF64, SemanticType};

#[derive(Debug, Clone, PartialEq)]
pub enum SemanticDdl {
    /// `CREATE SEMANTIC INDEX ON table(column)`
    CreateIndex { table: String, column: String },
    /// `CREATE [OR REPLACE] SEMANTIC TYPE [IF NOT EXISTS] Name AS (...)`
    CreateType {
        ty: SemanticType,
        on_exists: OnExists,
    },
    /// `DROP SEMANTIC TYPE [IF EXISTS] Name`
    DropType { name: String, if_exists: bool },
    /// `ALTER TABLE table ADD SEMANTIC COLUMN name AS (column MEANS 'condition')`
    AddColumn {
        table: String,
        /// `ALTER TABLE IF EXISTS`: a missing table is no error.
        table_if_exists: bool,
        name: String,
        /// The text column the question reads.
        text: String,
        condition: String,
    },
    /// `ALTER TABLE table DROP SEMANTIC COLUMN [IF EXISTS] name`
    DropColumn {
        table: String,
        table_if_exists: bool,
        name: String,
        if_exists: bool,
    },
    /// `[EXPLAIN] REFRESH SEMANTIC COLUMN table(name)`: with `EXPLAIN`, what
    /// the refresh would cost, without running it.
    RefreshColumn {
        table: String,
        name: String,
        explain: bool,
    },
    /// `REFRESH SEMANTIC INDEX ON table(column)`: embed rows the index
    /// hasn't seen, forget text gone from the column.
    RefreshIndex { table: String, column: String },
    /// `[EXPLAIN] REFRESH SEMANTIC VIEW name`: pay ahead for every semantic
    /// question the view asks, or with `EXPLAIN`, quote it.
    RefreshView { name: String, explain: bool },
    /// `INVALIDATE VERDICTS WHERE <predicate over semcast_verdicts>`, or
    /// `INVALIDATE ALL VERDICTS` (`predicate: None`).
    InvalidateVerdicts { predicate: Option<String> },
    /// `CREATE SEMANTIC PREDICATE name(params) AS template [CHEAP USING ...]`
    CreatePredicate {
        name: String,
        params: Vec<String>,
        /// `MEANS` template with `{param}` placeholders.
        template: String,
        /// Optional `CHEAP USING` override — a user-pinned pre-filter.
        cheap_using: Option<String>,
    },
}

/// Parse the tail of a semantic DDL statement — the leading `CREATE [OR
/// REPLACE] SEMANTIC` is already consumed by
/// [`crate::sql::statement::parse_semcast_statement`], which is the only
/// thing that decides whether a statement is ours.
pub fn parse_semantic_ddl(parser: &mut Parser, or_replace: bool) -> crate::Result<SemanticDdl> {
    match parser.next_token().token {
        Token::Word(word) if word.value.eq_ignore_ascii_case("type") => {
            parse_create_type(parser, or_replace)
        }
        _ if or_replace => Err(type_error(
            "OR REPLACE applies only to CREATE SEMANTIC TYPE".to_owned(),
        )),
        Token::Word(word) if word.value.eq_ignore_ascii_case("index") => parse_create_index(parser),
        Token::Word(word) if word.value.eq_ignore_ascii_case("predicate") => {
            Err(crate::SemcastError::DataFusion(DataFusionError::Plan(
                "CREATE SEMANTIC PREDICATE is not implemented yet (needs template \
                 substitution and CHEAP USING plumbing)"
                    .to_owned(),
            )))
        }
        other => Err(index_error(format!(
            "expected INDEX, TYPE, or PREDICATE, got {other}"
        ))),
    }
}

/// Parse the tail of a `DROP SEMANTIC` statement — the leading `DROP
/// SEMANTIC` is already consumed. Only types can be dropped: an index goes
/// with its table.
pub fn parse_semantic_drop(parser: &mut Parser) -> crate::Result<SemanticDdl> {
    expect_word(parser, "TYPE").map_err(type_error)?;
    let if_exists = parser.parse_keywords(&[
        datafusion::sql::sqlparser::keywords::Keyword::IF,
        datafusion::sql::sqlparser::keywords::Keyword::EXISTS,
    ]);
    let name = parser
        .parse_identifier()
        .map_err(|e| type_error(e.to_string()))?
        .value;
    let _ = parser.consume_token(&Token::SemiColon);
    parser
        .expect_token(&Token::EOF)
        .map_err(|e| type_error(e.to_string()))?;
    Ok(SemanticDdl::DropType { name, if_exists })
}

/// Parse the tail of `ALTER TABLE table {ADD | DROP} SEMANTIC COLUMN ...` —
/// `ALTER TABLE` is already consumed; the dispatcher checked that `ADD
/// SEMANTIC` or `DROP SEMANTIC` follows the table name.
pub fn parse_alter_semantic(parser: &mut Parser) -> crate::Result<SemanticDdl> {
    let table_if_exists = parser.parse_keywords(&[
        datafusion::sql::sqlparser::keywords::Keyword::IF,
        datafusion::sql::sqlparser::keywords::Keyword::EXISTS,
    ]);
    let table = parse_table_name(parser).map_err(column_error)?;
    let add = match parser.next_token().token {
        Token::Word(word) if word.value.eq_ignore_ascii_case("add") => true,
        Token::Word(word) if word.value.eq_ignore_ascii_case("drop") => false,
        other => return Err(column_error(format!("expected ADD or DROP, got {other}"))),
    };
    expect_word(parser, "SEMANTIC").map_err(column_error)?;
    expect_word(parser, "COLUMN").map_err(column_error)?;
    let ddl = if add {
        let name = parser
            .parse_identifier()
            .map_err(|e| column_error(e.to_string()))?;
        expect_word(parser, "AS").map_err(column_error)?;
        parser
            .expect_token(&Token::LParen)
            .map_err(|e| column_error(e.to_string()))?;
        let text = parser
            .parse_identifier()
            .map_err(|e| column_error(e.to_string()))?;
        expect_word(parser, "MEANS").map_err(column_error)?;
        let condition = match parser.next_token().token {
            Token::SingleQuotedString(condition) => condition,
            other => {
                return Err(column_error(format!(
                    "expected the condition as a string literal, got {other}"
                )));
            }
        };
        parser
            .expect_token(&Token::RParen)
            .map_err(|e| column_error(e.to_string()))?;
        SemanticDdl::AddColumn {
            table,
            table_if_exists,
            name: normalized(name),
            text: normalized(text),
            condition,
        }
    } else {
        let if_exists = parser.parse_keywords(&[
            datafusion::sql::sqlparser::keywords::Keyword::IF,
            datafusion::sql::sqlparser::keywords::Keyword::EXISTS,
        ]);
        let name = parser
            .parse_identifier()
            .map_err(|e| column_error(e.to_string()))?;
        SemanticDdl::DropColumn {
            table,
            table_if_exists,
            name: normalized(name),
            if_exists,
        }
    };
    let _ = parser.consume_token(&Token::SemiColon);
    parser
        .expect_token(&Token::EOF)
        .map_err(|e| column_error(e.to_string()))?;
    Ok(ddl)
}

/// Parse the tail of `REFRESH SEMANTIC COLUMN table(name)`, `REFRESH
/// SEMANTIC VIEW name` or `REFRESH SEMANTIC INDEX ON table(column)` —
/// `REFRESH SEMANTIC` is already consumed.
pub fn parse_semantic_refresh(parser: &mut Parser, explain: bool) -> crate::Result<SemanticDdl> {
    if peek_word(parser, "INDEX") {
        parser.next_token();
        if explain {
            return Err(index_error(
                "EXPLAIN REFRESH SEMANTIC INDEX is not supported: a refresh only embeds \
                 new text"
                    .to_owned(),
            ));
        }
        return match parse_create_index(parser)? {
            SemanticDdl::CreateIndex { table, column } => {
                Ok(SemanticDdl::RefreshIndex { table, column })
            }
            other => unreachable!("parse_create_index returned {other:?}"),
        };
    }
    if matches!(&parser.peek_token().token, Token::Word(w) if w.value.eq_ignore_ascii_case("VIEW"))
    {
        parser.next_token();
        let name = parse_table_name(parser).map_err(view_error)?;
        let _ = parser.consume_token(&Token::SemiColon);
        parser
            .expect_token(&Token::EOF)
            .map_err(|e| view_error(e.to_string()))?;
        return Ok(SemanticDdl::RefreshView { name, explain });
    }
    expect_word(parser, "COLUMN").map_err(column_error)?;
    let table = parse_table_name(parser).map_err(column_error)?;
    parser
        .expect_token(&Token::LParen)
        .map_err(|e| column_error(e.to_string()))?;
    let name = parser
        .parse_identifier()
        .map_err(|e| column_error(e.to_string()))?;
    parser
        .expect_token(&Token::RParen)
        .map_err(|e| column_error(e.to_string()))?;
    let _ = parser.consume_token(&Token::SemiColon);
    parser
        .expect_token(&Token::EOF)
        .map_err(|e| column_error(e.to_string()))?;
    Ok(SemanticDdl::RefreshColumn {
        table,
        name: normalized(name),
        explain,
    })
}

/// Parse the tail of `INVALIDATE VERDICTS WHERE <expr>` or `INVALIDATE ALL
/// VERDICTS` — `INVALIDATE` is already consumed. A bare `INVALIDATE
/// VERDICTS` is refused: forgetting every paid-for answer must be said.
pub fn parse_invalidate(parser: &mut Parser) -> crate::Result<SemanticDdl> {
    let invalidate_error = |message: String| {
        crate::SemcastError::DataFusion(DataFusionError::Plan(format!(
            "invalid INVALIDATE statement: {message}; expected INVALIDATE VERDICTS WHERE \
             <predicate over semcast_verdicts> or INVALIDATE ALL VERDICTS"
        )))
    };
    let all = peek_word(parser, "ALL");
    if all {
        parser.next_token();
    }
    expect_word(parser, "VERDICTS").map_err(invalidate_error)?;
    let predicate = if all {
        None
    } else {
        if !parser.parse_keyword(datafusion::sql::sqlparser::keywords::Keyword::WHERE) {
            return Err(invalidate_error(
                "a WHERE is required (INVALIDATE ALL VERDICTS forgets everything)".to_owned(),
            ));
        }
        Some(
            parser
                .parse_expr()
                .map_err(|e| invalidate_error(e.to_string()))?
                .to_string(),
        )
    };
    let _ = parser.consume_token(&Token::SemiColon);
    parser
        .expect_token(&Token::EOF)
        .map_err(|e| invalidate_error(e.to_string()))?;
    Ok(SemanticDdl::InvalidateVerdicts { predicate })
}

/// A possibly qualified table name, each part normalized, rejoined with `.`.
fn parse_table_name(parser: &mut Parser) -> Result<String, String> {
    let mut parts = vec![normalized(
        parser.parse_identifier().map_err(|e| e.to_string())?,
    )];
    while parser.consume_token(&Token::Period) {
        parts.push(normalized(
            parser.parse_identifier().map_err(|e| e.to_string())?,
        ));
    }
    Ok(parts.join("."))
}

fn view_error(message: impl Into<String>) -> crate::SemcastError {
    crate::SemcastError::DataFusion(DataFusionError::Plan(format!(
        "invalid semantic view statement: {}; expected [EXPLAIN] REFRESH SEMANTIC VIEW name",
        message.into()
    )))
}

fn column_error(message: impl Into<String>) -> crate::SemcastError {
    crate::SemcastError::DataFusion(DataFusionError::Plan(format!(
        "invalid semantic column statement: {}; expected ALTER TABLE t ADD SEMANTIC \
         COLUMN name AS (column MEANS 'condition'), ALTER TABLE t DROP SEMANTIC COLUMN \
         name, or [EXPLAIN] REFRESH SEMANTIC COLUMN t(name)",
        message.into()
    )))
}

/// An identifier as DataFusion resolves it: unquoted folds to lowercase.
fn normalized(ident: datafusion::sql::sqlparser::ast::Ident) -> String {
    match ident.quote_style {
        Some(_) => ident.value,
        None => ident.value.to_lowercase(),
    }
}

/// Parse the tail of `CREATE SEMANTIC INDEX ON table(column)` (the leading
/// `CREATE SEMANTIC INDEX` is already consumed). `REFRESH SEMANTIC INDEX`
/// shares it.
fn parse_create_index(parser: &mut Parser) -> crate::Result<SemanticDdl> {
    expect_word(parser, "ON").map_err(index_error)?;
    let table = parser
        .parse_identifier()
        .map_err(|e| index_error(e.to_string()))?;
    parser
        .expect_token(&Token::LParen)
        .map_err(|e| index_error(e.to_string()))?;
    let column = parser
        .parse_identifier()
        .map_err(|e| index_error(e.to_string()))?;
    parser
        .expect_token(&Token::RParen)
        .map_err(|e| index_error(e.to_string()))?;
    let _ = parser.consume_token(&Token::SemiColon);
    parser
        .expect_token(&Token::EOF)
        .map_err(|e| index_error(e.to_string()))?;

    Ok(SemanticDdl::CreateIndex {
        table: normalized(table),
        column: normalized(column),
    })
}

/// Parse the tail of `CREATE [OR REPLACE] SEMANTIC TYPE [IF NOT EXISTS] Name
/// AS ( entries )` (everything up to `TYPE` is already consumed).
///
/// ```text
/// entry     := field_def | TOGETHER ( field_def [, field_def]+ )
/// field_def := <ident> type '<doc string>'
/// type      := base [ '[' ']' ]
/// base      := TEXT | INT | BOOL
///            | REAL [ CHECK ( <num> .. <num> ) ]
///            | ONEOF ( <ident> [, <ident>]* )
///            | LEVEL ( <ident> [, <ident>]* )
/// ```
fn parse_create_type(parser: &mut Parser, or_replace: bool) -> crate::Result<SemanticDdl> {
    let if_not_exists = parser.parse_keywords(&[
        datafusion::sql::sqlparser::keywords::Keyword::IF,
        datafusion::sql::sqlparser::keywords::Keyword::NOT,
        datafusion::sql::sqlparser::keywords::Keyword::EXISTS,
    ]);
    let on_exists = match (or_replace, if_not_exists) {
        (true, true) => {
            return Err(type_error(
                "OR REPLACE and IF NOT EXISTS cannot both be given".to_owned(),
            ));
        }
        (true, false) => OnExists::Replace,
        (false, true) => OnExists::Skip,
        (false, false) => OnExists::Fail,
    };
    let name = parser
        .parse_identifier()
        .map_err(|e| type_error(e.to_string()))?
        .value;
    expect_word(parser, "AS").map_err(type_error)?;
    parser
        .expect_token(&Token::LParen)
        .map_err(|e| type_error(e.to_string()))?;

    let mut fields: Vec<FieldSpec> = Vec::new();
    let mut together: Vec<Vec<String>> = Vec::new();
    loop {
        if peek_word(parser, "TOGETHER") {
            parser.next_token();
            parser
                .expect_token(&Token::LParen)
                .map_err(|e| type_error(e.to_string()))?;
            let mut group = Vec::new();
            loop {
                let spec = parse_field_def(parser)?;
                group.push(spec.name.clone());
                fields.push(spec);
                match parser.next_token().token {
                    Token::Comma => continue,
                    Token::RParen => break,
                    other => {
                        return Err(type_error(format!(
                            "expected , or ) in TOGETHER, got {other}"
                        )));
                    }
                }
            }
            if group.len() < 2 {
                return Err(type_error(
                    "a TOGETHER group needs at least two fields".to_owned(),
                ));
            }
            together.push(group);
        } else {
            fields.push(parse_field_def(parser)?);
        }
        match parser.next_token().token {
            Token::Comma => continue,
            Token::RParen => break,
            other => {
                return Err(type_error(format!(
                    "expected , or ) between fields, got {other}"
                )));
            }
        }
    }
    let _ = parser.consume_token(&Token::SemiColon);
    parser
        .expect_token(&Token::EOF)
        .map_err(|e| type_error(e.to_string()))?;

    if fields.is_empty() {
        return Err(type_error(
            "a semantic type needs at least one field".to_owned(),
        ));
    }
    // No duplicate field names (checked across groups and singletons).
    for (i, f) in fields.iter().enumerate() {
        if fields[..i].iter().any(|g| g.name == f.name) {
            return Err(type_error(format!("duplicate field name {}", f.name)));
        }
    }

    let version = canonical_version(&fields, &together);
    Ok(SemanticDdl::CreateType {
        ty: SemanticType {
            name,
            version,
            fields,
            together,
        },
        on_exists,
    })
}

fn parse_field_def(parser: &mut Parser) -> crate::Result<FieldSpec> {
    let name = match parser.next_token().token {
        Token::Word(word) => word.value,
        Token::DoubleQuotedString(s) => s,
        other => return Err(type_error(format!("expected a field name, got {other}"))),
    };
    let ty = parse_field_type(parser)?;
    let doc = match parser.next_token().token {
        Token::SingleQuotedString(s) => s,
        other => {
            return Err(type_error(format!(
                "expected a single-quoted doc string after field {name}, got {other}"
            )));
        }
    };
    Ok(FieldSpec { name, ty, doc })
}

/// Parse a field type from its canonical `FieldType::to_string` rendering —
/// the inline-`EXTRACT` path serializes the type to a string literal at parse
/// time (the dialect hook has no registry), then the optimizer parses it back.
pub(crate) fn parse_field_type_str(spec: &str) -> crate::Result<FieldType> {
    let mut parser = Parser::new(&GenericDialect {})
        .try_with_sql(spec)
        .map_err(|e| type_error(e.to_string()))?;
    let ty = parse_field_type(&mut parser)?;
    parser
        .expect_token(&Token::EOF)
        .map_err(|e| type_error(format!("trailing input after field type `{spec}`: {e}")))?;
    Ok(ty)
}

/// Parse a field type. Shared with the dialect's inline-`EXTRACT` hook, which
/// hands the canonical `FieldType::to_string` rendering back through here.
pub(crate) fn parse_field_type(parser: &mut Parser) -> crate::Result<FieldType> {
    let base = match parser.next_token().token {
        Token::Word(word) => match word.value.to_uppercase().as_str() {
            "TEXT" => FieldType::Text,
            "INT" => FieldType::Int,
            "BOOL" => FieldType::Bool,
            "REAL" => {
                if peek_word(parser, "CHECK") {
                    parser.next_token();
                    let (min, max) = parse_check_range(parser)?;
                    FieldType::RealBounded {
                        min: OrderedF64(min),
                        max: OrderedF64(max),
                    }
                } else {
                    FieldType::Real
                }
            }
            "ONEOF" => FieldType::OneOf(parse_variant_list(parser)?),
            "LEVEL" => FieldType::Level(parse_variant_list(parser)?),
            // A bare unknown type name is a nested semantic type reference.
            other => {
                return Err(type_error(format!(
                    "nested semantic types are not implemented yet (field type {other})"
                )));
            }
        },
        other => return Err(type_error(format!("expected a field type, got {other}"))),
    };
    // Optional `[]` suffix → a list of the base type.
    if matches!(parser.peek_token().token, Token::LBracket) {
        parser.next_token();
        parser
            .expect_token(&Token::RBracket)
            .map_err(|e| type_error(e.to_string()))?;
        Ok(FieldType::List(Box::new(base)))
    } else {
        Ok(base)
    }
}

fn parse_variant_list(parser: &mut Parser) -> crate::Result<Vec<String>> {
    parser
        .expect_token(&Token::LParen)
        .map_err(|e| type_error(e.to_string()))?;
    let mut variants: Vec<String> = Vec::new();
    loop {
        match parser.next_token().token {
            Token::Word(word) => variants.push(word.value),
            other => return Err(type_error(format!("expected a variant name, got {other}"))),
        }
        match parser.next_token().token {
            Token::Comma => continue,
            Token::RParen => break,
            other => {
                return Err(type_error(format!(
                    "expected , or ) in the variant list, got {other}"
                )));
            }
        }
    }
    for (i, v) in variants.iter().enumerate() {
        if variants[..i].iter().any(|w| w == v) {
            return Err(type_error(format!("duplicate variant {v}")));
        }
    }
    Ok(variants)
}

/// Parse `( <num> .. <num> )`. The `..` range operator lexes inconsistently
/// (`0..1` becomes `Number("0.") Period Number("1")`), so collect the raw
/// tokens between the parens, render them back to text, and split on `..`.
fn parse_check_range(parser: &mut Parser) -> crate::Result<(f64, f64)> {
    parser
        .expect_token(&Token::LParen)
        .map_err(|e| type_error(e.to_string()))?;
    let mut rendered = String::new();
    loop {
        match parser.peek_token().token {
            Token::RParen => {
                parser.next_token();
                break;
            }
            Token::EOF => return Err(type_error("unterminated CHECK range".to_owned())),
            other => {
                rendered.push_str(&other.to_string());
                parser.next_token();
            }
        }
    }
    let (lo, hi) = rendered
        .split_once("..")
        .ok_or_else(|| type_error(format!("expected `a..b` in CHECK, got `{rendered}`")))?;
    let lo: f64 = lo
        .trim()
        .parse()
        .map_err(|_| type_error(format!("invalid CHECK lower bound `{lo}`")))?;
    let hi: f64 = hi
        .trim()
        .parse()
        .map_err(|_| type_error(format!("invalid CHECK upper bound `{hi}`")))?;
    Ok((lo, hi))
}

/// The type's `version` — a hash of its canonical rendering. Display/EXPLAIN
/// provenance only; per-field cache keys use per-unit hashes.
fn canonical_version(fields: &[FieldSpec], together: &[Vec<String>]) -> String {
    let mut hasher = DefaultHasher::new();
    for f in fields {
        f.name.hash(&mut hasher);
        f.ty.to_string().hash(&mut hasher);
        f.doc.hash(&mut hasher);
    }
    together.hash(&mut hasher);
    format!("{:x}", hasher.finish())
}

/// `SEMANTIC`, `INDEX`, and `ON` are plain words to the tokenizer (or
/// keywords we don't want keyword semantics for) — match them textually.
fn expect_word(parser: &mut Parser, expected: &str) -> Result<(), String> {
    match parser.next_token().token {
        Token::Word(word) if word.value.eq_ignore_ascii_case(expected) => Ok(()),
        other => Err(format!("expected {expected}, got {other}")),
    }
}

/// Is the next token the keyword `word` (without consuming it)?
fn peek_word(parser: &mut Parser, word: &str) -> bool {
    matches!(parser.peek_token().token, Token::Word(w) if w.value.eq_ignore_ascii_case(word))
}

fn index_error(message: impl Into<String>) -> crate::SemcastError {
    crate::SemcastError::DataFusion(DataFusionError::Plan(format!(
        "invalid semantic index statement: {}; \
         expected CREATE SEMANTIC INDEX ON table(column) or REFRESH SEMANTIC INDEX ON \
         table(column)",
        message.into()
    )))
}

fn type_error(message: impl Into<String>) -> crate::SemcastError {
    crate::SemcastError::DataFusion(DataFusionError::Plan(format!(
        "invalid CREATE SEMANTIC TYPE statement: {}",
        message.into()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sql::statement::{SemcastStatement, parse_semcast_statement};

    /// The grammar is only reachable through the statement parser, so the
    /// tests drive it the way production does.
    fn ddl(sql: &str) -> SemanticDdl {
        match parse_semcast_statement(sql).unwrap() {
            SemcastStatement::Ddl(ddl, _) => ddl,
            SemcastStatement::Sql(statement, _) => {
                panic!("expected DDL, parsed as SQL: {statement}")
            }
        }
    }

    fn parse_err(sql: &str) -> crate::SemcastError {
        parse_semcast_statement(sql).unwrap_err()
    }

    #[test]
    fn parses_create_semantic_index() {
        assert_eq!(
            ddl("CREATE SEMANTIC INDEX ON meetings(transcript)"),
            SemanticDdl::CreateIndex {
                table: "meetings".to_owned(),
                column: "transcript".to_owned(),
            },
        );
    }

    #[test]
    fn is_case_insensitive_and_tolerates_whitespace_and_semicolon() {
        assert_eq!(
            ddl("  create Semantic INDEX on  Meetings ( Transcript ) ;"),
            SemanticDdl::CreateIndex {
                table: "meetings".to_owned(),
                column: "transcript".to_owned(),
            },
            "unquoted names fold to lowercase, as DataFusion resolves them",
        );
    }

    #[test]
    fn quoted_index_names_keep_their_case() {
        assert_eq!(
            ddl(r#"CREATE SEMANTIC INDEX ON "Meetings"("Transcript")"#),
            SemanticDdl::CreateIndex {
                table: "Meetings".to_owned(),
                column: "Transcript".to_owned(),
            },
        );
    }

    #[test]
    fn parses_drop_semantic_type() {
        use crate::sql::statement::{SemcastStatement, parse_semcast_statement};
        for (sql, if_exists) in [
            ("DROP SEMANTIC TYPE Ticket", false),
            ("drop semantic type if exists Ticket;", true),
        ] {
            let Ok(SemcastStatement::Ddl(ddl, _)) = parse_semcast_statement(sql) else {
                panic!("{sql} is semantic DDL");
            };
            assert_eq!(
                ddl,
                SemanticDdl::DropType {
                    name: "Ticket".to_owned(),
                    if_exists
                }
            );
        }
    }

    #[test]
    fn respects_quoted_identifiers() {
        assert_eq!(
            ddl(r#"CREATE SEMANTIC INDEX ON "my table"("weird column")"#),
            SemanticDdl::CreateIndex {
                table: "my table".to_owned(),
                column: "weird column".to_owned(),
            },
        );
    }

    #[test]
    fn malformed_index_statement_is_a_clear_error() {
        let message = parse_err("CREATE SEMANTIC INDEX meetings(transcript)").to_string();
        assert!(message.contains("expected ON"), "got: {message}");
        assert!(
            message.contains("CREATE SEMANTIC INDEX ON table(column)"),
            "shows the expected shape: {message}",
        );

        let err = parse_err("CREATE SEMANTIC INDEX ON meetings(transcript) garbage");
        assert!(err.to_string().contains("EOF"), "got: {err}");
    }

    #[test]
    fn predicate_is_explicit_not_implemented() {
        let err = parse_err("CREATE SEMANTIC PREDICATE p(t) AS t");
        assert!(err.to_string().contains("not implemented"), "got: {err}");
    }

    fn create_type(sql: &str) -> SemanticType {
        match ddl(sql) {
            SemanticDdl::CreateType { ty, .. } => ty,
            other => panic!("expected CreateType, got {other:?}"),
        }
    }

    #[test]
    fn create_type_reads_or_replace_and_if_not_exists() {
        for (sql, expected) in [
            ("CREATE SEMANTIC TYPE T AS (x TEXT 'a')", OnExists::Fail),
            (
                "CREATE OR REPLACE SEMANTIC TYPE T AS (x TEXT 'a')",
                OnExists::Replace,
            ),
            (
                "create or replace semantic type T AS (x TEXT 'a')",
                OnExists::Replace,
            ),
            (
                "CREATE SEMANTIC TYPE IF NOT EXISTS T AS (x TEXT 'a')",
                OnExists::Skip,
            ),
        ] {
            match ddl(sql) {
                SemanticDdl::CreateType { ty, on_exists } => {
                    assert_eq!(ty.name, "T", "for `{sql}`");
                    assert_eq!(on_exists, expected, "for `{sql}`");
                }
                other => panic!("expected CreateType, got {other:?}"),
            }
        }
        for sql in [
            "CREATE OR REPLACE SEMANTIC TYPE IF NOT EXISTS T AS (x TEXT 'a')",
            "CREATE OR REPLACE SEMANTIC INDEX ON t(c)",
        ] {
            let err = parse_err(sql).to_string();
            assert!(err.contains("OR REPLACE"), "for `{sql}`: {err}");
        }
    }

    #[test]
    fn parses_the_meeting_facts_example() {
        let ty = create_type(
            "CREATE SEMANTIC TYPE MeetingFacts AS (\
               products  TEXT[]   'product names discussed in this meeting',\
               decisions TEXT[]   'concrete decisions that were made',\
               TOGETHER (\
                 launch_stage ONEOF(none, idea, planned, scheduled, shipped) \
                              'the furthest launch stage discussed',\
                 stage_quote  TEXT 'the transcript line that shows that stage'\
               )\
             )",
        );
        assert_eq!(ty.name, "MeetingFacts");
        let names: Vec<&str> = ty.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["products", "decisions", "launch_stage", "stage_quote"]
        );
        assert_eq!(ty.fields[0].ty, FieldType::List(Box::new(FieldType::Text)),);
        assert_eq!(
            ty.fields[2].ty,
            FieldType::OneOf(vec![
                "none".to_owned(),
                "idea".to_owned(),
                "planned".to_owned(),
                "scheduled".to_owned(),
                "shipped".to_owned(),
            ]),
        );
        assert_eq!(
            ty.together,
            vec![vec!["launch_stage".to_owned(), "stage_quote".to_owned()]],
        );
        assert!(!ty.version.is_empty());
    }

    #[test]
    fn parses_scalar_types_and_check_range() {
        let ty = create_type(
            "CREATE SEMANTIC TYPE T AS (\
               n INT 'a count',\
               ok BOOL 'a flag',\
               score REAL CHECK (0..1) 'a confidence',\
               level LEVEL(low, medium, high) 'a rank'\
             )",
        );
        assert_eq!(ty.fields[0].ty, FieldType::Int);
        assert_eq!(ty.fields[1].ty, FieldType::Bool);
        assert_eq!(
            ty.fields[2].ty,
            FieldType::RealBounded {
                min: OrderedF64(0.0),
                max: OrderedF64(1.0),
            },
        );
        assert_eq!(
            ty.fields[3].ty,
            FieldType::Level(vec![
                "low".to_owned(),
                "medium".to_owned(),
                "high".to_owned()
            ]),
        );
    }

    #[test]
    fn field_type_round_trips_through_display() {
        // parse_field_type must accept FieldType::to_string output.
        for ty in [
            FieldType::Text,
            FieldType::Int,
            FieldType::Bool,
            FieldType::Real,
            FieldType::RealBounded {
                min: OrderedF64(0.0),
                max: OrderedF64(1.0),
            },
            FieldType::OneOf(vec!["a".to_owned(), "b".to_owned()]),
            FieldType::Level(vec!["low".to_owned(), "high".to_owned()]),
            FieldType::List(Box::new(FieldType::Text)),
        ] {
            let rendered = ty.to_string();
            let mut parser = Parser::new(&GenericDialect {})
                .try_with_sql(&rendered)
                .unwrap();
            let parsed = parse_field_type(&mut parser).unwrap();
            assert_eq!(parsed, ty, "round-trip failed for `{rendered}`");
        }
    }

    #[test]
    fn duplicate_field_name_is_an_error() {
        let err = parse_err("CREATE SEMANTIC TYPE T AS (x TEXT 'a', x INT 'b')");
        assert!(
            err.to_string().contains("duplicate field name x"),
            "got: {err}"
        );
    }

    #[test]
    fn together_needs_at_least_two_members() {
        let err = parse_err("CREATE SEMANTIC TYPE T AS (TOGETHER (x TEXT 'a'))");
        assert!(err.to_string().contains("at least two"), "got: {err}");
    }

    #[test]
    fn nested_type_reference_is_deferred() {
        let err = parse_err("CREATE SEMANTIC TYPE T AS (sub OtherType 'a nested thing')");
        assert!(
            err.to_string().contains("nested semantic types"),
            "got: {err}"
        );
    }

    #[test]
    fn missing_doc_string_is_a_clear_error() {
        let err = parse_err("CREATE SEMANTIC TYPE T AS (x TEXT)");
        assert!(err.to_string().contains("doc string"), "got: {err}");
    }
}
