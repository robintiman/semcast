//! `$n` placeholders in extended-protocol statements.
//!
//! Bound values are written into the statement text as SQL literals before
//! it is planned, so a prepared statement runs exactly as its simple-
//! protocol twin would. That is what semantic syntax needs: `MEANS $1`,
//! `RELEVANCE TO $1` and `WITH RECALL $1` are read as literals by the text
//! rewrites in [`crate::sql`], and a `MEANS` condition is normalized and
//! keyed (the verdict store's `expr_id`) from its text. A bound condition
//! is keyed by its value, never by `$1`.
//!
//! Describing a statement before any value exists still needs a plan, so a
//! placeholder in a semantic position ([`Slot`]) stands in as a dummy
//! literal there, and ordinary placeholders stay for DataFusion to type.
//!
//! Every literal is built from a value checked against its type: numbers
//! must parse as numbers, everything else is single-quoted with `'`
//! doubled and spaced off its neighbours (neither semcast's dialect nor
//! Postgres's treats a backslash in a plain `'…'` as an escape, and a
//! space keeps a prefix like `E` or `U&` from attaching), so no bound value
//! can change the statement's shape. Placeholders are found by the
//! dialect's own tokenizer, so none inside a literal or comment is touched.

use chrono::{DateTime, FixedOffset, NaiveDate, NaiveDateTime, NaiveTime};
use pgwire::api::Type;
use pgwire::api::portal::Portal;
use pgwire::error::{ErrorInfo, PgWireError, PgWireResult};
use rust_decimal::Decimal;

use datafusion::sql::sqlparser::dialect::{Dialect, PostgreSqlDialect};
use datafusion::sql::sqlparser::tokenizer::{Token, Tokenizer};

use crate::sql::SemcastDialect;
use crate::sql::head::{byte_offset, line_offsets};

/// What a placeholder's position takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    /// Anywhere plain SQL allows a value; DataFusion types it.
    Ordinary,
    /// A semantic operand read as a string literal: `MEANS $1`,
    /// `RELEVANCE TO $1`.
    Text,
    /// A statement knob read as a number literal: `WITH RECALL $1`,
    /// `WITH CONFIDENCE $1`, `WITH SIMILARITY $1`.
    Number,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placeholder {
    /// Byte range of `$n` in the statement.
    pub start: usize,
    pub end: usize,
    /// `n`, 1-based.
    pub index: usize,
    pub slot: Slot,
}

/// Every `$n` placeholder token, in order, as `dialect` tokenizes `sql`;
/// `None` if it doesn't tokenize.
///
/// The parser's own tokenizer decides what is a placeholder, so a `$1`
/// inside any literal the dialect knows (`'…'`, `E'\'…'`, `Q'[…]'`,
/// `$tag$…$tag$`, comments) is never substituted: a hand-rolled scan that
/// disagreed with the parser about where a string ends would let a bound
/// value's quotes close it.
fn scan_with(dialect: &dyn Dialect, sql: &str) -> Option<Vec<Placeholder>> {
    let tokens = Tokenizer::new(dialect, sql).tokenize_with_location().ok()?;
    let offsets = line_offsets(sql);
    let mut found = Vec::new();
    // The two words before the current token, nearest first; any other
    // token clears them. Comments are whitespace to the tokenizer.
    let mut previous: [Option<String>; 2] = [None, None];
    // `MEANING OF ... FOR $1` takes its aspect as a string literal, but
    // `FOR` is also SQL's own (`SUBSTRING(x FROM 1 FOR $1)`): only the
    // `FOR` at the parenthesis depth of an open `MEANING OF` is the aspect.
    let mut depth = 0usize;
    let mut meaning_of: Option<usize> = None;
    let mut aspect_next = false;
    for token in &tokens {
        let aspect = std::mem::take(&mut aspect_next);
        let word = match &token.token {
            Token::Whitespace(_) => {
                aspect_next = aspect;
                continue;
            }
            Token::LParen => {
                depth += 1;
                None
            }
            Token::RParen => {
                depth = depth.saturating_sub(1);
                if meaning_of.is_some_and(|open| depth < open) {
                    meaning_of = None;
                }
                None
            }
            Token::Placeholder(text) => {
                if let Some(Ok(index @ 1..)) = text
                    .strip_prefix('$')
                    .filter(|n| n.bytes().all(|b| b.is_ascii_digit()))
                    .map(str::parse::<usize>)
                {
                    let start = byte_offset(
                        sql,
                        &offsets,
                        token.span.start.line,
                        token.span.start.column,
                    )?;
                    let end = start + text.len();
                    // The token must be exactly the text it came from.
                    if sql.get(start..end) != Some(text.as_str()) {
                        return None;
                    }
                    found.push(Placeholder {
                        start,
                        end,
                        index,
                        slot: if aspect {
                            Slot::Text
                        } else {
                            slot_after(&previous)
                        },
                    });
                }
                None
            }
            Token::Word(word) if word.quote_style.is_none() => {
                let word = word.value.to_ascii_uppercase();
                if word == "OF" && previous[0].as_deref() == Some("MEANING") {
                    meaning_of = Some(depth);
                } else if word == "FOR" && meaning_of == Some(depth) {
                    meaning_of = None;
                    aspect_next = true;
                }
                Some(word)
            }
            _ => None,
        };
        previous[1] = previous[0].take();
        previous[0] = word;
    }
    Some(found)
}

/// Every `$n` in `sql` as semcast's dialect reads it. A statement that
/// doesn't tokenize has none: it is passed through as written and fails
/// to parse.
pub fn scan(sql: &str) -> Vec<Placeholder> {
    scan_with(&SemcastDialect::default(), sql).unwrap_or_default()
}

/// Does the Postgres dialect find the same placeholders in `sql`? A catalog
/// query is re-tokenized by it (`super::pg_catalog`), and a dialect that
/// ends a string elsewhere (semcast reads `Q'[…]'` quotes, Postgres
/// doesn't) would see a bound literal break out of one.
pub fn postgres_agrees(sql: &str, placeholders: &[Placeholder]) -> bool {
    placeholders.is_empty()
        || scan_with(&PostgreSqlDialect {}, sql).is_some_and(|theirs| {
            theirs.len() == placeholders.len()
                && theirs
                    .iter()
                    .zip(placeholders)
                    .all(|(a, b)| (a.start, a.end) == (b.start, b.end))
        })
}

fn slot_after(previous: &[Option<String>; 2]) -> Slot {
    match (previous[0].as_deref(), previous[1].as_deref()) {
        (Some("MEANS"), _) | (Some("TO"), Some("RELEVANCE")) => Slot::Text,
        (Some("RECALL" | "CONFIDENCE" | "SIMILARITY"), Some("WITH")) => Slot::Number,
        _ => Slot::Ordinary,
    }
}

/// The number of parameters a statement takes: its highest `$n`.
pub fn count(placeholders: &[Placeholder]) -> usize {
    placeholders.iter().map(|p| p.index).max().unwrap_or(0)
}

/// `sql` with each placeholder replaced by `literal(placeholder)`, or kept
/// when that is `None`.
pub fn substitute(
    sql: &str,
    placeholders: &[Placeholder],
    mut literal: impl FnMut(&Placeholder) -> Option<String>,
) -> String {
    let mut out = String::with_capacity(sql.len());
    let mut last = 0;
    for placeholder in placeholders {
        out.push_str(&sql[last..placeholder.start]);
        match literal(placeholder) {
            // Spaced, so a literal can't fuse with its neighbours (`-$1`
            // with a negative value must not become a `--` comment).
            Some(text) => {
                out.push(' ');
                out.push_str(&text);
                out.push(' ');
            }
            None => out.push_str(&sql[placeholder.start..placeholder.end]),
        }
        last = placeholder.end;
    }
    out.push_str(&sql[last..]);
    out
}

/// The statement to plan when describing: semantic placeholders become
/// harmless literals, ordinary ones stay for DataFusion to type.
pub fn for_describe(sql: &str, placeholders: &[Placeholder]) -> String {
    substitute(sql, placeholders, |p| match p.slot {
        Slot::Ordinary => None,
        Slot::Text => Some("'?'".to_owned()),
        Slot::Number => Some("0.5".to_owned()),
    })
}

/// Parameter `index` (0-based) of `portal`, as the text Postgres would
/// print for it, or `None` for NULL. Binary values are decoded by `ty`.
pub fn value_text<S: Clone>(
    portal: &Portal<S>,
    index: usize,
    ty: &Type,
) -> PgWireResult<Option<String>> {
    let Some(raw) = portal.parameters.get(index) else {
        return Err(user_error(format!(
            "parameter ${} was not bound",
            index + 1
        )));
    };
    let Some(raw) = raw else {
        return Ok(None);
    };
    if !portal.parameter_format.is_binary(index) {
        return String::from_utf8(raw.to_vec())
            .map(Some)
            .map_err(|_| user_error(format!("parameter ${} is not valid UTF-8", index + 1)));
    }
    let text = match *ty {
        Type::BOOL => portal.parameter::<bool>(index, ty)?.map(|v| v.to_string()),
        Type::INT2 => portal.parameter::<i16>(index, ty)?.map(|v| v.to_string()),
        Type::INT4 => portal.parameter::<i32>(index, ty)?.map(|v| v.to_string()),
        Type::INT8 => portal.parameter::<i64>(index, ty)?.map(|v| v.to_string()),
        Type::OID => portal.parameter::<u32>(index, ty)?.map(|v| v.to_string()),
        Type::FLOAT4 => portal.parameter::<f32>(index, ty)?.map(float_text),
        Type::FLOAT8 => portal.parameter::<f64>(index, ty)?.map(float_text),
        Type::NUMERIC => portal
            .parameter::<Decimal>(index, ty)?
            .map(|v| v.to_string()),
        Type::DATE => portal
            .parameter::<NaiveDate>(index, ty)?
            .map(|v| v.to_string()),
        Type::TIME => portal
            .parameter::<NaiveTime>(index, ty)?
            .map(|v| v.to_string()),
        Type::TIMESTAMP => portal
            .parameter::<NaiveDateTime>(index, ty)?
            .map(|v| v.to_string()),
        Type::TIMESTAMPTZ => portal
            .parameter::<DateTime<FixedOffset>>(index, ty)?
            .map(|v| v.to_rfc3339()),
        Type::TEXT | Type::VARCHAR | Type::BPCHAR | Type::NAME | Type::UNKNOWN => {
            portal.parameter::<String>(index, ty)?
        }
        _ => {
            return Err(user_error(format!(
                "parameter ${}: binary {} values are not supported; send it as text",
                index + 1,
                ty.name()
            )));
        }
    };
    Ok(text)
}

/// Rust prints `inf`/`NaN`; Postgres reads `Infinity`/`NaN`.
fn float_text(v: impl Into<f64>) -> String {
    let v: f64 = v.into();
    if v.is_nan() {
        "NaN".to_owned()
    } else if v.is_infinite() {
        if v > 0.0 { "Infinity" } else { "-Infinity" }.to_owned()
    } else {
        v.to_string()
    }
}

/// `value` (Postgres text form, `None` for NULL) as a SQL literal for a
/// placeholder in `slot` whose type is `ty`.
pub fn literal(value: Option<&str>, ty: &Type, slot: Slot, index: usize) -> PgWireResult<String> {
    let Some(value) = value else {
        return match slot {
            Slot::Ordinary => Ok("NULL".to_owned()),
            _ => Err(user_error(format!(
                "parameter ${index} is NULL where semcast needs a value"
            ))),
        };
    };
    match slot {
        Slot::Text => return Ok(quote(value)),
        Slot::Number => {
            return number(value).ok_or_else(|| {
                user_error(format!(
                    "parameter ${index} must be a number, got {value:?}"
                ))
            });
        }
        Slot::Ordinary => {}
    }
    let bad = |what: &str| {
        user_error(format!(
            "parameter ${index} is not a valid {what}: {value:?}"
        ))
    };
    Ok(match *ty {
        Type::INT2 | Type::INT4 | Type::INT8 | Type::OID | Type::NUMERIC => {
            parenthesized(number(value).ok_or_else(|| bad(ty.name()))?)
        }
        Type::FLOAT4 | Type::FLOAT8 => match number(value) {
            Some(n) => parenthesized(n),
            None => match value.trim().to_ascii_lowercase().as_str() {
                "nan" | "infinity" | "+infinity" | "-infinity" | "inf" | "-inf" => {
                    format!("CAST({} AS DOUBLE)", quote(value.trim()))
                }
                _ => return Err(bad(ty.name())),
            },
        },
        Type::BOOL => match value.trim().to_ascii_lowercase().as_str() {
            "t" | "true" | "y" | "yes" | "on" | "1" => "true".to_owned(),
            "f" | "false" | "n" | "no" | "off" | "0" => "false".to_owned(),
            _ => return Err(bad("boolean")),
        },
        Type::DATE => format!("DATE {}", quote(value)),
        Type::TIMESTAMP => format!("TIMESTAMP {}", quote(value)),
        Type::TIMESTAMPTZ => format!("CAST({} AS TIMESTAMP WITH TIME ZONE)", quote(value)),
        Type::TIME => format!("CAST({} AS TIME)", quote(value)),
        _ => quote(value),
    })
}

/// A single-quoted SQL string literal.
pub fn quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}

/// `value` as a bare numeric literal, if it is one: optional sign, digits
/// with at most one point, optional exponent. Nothing else gets through.
fn number(value: &str) -> Option<String> {
    let value = value.trim();
    let body = value.strip_prefix(['+', '-']).unwrap_or(value);
    let (mantissa, exponent) = match body.find(['e', 'E']) {
        Some(at) => (&body[..at], Some(&body[at + 1..])),
        None => (body, None),
    };
    let digits = mantissa.chars().filter(char::is_ascii_digit).count();
    let points = mantissa.chars().filter(|&c| c == '.').count();
    let mantissa_ok =
        digits > 0 && points <= 1 && mantissa.chars().all(|c| c.is_ascii_digit() || c == '.');
    let exponent_ok = exponent.is_none_or(|e| {
        let e = e.strip_prefix(['+', '-']).unwrap_or(e);
        !e.is_empty() && e.chars().all(|c| c.is_ascii_digit())
    });
    (mantissa_ok && exponent_ok).then(|| value.trim_start_matches('+').to_owned())
}

fn parenthesized(number: String) -> String {
    if number.starts_with('-') {
        format!("({number})")
    } else {
        number
    }
}

pub fn user_error(message: String) -> PgWireError {
    PgWireError::UserError(Box::new(ErrorInfo::new(
        "ERROR".to_owned(),
        "22023".to_owned(),
        message,
    )))
}

/// A Postgres type for a DataFusion parameter type; `None` (DataFusion
/// can't tell) reads as text, as Postgres does for an untyped parameter.
pub fn pg_type(datatype: Option<&datafusion::arrow::datatypes::DataType>) -> Type {
    datatype.map_or(Type::TEXT, super::encode::pg_type)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slots(sql: &str) -> Vec<(usize, Slot)> {
        scan(sql).into_iter().map(|p| (p.index, p.slot)).collect()
    }

    #[test]
    fn placeholders_are_found_outside_quotes_and_comments() {
        assert_eq!(
            slots("SELECT '$1', \"$2\", $3 -- $4\n /* $5 */ FROM t WHERE a = $6"),
            vec![(3, Slot::Ordinary), (6, Slot::Ordinary)],
        );
        assert_eq!(slots("SELECT $q$ $1 $q$, $2"), vec![(2, Slot::Ordinary)]);
        // `$` inside an identifier is part of it.
        assert_eq!(slots("SELECT a$1 FROM t"), vec![]);
    }

    #[test]
    fn semantic_positions_are_told_apart() {
        assert_eq!(
            slots(
                "SELECT id FROM t WHERE body means $1 AND id > $2 \
                 ORDER BY body RELEVANCE TO $3 WITH RECALL $4 WITH CONFIDENCE $5"
            ),
            vec![
                (1, Slot::Text),
                (2, Slot::Ordinary),
                (3, Slot::Text),
                (4, Slot::Number),
                (5, Slot::Number),
            ],
        );
        // A comment between the operator and the operand changes nothing.
        assert_eq!(slots("x MEANS /* why */ $1"), vec![(1, Slot::Text)]);
        // `MEANING OF`'s aspect is text; SQL's own `FOR` is not.
        assert_eq!(
            slots(
                "SELECT count(*) FROM t GROUP BY MEANING OF substring(body FROM 1 FOR $1) \
                 FOR /* aspect */ $2"
            ),
            vec![(1, Slot::Ordinary), (2, Slot::Text)],
        );
        // `TO` alone is not `RELEVANCE TO`.
        assert_eq!(
            slots("SELECT CAST($1 AS INT) TO $2"),
            vec![(1, Slot::Ordinary), (2, Slot::Ordinary)]
        );
    }

    #[test]
    fn substitution_spaces_literals_and_keeps_the_rest() {
        let sql = "SELECT 1-$1 WHERE x MEANS $2";
        let placeholders = scan(sql);
        let bound = substitute(sql, &placeholders, |p| match p.index {
            1 => Some("(-5)".to_owned()),
            _ => None,
        });
        assert_eq!(bound, "SELECT 1- (-5)  WHERE x MEANS $2");
        assert_eq!(
            for_describe(sql, &placeholders),
            "SELECT 1-$1 WHERE x MEANS  '?' "
        );
    }

    #[test]
    fn literals_cannot_change_the_statement() {
        let text = literal(
            Some("it's'; DROP TABLE t; --"),
            &Type::TEXT,
            Slot::Ordinary,
            1,
        );
        assert_eq!(text.unwrap(), "'it''s''; DROP TABLE t; --'");
        assert!(literal(Some("1; DROP TABLE t"), &Type::INT8, Slot::Ordinary, 1).is_err());
        assert!(literal(Some("0.9 --"), &Type::TEXT, Slot::Number, 1).is_err());
        assert_eq!(
            literal(Some("-5"), &Type::INT8, Slot::Ordinary, 1).unwrap(),
            "(-5)"
        );
        assert_eq!(
            literal(Some("0.9"), &Type::TEXT, Slot::Number, 1).unwrap(),
            "0.9"
        );
        assert_eq!(
            literal(Some("1e3"), &Type::FLOAT8, Slot::Ordinary, 1).unwrap(),
            "1e3"
        );
        assert_eq!(
            literal(Some("NaN"), &Type::FLOAT8, Slot::Ordinary, 1).unwrap(),
            "CAST('NaN' AS DOUBLE)"
        );
        // A semantic operand is a string whatever the declared type.
        assert_eq!(
            literal(Some("42"), &Type::INT4, Slot::Text, 1).unwrap(),
            "'42'"
        );
        assert_eq!(
            literal(None, &Type::TEXT, Slot::Ordinary, 1).unwrap(),
            "NULL"
        );
        assert!(literal(None, &Type::TEXT, Slot::Text, 1).is_err());
        assert_eq!(
            literal(Some("2024-01-02"), &Type::DATE, Slot::Ordinary, 1).unwrap(),
            "DATE '2024-01-02'"
        );
        assert_eq!(
            literal(Some("yes"), &Type::BOOL, Slot::Ordinary, 1).unwrap(),
            "true"
        );
    }

    /// Placeholders the dialect reads as part of a literal or comment are
    /// left alone, wherever a naive quote scan would lose track.
    #[test]
    fn placeholders_inside_dialect_literals_are_not_placeholders() {
        for sql in [
            r"SELECT E'\'$1'",
            "SELECT Q'[it's $1]'",
            "SELECT $q$ it's $1 $q$",
            "SELECT U&'$1'",
            "SELECT X'$1'",
            "SELECT 1 /* nested /* $1 */ $1 */",
            "SELECT 1 -- $1",
        ] {
            assert_eq!(slots(sql), vec![], "{sql}");
        }
        // After an escaped quote the string really ends where the dialect
        // says, and the placeholder after it is found.
        assert_eq!(slots(r"SELECT E'it\'s', $1"), vec![(1, Slot::Ordinary)]);
        // `$10` is its own placeholder, not `$1` followed by `0`.
        let found = scan("SELECT $10, $1");
        assert_eq!(
            found.iter().map(|p| p.index).collect::<Vec<_>>(),
            vec![10, 1]
        );
        assert_eq!(
            substitute("SELECT $10, $1", &found, |p| Some(p.index.to_string())),
            "SELECT  10 ,  1 "
        );
        // Multibyte text earlier on the line doesn't shift the offsets.
        let sql = "SELECT 'åäö', $1";
        let found = scan(sql);
        assert_eq!(&sql[found[0].start..found[0].end], "$1");
    }

    /// The bound statement tokenizes as the template did, with exactly one
    /// string literal where each placeholder was, whatever the value.
    #[test]
    fn bound_values_stay_one_literal() {
        use datafusion::sql::sqlparser::dialect::Dialect;
        let hostile = [
            "x' ; DROP TABLE t; --",
            r"\",
            r"\'",
            "'",
            "''",
            "$$; DROP TABLE t; $$",
            "$1",
            "/* ",
            "*/",
            "-- ",
            "U&'\\0041'",
            "E'\\''",
            "a\0b",
            "]' ; DROP TABLE t; --",
            "\u{2028}\n\r'",
        ];
        let template = "SELECT $1, E'a\\'b', $2 FROM t WHERE x MEANS $3";
        let placeholders = scan(template);
        assert_eq!(placeholders.len(), 3);
        let dialects: [&dyn Dialect; 2] = [&SemcastDialect::default(), &PostgreSqlDialect {}];
        for value in hostile {
            let bound = substitute(template, &placeholders, |p| {
                Some(literal(Some(value), &Type::TEXT, p.slot, p.index).unwrap())
            });
            for dialect in dialects {
                let tokens: Vec<Token> = Tokenizer::new(dialect, &bound)
                    .tokenize()
                    .unwrap()
                    .into_iter()
                    .filter(|t| !matches!(t, Token::Whitespace(_)))
                    .collect();
                let strings: Vec<&Token> = tokens
                    .iter()
                    .filter(|t| matches!(t, Token::SingleQuotedString(_)))
                    .collect();
                assert_eq!(
                    strings,
                    vec![
                        &Token::SingleQuotedString(value.to_owned()),
                        &Token::SingleQuotedString(value.to_owned()),
                        &Token::SingleQuotedString(value.to_owned()),
                    ],
                    "{dialect:?} {bound}"
                );
                assert!(!tokens.contains(&Token::SemiColon), "{bound}");
            }
        }
    }

    #[test]
    fn hostile_numbers_are_refused() {
        for value in [
            "1; DROP TABLE t",
            "0x10",
            "1 2",
            "--1",
            "1e",
            "",
            "-",
            ".",
            "1.2.3",
            "1/*",
            "Infinity",
            "NaN",
        ] {
            assert!(
                literal(Some(value), &Type::INT8, Slot::Ordinary, 1).is_err(),
                "{value}"
            );
            assert!(
                literal(Some(value), &Type::TEXT, Slot::Number, 1).is_err(),
                "{value}"
            );
        }
        assert_eq!(
            literal(Some(" +7 "), &Type::INT4, Slot::Ordinary, 1).unwrap(),
            "7"
        );
        assert_eq!(
            literal(Some("1e5"), &Type::NUMERIC, Slot::Ordinary, 1).unwrap(),
            "1e5"
        );
        assert_eq!(
            literal(Some("-Infinity"), &Type::FLOAT8, Slot::Ordinary, 1).unwrap(),
            "CAST('-Infinity' AS DOUBLE)"
        );
        assert!(literal(Some("NaN; --"), &Type::FLOAT8, Slot::Ordinary, 1).is_err());
    }

    #[test]
    fn dialects_must_agree_on_placeholders() {
        let sql = "SELECT relname FROM pg_class WHERE relname = $1";
        assert!(postgres_agrees(sql, &scan(sql)));
        // Semcast reads `Q'[']'` as one string; Postgres reads `Q`, `'['`,
        // `]` and then a string running through `$1`.
        let sql = "SELECT Q'[']', $1, 'x' FROM pg_class --'";
        let found = scan(sql);
        assert_eq!(found.len(), 1);
        assert!(!postgres_agrees(sql, &found));
    }
}
