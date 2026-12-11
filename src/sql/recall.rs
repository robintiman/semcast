//! Trailing `WITH <knob> <value>` clauses — statement-level syntax.
//!
//! The dialect can't carry these: infix `MEANS` desugars to a function call,
//! and a recall target rides the whole statement, not one expression. So they
//! are consumed after the statement, off the same parser
//! ([`crate::sql::statement`]). [`crate::sql`] threads each value back into
//! the calls it governs.
//!
//! Three knobs today, all fractions in `(0, 1]`: `WITH RECALL` calibrates the
//! index pre-filter under a `MEANS`, `WITH CONFIDENCE` turns that target into
//! a certified lower bound rather than a point estimate, and `WITH SIMILARITY`
//! sets how alike two documents must be to count as duplicates under a
//! `SEMANTIC DISTINCT ON`. `WITH MAX_ERROR_RATIO r`, in `[0, 1]`, caps the
//! share of rows an operator's model calls may fail before the statement
//! does ([`crate::physical::errors`]). Two more are caps on spend: `WITH
//! MAX_CALLS n` and `WITH MAX_COST '$x'` bound what the statement may spend
//! on model calls ([`crate::model::cap`]).
//!
//! The clauses are cut off the statement's text before it is parsed
//! ([`split_trailing_clauses`]): left in place, sqlparser reads the `WITH`
//! after a `GROUP BY` as the start of `WITH ROLLUP` and fails, and semantic
//! DDL has no parse of its own to leave them to.

use datafusion::error::DataFusionError;
use datafusion::sql::sqlparser::dialect::Dialect;
use datafusion::sql::sqlparser::keywords::Keyword;
use datafusion::sql::sqlparser::parser::Parser;
use datafusion::sql::sqlparser::tokenizer::{Location, Token, Tokenizer};

/// The trailing knobs a statement carried.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TrailingClauses {
    /// `WITH RECALL <f>` — calibration target for the index pre-filter.
    pub recall: Option<f64>,
    /// `WITH CONFIDENCE <f>` — certify the recall target at this confidence
    /// instead of estimating it. Needs a `RECALL` to certify.
    pub confidence: Option<f64>,
    /// `WITH SIMILARITY <f>` — the duplicate threshold for a semantic dedupe.
    pub similarity: Option<f64>,
    /// `WITH MAX_CALLS <n>` and `WITH MAX_COST '<$x>'` — hard caps on what
    /// the statement may spend on model calls.
    pub caps: crate::model::QueryCaps,
    /// `WITH MAX_ERROR_RATIO <f>` — fail once more than this share of an
    /// operator's rows fail, in `[0, 1]`.
    pub max_error_ratio: Option<f64>,
}

impl TrailingClauses {
    /// Whether any knob was given.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// These clauses and `other`'s together; a knob both give is an error.
    pub fn merge(self, other: TrailingClauses) -> crate::Result<TrailingClauses> {
        fn one<T>(a: Option<T>, b: Option<T>, knob: &str) -> crate::Result<Option<T>> {
            match (a, b) {
                (Some(_), Some(_)) => Err(plan_error(format!("WITH {knob} given twice"))),
                (a, b) => Ok(a.or(b)),
            }
        }
        Ok(TrailingClauses {
            recall: one(self.recall, other.recall, "RECALL")?,
            confidence: one(self.confidence, other.confidence, "CONFIDENCE")?,
            similarity: one(self.similarity, other.similarity, "SIMILARITY")?,
            caps: crate::model::QueryCaps {
                max_calls: one(self.caps.max_calls, other.caps.max_calls, "MAX_CALLS")?,
                max_cost_usd: one(self.caps.max_cost_usd, other.caps.max_cost_usd, "MAX_COST")?,
            },
            max_error_ratio: one(
                self.max_error_ratio,
                other.max_error_ratio,
                "MAX_ERROR_RATIO",
            )?,
        })
    }
}

/// The knobs a trailing `WITH` may name.
const KNOBS: [&str; 6] = [
    "recall",
    "confidence",
    "similarity",
    "max_calls",
    "max_cost",
    "max_error_ratio",
];

/// Cut the trailing `WITH <knob> <value>` clauses off `query`, token by
/// token, and parse them: the statement text before them, and what they
/// say. A run is recognized only at the very end (before an optional `;`)
/// and only for the known knobs, so a CTE's `WITH`, or a `WITH ROLLUP`,
/// is never touched. Text the tokenizer can't read is returned whole, for
/// the statement parser to report.
pub fn split_trailing_clauses(
    query: &str,
    dialect: &dyn Dialect,
) -> crate::Result<(String, TrailingClauses)> {
    let Ok(tokens) = Tokenizer::new(dialect, query).tokenize_with_location() else {
        return Ok((query.to_owned(), TrailingClauses::default()));
    };
    let significant: Vec<usize> = (0..tokens.len())
        .filter(|&i| !matches!(tokens[i].token, Token::Whitespace(_) | Token::EOF))
        .collect();
    let mut end = significant.len();
    while end > 0 && tokens[significant[end - 1]].token == Token::SemiColon {
        end -= 1;
    }
    let word = |at: usize, wanted: &[&str]| match &tokens[significant[at]].token {
        Token::Word(word) if word.quote_style.is_none() => {
            wanted.iter().any(|w| word.value.eq_ignore_ascii_case(w))
        }
        _ => false,
    };
    let mut cut = None;
    // `<value>` is a number, a string, or a negative number (an error the
    // clause parser words).
    while let Some(value) = end.checked_sub(1) {
        let value_start = match &tokens[significant[value]].token {
            Token::Number(..)
                if value > 0 && tokens[significant[value - 1]].token == Token::Minus =>
            {
                value - 1
            }
            Token::Number(..) | Token::SingleQuotedString(_) => value,
            _ => break,
        };
        if value_start < 2 || !word(value_start - 1, &KNOBS) || !word(value_start - 2, &["with"]) {
            break;
        }
        end = value_start - 2;
        cut = Some(end);
    }
    let Some(cut) = cut else {
        return Ok((query.to_owned(), TrailingClauses::default()));
    };
    // Nothing before the clauses: leave it to the statement parser to say so.
    if cut == 0 {
        return Ok((query.to_owned(), TrailingClauses::default()));
    }
    let offset = byte_offset(query, tokens[significant[cut]].span.start);
    let mut parser = Parser::new(dialect)
        .try_with_sql(&query[offset..])
        .map_err(|error| plan_error(error.to_string()))?;
    let clauses = trailing_clauses(&mut parser)?;
    Ok((query[..offset].to_owned(), clauses))
}

/// The byte offset of a tokenizer location (1-based line and character
/// column) in `text`.
fn byte_offset(text: &str, at: Location) -> usize {
    let (mut line, mut column) = (1, 1);
    for (offset, ch) in text.char_indices() {
        if line == at.line && column == at.column {
            return offset;
        }
        if ch == '\n' {
            line += 1;
            column = 1;
        } else {
            column += 1;
        }
    }
    text.len()
}

/// Consume any trailing `WITH <knob> <value>` clauses, then the end of the
/// statement. Called with the parser left where the statement parse stopped.
pub(crate) fn trailing_clauses(parser: &mut Parser) -> crate::Result<TrailingClauses> {
    // The statement parse stops before a trailing WITH — only the
    // multi-statement loop of `Parser::parse_sql` would reject it. Loop, so
    // a statement can carry more than one knob.
    let mut clauses = TrailingClauses::default();
    while parser.parse_keyword(Keyword::WITH) {
        let knob = match parser.next_token().token {
            Token::Word(word) => word.value.to_lowercase(),
            other => {
                return Err(plan_error(format!("{EXPECTED_KNOB}, got {other}")));
            }
        };
        let twice = || plan_error(format!("WITH {} given twice", knob.to_uppercase()));
        match knob.as_str() {
            "max_calls" => {
                if clauses.caps.max_calls.is_some() {
                    return Err(twice());
                }
                clauses.caps.max_calls = Some(parse_max_calls(parser)?);
                continue;
            }
            "max_cost" => {
                if clauses.caps.max_cost_usd.is_some() {
                    return Err(twice());
                }
                clauses.caps.max_cost_usd = Some(parse_max_cost(parser)?);
                continue;
            }
            "max_error_ratio" => {
                if clauses.max_error_ratio.is_some() {
                    return Err(twice());
                }
                clauses.max_error_ratio = Some(parse_ratio(parser)?);
                continue;
            }
            _ => {}
        }
        let slot = match knob.as_str() {
            "recall" => &mut clauses.recall,
            "confidence" => &mut clauses.confidence,
            "similarity" => &mut clauses.similarity,
            other => {
                return Err(plan_error(format!("{EXPECTED_KNOB}, got {other}")));
            }
        };
        if slot.is_some() {
            return Err(twice());
        }
        *slot = Some(parse_fraction(parser, &knob.to_uppercase())?);
    }

    let _ = parser.consume_token(&Token::SemiColon);
    parser
        .expect_token(&Token::EOF)
        .map_err(|e| plan_error(format!("unexpected trailing input: {e}")))?;
    Ok(clauses)
}

const EXPECTED_KNOB: &str = "expected RECALL, CONFIDENCE, SIMILARITY, MAX_CALLS, MAX_COST or \
                             MAX_ERROR_RATIO after trailing WITH";

/// A share of failed rows in `[0, 1]`: 0 fails on any failure, 1 never.
fn parse_ratio(parser: &mut Parser) -> crate::Result<f64> {
    let ratio = match parser.next_token().token {
        Token::Number(number, _) => number.parse::<f64>().map_err(|e| {
            plan_error(format!(
                "WITH MAX_ERROR_RATIO expects a number, got {number}: {e}"
            ))
        })?,
        other => {
            return Err(plan_error(format!(
                "WITH MAX_ERROR_RATIO expects a number in [0, 1], got {other}"
            )));
        }
    };
    if !(0.0..=1.0).contains(&ratio) {
        return Err(plan_error(format!(
            "WITH MAX_ERROR_RATIO must be in [0, 1], got {ratio}"
        )));
    }
    Ok(ratio)
}

/// `MAX_CALLS` is a whole number of calls; 0 answers from the store only.
fn parse_max_calls(parser: &mut Parser) -> crate::Result<u64> {
    match parser.next_token().token {
        Token::Number(number, _) => number.parse::<u64>().map_err(|_| {
            plan_error(format!(
                "WITH MAX_CALLS expects a whole number of calls, got {number}"
            ))
        }),
        other => Err(plan_error(format!(
            "WITH MAX_CALLS expects a whole number of calls, got {other}"
        ))),
    }
}

/// `MAX_COST` is US dollars: `'$0.50'`, `'0.50'` or `0.50`.
fn parse_max_cost(parser: &mut Parser) -> crate::Result<f64> {
    let token = parser.next_token().token;
    let text = match &token {
        Token::Number(number, _) => number.clone(),
        Token::SingleQuotedString(text) => text.trim().trim_start_matches('$').trim().to_owned(),
        _ => String::new(),
    };
    match text.parse::<f64>() {
        Ok(usd) if usd.is_finite() && usd >= 0.0 => Ok(usd),
        _ => Err(plan_error(format!(
            "WITH MAX_COST expects a dollar amount such as '$5.00', got {token}"
        ))),
    }
}

/// Every knob is a fraction in `(0, 1]`; neither zero nor "more than all"
/// means anything for a recall target, a confidence level, or a similarity
/// threshold.
fn parse_fraction(parser: &mut Parser, knob: &str) -> crate::Result<f64> {
    let target = match parser.next_token().token {
        Token::Number(number, _) => number
            .parse::<f64>()
            .map_err(|e| plan_error(format!("WITH {knob} expects a number, got {number}: {e}")))?,
        other => {
            return Err(plan_error(format!(
                "WITH {knob} expects a number in (0, 1], got {other}"
            )));
        }
    };
    if !(target > 0.0 && target <= 1.0) {
        return Err(plan_error(format!(
            "WITH {knob} must be in (0, 1], got {target}"
        )));
    }
    Ok(target)
}

fn plan_error(message: String) -> crate::SemcastError {
    crate::SemcastError::DataFusion(DataFusionError::Plan(message))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sql::statement::parse_statement_with_recall;
    use datafusion::sql::parser::Statement;

    fn recall_of(query: &str) -> Option<f64> {
        parse_statement_with_recall(query).unwrap().1.recall
    }

    fn similarity_of(query: &str) -> Option<f64> {
        parse_statement_with_recall(query).unwrap().1.similarity
    }

    fn error_of(query: &str) -> String {
        parse_statement_with_recall(query).unwrap_err().to_string()
    }

    #[test]
    fn parses_max_error_ratio_including_zero() {
        let ratio = |q: &str| parse_statement_with_recall(q).unwrap().1.max_error_ratio;
        assert_eq!(ratio("SELECT 1 WITH MAX_ERROR_RATIO 0.1"), Some(0.1));
        assert_eq!(ratio("SELECT 1 with max_error_ratio 0"), Some(0.0));
        assert_eq!(
            ratio("SELECT 1 WITH RECALL 0.9 WITH MAX_ERROR_RATIO 1"),
            Some(1.0)
        );
        assert_eq!(
            ratio("SELECT a, count(*) FROM t GROUP BY a WITH MAX_ERROR_RATIO 0.2"),
            Some(0.2)
        );
        assert!(error_of("SELECT 1 WITH MAX_ERROR_RATIO 1.5").contains("[0, 1]"));
        assert!(error_of("SELECT 1 WITH MAX_ERROR_RATIO -0.1").contains("expects a number"));
    }

    #[test]
    fn statement_without_clause_parses_as_before() {
        assert_eq!(recall_of("SELECT 1"), None);
        assert_eq!(recall_of("SELECT 1;"), None);
    }

    #[test]
    fn parses_trailing_with_recall() {
        assert_eq!(
            recall_of("SELECT * FROM t WHERE x MEANS 'c' WITH RECALL 0.9"),
            Some(0.9),
        );
    }

    #[test]
    fn is_case_insensitive_and_tolerates_whitespace_and_semicolon() {
        assert_eq!(recall_of("SELECT 1  with   Recall 0.75 ;"), Some(0.75));
    }

    #[test]
    fn recall_one_is_allowed() {
        assert_eq!(recall_of("SELECT 1 WITH RECALL 1"), Some(1.0));
    }

    #[test]
    fn works_under_explain() {
        let (statement, clauses) =
            parse_statement_with_recall("EXPLAIN SELECT 1 WITH RECALL 0.9").unwrap();
        assert!(matches!(statement, Statement::Explain(_)));
        assert_eq!(clauses.recall, Some(0.9));
    }

    #[test]
    fn parses_create_external_table() {
        let (statement, clauses) = parse_statement_with_recall(
            "CREATE EXTERNAL TABLE t STORED AS CSV LOCATION '/data/t.csv'",
        )
        .unwrap();
        assert!(matches!(statement, Statement::CreateExternalTable(_)));
        assert_eq!(clauses, TrailingClauses::default());
    }

    #[test]
    fn clause_inside_a_string_literal_is_not_the_clause() {
        assert_eq!(
            recall_of("SELECT * FROM t WHERE x MEANS 'says WITH RECALL 0.9'"),
            None,
        );
    }

    #[test]
    fn leading_with_cte_is_still_a_cte() {
        assert_eq!(
            recall_of("WITH c AS (SELECT 1 AS x) SELECT x FROM c WITH RECALL 0.5"),
            Some(0.5),
        );
    }

    #[test]
    fn out_of_range_targets_are_rejected() {
        for query in [
            "SELECT 1 WITH RECALL 0",
            "SELECT 1 WITH RECALL 0.0",
            "SELECT 1 WITH RECALL 1.5",
        ] {
            let message = error_of(query);
            assert!(message.contains("(0, 1]"), "got: {message}");
        }
    }

    #[test]
    fn negative_and_non_numeric_targets_are_clear_errors() {
        let message = error_of("SELECT 1 WITH RECALL -0.9");
        assert!(message.contains("expects a number"), "got: {message}");
        let message = error_of("SELECT 1 WITH RECALL high");
        assert!(message.contains("expects a number"), "got: {message}");
        let message = error_of("SELECT 1 WITH RECALL");
        assert!(message.contains("expects a number"), "got: {message}");
    }

    #[test]
    fn trailing_garbage_is_rejected() {
        let message = error_of("SELECT 1 WITH RECALL 0.9 garbage");
        assert!(message.contains("trailing input"), "got: {message}");
        let message = error_of("SELECT 1; SELECT 2");
        assert!(message.contains("trailing input"), "got: {message}");
    }

    #[test]
    fn trailing_with_that_is_not_a_known_knob_is_rejected() {
        let message = error_of("SELECT 1 WITH options");
        assert!(
            message.contains(
                "expected RECALL, CONFIDENCE, SIMILARITY, MAX_CALLS, MAX_COST or MAX_ERROR_RATIO"
            ),
            "got: {message}"
        );
    }

    #[test]
    fn parses_trailing_with_confidence() {
        let clauses = parse_statement_with_recall(
            "SELECT * FROM t WHERE x MEANS 'c' WITH RECALL 0.9 WITH CONFIDENCE 0.95",
        )
        .unwrap()
        .1;
        assert_eq!(clauses.recall, Some(0.9));
        assert_eq!(clauses.confidence, Some(0.95));
    }

    #[test]
    fn confidence_shares_the_range_check() {
        assert!(error_of("SELECT 1 WITH CONFIDENCE 0").contains("must be in (0, 1]"));
        assert!(error_of("SELECT 1 WITH CONFIDENCE 1.5").contains("must be in (0, 1]"));
    }

    #[test]
    fn parses_trailing_with_similarity() {
        assert_eq!(similarity_of("SELECT 1 WITH SIMILARITY 0.85"), Some(0.85));
        assert_eq!(similarity_of("select 1 with similarity 0.5;"), Some(0.5));
        assert_eq!(similarity_of("SELECT 1"), None);
    }

    #[test]
    fn similarity_shares_the_range_check() {
        assert!(error_of("SELECT 1 WITH SIMILARITY 0").contains("must be in (0, 1]"));
        assert!(error_of("SELECT 1 WITH SIMILARITY 1.5").contains("must be in (0, 1]"));
        assert!(error_of("SELECT 1 WITH SIMILARITY high").contains("expects a number"));
    }

    /// Both knobs can ride one statement — a dedupe over a filtered scan
    /// wants a threshold *and* a recall target.
    #[test]
    fn knobs_compose() {
        let clauses = parse_statement_with_recall("SELECT 1 WITH RECALL 0.9 WITH SIMILARITY 0.8")
            .unwrap()
            .1;
        assert_eq!(clauses.recall, Some(0.9));
        assert_eq!(clauses.similarity, Some(0.8));
    }

    #[test]
    fn the_same_knob_twice_is_rejected() {
        let message = error_of("SELECT 1 WITH RECALL 0.9 WITH RECALL 0.8");
        assert!(message.contains("given twice"), "got: {message}");
    }

    #[test]
    fn parses_caps_in_any_order_beside_recall() {
        for query in [
            "SELECT 1 WITH MAX_CALLS 10 WITH RECALL 0.9 WITH MAX_COST '$0.50'",
            "SELECT 1 WITH RECALL 0.9 WITH MAX_COST 0.5 WITH MAX_CALLS 10;",
        ] {
            let clauses = parse_statement_with_recall(query).unwrap().1;
            assert_eq!(clauses.recall, Some(0.9));
            assert_eq!(clauses.caps.max_calls, Some(10));
            assert_eq!(clauses.caps.max_cost_usd, Some(0.5));
        }
        let clauses = parse_statement_with_recall("SELECT 1 with max_calls 0")
            .unwrap()
            .1;
        assert_eq!(clauses.caps.max_calls, Some(0));
    }

    #[test]
    fn bad_caps_are_clear_errors() {
        assert!(error_of("SELECT 1 WITH MAX_CALLS 1.5").contains("whole number"));
        assert!(error_of("SELECT 1 WITH MAX_CALLS -1").contains("whole number"));
        assert!(error_of("SELECT 1 WITH MAX_COST 'five'").contains("dollar amount"));
        assert!(error_of("SELECT 1 WITH MAX_COST '-$1'").contains("dollar amount"));
        assert!(error_of("SELECT 1 WITH MAX_CALLS 1 WITH MAX_CALLS 2").contains("given twice"));
        assert!(error_of("SELECT 1 WITH MAX_COST '$-1'").contains("dollar amount"));
    }

    #[test]
    fn max_cost_spellings() {
        for (query, usd) in [
            ("SELECT 1 WITH MAX_COST '$5'", 5.0),
            ("SELECT 1 WITH MAX_COST '5.00'", 5.0),
            ("SELECT 1 WITH MAX_COST 0.25", 0.25),
            ("SELECT 1 WITH MAX_COST 0", 0.0),
        ] {
            let clauses = parse_statement_with_recall(query).unwrap().1;
            assert_eq!(clauses.caps.max_cost_usd, Some(usd), "{query}");
        }
    }

    fn split(query: &str) -> (String, TrailingClauses) {
        split_trailing_clauses(query, &crate::sql::SemcastDialect::default()).unwrap()
    }

    #[test]
    fn clauses_are_cut_off_by_token() {
        let (text, clauses) =
            split("SELECT a FROM t GROUP BY a with recall 0.9 WITH MAX_CALLS 5 ;");
        assert_eq!(text, "SELECT a FROM t GROUP BY a ");
        assert_eq!(clauses.recall, Some(0.9));
        assert_eq!(clauses.caps.max_calls, Some(5));
        // A comment between them, and a newline before the clause.
        let (text, clauses) = split("SELECT 1 -- note\nWITH /* c */ MAX_COST '$1'");
        assert_eq!(text, "SELECT 1 -- note\n");
        assert_eq!(clauses.caps.max_cost_usd, Some(1.0));
        // Not trailing knobs: a CTE, WITH ROLLUP, a quoted name, a string
        // that only looks like a clause.
        for query in [
            "WITH recall AS (SELECT 1) SELECT * FROM recall",
            "SELECT a FROM t GROUP BY a WITH ROLLUP",
            "SELECT a FROM t WITH \"recall\" 0.9",
            "SELECT 'x WITH RECALL 0.9'",
        ] {
            let (text, clauses) = split(query);
            assert_eq!(text, query);
            assert!(clauses.is_empty(), "{query}");
        }
        // A bad value is still an error, worded by the clause parser.
        let error = split_trailing_clauses(
            "SELECT a FROM t GROUP BY a WITH MAX_CALLS -1",
            &crate::sql::SemcastDialect::default(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("whole number"), "{error}");
    }

    #[test]
    fn a_clause_parses_after_group_by() {
        let (statement, clauses) =
            parse_statement_with_recall("SELECT a, count(*) FROM t GROUP BY a WITH RECALL 0.8")
                .unwrap();
        assert!(statement.to_string().ends_with("GROUP BY a"), "{statement}");
        assert_eq!(clauses.recall, Some(0.8));
    }
}
