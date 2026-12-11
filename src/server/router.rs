//! Splits a simple-protocol query string into statements and decides, per
//! statement, whether the engine sees it. Clients open with session chatter
//! (`SET`, `BEGIN`, `SHOW transaction_isolation`) that DataFusion would
//! reject — and the context is shared across connections, so `SET` must not
//! reach it anyway. The one `SET` that does something is `SET
//! semcast.max_calls` / `semcast.max_cost`: a default cap for the
//! connection's statements, kept in the connection's own metadata.

use datafusion::sql::sqlparser::ast::{Reset, Statement};
use datafusion::sql::sqlparser::parser::Parser;

use crate::sql::SemcastDialect;
use crate::sql::head;

use super::jobs;

/// Where a statement goes. `Canned*` variants answer client handshake
/// probes without touching the engine.
#[derive(Debug, Clone, PartialEq)]
pub enum Route<'a> {
    /// `SET semcast.max_calls = n`, `SET semcast.max_cost = '$x'`, or a
    /// `RESET` of them: this connection's default caps.
    SetCap(CapSetting),
    /// `DISCARD ALL`: a pooler's reset between clients, which must not
    /// hand one client's caps or temporary tables to the next.
    DiscardAll,
    /// `DISCARD TEMP`: drop this connection's temporary tables.
    DiscardTemp,
    /// `SHOW semcast.max_calls` / `SHOW semcast.max_cost`.
    ShowCap(&'static str),
    /// A malformed cap setting; the message goes straight to the client.
    SettingError(String),
    /// No-op accepted for client compatibility; respond with this command tag.
    NoOp(&'static str),
    /// One-row `SHOW transaction_isolation` answer.
    CannedTransactionIsolation,
    /// One-row `SHOW server_version` answer.
    CannedServerVersion,
    /// Zero-row answer to dbt's `pg_depend` relation-dependency walk, which
    /// needs SQL types DataFusion doesn't have. See
    /// [`crate::server::pg_catalog::is_relation_dependency_query`].
    CannedRelationDependencies,
    /// `SUBMIT <statement>` — run detached, carrying the statement verbatim.
    Submit(&'a str),
    /// `CANCEL JOB '<id>'`.
    CancelJob(String),
    /// A malformed job statement; the message goes straight to the client.
    JobError(String),
    /// Everything real: `semcast::sql` via the query engine.
    Engine,
}

/// The connection metadata key of `semcast.max_calls`.
pub const MAX_CALLS_SETTING: &str = "semcast.max_calls";
/// The connection metadata key of `semcast.max_cost`.
pub const MAX_COST_SETTING: &str = "semcast.max_cost";

/// A change to a connection's default caps. `None` clears one.
#[derive(Debug, Clone, PartialEq)]
pub enum CapSetting {
    MaxCalls(Option<u64>),
    MaxCost(Option<f64>),
    /// `RESET ALL`.
    ResetAll,
}

/// Read a connection's default caps back out of its metadata.
pub fn caps_from_settings(
    settings: &std::collections::HashMap<String, String>,
) -> crate::model::QueryCaps {
    crate::model::QueryCaps {
        max_calls: settings
            .get(MAX_CALLS_SETTING)
            .and_then(|value| value.parse().ok()),
        max_cost_usd: settings
            .get(MAX_COST_SETTING)
            .and_then(|value| value.parse().ok()),
    }
}

/// Apply `setting` to a connection's metadata.
pub fn apply_cap_setting(
    settings: &mut std::collections::HashMap<String, String>,
    setting: &CapSetting,
) {
    let mut put = |key: &str, value: Option<String>| match value {
        Some(value) => {
            settings.insert(key.to_owned(), value);
        }
        None => {
            settings.remove(key);
        }
    };
    match setting {
        CapSetting::MaxCalls(calls) => put(MAX_CALLS_SETTING, calls.map(|c| c.to_string())),
        CapSetting::MaxCost(usd) => put(MAX_COST_SETTING, usd.map(|c| c.to_string())),
        CapSetting::ResetAll => {
            put(MAX_CALLS_SETTING, None);
            put(MAX_COST_SETTING, None);
        }
    }
}

/// The `semcast.*` setting `name` names, if any.
fn cap_setting_name(name: &str) -> Option<&'static str> {
    match name.to_ascii_lowercase().as_str() {
        MAX_CALLS_SETTING => Some(MAX_CALLS_SETTING),
        MAX_COST_SETTING => Some(MAX_COST_SETTING),
        _ => None,
    }
}

/// `SET <setting> = <value>` for a cap; `DEFAULT` clears it.
fn cap_setting(setting: &'static str, value: &str) -> Route<'static> {
    let value = value.trim();
    let text = value.trim_matches('\'').trim();
    if text.eq_ignore_ascii_case("default") {
        return Route::SetCap(match setting {
            MAX_CALLS_SETTING => CapSetting::MaxCalls(None),
            _ => CapSetting::MaxCost(None),
        });
    }
    if setting == MAX_CALLS_SETTING {
        return match text.parse::<u64>() {
            Ok(calls) => Route::SetCap(CapSetting::MaxCalls(Some(calls))),
            Err(_) => Route::SettingError(format!(
                "{setting} expects a whole number of calls, got {value}"
            )),
        };
    }
    match text.trim_start_matches('$').trim().parse::<f64>() {
        Ok(usd) if usd.is_finite() && usd >= 0.0 => Route::SetCap(CapSetting::MaxCost(Some(usd))),
        _ => Route::SettingError(format!(
            "{setting} expects a dollar amount such as '$5.00', got {value}"
        )),
    }
}

/// Split on top-level `;`, honoring `'...'` (with `''` escapes), `"..."`
/// identifiers, `$tag$...$tag$` dollar quotes, `--` line comments, and
/// nested `/* */` block comments. Statements keep their original text —
/// re-serializing tokens would risk mangling `MEANS '...'` literals.
pub fn split_statements(input: &str) -> Vec<&str> {
    let bytes = input.as_bytes();
    let mut statements = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b';' => {
                let stmt = input[start..i].trim();
                if !stmt.is_empty() {
                    statements.push(stmt);
                }
                start = i + 1;
                i += 1;
            }
            b'\'' | b'"' => i = skip_quoted(bytes, i),
            b'$' => i = skip_dollar_quoted(input, i),
            b'-' if bytes.get(i + 1) == Some(&b'-') => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => i = skip_block_comment(bytes, i),
            _ => i += 1,
        }
    }
    let stmt = input[start..].trim();
    if !stmt.is_empty() {
        statements.push(stmt);
    }
    statements
}

/// Byte index just past a `'...'` or `"..."` run starting at `open`.
/// Doubling the delimiter (`''`, `""`) escapes it.
fn skip_quoted(bytes: &[u8], open: usize) -> usize {
    let quote = bytes[open];
    let mut i = open + 1;
    while i < bytes.len() {
        if bytes[i] == quote {
            if bytes.get(i + 1) == Some(&quote) {
                i += 2;
                continue;
            }
            return i + 1;
        }
        i += 1;
    }
    i
}

/// Byte index just past `$tag$...$tag$` starting at `open`, or `open + 1`
/// if this `$` doesn't begin a dollar quote (e.g. `$1` placeholders).
fn skip_dollar_quoted(input: &str, open: usize) -> usize {
    let rest = &input[open + 1..];
    let Some(tag_len) = rest
        .find('$')
        .filter(|&n| rest[..n].chars().all(|c| c.is_alphanumeric() || c == '_'))
    else {
        return open + 1;
    };
    let delim = &input[open..open + tag_len + 2]; // "$tag$"
    match input[open + delim.len()..].find(delim) {
        Some(n) => open + delim.len() + n + delim.len(),
        None => input.len(),
    }
}

/// Byte index just past a `/* ... */` run starting at `open`; Postgres block
/// comments nest.
fn skip_block_comment(bytes: &[u8], open: usize) -> usize {
    let mut depth = 0;
    let mut i = open;
    while i < bytes.len() {
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
            depth += 1;
            i += 2;
        } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
            depth -= 1;
            i += 2;
            if depth == 0 {
                return i;
            }
        } else {
            i += 1;
        }
    }
    i
}

/// Decide where a statement goes.
///
/// Session chatter is recognized from the *parse tree*, not from leading
/// words. Reading words off raw text is what made a leading comment hide the
/// statement (issue #17) — `-- note\nSET x = 1` looked like a statement
/// starting with `--` and went to the engine, which is exactly where `SET`
/// must never go.
///
/// Anything sqlparser rejects falls through to [`Route::Engine`]: semcast
/// syntax (`CREATE SEMANTIC ...`, a trailing `WITH RECALL`) and DataFusion
/// syntax (`CREATE EXTERNAL TABLE`) are not plain SQL, and the engine — not
/// the router — owns every error message.
pub fn classify(statement: &str) -> Route<'_> {
    // Job statements are matched on the original text: `SUBMIT` passes its
    // payload through untouched, so it must not be re-serialized.
    if let Some(job_sql) = jobs::parse::parse_submit(statement) {
        return Route::Submit(job_sql);
    }
    match jobs::parse::parse_cancel_job(statement) {
        Ok(Some(id)) => return Route::CancelJob(id),
        Ok(None) => {}
        Err(message) => return Route::JobError(message),
    }
    if super::pg_catalog::is_relation_dependency_query(statement) {
        return Route::CannedRelationDependencies;
    }

    // sqlparser models `ABORT` only as an `OR ABORT` conflict clause, never
    // as a statement, so the parse below cannot see it. Postgres clients do
    // send it, so it keeps an explicit check — read through the tokenizer,
    // which is what makes it comment-proof.
    if head::leading_words(statement, 1) == ["ABORT"] {
        return Route::NoOp("ROLLBACK");
    }

    let Ok(parsed) = Parser::parse_sql(&SemcastDialect::default(), statement) else {
        return Route::Engine;
    };
    let [statement] = parsed.as_slice() else {
        return Route::Engine;
    };
    match statement {
        Statement::Set(datafusion::sql::sqlparser::ast::Set::SingleAssignment {
            variable,
            values,
            ..
        }) if cap_setting_name(&variable.to_string()).is_some() => {
            let setting = cap_setting_name(&variable.to_string()).expect("checked above");
            match values.as_slice() {
                [value] => cap_setting(setting, &value.to_string()),
                _ => Route::SettingError(format!("{setting} takes one value")),
            }
        }
        Statement::Set(_) => Route::NoOp("SET"),
        // Covers both `BEGIN` and `START TRANSACTION`.
        Statement::StartTransaction { .. } => Route::NoOp("BEGIN"),
        // Covers `END` too.
        Statement::Commit { .. } => Route::NoOp("COMMIT"),
        Statement::Rollback { .. } => Route::NoOp("ROLLBACK"),
        Statement::Discard {
            object_type: datafusion::sql::sqlparser::ast::DiscardObject::ALL,
        } => Route::DiscardAll,
        Statement::Discard {
            object_type: datafusion::sql::sqlparser::ast::DiscardObject::TEMP,
        } => Route::DiscardTemp,
        Statement::Discard { .. } => Route::NoOp("DISCARD"),
        Statement::Reset(reset) => match &reset.reset {
            Reset::ALL => Route::SetCap(CapSetting::ResetAll),
            Reset::ConfigurationParameter(name) => match cap_setting_name(&name.to_string()) {
                Some(MAX_CALLS_SETTING) => Route::SetCap(CapSetting::MaxCalls(None)),
                Some(_) => Route::SetCap(CapSetting::MaxCost(None)),
                None => Route::NoOp("RESET"),
            },
        },
        // `SHOW` is mostly the engine's — only the handshake probes are
        // answered here, matched on the variable the client actually asked
        // for rather than on the tail of the string.
        Statement::ShowVariable { variable } => {
            let variable = variable
                .iter()
                .map(|ident| ident.value.to_ascii_lowercase())
                .collect::<Vec<_>>()
                .join(" ");
            match variable.as_str() {
                "transaction_isolation" | "transaction isolation level" => {
                    Route::CannedTransactionIsolation
                }
                "server_version" => Route::CannedServerVersion,
                // A dotted name may arrive as one identifier or several.
                other => match cap_setting_name(other)
                    .or_else(|| cap_setting_name(&other.replace(' ', ".")))
                {
                    Some(setting) => Route::ShowCap(setting),
                    None => Route::Engine,
                },
            }
        }
        _ => Route::Engine,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_on_top_level_semicolons_only() {
        assert_eq!(
            split_statements("SELECT 1; SELECT 2;\n SELECT 3"),
            vec!["SELECT 1", "SELECT 2", "SELECT 3"],
        );
        assert_eq!(
            split_statements("SELECT * FROM t WHERE x MEANS 'a; b'; SELECT 2"),
            vec!["SELECT * FROM t WHERE x MEANS 'a; b'", "SELECT 2"],
        );
        assert_eq!(
            split_statements(r#"SELECT "odd;name" FROM t"#),
            vec![r#"SELECT "odd;name" FROM t"#],
        );
        assert_eq!(
            split_statements("SELECT 'it''s; fine'; SELECT 2"),
            vec!["SELECT 'it''s; fine'", "SELECT 2"],
        );
        assert_eq!(
            split_statements("SELECT $q$a; b$q$; SELECT 2"),
            vec!["SELECT $q$a; b$q$", "SELECT 2"],
        );
        assert_eq!(
            split_statements("SELECT 1 -- trailing; comment\n; SELECT 2"),
            vec!["SELECT 1 -- trailing; comment", "SELECT 2"],
        );
        assert_eq!(
            split_statements("SELECT 1 /* a; /* nested; */ b */; SELECT 2"),
            vec!["SELECT 1 /* a; /* nested; */ b */", "SELECT 2"],
        );
    }

    #[test]
    fn drops_empty_statements() {
        assert_eq!(split_statements("; ;\n;"), Vec::<&str>::new());
        assert_eq!(split_statements("SELECT 1;;"), vec!["SELECT 1"]);
        assert_eq!(split_statements(""), Vec::<&str>::new());
    }

    #[test]
    fn unterminated_quote_swallows_the_rest() {
        assert_eq!(
            split_statements("SELECT 'unterminated; SELECT 2"),
            vec!["SELECT 'unterminated; SELECT 2"],
        );
    }

    #[test]
    fn session_chatter_becomes_noops() {
        assert_eq!(classify("SET application_name = 'x'"), Route::NoOp("SET"));
        assert_eq!(classify("set datestyle to iso"), Route::NoOp("SET"));
        assert_eq!(classify("BEGIN"), Route::NoOp("BEGIN"));
        assert_eq!(classify("START TRANSACTION"), Route::NoOp("BEGIN"));
        assert_eq!(classify("COMMIT"), Route::NoOp("COMMIT"));
        assert_eq!(classify("ROLLBACK"), Route::NoOp("ROLLBACK"));
        assert_eq!(classify("DISCARD ALL"), Route::DiscardAll);
        assert_eq!(classify("DISCARD TEMP"), Route::DiscardTemp);
        assert_eq!(classify("DISCARD PLANS"), Route::NoOp("DISCARD"));
        assert_eq!(classify("RESET datestyle"), Route::NoOp("RESET"));
    }

    #[test]
    fn cap_settings_are_the_connections() {
        assert_eq!(
            classify("SET semcast.max_calls = 50"),
            Route::SetCap(CapSetting::MaxCalls(Some(50)))
        );
        assert_eq!(
            classify("set SEMCAST.MAX_COST to '$0.25'"),
            Route::SetCap(CapSetting::MaxCost(Some(0.25)))
        );
        assert_eq!(
            classify("SET semcast.max_calls = DEFAULT"),
            Route::SetCap(CapSetting::MaxCalls(None))
        );
        assert_eq!(
            classify("RESET semcast.max_cost"),
            Route::SetCap(CapSetting::MaxCost(None))
        );
        assert_eq!(classify("RESET ALL"), Route::SetCap(CapSetting::ResetAll));
        assert_eq!(
            classify("SHOW semcast.max_calls"),
            Route::ShowCap(MAX_CALLS_SETTING)
        );
        assert!(matches!(
            classify("SET semcast.max_calls = 'lots'"),
            Route::SettingError(_)
        ));

        let mut settings = std::collections::HashMap::new();
        apply_cap_setting(&mut settings, &CapSetting::MaxCalls(Some(5)));
        apply_cap_setting(&mut settings, &CapSetting::MaxCost(Some(0.5)));
        let caps = caps_from_settings(&settings);
        assert_eq!(caps.max_calls, Some(5));
        assert_eq!(caps.max_cost_usd, Some(0.5));
        apply_cap_setting(&mut settings, &CapSetting::ResetAll);
        assert!(!caps_from_settings(&settings).is_set());
    }

    #[test]
    fn handshake_shows_are_canned_the_rest_hit_the_engine() {
        assert_eq!(
            classify("SHOW transaction_isolation"),
            Route::CannedTransactionIsolation,
        );
        assert_eq!(
            classify("SHOW TRANSACTION ISOLATION LEVEL"),
            Route::CannedTransactionIsolation,
        );
        assert_eq!(classify("SHOW server_version"), Route::CannedServerVersion);
        assert_eq!(classify("SHOW tables"), Route::Engine);
        assert_eq!(
            classify("SHOW datafusion.execution.batch_size"),
            Route::Engine
        );
    }

    /// Issue #17, the routing half: a leading comment used to make every
    /// classification fall through, so a commented `SET` reached the shared
    /// `SessionContext`.
    #[test]
    fn a_leading_comment_never_changes_the_route() {
        assert_eq!(
            classify("-- set it up\nSET application_name = 'x'"),
            Route::NoOp("SET"),
        );
        assert_eq!(classify("/* begin */ BEGIN"), Route::NoOp("BEGIN"));
        assert_eq!(classify("-- bail\nABORT"), Route::NoOp("ROLLBACK"));
        assert_eq!(
            classify("/* what isolation? */ SHOW transaction_isolation"),
            Route::CannedTransactionIsolation,
        );
        assert_eq!(
            classify("-- the real work\nSELECT * FROM t WHERE x MEANS 'a'"),
            Route::Engine,
        );
    }

    #[test]
    fn the_words_have_to_be_tokens() {
        // A statement that merely mentions the chatter is not the chatter.
        assert_eq!(classify("SELECT 'SET application_name'"), Route::Engine);
        assert_eq!(classify(r#"SELECT "commit" FROM t"#), Route::Engine);
    }

    #[test]
    fn real_sql_hits_the_engine() {
        for sql in [
            "SELECT 1",
            "CREATE SEMANTIC INDEX ON meetings(transcript)",
            "SELECT id FROM t WHERE x MEANS 'a' WITH RECALL 0.9",
            "EXPLAIN SELECT 1",
            "CREATE EXTERNAL TABLE t STORED AS PARQUET LOCATION '/x'",
            "INSERT INTO t VALUES (1)",
        ] {
            assert_eq!(classify(sql), Route::Engine, "{sql}");
        }
    }
}
