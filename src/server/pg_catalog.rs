//! `pg_catalog`, so the introspection Postgres clients run on connect and in
//! their schema browsers (psql `\d`, DBeaver, pgJDBC metadata, dbt's
//! relation cache) gets answers.
//!
//! The catalog itself is `datafusion-pg-catalog`: `pg_class`,
//! `pg_attribute`, `pg_namespace`, `pg_type`, `pg_tables`, ... computed live
//! from the session's catalog list, plus the functions clients call on them
//! (`format_type`, `pg_get_userbyid`, `has_table_privilege`, ...). Hand-
//! rolling that surface is thousands of lines of OIDs and type rows; the
//! crate tracks it upstream, on the same DataFusion and pgwire versions.
//!
//! What the crate doesn't own is routing. Client catalog SQL is Postgres
//! SQL DataFusion can't plan as written (`'t'::regclass`, `OPERATOR(pg_catalog.~)`,
//! unqualified `pg_namespace`), and the crate's compatibility parser rewrites
//! it. That parser knows nothing of semcast syntax, so it only sees a
//! statement that names the catalog ([`is_catalog_query`]) and parses as one
//! plain Postgres query; everything else, and anything it can't plan, goes
//! through [`crate::sql`] as before.

use std::sync::{Arc, LazyLock};

use async_trait::async_trait;
use datafusion::catalog::{SchemaProvider, TableProvider};
use datafusion::common::ScalarValue;
use datafusion::datasource::{ViewTable, provider_as_source};
use datafusion::error::DataFusionError;
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::{Expr, JoinType, LogicalPlan, LogicalPlanBuilder, col, lit};
use datafusion::sql::sqlparser::ast::Statement;
use datafusion::sql::sqlparser::dialect::PostgreSqlDialect;
use datafusion::sql::sqlparser::tokenizer::{Token, Tokenizer};
use datafusion_pg_catalog::pg_catalog::PG_CATALOG_TABLES;
use datafusion_pg_catalog::pg_catalog::context::EmptyContextProvider;
use datafusion_pg_catalog::sql::PostgresCompatibilityParser;

use crate::Result;

/// Catalog functions a client query may use without naming a `pg_` table.
const CATALOG_WORDS: &[&str] = &[
    "current_database",
    "current_schema",
    "current_schemas",
    "format_type",
    "has_any_column_privilege",
    "has_database_privilege",
    "has_schema_privilege",
    "has_table_privilege",
    "regclass",
    "regnamespace",
    "regproc",
    "regtype",
];

/// Building the parser tokenizes its whole rewrite table; do it once.
static PARSER: LazyLock<PostgresCompatibilityParser> =
    LazyLock::new(PostgresCompatibilityParser::new);

/// Register `pg_catalog` and its functions on `ctx`, under the default
/// catalog (the database name clients see).
pub fn install(ctx: &SessionContext) -> Result<()> {
    let catalog = ctx
        .state()
        .config()
        .options()
        .catalog
        .default_catalog
        .clone();
    datafusion_pg_catalog::setup_pg_catalog(ctx, &catalog, EmptyContextProvider)
        .map_err(|error| *error)?;
    let schemas = ctx
        .catalog(&catalog)
        .ok_or_else(|| DataFusionError::Plan(format!("no catalog {catalog}")))?;
    let inner = schemas
        .schema("pg_catalog")
        .ok_or_else(|| DataFusionError::Plan("pg_catalog was not registered".to_owned()))?;
    schemas.register_schema("pg_catalog", Arc::new(RelationViews { inner }))?;
    ctx.register_udf(pg_is_other_temp_schema());
    Ok(())
}

/// `pg_is_other_temp_schema(oid)`: whether a schema holds another session's
/// temporary tables. dbt's `docs generate` filters its column catalog with
/// it. A connection's temporary tables live in the shared schemas here, so
/// no schema is ever another session's: always false.
fn pg_is_other_temp_schema() -> datafusion::logical_expr::ScalarUDF {
    use datafusion::arrow::array::{ArrayRef, BooleanArray};
    use datafusion::arrow::datatypes::DataType;
    use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
    let never = |args: &[ColumnarValue]| {
        let rows = ColumnarValue::values_to_arrays(args)?[0].len();
        let array: ArrayRef = Arc::new(BooleanArray::from(vec![false; rows]));
        Ok(ColumnarValue::Array(array))
    };
    create_udf(
        "pg_is_other_temp_schema",
        vec![DataType::Int32],
        DataType::Boolean,
        Volatility::Stable,
        Arc::new(never),
    )
}

/// The crate's `pg_tables` lists views as tables and its `pg_views` is
/// empty; dbt reads both to tell a table from a view (and picks `DROP
/// TABLE` or `DROP VIEW` by it). Both are answered from `pg_class`, whose
/// `relkind` is right, and everything else passes through.
#[derive(Debug)]
struct RelationViews {
    inner: Arc<dyn SchemaProvider>,
}

#[async_trait]
impl SchemaProvider for RelationViews {
    fn table_names(&self) -> Vec<String> {
        self.inner.table_names()
    }

    async fn table(&self, name: &str) -> datafusion::error::Result<Option<Arc<dyn TableProvider>>> {
        let (kinds, name_column, extra): (&[&str], &str, Vec<Expr>) =
            match name.to_ascii_lowercase().as_str() {
                "pg_tables" => (
                    &["r", "p"],
                    "tablename",
                    vec![
                        lit("postgres").alias("tableowner"),
                        lit(ScalarValue::Utf8(None)).alias("tablespace"),
                        lit(false).alias("hasindexes"),
                        lit(false).alias("hasrules"),
                        lit(false).alias("hastriggers"),
                        lit(false).alias("rowsecurity"),
                    ],
                ),
                "pg_views" => (
                    &["v"],
                    "viewname",
                    vec![
                        lit("postgres").alias("viewowner"),
                        lit(ScalarValue::Utf8(None)).alias("definition"),
                    ],
                ),
                _ => return self.inner.table(name).await,
            };
        let scan = |table: Arc<dyn TableProvider>, alias: &str| {
            LogicalPlanBuilder::scan(alias, provider_as_source(table), None)
        };
        let (Some(class), Some(namespace)) = (
            self.inner.table("pg_class").await?,
            self.inner.table("pg_namespace").await?,
        ) else {
            return self.inner.table(name).await;
        };
        let mut columns = vec![
            col("n.nspname").alias("schemaname"),
            col("c.relname").alias(name_column),
        ];
        columns.extend(extra);
        let plan = scan(class, "c")?
            .join(
                scan(namespace, "n")?.build()?,
                JoinType::Inner,
                (vec!["c.relnamespace"], vec!["n.oid"]),
                None,
            )?
            .filter(col("c.relkind").in_list(kinds.iter().map(|k| lit(*k)).collect(), false))?
            .project(columns)?
            .build()?;
        Ok(Some(Arc::new(ViewTable::new(plan, None))))
    }

    fn table_exist(&self, name: &str) -> bool {
        self.inner.table_exist(name)
    }
}

/// Does `sql` read the catalog: a `pg_*` relation or function, or one of
/// [`CATALOG_WORDS`]? Judged on tokens, so a string literal mentioning
/// `pg_class` (a `MEANS` condition, say) doesn't count.
pub fn is_catalog_query(sql: &str) -> bool {
    let Ok(tokens) = Tokenizer::new(&PostgreSqlDialect {}, sql).tokenize() else {
        return false;
    };
    tokens.iter().any(|token| match token {
        Token::Word(word) => {
            let word = word.value.to_ascii_lowercase();
            word == "pg_catalog"
                || word.starts_with("pg_")
                || CATALOG_WORDS.contains(&word.as_str())
                || PG_CATALOG_TABLES.contains(&word.as_str())
        }
        _ => false,
    })
}

/// Plan a catalog query through the compatibility parser. `None` when this
/// path doesn't apply (not a catalog query, not one plain Postgres query);
/// the caller then plans `sql` the ordinary way. Planning only: nothing runs.
pub async fn plan(ctx: &SessionContext, sql: &str) -> Option<Result<LogicalPlan>> {
    if !is_catalog_query(sql) {
        return None;
    }
    let mut statements = PARSER.parse(sql).ok()?;
    if statements.len() != 1 {
        return None;
    }
    let statement = statements.pop()?;
    if !matches!(statement, Statement::Query(_)) {
        return None;
    }
    let statement = datafusion::sql::parser::Statement::Statement(Box::new(statement));
    Some(
        ctx.state()
            .statement_to_plan(statement)
            .await
            .map_err(Into::into),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::model::MockModel;

    async fn context() -> SessionContext {
        let ctx = crate::SemcastContextBuilder::new(Arc::new(MockModel::default()))
            .with_information_schema(true)
            .build();
        install(&ctx).unwrap();
        ctx
    }

    async fn column(ctx: &SessionContext, sql: &str) -> Vec<String> {
        let plan = plan(ctx, sql).await.expect("a catalog query").unwrap();
        let batches = ctx
            .execute_logical_plan(plan)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let mut out = Vec::new();
        for batch in &batches {
            let formatter = datafusion::arrow::util::display::ArrayFormatter::try_new(
                batch.column(0).as_ref(),
                &Default::default(),
            )
            .unwrap();
            for row in 0..batch.num_rows() {
                out.push(formatter.value(row).to_string());
            }
        }
        out.sort();
        out
    }

    #[test]
    fn catalog_queries_are_told_apart_by_tokens() {
        assert!(is_catalog_query("SELECT relname FROM pg_catalog.pg_class"));
        assert!(is_catalog_query("select nspname from pg_namespace"));
        assert!(is_catalog_query("SELECT 'meetings'::regclass"));
        assert!(is_catalog_query("SELECT current_schema()"));
        assert!(!is_catalog_query("SELECT 1"));
        assert!(!is_catalog_query(
            "SELECT id FROM t WHERE body MEANS 'mentions pg_class'"
        ));
    }

    #[tokio::test]
    async fn the_catalog_tracks_tables_as_they_are_created() {
        let ctx = context().await;
        crate::sql(&ctx, "CREATE TABLE meetings AS SELECT 1 AS id, 'x' AS note")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(
            column(
                &ctx,
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            )
            .await,
            vec!["meetings"],
        );
        assert_eq!(
            column(
                &ctx,
                "SELECT a.attname FROM pg_catalog.pg_attribute a \
                 JOIN pg_catalog.pg_class c ON a.attrelid = c.oid \
                 WHERE c.relname = 'meetings' AND a.attnum > 0",
            )
            .await,
            vec!["id", "note"],
        );
    }

    #[tokio::test]
    async fn semcast_syntax_is_left_to_semcast() {
        let ctx = context().await;
        // Names the catalog, but isn't Postgres: the ordinary path owns it.
        assert!(
            plan(&ctx, "SELECT relname FROM pg_class WHERE relname MEANS 'x'")
                .await
                .is_none()
        );
    }
}
