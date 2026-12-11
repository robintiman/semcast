//! A `pg_catalog` shim wide enough for dbt.
//!
//! dbt-postgres introspects through `pg_namespace`, `pg_tables`, `pg_views`,
//! `pg_matviews` and `pg_proc` — unqualified, so they resolve in the default
//! schema. Each is a view over `information_schema`, which DataFusion keeps
//! live, so `CREATE TABLE` shows up in the next `pg_tables` scan.
//!
//! The shim's own views are filtered out of `pg_views`: they live in the
//! default schema, which is usually a dbt target schema, and dbt would
//! otherwise cache them as models it owns.

use datafusion::execution::context::SessionContext;

use crate::Result;

/// Views the shim installs — and the names it hides from `pg_views`.
pub const SHIM_VIEWS: [&str; 5] = [
    "pg_namespace",
    "pg_tables",
    "pg_views",
    "pg_matviews",
    "pg_proc",
];

/// Column list dbt's `postgres__get_relations` expects back. The shim answers
/// that query with zero rows — see [`is_relation_dependency_query`].
pub const RELATION_DEPENDENCY_COLUMNS: [&str; 4] = [
    "dependent_schema",
    "dependent_name",
    "referenced_schema",
    "referenced_name",
];

/// Install the shim into `ctx`. Idempotent — every view is `OR REPLACE`.
pub async fn install(ctx: &SessionContext) -> Result<()> {
    let hidden = SHIM_VIEWS.map(|name| format!("'{name}'")).join(", ");
    // Postgres's catalog shows the current database only; dbt reads schema
    // names alone and stamps its own database on every row.
    let database = {
        let state = ctx.state();
        state
            .config()
            .options()
            .catalog
            .default_catalog
            .replace('\'', "''")
    };
    let statements = [
        // `oid` exists only to satisfy the `pg_proc` join below; nothing reads
        // it, and `pg_proc` is always empty.
        format!(
            "CREATE OR REPLACE VIEW pg_namespace AS \
             SELECT schema_name AS nspname, 0 AS oid FROM information_schema.schemata \
             WHERE catalog_name = '{database}'"
        ),
        format!(
            "CREATE OR REPLACE VIEW pg_tables AS \
             SELECT table_schema AS schemaname, table_name AS tablename, '' AS tableowner \
             FROM information_schema.tables \
             WHERE table_type = 'BASE TABLE' AND table_schema <> 'information_schema' \
               AND table_catalog = '{database}'"
        ),
        // `information_schema.views` lists every table, with whatever
        // definition it has (an external table's `CREATE` too): keep the
        // ones `information_schema.tables` calls views.
        format!(
            "CREATE OR REPLACE VIEW pg_views AS \
             SELECT v.table_schema AS schemaname, v.table_name AS viewname, \
                    '' AS viewowner, v.definition \
             FROM information_schema.views AS v \
             JOIN information_schema.tables AS t \
               ON v.table_catalog = t.table_catalog \
              AND v.table_schema = t.table_schema \
              AND v.table_name = t.table_name \
             WHERE t.table_type = 'VIEW' \
               AND v.table_catalog = '{database}' \
               AND v.table_schema <> 'information_schema' \
               AND v.table_name NOT IN ({hidden})"
        ),
        // No materialized views and no user functions, but dbt unions both in,
        // so they have to exist with the right shape.
        "CREATE OR REPLACE VIEW pg_matviews AS \
         SELECT table_schema AS schemaname, table_name AS matviewname, '' AS matviewowner \
         FROM information_schema.tables WHERE false"
            .to_owned(),
        "CREATE OR REPLACE VIEW pg_proc AS \
         SELECT table_name AS proname, 0 AS pronamespace \
         FROM information_schema.tables WHERE false"
            .to_owned(),
    ];
    for statement in statements {
        ctx.sql(&statement).await?.collect().await?;
    }
    Ok(())
}

/// Does this statement look like dbt's `postgres__get_relations` — the
/// `pg_depend`/`pg_rewrite` walk that links a cached view to the relations it
/// reads?
///
/// It casts to `regclass`, which DataFusion has no type for, so the shim
/// answers it directly with zero rows. Cost of lying: dbt's relation cache
/// doesn't know view→table edges, so a `DROP ... CASCADE` on a table leaves
/// dependent views in the cache. Rebuilding a dropped view still works — dbt
/// re-reads `pg_views` per run — but a cascade within one run can go stale.
///
/// Matched narrowly, since the answer skips the engine: a `SELECT` that
/// reads `pg_depend` and casts `'pg_rewrite'::regclass`. Anything else that
/// mentions them, a write above all, runs as written.
pub fn is_relation_dependency_query(statement: &str) -> bool {
    let lower = statement.to_ascii_lowercase();
    crate::sql::head::leading_words(statement, 1) == ["SELECT"]
        && lower.contains("pg_depend")
        && lower.contains("'pg_rewrite'::regclass")
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::model::MockModel;

    async fn shimmed() -> SessionContext {
        let ctx = crate::SemcastContextBuilder::new(Arc::new(MockModel::default()))
            .with_information_schema(true)
            .build();
        install(&ctx).await.unwrap();
        ctx
    }

    async fn rows(ctx: &SessionContext, sql: &str) -> Vec<String> {
        let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        let mut out = Vec::new();
        for batch in &batches {
            let column = batch.column(0);
            let formatter = datafusion::arrow::util::display::ArrayFormatter::try_new(
                column.as_ref(),
                &datafusion::arrow::util::display::FormatOptions::default(),
            )
            .unwrap();
            for row in 0..batch.num_rows() {
                out.push(formatter.value(row).to_string());
            }
        }
        out.sort();
        out
    }

    #[tokio::test]
    async fn pg_tables_tracks_tables_as_they_are_created() {
        let ctx = shimmed().await;
        assert!(
            rows(&ctx, "SELECT tablename FROM pg_tables")
                .await
                .is_empty()
        );

        ctx.sql("CREATE TABLE hello AS SELECT 1 AS id")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();

        assert_eq!(
            rows(&ctx, "SELECT tablename FROM pg_tables").await,
            vec!["hello"],
        );
    }

    #[tokio::test]
    async fn pg_views_holds_views_only_and_hides_the_shim_itself() {
        let ctx = shimmed().await;
        // semcast's own relations (`semcast_verdicts`) are real views and
        // stay listed; the shim's are hidden.
        let user_views = "SELECT viewname FROM pg_views WHERE viewname NOT LIKE 'semcast\\_%'";
        let user_tables = "SELECT tablename FROM pg_tables WHERE tablename NOT LIKE 'semcast\\_%'";
        assert!(rows(&ctx, user_views).await.is_empty());

        ctx.sql("CREATE TABLE t AS SELECT 1 AS id")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        ctx.sql("CREATE VIEW v AS SELECT 1 AS id")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let csv = tempfile::NamedTempFile::with_suffix(".csv").unwrap();
        std::fs::write(csv.path(), "id\n1\n").unwrap();
        ctx.sql(&format!(
            "CREATE EXTERNAL TABLE ext STORED AS CSV LOCATION '{}'",
            csv.path().display()
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();

        // A table must not show up as a view: dbt would then hold two cache
        // entries for it and reach for `DROP VIEW` on a table.
        // Nor an external table, which has a definition too.
        assert_eq!(rows(&ctx, user_views).await, vec!["v"]);
        assert_eq!(rows(&ctx, user_tables).await, vec!["ext", "t"]);
    }

    #[tokio::test]
    async fn pg_namespace_lists_schemas() {
        let ctx = shimmed().await;
        let schemas = rows(&ctx, "SELECT nspname FROM pg_namespace").await;
        assert!(schemas.contains(&"public".to_owned()), "got {schemas:?}");
    }

    /// Another database's schemas and tables are not this one's.
    #[tokio::test]
    async fn other_databases_are_not_listed() {
        let ctx = shimmed().await;
        for statement in [
            "CREATE DATABASE other",
            "CREATE SCHEMA other.analytics",
            "CREATE TABLE other.analytics.model AS SELECT 1 AS id",
            "CREATE VIEW other.analytics.v AS SELECT 1 AS id",
        ] {
            ctx.sql(statement).await.unwrap().collect().await.unwrap();
        }
        let schemas = rows(&ctx, "SELECT nspname FROM pg_namespace").await;
        assert!(
            !schemas.contains(&"analytics".to_owned()),
            "got {schemas:?}"
        );
        assert!(
            rows(
                &ctx,
                "SELECT tablename FROM pg_tables WHERE tablename = 'model'"
            )
            .await
            .is_empty()
        );
        assert!(
            rows(&ctx, "SELECT viewname FROM pg_views WHERE viewname = 'v'")
                .await
                .is_empty()
        );
    }

    #[tokio::test]
    async fn empty_catalogs_still_have_the_shape_dbt_unions() {
        let ctx = shimmed().await;
        assert!(
            rows(&ctx, "SELECT matviewname FROM pg_matviews")
                .await
                .is_empty()
        );
        assert!(
            rows(
                &ctx,
                "SELECT proname FROM pg_proc JOIN pg_namespace AS ns ON pronamespace = ns.oid",
            )
            .await
            .is_empty()
        );
    }

    #[test]
    fn the_dependency_walk_is_recognized() {
        assert!(is_relation_dependency_query(
            "select distinct x from pg_class \
             join pg_depend as d on d.classid = 'pg_rewrite'::regclass",
        ));
        assert!(!is_relation_dependency_query("SELECT * FROM pg_tables"));
        assert!(!is_relation_dependency_query(
            "INSERT INTO notes VALUES ('pg_depend joins ''pg_rewrite''::regclass')"
        ));
    }
}
