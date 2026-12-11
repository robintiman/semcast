//! AST-level accommodations for Postgres clients that emit SQL DataFusion
//! doesn't quite accept.

use datafusion::sql::TableReference;
use datafusion::sql::parser::Statement;
use datafusion::sql::sqlparser::ast::Statement as SQLStatement;
use datafusion::sql::sqlparser::parser::Parser;

use crate::sql::SemcastDialect;

/// Treat `CREATE TEMPORARY TABLE` as a plain `CREATE TABLE`.
///
/// DataFusion rejects the keyword outright, and dbt's incremental
/// materialization leans on it: it stages the new rows in `<model>__dbt_tmp`,
/// appends them, then drops it. A regular table gets the same result: the
/// staging relation is created and dropped inside one materialization.
///
/// What's lost is the isolation: a temporary table is private to its session
/// and vanishes when the session ends. A semcast server shares one context
/// across connections, so the staging table is briefly visible to everyone,
/// and a crash mid-materialization leaves it behind. It is an in-memory
/// table, so the durable catalog never saves it.
pub fn demote_temporary_tables(statement: &mut Statement) {
    if let Statement::Statement(inner) = statement
        && let SQLStatement::CreateTable(create) = inner.as_mut()
    {
        create.temporary = false;
    }
}

/// The table a `CREATE TEMPORARY TABLE` statement defines, so the server
/// can drop it when the connection that made it closes, as Postgres would.
pub fn temporary_table(statement: &str) -> Option<TableReference> {
    let statements = Parser::parse_sql(&SemcastDialect::default(), statement).ok()?;
    match statements.as_slice() {
        [SQLStatement::CreateTable(create)] if create.temporary => {
            crate::sql::rename::table_reference(&create.name)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::model::MockModel;
    use crate::semcast_context;
    use crate::sql::{SemcastStatement, parse_semcast_statement};

    fn parse(sql: &str) -> Statement {
        match parse_semcast_statement(sql).unwrap() {
            SemcastStatement::Sql(statement, _) => statement,
            SemcastStatement::Ddl(..) => panic!("not semantic DDL: {sql}"),
        }
    }

    fn is_temporary(statement: &Statement) -> bool {
        matches!(
            statement,
            Statement::Statement(inner)
                if matches!(inner.as_ref(), SQLStatement::CreateTable(c) if c.temporary),
        )
    }

    #[test]
    fn temporary_is_dropped_from_create_table() {
        let mut statement = parse("CREATE TEMPORARY TABLE t AS SELECT 1");
        assert!(is_temporary(&statement));
        demote_temporary_tables(&mut statement);
        assert!(!is_temporary(&statement));
    }

    #[test]
    fn a_temporary_table_is_named() {
        assert_eq!(
            temporary_table(r#"create temporary table "inc__dbt_tmp1" as (select 1)"#),
            Some(TableReference::bare("inc__dbt_tmp1")),
        );
        assert_eq!(temporary_table("CREATE TABLE t AS SELECT 1"), None);
        assert_eq!(temporary_table("SELECT 1"), None);
    }

    #[tokio::test]
    async fn temporary_tables_are_queryable() {
        let ctx = semcast_context(Arc::new(MockModel::default()));
        crate::sql(&ctx, "CREATE TEMPORARY TABLE staging AS SELECT 1 AS id")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();

        let rows = crate::sql(&ctx, "SELECT id FROM staging")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(rows.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    }
}
