//! Accommodations for Postgres clients that emit SQL DataFusion doesn't
//! quite accept: `CREATE TEMPORARY TABLE`.
//!
//! DataFusion refuses the keyword, and dbt's incremental materialization
//! leans on it: it stages the new rows in `<model>__dbt_tmp`, appends them,
//! and lets the table vanish with the connection. A semcast server shares
//! one context across connections, so a temporary table is a shared
//! in-memory table (never saved by the durable catalog), visible to everyone
//! while it lives.
//!
//! What makes it temporary is its owner. A connection runs each statement
//! inside [`with_temporary_tables`]; a temporary table created there is
//! built and registered here, and the exact provider registered is pushed
//! to the connection's list, which drops it when the connection closes. No
//! name is looked up to decide ownership, so a table another connection
//! defines under the same name is never mistaken for this one's. Outside
//! such a scope (a `SUBMIT`ted job, the library API) nothing owns it, and it
//! is a plain table.

use std::sync::{Arc, Mutex, Weak};

use datafusion::catalog::TableProvider;
use datafusion::dataframe::DataFrame;
use datafusion::datasource::MemTable;
use datafusion::error::DataFusionError;
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::{CreateMemoryTable, LogicalPlanBuilder};
use datafusion::sql::TableReference;
use datafusion::sql::parser::Statement;
use datafusion::sql::sqlparser::ast::Statement as SQLStatement;

use crate::SemcastError;

/// The temporary tables one connection created, each with the provider it
/// registered. Weak: a table dropped by name frees its rows at once, not
/// when the connection closes.
pub type TemporaryTables = Arc<Mutex<Vec<(TableReference, Weak<dyn TableProvider>)>>>;

tokio::task_local! {
    static TEMPORARY_TABLES: TemporaryTables;
}

/// Run `statement` with temporary tables it creates recorded in `tables`.
pub async fn with_temporary_tables<F: Future>(tables: TemporaryTables, statement: F) -> F::Output {
    TEMPORARY_TABLES.scope(tables, statement).await
}

/// Clear `TEMPORARY` so DataFusion plans the statement, and say whether it
/// was set. `CREATE OR REPLACE TEMPORARY TABLE`, which Postgres doesn't
/// accept either, is refused: here it would replace a shared table, not
/// shadow it.
pub fn demote_temporary_tables(statement: &mut Statement) -> crate::Result<bool> {
    if let Statement::Statement(inner) = statement
        && let SQLStatement::CreateTable(create) = inner.as_mut()
        && create.temporary
    {
        if create.or_replace {
            return Err(plan_error(
                "CREATE OR REPLACE TEMPORARY TABLE is not supported: a temporary table is \
                 shared here, so it would replace the table for every connection",
            ));
        }
        create.temporary = false;
        return Ok(true);
    }
    Ok(false)
}

/// Create the temporary table `create` defines and record it for the
/// connection, or `None` when no connection is there to own it: the caller
/// then defines a plain table.
pub async fn create_temporary_table(
    ctx: &SessionContext,
    create: &CreateMemoryTable,
) -> Option<crate::Result<DataFrame>> {
    let tables = TEMPORARY_TABLES.try_with(Arc::clone).ok()?;
    Some(create_owned(ctx, create, &tables).await)
}

async fn create_owned(
    ctx: &SessionContext,
    create: &CreateMemoryTable,
    tables: &TemporaryTables,
) -> crate::Result<DataFrame> {
    let name = &create.name;
    let taken = || -> crate::Result<DataFrame> {
        if create.if_not_exists {
            let no_rows = LogicalPlanBuilder::empty(false).build()?;
            Ok(DataFrame::new(ctx.state(), no_rows))
        } else {
            Err(plan_error(&format!("table {name} already exists")))
        }
    };
    if ctx.table_exist(name.clone())? {
        return taken();
    }
    let rows = ctx
        .execute_logical_plan(create.input.as_ref().clone())
        .await?;
    let schema = Arc::clone(rows.schema().inner());
    let batches = rows.collect().await?;
    let table = MemTable::try_new(schema, vec![batches])?
        .with_constraints(create.constraints.clone())
        .with_column_defaults(create.column_defaults.iter().cloned().collect());
    let provider: Arc<dyn TableProvider> = Arc::new(table);
    // Another statement may have defined the name while the rows were
    // computed, and registering over it fails: its table stays.
    if let Err(error) = ctx.register_table(name.clone(), Arc::clone(&provider)) {
        return match ctx.table_exist(name.clone()) {
            Ok(true) => taken(),
            _ => Err(error.into()),
        };
    }
    let mut tables = tables.lock().expect("temporary tables poisoned");
    tables.retain(|(_, table)| table.strong_count() > 0);
    tables.push((name.clone(), Arc::downgrade(&provider)));
    let no_rows = LogicalPlanBuilder::empty(false).build()?;
    Ok(DataFrame::new(ctx.state(), no_rows))
}

/// Drop `tables`, as `DROP TABLE` would (an index on one goes with it), each
/// only while its name still holds the provider it was created with.
///
/// The name is checked before it is deregistered, and the provider the
/// deregistration gives back is checked again: one rebound in between is put
/// back, and if even that fails (a third statement took the name in that
/// instant) the loss is logged as an error.
pub async fn drop_temporary_tables(ctx: &SessionContext, tables: &TemporaryTables) {
    let tables = std::mem::take(&mut *tables.lock().expect("temporary tables poisoned"));
    for (name, provider) in tables {
        // Gone already: dropped by name, its rows freed.
        let Some(provider) = provider.upgrade() else {
            continue;
        };
        let current = ctx.table_provider(name.clone()).await;
        if !current.is_ok_and(|current| Arc::ptr_eq(&current, &provider)) {
            continue;
        }
        let dropped = match ctx.deregister_table(name.clone()) {
            Ok(Some(current)) if Arc::ptr_eq(&current, &provider) => {
                crate::catalog::forget_dropped(ctx, &name).await
            }
            Ok(Some(current)) => {
                if let Err(error) = ctx.register_table(name.clone(), current) {
                    tracing::error!(%name, %error, "a table rebound while a temporary one was dropped could not be put back");
                }
                Ok(())
            }
            Ok(None) => Ok(()),
            Err(error) => Err(error.into()),
        };
        if let Err(error) = dropped {
            tracing::warn!(%name, %error, "could not drop a temporary table");
        }
    }
}

fn plan_error(message: &str) -> SemcastError {
    SemcastError::DataFusion(DataFusionError::Plan(message.to_owned()))
}

#[cfg(test)]
mod tests {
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

    #[test]
    fn temporary_is_cleared_and_reported() {
        let mut statement = parse("CREATE TEMPORARY TABLE t AS SELECT 1");
        assert!(demote_temporary_tables(&mut statement).unwrap());
        assert!(!demote_temporary_tables(&mut statement).unwrap());

        let mut replace = parse("CREATE OR REPLACE TEMPORARY TABLE t AS SELECT 1");
        assert!(demote_temporary_tables(&mut replace).is_err());
    }

    async fn run(ctx: &SessionContext, sql: &str) -> crate::Result<usize> {
        let batches = crate::sql(ctx, sql).await?.collect().await?;
        Ok(batches.iter().map(|b| b.num_rows()).sum())
    }

    #[tokio::test]
    async fn without_a_connection_a_temporary_table_is_a_plain_one() {
        let ctx = semcast_context(Arc::new(MockModel::default()));
        run(&ctx, "CREATE TEMPORARY TABLE staging AS SELECT 1 AS id")
            .await
            .unwrap();
        assert_eq!(run(&ctx, "SELECT id FROM staging").await.unwrap(), 1);
    }

    #[tokio::test]
    async fn a_connection_drops_only_the_tables_it_created() {
        let ctx = semcast_context(Arc::new(MockModel::default()));
        run(&ctx, "CREATE TABLE kept AS SELECT 1 AS id")
            .await
            .unwrap();
        let tables = TemporaryTables::default();
        with_temporary_tables(Arc::clone(&tables), async {
            // Semcast syntax is rewritten before the table is built.
            run(
                &ctx,
                "CREATE TEMPORARY TABLE staging AS \
                 SELECT id FROM kept WHERE CAST(id AS VARCHAR) MEANS 'anything'",
            )
            .await
            .unwrap();
            // A name already taken is not this connection's.
            run(
                &ctx,
                "CREATE TEMPORARY TABLE IF NOT EXISTS kept AS SELECT 2 AS id",
            )
            .await
            .unwrap();
            assert!(
                run(&ctx, "CREATE TEMPORARY TABLE kept AS SELECT 2 AS id")
                    .await
                    .is_err()
            );
        })
        .await;
        assert_eq!(tables.lock().unwrap().len(), 1);
        assert!(ctx.table_exist("staging").unwrap());

        drop_temporary_tables(&ctx, &tables).await;
        assert!(!ctx.table_exist("staging").unwrap());
        assert_eq!(run(&ctx, "SELECT id FROM kept").await.unwrap(), 1);
    }

    /// A temporary table dropped by name frees its rows then, not when the
    /// connection closes; defaults it was declared with apply.
    #[tokio::test]
    async fn a_dropped_temporary_table_is_not_held() {
        let ctx = semcast_context(Arc::new(MockModel::default()));
        let tables = TemporaryTables::default();
        with_temporary_tables(Arc::clone(&tables), async {
            run(&ctx, "CREATE TEMPORARY TABLE staging AS SELECT 1 AS id")
                .await
                .unwrap();
            run(&ctx, "DROP TABLE staging").await.unwrap();
        })
        .await;
        let held = tables.lock().unwrap();
        assert!(held.iter().all(|(_, table)| table.strong_count() == 0));
    }

    #[tokio::test]
    async fn a_name_rebound_since_is_not_dropped() {
        let ctx = semcast_context(Arc::new(MockModel::default()));
        let tables = TemporaryTables::default();
        with_temporary_tables(Arc::clone(&tables), async {
            run(&ctx, "CREATE TEMPORARY TABLE staging AS SELECT 1 AS id")
                .await
                .unwrap();
        })
        .await;
        run(&ctx, "CREATE OR REPLACE TABLE staging AS SELECT 2 AS id")
            .await
            .unwrap();
        drop_temporary_tables(&ctx, &tables).await;
        assert!(ctx.table_exist("staging").unwrap());
    }
}
