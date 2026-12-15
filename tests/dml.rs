//! The DML dbt sends that DataFusion can't run on its own: `DELETE` with an
//! `IN (SELECT ...)` (the `delete+insert` incremental), `UPDATE ... FROM`
//! (snapshots) and `MERGE` (the `merge` incremental).

use std::sync::Arc;

use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::execution::context::SessionContext;
use semcast::model::MockModel;
use semcast::semcast_context;

async fn run(ctx: &SessionContext, sql: &str) -> String {
    let batches = semcast::sql(ctx, sql)
        .await
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .collect()
        .await
        .unwrap_or_else(|e| panic!("{sql}: {e}"));
    pretty_format_batches(&batches).unwrap().to_string()
}

async fn tables() -> SessionContext {
    let ctx = semcast_context(Arc::new(MockModel::default()));
    run(
        &ctx,
        "CREATE TABLE t AS SELECT * FROM (VALUES (1, 'a'), (2, 'b'), (3, 'c')) AS v(id, name)",
    )
    .await;
    run(
        &ctx,
        "CREATE TABLE s AS SELECT * FROM (VALUES (2, 'B'), (4, 'D')) AS v(id, name)",
    )
    .await;
    ctx
}

async fn rows(ctx: &SessionContext) -> String {
    run(ctx, "SELECT id, name FROM t ORDER BY id").await
}

#[tokio::test]
async fn delete_with_an_uncorrelated_subquery() {
    let ctx = tables().await;
    // dbt's delete+insert, as it writes it.
    run(
        &ctx,
        "delete from t as DBT_INTERNAL_DEST where (id) in (select distinct id from s as DBT_INTERNAL_SOURCE)",
    )
    .await;
    let out = rows(&ctx).await;
    assert!(!out.contains("| 2  |") && out.contains("| 3  |"), "{out}");
    // Nothing to delete is no error, and NOT IN keeps the rest.
    run(
        &ctx,
        "DELETE FROM t WHERE id IN (SELECT id FROM s WHERE id > 100)",
    )
    .await;
    run(&ctx, "DELETE FROM t WHERE id NOT IN (SELECT id - 1 FROM s)").await;
    let out = rows(&ctx).await;
    assert!(out.contains("| 1  |") && out.contains("| 3  |"), "{out}");
}

#[tokio::test]
async fn a_correlated_subquery_is_still_refused() {
    let ctx = tables().await;
    let err = semcast::sql(
        &ctx,
        "DELETE FROM t WHERE EXISTS (SELECT 1 FROM s WHERE s.id = t.id)",
    )
    .await
    .expect_err("correlated")
    .to_string();
    assert!(err.contains("correlated subquery"), "{err}");
}

#[tokio::test]
async fn update_from_sets_matched_rows() {
    let ctx = tables().await;
    // dbt's snapshot update, with the target fully qualified.
    let out = run(
        &ctx,
        "update \"datafusion\".\"public\".\"t\" set name = SRC.name from s as SRC \
         where SRC.id::text = \"datafusion\".\"public\".\"t\".id::text \
         and \"datafusion\".\"public\".\"t\".name is not null",
    )
    .await;
    assert!(out.contains("| 1     |"), "one row updated: {out}");
    let out = rows(&ctx).await;
    assert!(out.contains("| 2  | B    |"), "{out}");
    assert!(
        out.contains("| 1  | a    |") && out.contains("| 3  | c    |"),
        "{out}"
    );
    // An alias works too, and so does a computed value cast to the column.
    run(
        &ctx,
        "UPDATE t AS x SET id = s.id * 10 FROM s WHERE s.name = upper(x.name)",
    )
    .await;
    let out = rows(&ctx).await;
    assert!(out.contains("| 20 | B    |"), "{out}");
}

#[tokio::test]
async fn merge_updates_matches_and_inserts_the_rest() {
    let ctx = tables().await;
    // dbt's merge incremental, as it writes it.
    let out = run(
        &ctx,
        "merge into t as DBT_INTERNAL_DEST using s as DBT_INTERNAL_SOURCE \
         on (DBT_INTERNAL_SOURCE.id = DBT_INTERNAL_DEST.id) \
         when matched then update set \"name\" = DBT_INTERNAL_SOURCE.\"name\" \
         when not matched then insert (\"id\", \"name\") \
         values (DBT_INTERNAL_SOURCE.\"id\", DBT_INTERNAL_SOURCE.\"name\")",
    )
    .await;
    assert!(out.contains("| 2     |"), "one update, one insert: {out}");
    let out = rows(&ctx).await;
    for row in [
        "| 1  | a    |",
        "| 2  | B    |",
        "| 3  | c    |",
        "| 4  | D    |",
    ] {
        assert!(out.contains(row), "{row}: {out}");
    }
    run(
        &ctx,
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED AND s.name = 'D' THEN DELETE",
    )
    .await;
    let out = rows(&ctx).await;
    assert!(
        !out.contains("| 4  |") && out.contains("| 2  | B    |"),
        "{out}"
    );
}

#[tokio::test]
async fn a_view_over_an_updated_table_sees_the_update() {
    let ctx = tables().await;
    run(&ctx, "CREATE VIEW v AS SELECT name FROM t WHERE id = 2").await;
    run(&ctx, "UPDATE t SET name = s.name FROM s WHERE s.id = t.id").await;
    let out = run(&ctx, "SELECT name FROM v").await;
    assert!(
        out.contains("| B    |"),
        "the table is written in place: {out}"
    );
}

#[tokio::test]
async fn unsupported_merge_clauses_are_refused() {
    let ctx = tables().await;
    let err = semcast::sql(
        &ctx,
        "MERGE INTO t USING s ON t.id = s.id \
         WHEN MATCHED AND s.id = 2 THEN UPDATE SET name = 'x' \
         WHEN MATCHED THEN DELETE",
    )
    .await
    .expect_err("two WHEN MATCHED")
    .to_string();
    assert!(err.contains("MERGE supports"), "{err}");
}

/// A condition that names no column is settled before the table sees the
/// statement: DataFusion hands a table only conditions on its columns, so
/// a constant one would otherwise vanish and the statement touch every row.
#[tokio::test]
async fn a_constant_condition_is_honored() {
    let ctx = tables().await;
    for sql in [
        "DELETE FROM t WHERE false",
        "DELETE FROM t WHERE 1 = 0",
        "DELETE FROM t WHERE id = 1 AND false",
        "DELETE FROM t WHERE NULL",
        "UPDATE t SET name = 'z' WHERE false",
        "UPDATE t SET name = 'z' WHERE id = 1 AND 1 = 2",
    ] {
        run(&ctx, sql).await;
        let out = rows(&ctx).await;
        for row in ["| 1  | a    |", "| 2  | b    |", "| 3  | c    |"] {
            assert!(out.contains(row), "{sql}: {out}");
        }
    }
    run(&ctx, "DELETE FROM t WHERE id = 1 AND true").await;
    let out = rows(&ctx).await;
    assert!(!out.contains("| 1  |") && out.contains("| 2  |"), "{out}");
}

#[tokio::test]
async fn exists_needs_a_row_not_a_column() {
    let ctx = tables().await;
    run(
        &ctx,
        "DELETE FROM t WHERE EXISTS (SELECT * FROM s WHERE s.id > 100)",
    )
    .await;
    assert!(rows(&ctx).await.contains("| 1  | a    |"));
    run(
        &ctx,
        "DELETE FROM t WHERE id = 1 AND EXISTS (SELECT * FROM s)",
    )
    .await;
    let out = rows(&ctx).await;
    assert!(!out.contains("| 1  |") && out.contains("| 2  |"), "{out}");
}

#[tokio::test]
async fn merge_refuses_a_row_matched_twice() {
    let ctx = tables().await;
    run(&ctx, "INSERT INTO s VALUES (2, 'B2')").await;
    let err = semcast::sql(
        &ctx,
        "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET name = s.name",
    )
    .await
    .expect_err("two source rows for id 2")
    .to_string();
    assert!(err.contains("more than once"), "{err}");
    assert!(rows(&ctx).await.contains("| 2  | b    |"), "unchanged");
}

/// With an alias, the bare name is free for another table, as in Postgres.
#[tokio::test]
async fn an_alias_frees_the_bare_name() {
    let ctx = tables().await;
    run(
        &ctx,
        "UPDATE t AS d SET name = t.name FROM s AS t WHERE d.id = t.id",
    )
    .await;
    let out = rows(&ctx).await;
    assert!(
        out.contains("| 2  | B    |") && out.contains("| 1  | a    |"),
        "{out}"
    );
    // A nested query's own `t` is left alone.
    run(
        &ctx,
        "UPDATE t SET name = 'n' FROM s \
         WHERE s.id = t.id AND t.id IN (SELECT t.id FROM t WHERE t.name = 'B')",
    )
    .await;
    assert!(rows(&ctx).await.contains("| 2  | n    |"));
}

#[tokio::test]
async fn unquoted_names_fold_to_lowercase() {
    let ctx = tables().await;
    run(&ctx, "UPDATE T SET Name = S.name FROM S WHERE S.id = T.id").await;
    assert!(rows(&ctx).await.contains("| 2  | B    |"));
}

/// A write-back that can't insert leaves the table as it was.
#[tokio::test]
async fn a_failed_write_back_keeps_the_rows() {
    let ctx = tables().await;
    run(&ctx, "CREATE TABLE n (id INT NOT NULL, name TEXT)").await;
    run(&ctx, "INSERT INTO n VALUES (1, 'a'), (2, 'b')").await;
    let err = semcast::sql(
        &ctx,
        "UPDATE n SET id = s.x FROM (SELECT 2 AS id, CAST(NULL AS INT) AS x) AS s WHERE s.id = n.id",
    )
    .await
    .expect_err("NULL into NOT NULL")
    .to_string();
    assert!(err.contains("NULL"), "{err}");
    let out = run(&ctx, "SELECT id, name FROM n ORDER BY id").await;
    assert!(
        out.contains("| 1  | a    |") && out.contains("| 2  | b    |"),
        "{out}"
    );
}

/// dbt's `delete+insert` with a key of several columns.
#[tokio::test]
async fn delete_using_deletes_the_matched_rows() {
    let ctx = tables().await;
    run(
        &ctx,
        "delete from t as DBT_INTERNAL_DEST using s as DBT_INTERNAL_SOURCE \
         where (DBT_INTERNAL_SOURCE.id = DBT_INTERNAL_DEST.id and lower(DBT_INTERNAL_SOURCE.name) = DBT_INTERNAL_DEST.name)",
    )
    .await;
    let out = rows(&ctx).await;
    assert!(
        !out.contains("| 2  |") && out.contains("| 1  |") && out.contains("| 3  |"),
        "{out}"
    );
}

#[tokio::test]
async fn explain_analyze_refuses_what_only_the_statement_settles() {
    let ctx = tables().await;
    for sql in [
        "EXPLAIN ANALYZE DELETE FROM t WHERE id IN (SELECT id FROM s)",
        "EXPLAIN ANALYZE DELETE FROM t WHERE false",
    ] {
        let err = semcast::sql(&ctx, sql).await.expect_err(sql).to_string();
        assert!(err.contains("EXPLAIN ANALYZE"), "{sql}: {err}");
    }
    assert!(
        rows(&ctx).await.contains("| 1  | a    |"),
        "nothing deleted"
    );
}

/// MERGE may match on MEANS; a row the model fails on refuses it, rather
/// than count as unmatched and be inserted twice.
#[tokio::test]
async fn merge_on_means_refuses_a_failed_row() {
    let model = Arc::new(MockModel::answering_yes_to(["same"]).failing_on(["flaky"]));
    let ctx = semcast_context(Arc::clone(&model) as _);
    run(
        &ctx,
        "CREATE TABLE t AS SELECT * FROM (VALUES (1, 'same a'), (2, 'flaky b')) AS v(id, name)",
    )
    .await;
    run(
        &ctx,
        "CREATE TABLE s AS SELECT * FROM (VALUES (9, 'x')) AS v(id, name)",
    )
    .await;
    let sql = "MERGE INTO t USING s ON t.name MEANS 'the same thing as before' \
               WHEN NOT MATCHED THEN INSERT (id, name) VALUES (s.id, s.name)";
    let err = semcast::sql(&ctx, sql).await.expect_err(sql).to_string();
    assert!(err.contains("model failed"), "{err}");
    let out = run(&ctx, "SELECT count(*) AS n FROM t").await;
    assert!(out.contains("| 2 |"), "nothing inserted: {out}");
}

/// A table in several partitions reads back in any order; that is not a
/// change.
#[tokio::test]
async fn a_table_in_partitions_updates() {
    let ctx = tables().await;
    run(
        &ctx,
        "CREATE TABLE p AS SELECT 1 AS id, 'a' AS name UNION ALL SELECT 2, 'b' \
         UNION ALL SELECT 3, 'c' UNION ALL SELECT 4, 'd'",
    )
    .await;
    for _ in 0..5 {
        run(
            &ctx,
            "UPDATE p SET name = upper(s.name) FROM s WHERE s.id = p.id",
        )
        .await;
    }
    let out = run(&ctx, "SELECT id, name FROM p ORDER BY id").await;
    assert!(
        out.contains("| 2  | B    |")
            && out.contains("| 4  | D    |")
            && out.contains("| 3  | c    |"),
        "{out}"
    );
}

/// A row the model fails on in a subquery would be left out of its answer,
/// and deleted under NOT, however it is written: the statement is refused.
#[tokio::test]
async fn a_failed_row_under_not_in_refuses_the_delete() {
    let model = Arc::new(MockModel::answering_yes_to(["keep"]).failing_on(["flaky"]));
    let ctx = semcast_context(Arc::clone(&model) as _);
    run(
        &ctx,
        "CREATE TABLE notes AS SELECT * FROM (VALUES (1, 'keep this'), (2, 'flaky one'), (3, 'drop')) AS v(id, body)",
    )
    .await;
    for sql in [
        "DELETE FROM notes WHERE id NOT IN (SELECT id FROM notes WHERE body MEANS 'worth keeping')",
        "DELETE FROM notes WHERE NOT (id IN (SELECT id FROM notes WHERE body MEANS 'worth keeping'))",
        "DELETE FROM notes USING notes AS o WHERE o.id = notes.id \
         AND notes.id NOT IN (SELECT id FROM notes WHERE body MEANS 'worth keeping')",
    ] {
        let err = semcast::sql(&ctx, sql).await.expect_err(sql).to_string();
        assert!(err.contains("model failed"), "{sql}: {err}");
        let out = run(&ctx, "SELECT id FROM notes ORDER BY id").await;
        assert!(out.contains("| 2  |"), "the failed row stays: {out}");
    }
}

/// `"T"` and `t` are two tables: a column of one is not the other's.
#[tokio::test]
async fn a_quoted_name_is_its_own_table() {
    let ctx = tables().await;
    run(
        &ctx,
        r#"CREATE TABLE "T" AS SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS v(id, name)"#,
    )
    .await;
    run(
        &ctx,
        r#"UPDATE "T" SET name = 'x' FROM t WHERE t.id = "T".id AND t.name = 'a'"#,
    )
    .await;
    let out = run(&ctx, r#"SELECT id, name FROM "T" ORDER BY id"#).await;
    assert!(
        out.contains("| 1  | x    |") && out.contains("| 2  | b    |"),
        "{out}"
    );
}

#[tokio::test]
async fn a_volatile_condition_naming_no_column_is_refused() {
    let ctx = tables().await;
    let sql = "DELETE FROM t WHERE random() < 0.5";
    let err = semcast::sql(&ctx, sql).await.expect_err(sql).to_string();
    assert!(err.contains("volatile"), "{err}");
    assert!(rows(&ctx).await.contains("| 3  | c    |"));
}

/// A subquery answering only NULL leaves a condition that never holds:
/// nothing is touched, not every row.
#[tokio::test]
async fn a_null_answer_touches_nothing() {
    let ctx = tables().await;
    for sql in [
        "DELETE FROM t WHERE id = (SELECT max(id) FROM s WHERE id > 100)",
        "DELETE FROM t WHERE id IN (SELECT CAST(NULL AS BIGINT) FROM s LIMIT 1)",
        "UPDATE t SET name = 'z' WHERE id = (SELECT max(id) FROM s WHERE id > 100)",
    ] {
        run(&ctx, sql).await;
        let out = rows(&ctx).await;
        for row in ["| 1  | a    |", "| 2  | b    |", "| 3  | c    |"] {
            assert!(out.contains(row), "{sql}: {out}");
        }
    }
}

/// A MERGE whose inserts can't land writes none of its updates either.
#[tokio::test]
async fn a_merge_with_a_bad_insert_changes_nothing() {
    let ctx = tables().await;
    run(&ctx, "CREATE TABLE n (id INT NOT NULL, name TEXT)").await;
    run(&ctx, "INSERT INTO n VALUES (2, 'b')").await;
    let sql = "MERGE INTO n USING (SELECT * FROM (VALUES (2, 'B'), (CAST(NULL AS INT), 'X')) AS v(id, name)) AS s \
               ON n.id = s.id \
               WHEN MATCHED THEN UPDATE SET name = s.name \
               WHEN NOT MATCHED THEN INSERT (id, name) VALUES (s.id, s.name)";
    let err = semcast::sql(&ctx, sql).await.expect_err(sql).to_string();
    assert!(err.contains("NULL"), "{err}");
    let out = run(&ctx, "SELECT id, name FROM n").await;
    assert!(out.contains("| 2  | b    |"), "not updated: {out}");
}

/// An insert value that won't convert is refused before any update lands.
#[tokio::test]
async fn a_merge_with_an_unconvertible_insert_changes_nothing() {
    let ctx = tables().await;
    run(&ctx, "CREATE TABLE n (id INT NOT NULL, name TEXT)").await;
    run(&ctx, "INSERT INTO n VALUES (2, 'b')").await;
    let sql = "MERGE INTO n USING (SELECT * FROM (VALUES (2, 'B', '2'), (3, 'X', 'abc')) AS v(id, name, code)) AS s \
               ON n.id = s.id \
               WHEN MATCHED THEN UPDATE SET name = s.name \
               WHEN NOT MATCHED THEN INSERT (id, name) VALUES (s.code, s.name)";
    let err = semcast::sql(&ctx, sql).await.expect_err(sql).to_string();
    assert!(err.contains("can't hold"), "{err}");
    let out = run(&ctx, "SELECT id, name FROM n").await;
    assert!(out.contains("| 2  | b    |"), "not updated: {out}");
}

/// A NOT NULL column with a DEFAULT may be left out of the insert.
#[tokio::test]
async fn a_merge_insert_may_leave_out_a_defaulted_column() {
    let ctx = tables().await;
    run(
        &ctx,
        "CREATE TABLE n (id INT, status TEXT NOT NULL DEFAULT 'new')",
    )
    .await;
    run(
        &ctx,
        "MERGE INTO n USING (SELECT * FROM (VALUES (7)) AS v(id)) AS s ON n.id = s.id \
         WHEN NOT MATCHED THEN INSERT (id) VALUES (s.id)",
    )
    .await;
    let out = run(&ctx, "SELECT id, status FROM n").await;
    assert!(out.contains("| 7  | new    |"), "{out}");
}

/// A plain EXPLAIN changes nothing (DataFusion would carry out the write
/// while planning it) and is not refused like EXPLAIN ANALYZE.
#[tokio::test]
async fn plain_explain_of_a_write_changes_nothing() {
    let ctx = tables().await;
    for sql in [
        "EXPLAIN DELETE FROM t WHERE id = 3",
        "EXPLAIN DELETE FROM t WHERE false",
        "EXPLAIN DELETE FROM t WHERE id IN (SELECT id FROM s)",
        "EXPLAIN UPDATE t SET name = 'z' WHERE id = 3",
    ] {
        let plan = run(&ctx, sql).await;
        let out = rows(&ctx).await;
        assert!(out.contains("| 3  | c    |"), "{sql}: {plan}\n{out}");
    }
}

/// An INSERT column the target lacks, or one named twice, is refused before
/// any update lands.
#[tokio::test]
async fn a_merge_insert_with_a_bad_column_changes_nothing() {
    for columns in ["(id, nmae)", "(id, id)"] {
        let ctx = tables().await;
        let sql = format!(
            "MERGE INTO t USING s ON t.id = s.id \
             WHEN MATCHED THEN UPDATE SET name = s.name \
             WHEN NOT MATCHED THEN INSERT {columns} VALUES (s.id, s.name)"
        );
        let err = semcast::sql(&ctx, &sql).await.expect_err(&sql).to_string();
        assert!(err.contains("MERGE INSERT names column"), "{err}");
        assert!(rows(&ctx).await.contains("| 2  | b    |"), "{sql}");
    }
}

/// ANY/ALL over a subquery would reach the table as no condition at all.
#[tokio::test]
async fn any_or_all_of_a_subquery_is_refused() {
    let ctx = tables().await;
    for sql in [
        "DELETE FROM t WHERE id = ANY (SELECT id FROM s)",
        "UPDATE t SET name = 'z' WHERE id > ALL (SELECT id FROM s)",
    ] {
        let err = semcast::sql(&ctx, sql).await.expect_err(sql).to_string();
        assert!(err.contains("ANY or ALL"), "{sql}: {err}");
    }
    let out = rows(&ctx).await;
    assert!(
        out.contains("| 1  | a    |") && out.contains("| 3  | c    |"),
        "{out}"
    );
}

/// A table with a MAP column (no row format) still updates.
#[tokio::test]
async fn a_table_with_a_map_column_updates() {
    let ctx = tables().await;
    run(
        &ctx,
        "CREATE TABLE m AS SELECT 2 AS id, MAP(['k'], ['v']) AS attrs, 'b' AS name",
    )
    .await;
    run(&ctx, "UPDATE m SET name = s.name FROM s WHERE s.id = m.id").await;
    let out = run(&ctx, "SELECT name FROM m").await;
    assert!(out.contains("| B    |"), "{out}");
}
