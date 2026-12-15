//! Tests for roadmap step 4: typed extraction. This file covers the logical
//! rewrite (`CAST(... AS T)[.field]` → `SemExtract` node) and the plan-time
//! errors; end-to-end execution against the mock model lands with the physical
//! `SemExtractExec`.

use std::sync::Arc;

use datafusion::arrow::array::{Array, RecordBatch, StringArray};
use datafusion::execution::context::SessionContext;
use semcast::cache::InMemoryCache;
use semcast::model::MockModel;
use semcast::{semcast_context, semcast_context_with_cache};

/// A context with a `meetings` table and the README's `MeetingFacts` type.
async fn facts_context() -> SessionContext {
    facts_context_with(semcast_context(Arc::new(MockModel::default()))).await
}

/// A mock that fills the launch-stage fields from the transcript text.
fn json_mock() -> Arc<MockModel> {
    Arc::new(MockModel::answering_json_with(|req| {
        let stage = if req.input.contains("shipped") {
            "shipped"
        } else {
            "none"
        };
        serde_json::json!({
            "launch_stage": stage,
            "stage_quote": "the line",
            "products": [],
            "decisions": [],
        })
    }))
}

/// Load the `meetings` table (one shipped, one not, one NULL) and the type
/// into a caller-supplied context.
async fn facts_context_with(ctx: SessionContext) -> SessionContext {
    ctx.sql(
        "CREATE TABLE meetings AS
         SELECT * FROM (VALUES
             (1, 'we shipped offline sync'),
             (2, 'nothing notable happened'),
             (3, CAST(NULL AS VARCHAR))
         ) AS t(meeting_id, transcript)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    semcast::sql(
        &ctx,
        "CREATE SEMANTIC TYPE MeetingFacts AS (
             products  TEXT[]   'product names discussed in this meeting',
             decisions TEXT[]   'concrete decisions that were made',
             TOGETHER (
                 launch_stage ONEOF(none, idea, planned, scheduled, shipped)
                              'the furthest launch stage discussed',
                 stage_quote  TEXT 'the transcript line that shows that stage'
             )
         )",
    )
    .await
    .unwrap();
    ctx
}

async fn rows(ctx: &SessionContext, sql: &str) -> Vec<RecordBatch> {
    semcast::sql(ctx, sql)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap()
}

/// The (meeting_id, launch_stage) pairs from a two-column result.
fn stage_pairs(batches: &[RecordBatch]) -> Vec<(i64, Option<String>)> {
    use datafusion::arrow::array::Int64Array;
    let mut out = Vec::new();
    for batch in batches {
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let stages = batch
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for row in 0..batch.num_rows() {
            let stage = stages.is_valid(row).then(|| stages.value(row).to_owned());
            out.push((ids.value(row), stage));
        }
    }
    out
}

async fn optimized(ctx: &SessionContext, sql: &str) -> datafusion::logical_expr::LogicalPlan {
    semcast::sql(ctx, sql)
        .await
        .unwrap()
        .into_optimized_plan()
        .unwrap()
}

#[tokio::test]
async fn field_access_plans_a_sem_extract_node() {
    let ctx = facts_context().await;
    let plan = optimized(
        &ctx,
        "SELECT meeting_id, CAST(transcript AS MeetingFacts).launch_stage FROM meetings",
    )
    .await;
    let display = format!("{}", plan.display_indent());
    assert!(
        display.contains("SemExtract: MeetingFacts"),
        "no SemExtract in optimized plan:\n{display}"
    );
}

#[tokio::test]
async fn field_pushdown_pulls_the_together_closure_and_nothing_else() {
    let ctx = facts_context().await;
    // Referencing launch_stage pulls in its TOGETHER sibling stage_quote, but
    // not the independent products/decisions fields.
    let plan = optimized(
        &ctx,
        "SELECT CAST(transcript AS MeetingFacts).launch_stage FROM meetings",
    )
    .await;
    let display = format!("{}", plan.display_indent());
    assert!(
        display.contains("SemExtract: MeetingFacts [2 field(s)]"),
        "expected exactly the 2 TOGETHER fields:\n{display}"
    );
}

#[tokio::test]
async fn marker_outside_select_list_is_a_plan_error() {
    let ctx = facts_context().await;
    let err = semcast::sql(
        &ctx,
        "SELECT m.meeting_id FROM meetings m JOIN meetings n
         ON CAST(m.transcript AS MeetingFacts).launch_stage = n.transcript",
    )
    .await
    .unwrap()
    .into_optimized_plan()
    .unwrap_err();
    assert!(err.to_string().contains("to join or sort"), "got: {err}");
}

#[tokio::test]
async fn subquery_lets_you_group_on_an_extracted_field() {
    let ctx = facts_context().await;
    // The inner projection is rewritten first (BottomUp), so grouping on the
    // extracted column in the outer query is legal.
    let plan = optimized(
        &ctx,
        "SELECT stage, count(*) FROM (
             SELECT CAST(transcript AS MeetingFacts).launch_stage AS stage FROM meetings
         ) GROUP BY stage",
    )
    .await;
    let display = format!("{}", plan.display_indent());
    assert!(
        display.contains("SemExtract: MeetingFacts"),
        "no SemExtract under the aggregate:\n{display}"
    );
}

#[tokio::test]
async fn unknown_type_is_a_clear_error() {
    let ctx = facts_context().await;
    // A cast to an unregistered type is left alone by the rewrite, so it fails
    // in DataFusion's own type resolution.
    let err = semcast::sql(&ctx, "SELECT CAST(transcript AS Nonesuch).x FROM meetings").await;
    assert!(err.is_err(), "unknown type should not plan");
}

#[tokio::test]
async fn extraction_fills_values_and_null_source_stays_null() {
    let ctx = facts_context_with(semcast_context(json_mock())).await;
    let batches = rows(
        &ctx,
        "SELECT meeting_id, CAST(transcript AS MeetingFacts).launch_stage AS stage
         FROM meetings ORDER BY meeting_id",
    )
    .await;
    assert_eq!(
        stage_pairs(&batches),
        vec![
            (1, Some("shipped".to_owned())),
            (2, Some("none".to_owned())),
            // NULL transcript never reaches the model → NULL, no call.
            (3, None),
        ],
    );
}

#[tokio::test]
async fn field_pushdown_sends_only_the_together_closure() {
    let mock = json_mock();
    let ctx = facts_context_with(semcast_context(Arc::clone(&mock) as Arc<_>)).await;
    rows(
        &ctx,
        "SELECT CAST(transcript AS MeetingFacts).launch_stage FROM meetings",
    )
    .await;
    // Every request's schema carries exactly the TOGETHER closure — never the
    // independent products/decisions fields.
    let schemas = mock.completion_schemas();
    assert!(!schemas.is_empty(), "extraction made model calls");
    for schema in schemas.into_iter().flatten() {
        let props = schema["properties"].as_object().unwrap();
        let mut keys: Vec<&str> = props.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec!["launch_stage", "stage_quote"],
            "pushdown leaked fields"
        );
    }
}

#[tokio::test]
async fn rerun_is_served_from_cache() {
    let mock = json_mock();
    // A shared cache so the second run sees the first run's writes.
    let cache = Arc::new(InMemoryCache::default());
    let ctx = facts_context_with(semcast_context_with_cache(
        Arc::clone(&mock) as Arc<_>,
        cache,
    ))
    .await;
    let query =
        "SELECT CAST(transcript AS MeetingFacts).launch_stage FROM meetings ORDER BY meeting_id";
    rows(&ctx, query).await;
    let after_first = mock.completion_calls();
    assert!(after_first > 0, "first run calls the model");
    rows(&ctx, query).await;
    assert_eq!(
        mock.completion_calls(),
        after_first,
        "second run is fully cache-served",
    );
}

/// A store that counts how it is read.
#[derive(Debug, Default)]
struct CountingStore {
    inner: InMemoryCache,
    single_reads: std::sync::atomic::AtomicUsize,
    batched_reads: std::sync::atomic::AtomicUsize,
}

impl semcast::cache::SemanticCache for CountingStore {
    fn get(&self, key: &semcast::cache::CacheKey) -> Option<semcast::cache::CachedValue> {
        self.single_reads
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.inner.get(key)
    }
    fn put(&self, key: semcast::cache::CacheKey, value: semcast::cache::CachedValue) {
        self.inner.put(key, value);
    }
    fn get_many(
        &self,
        keys: &[semcast::cache::CacheKey],
    ) -> Vec<Option<semcast::cache::CachedValue>> {
        self.batched_reads
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        keys.iter().map(|key| self.inner.get(key)).collect()
    }
}

#[tokio::test]
async fn stored_extractions_are_read_once_per_batch() {
    let mock = json_mock();
    let store = Arc::new(CountingStore::default());
    let ctx = facts_context_with(semcast_context_with_cache(
        Arc::clone(&mock) as Arc<_>,
        Arc::clone(&store) as Arc<_>,
    ))
    .await;
    let query = "SELECT CAST(transcript AS MeetingFacts).products, \
                 CAST(transcript AS MeetingFacts).launch_stage FROM meetings";
    rows(&ctx, query).await;
    let calls = mock.completion_calls();
    let reads = |s: &CountingStore| {
        (
            s.single_reads.load(std::sync::atomic::Ordering::Relaxed),
            s.batched_reads.load(std::sync::atomic::Ordering::Relaxed),
        )
    };
    let before = reads(&store);
    rows(&ctx, query).await;
    let after = reads(&store);
    assert_eq!(
        mock.completion_calls(),
        calls,
        "the rerun is served from the store"
    );
    assert_eq!(after.0, before.0, "no field is read alone");
    assert_eq!(after.1 - before.1, 1, "one read for the whole batch");
}

#[tokio::test]
async fn means_and_cast_compose_extraction_runs_on_survivors_only() {
    // One mock answers both the MEANS verdict (schemaless) and the extraction
    // (schema). MEANS passes only the "shipped" row, so extraction runs on
    // that row alone.
    let mock = Arc::new(
        MockModel::answering_json_with(
            |_| serde_json::json!({ "launch_stage": "shipped", "stage_quote": "q" }),
        )
        .also_answering_yes_to(["shipped"]),
    );
    let ctx = facts_context_with(semcast_context(Arc::clone(&mock) as Arc<_>)).await;
    let batches = rows(
        &ctx,
        "SELECT meeting_id, CAST(transcript AS MeetingFacts).launch_stage AS stage
         FROM meetings WHERE transcript MEANS 'shipped a product' ORDER BY meeting_id",
    )
    .await;
    assert_eq!(
        stage_pairs(&batches),
        vec![(1, Some("shipped".to_owned()))],
        "only the MEANS survivor is extracted",
    );
    // Exactly one extraction (schema) request — for the single survivor.
    let schema_calls = mock
        .completion_schemas()
        .into_iter()
        .filter(Option::is_some)
        .count();
    assert_eq!(schema_calls, 1, "extraction runs only on the survivor");
}

/// A fact the document lacks is NULL, whether the model writes `null` or
/// the string `"null"` (a category's enum offers it; a text field past the
/// union cap has no other way); and it is an answer, stored, so a rerun
/// asks nothing.
#[tokio::test]
async fn an_absent_fact_is_null_and_stored() {
    let mock = Arc::new(MockModel::answering_json_with(|req| {
        let shipped = req.input.contains("shipped");
        serde_json::json!({
            "launch_stage": if shipped { "shipped" } else { "null" },
            "stage_quote": if shipped { "null" } else { "NULL " },
            "products": serde_json::Value::Null,
            "decisions": [],
        })
    }));
    let cache = Arc::new(InMemoryCache::default());
    let ctx = facts_context_with(semcast_context_with_cache(
        Arc::clone(&mock) as Arc<_>,
        cache,
    ))
    .await;
    let query = "SELECT meeting_id,
                        CAST(transcript AS MeetingFacts).launch_stage,
                        CAST(transcript AS MeetingFacts).stage_quote,
                        CAST(transcript AS MeetingFacts).products
                 FROM meetings ORDER BY meeting_id";
    let batches = rows(&ctx, query).await;
    assert_eq!(
        stage_pairs(&batches),
        vec![(1, Some("shipped".to_owned())), (2, None), (3, None)],
    );
    for batch in &batches {
        assert_eq!(
            batch.column(2).null_count(),
            batch.num_rows(),
            "\"null\" is NULL"
        );
        assert_eq!(
            batch.column(3).null_count(),
            batch.num_rows(),
            "a null list is NULL"
        );
    }
    let after_first = mock.completion_calls();
    assert_eq!(after_first, 2, "one call for each non-NULL row");
    rows(&ctx, query).await;
    assert_eq!(
        mock.completion_calls(),
        after_first,
        "null answers are stored"
    );
}

/// A list holds what was found: a null item is dropped, not kept as NULL.
#[tokio::test]
async fn a_null_list_item_is_dropped() {
    use datafusion::arrow::array::ListArray;
    let mock = Arc::new(MockModel::answering_json_with(|_| {
        serde_json::json!({
            "launch_stage": "none",
            "stage_quote": "q",
            "products": [serde_json::Value::Null, "offline sync"],
            "decisions": [],
        })
    }));
    let ctx = facts_context_with(semcast_context(mock)).await;
    let batches = rows(
        &ctx,
        "SELECT CAST(transcript AS MeetingFacts).products FROM meetings WHERE meeting_id = 1",
    )
    .await;
    let lists = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();
    let items = lists.value(0);
    let items = items.as_any().downcast_ref::<StringArray>().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items.value(0), "offline sync");
}

/// A replace re-plans views over the type, whatever letters its name has,
/// from the statement as written.
#[tokio::test]
async fn a_replace_re_plans_views_from_their_text() {
    let ctx = facts_context_with(semcast_context(json_mock())).await;
    rows(
        &ctx,
        "CREATE SEMANTIC TYPE Ärende AS (stage TEXT 'the launch stage', quote TEXT 'a line')",
    )
    .await;
    rows(
        &ctx,
        "CREATE VIEW d AS SELECT SEMANTIC DISTINCT ON (transcript) meeting_id,
                CAST(transcript AS Ärende).stage AS stage
         FROM meetings WITH SIMILARITY 0.95",
    )
    .await;
    let error = semcast::sql(
        &ctx,
        "CREATE OR REPLACE SEMANTIC TYPE Ärende AS (quote TEXT 'a line')",
    )
    .await
    .expect_err("the view reads the removed field")
    .to_string();
    assert!(error.contains("view"), "{error}");
    rows(
        &ctx,
        "CREATE OR REPLACE SEMANTIC TYPE Ärende AS (stage TEXT 'the stage', quote TEXT 'a line')",
    )
    .await;
    let provider = ctx.table_provider("d").await.unwrap();
    let view = provider
        .downcast_ref::<datafusion::datasource::ViewTable>()
        .unwrap();
    let definition = view.definition().unwrap();
    assert!(definition.contains("WITH SIMILARITY 0.95"), "{definition}");
}

/// A view whose text no longer plans for another reason (its table was
/// dropped; it still reads the table it was planned over) doesn't block a
/// replace: it is left as it is.
#[tokio::test]
async fn a_view_stale_for_another_reason_does_not_block_a_replace() {
    let ctx = facts_context_with(semcast_context(json_mock())).await;
    rows(
        &ctx,
        "CREATE SEMANTIC TYPE Ticket AS (stage TEXT 'the launch stage', quote TEXT 'a line')",
    )
    .await;
    rows(&ctx, "CREATE TABLE copy AS SELECT * FROM meetings").await;
    rows(
        &ctx,
        "CREATE VIEW over_copy AS SELECT CAST(transcript AS Ticket).stage AS stage FROM copy",
    )
    .await;
    rows(&ctx, "DROP TABLE copy").await;
    let before = ctx.table_provider("over_copy").await.unwrap();
    rows(
        &ctx,
        "CREATE OR REPLACE SEMANTIC TYPE Ticket AS (stage TEXT 'the stage', quote TEXT 'a line')",
    )
    .await;
    let after = ctx.table_provider("over_copy").await.unwrap();
    assert!(std::sync::Arc::ptr_eq(&before, &after), "left as it was");
}

/// A view over a plain view copies that view's plan in: after a replace it
/// is planned again after the inner one, whichever the catalog lists first.
#[tokio::test]
async fn a_view_over_a_view_follows_a_replaced_type() {
    let ctx = facts_context_with(semcast_context(json_mock())).await;
    rows(
        &ctx,
        "CREATE SEMANTIC TYPE Ticket AS (stage TEXT 'the launch stage')",
    )
    .await;
    rows(
        &ctx,
        "CREATE VIEW inner_v AS SELECT CAST(transcript AS Ticket).stage AS stage FROM meetings",
    )
    .await;
    // Several outer views, so some are listed before the inner one.
    for i in 0..6 {
        rows(
            &ctx,
            &format!("CREATE VIEW outer_{i} AS SELECT * FROM inner_v"),
        )
        .await;
    }
    rows(
        &ctx,
        "CREATE OR REPLACE SEMANTIC TYPE Ticket AS (stage INT 'days to launch')",
    )
    .await;
    for name in std::iter::once("inner_v".to_owned()).chain((0..6).map(|i| format!("outer_{i}"))) {
        let provider = ctx.table_provider(name.as_str()).await.unwrap();
        let ty = provider.schema().field(0).data_type().clone();
        assert!(ty.is_integer(), "{name}: {ty}");
    }
}

/// A view whose text no longer plans keeps its plan, so a replace that
/// would break that plan is refused.
#[tokio::test]
async fn a_replace_that_breaks_a_stale_view_is_refused() {
    let ctx = facts_context_with(semcast_context(json_mock())).await;
    rows(
        &ctx,
        "CREATE SEMANTIC TYPE Ticket AS (stage TEXT 'the launch stage', quote TEXT 'a line')",
    )
    .await;
    rows(&ctx, "CREATE TABLE copy AS SELECT * FROM meetings").await;
    rows(
        &ctx,
        "CREATE VIEW over_copy AS SELECT CAST(transcript AS Ticket).stage AS stage FROM copy",
    )
    .await;
    rows(&ctx, "DROP TABLE copy").await;
    for replace in [
        "CREATE OR REPLACE SEMANTIC TYPE Ticket AS (quote TEXT 'a line')",
        "CREATE OR REPLACE SEMANTIC TYPE Ticket AS (stage INT 'days', quote TEXT 'a line')",
    ] {
        let error = semcast::sql(&ctx, replace)
            .await
            .expect_err(replace)
            .to_string();
        assert!(
            error.contains("over_copy") && error.contains("break"),
            "{replace}: {error}"
        );
    }
}

/// A field a stale view reads only in its WHERE counts too.
#[tokio::test]
async fn a_stale_view_reading_a_field_in_where_is_checked() {
    let ctx = facts_context_with(semcast_context(json_mock())).await;
    rows(
        &ctx,
        "CREATE SEMANTIC TYPE Ticket AS (stage TEXT 'the launch stage', quote TEXT 'a line')",
    )
    .await;
    rows(&ctx, "CREATE TABLE copy AS SELECT * FROM meetings").await;
    rows(
        &ctx,
        "CREATE VIEW filtered AS SELECT meeting_id FROM copy
         WHERE CAST(transcript AS Ticket).stage = 'x'",
    )
    .await;
    rows(&ctx, "DROP TABLE copy").await;
    let replace = "CREATE OR REPLACE SEMANTIC TYPE Ticket AS (quote TEXT 'a line')";
    let error = semcast::sql(&ctx, replace)
        .await
        .expect_err(replace)
        .to_string();
    assert!(
        error.contains("filtered") && error.contains("stage"),
        "{error}"
    );
    // A change that leaves the field alone goes through.
    rows(
        &ctx,
        "CREATE OR REPLACE SEMANTIC TYPE Ticket AS (stage TEXT 'the stage', quote TEXT 'a line')",
    )
    .await;
}

/// A stale view reading the type only through a view it scans is checked
/// through that view.
#[tokio::test]
async fn a_stale_view_is_checked_through_the_views_it_scans() {
    let ctx = facts_context_with(semcast_context(json_mock())).await;
    rows(
        &ctx,
        "CREATE SEMANTIC TYPE Ticket AS (stage TEXT 'the launch stage', quote TEXT 'a line')",
    )
    .await;
    rows(
        &ctx,
        "CREATE VIEW staged AS SELECT meeting_id, CAST(transcript AS Ticket).stage AS stage,
                CAST(transcript AS Ticket).quote AS quote FROM meetings",
    )
    .await;
    // A semantic column keeps `staged` a scan inside the view below.
    rows(
        &ctx,
        "ALTER TABLE staged ADD SEMANTIC COLUMN early AS (stage MEANS 'an early stage')",
    )
    .await;
    rows(&ctx, "CREATE TABLE copy AS SELECT * FROM meetings").await;
    rows(
        &ctx,
        "CREATE VIEW joined AS SELECT s.quote FROM staged s JOIN copy c ON s.meeting_id = c.meeting_id",
    )
    .await;
    rows(&ctx, "DROP TABLE copy").await;
    let replace =
        "CREATE OR REPLACE SEMANTIC TYPE Ticket AS (stage TEXT 'the stage', quote INT 'a count')";
    let error = semcast::sql(&ctx, replace)
        .await
        .expect_err(replace)
        .to_string();
    assert!(
        error.contains("joined") && error.contains("quote"),
        "{error}"
    );
}

/// A view whose table was made again keeps reading the table it was created
/// over: a replace doesn't rebind it to the new one.
#[tokio::test]
async fn a_replace_does_not_rebind_a_view_to_a_new_table() {
    let ctx = facts_context_with(semcast_context(json_mock())).await;
    rows(
        &ctx,
        "CREATE SEMANTIC TYPE Ticket AS (stage TEXT 'the launch stage')",
    )
    .await;
    rows(
        &ctx,
        "CREATE VIEW staged AS SELECT *, CAST(transcript AS Ticket).stage AS stage FROM meetings",
    )
    .await;
    rows(
        &ctx,
        "CREATE OR REPLACE TABLE meetings AS SELECT 9 AS meeting_id, 'other' AS transcript, 1 AS extra",
    )
    .await;
    let columns = |batches: &[datafusion::arrow::array::RecordBatch]| batches[0].num_columns();
    let before = columns(&rows(&ctx, "SELECT * FROM staged").await);
    rows(
        &ctx,
        "CREATE OR REPLACE SEMANTIC TYPE Ticket AS (stage TEXT 'how far the launch got')",
    )
    .await;
    let after = columns(&rows(&ctx, "SELECT * FROM staged").await);
    assert_eq!(before, after, "the view kept its table");
}

/// A replace that only changes a field name's case breaks a stale view
/// reading the field by its old spelling: refused.
#[tokio::test]
async fn a_case_only_rename_is_checked_against_a_stale_view() {
    let ctx = facts_context_with(semcast_context(json_mock())).await;
    rows(
        &ctx,
        "CREATE SEMANTIC TYPE Ticket AS (stage TEXT 'the launch stage')",
    )
    .await;
    rows(&ctx, "CREATE TABLE copy AS SELECT * FROM meetings").await;
    rows(
        &ctx,
        "CREATE VIEW staged AS SELECT CAST(transcript AS Ticket).stage AS stage FROM copy",
    )
    .await;
    rows(&ctx, "DROP TABLE copy").await;
    let replace = "CREATE OR REPLACE SEMANTIC TYPE Ticket AS (\"Stage\" TEXT 'the launch stage')";
    let error = semcast::sql(&ctx, replace)
        .await
        .expect_err(replace)
        .to_string();
    assert!(error.contains("staged"), "{error}");
}

/// A view reading a file path directly is the same table each time the path
/// is looked up: a replace re-plans it.
#[tokio::test]
async fn a_view_over_a_path_follows_a_replaced_type() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("notes.csv");
    std::fs::write(&path, "id,body\n1,we shipped it\n").unwrap();
    let ctx = semcast_context(json_mock());
    rows(
        &ctx,
        "CREATE SEMANTIC TYPE Ticket AS (stage TEXT 'the launch stage')",
    )
    .await;
    rows(
        &ctx,
        &format!(
            "CREATE VIEW staged AS SELECT CAST(body AS Ticket).stage AS stage FROM '{}'",
            path.display()
        ),
    )
    .await;
    rows(
        &ctx,
        "CREATE OR REPLACE SEMANTIC TYPE Ticket AS (stage INT 'days to launch')",
    )
    .await;
    let view = ctx.table_provider("staged").await.unwrap();
    assert_eq!(
        view.schema().field(0).data_type(),
        &datafusion::arrow::datatypes::DataType::Int64,
        "re-planned to the new type"
    );
}

/// A view over a table function (a fresh table each lookup) follows a
/// replace rather than being taken for stale.
#[tokio::test]
async fn a_view_over_a_table_function_follows_a_replaced_type() {
    let ctx = semcast_context(json_mock());
    rows(
        &ctx,
        "CREATE SEMANTIC TYPE Ticket AS (stage TEXT 'the launch stage')",
    )
    .await;
    rows(
        &ctx,
        "CREATE VIEW staged AS SELECT CAST(t.s AS Ticket).stage AS stage
         FROM (SELECT 'x' AS s, value FROM generate_series(1, 3)) t",
    )
    .await;
    rows(
        &ctx,
        "CREATE OR REPLACE SEMANTIC TYPE Ticket AS (stage INT 'days to launch')",
    )
    .await;
    let view = ctx.table_provider("staged").await.unwrap();
    assert_eq!(
        view.schema().field(0).data_type(),
        &datafusion::arrow::datatypes::DataType::Int64
    );
}

/// An external table made again over the same file is another table: a
/// view over the first keeps its plan.
#[tokio::test]
async fn a_view_over_a_remade_external_table_keeps_its_plan() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("notes.csv");
    std::fs::write(&path, "id,body\n1,we shipped it\n").unwrap();
    let ctx = semcast_context(json_mock());
    let create = |columns: &str| {
        format!(
            "CREATE EXTERNAL TABLE notes ({columns}) STORED AS CSV LOCATION '{}' \
             OPTIONS ('format.has_header' 'true')",
            path.display()
        )
    };
    rows(&ctx, &create("id INT, body TEXT")).await;
    rows(
        &ctx,
        "CREATE SEMANTIC TYPE Ticket AS (stage TEXT 'the launch stage')",
    )
    .await;
    rows(
        &ctx,
        "CREATE VIEW staged AS SELECT *, CAST(body AS Ticket).stage AS stage FROM notes",
    )
    .await;
    rows(&ctx, "DROP TABLE notes").await;
    rows(&ctx, &create("body TEXT, id INT")).await;
    rows(
        &ctx,
        "CREATE OR REPLACE SEMANTIC TYPE Ticket AS (stage TEXT 'how far the launch got')",
    )
    .await;
    let view = ctx.table_provider("staged").await.unwrap();
    assert_eq!(
        view.schema().field(0).name(),
        "id",
        "kept the first table's plan"
    );
}

/// A stale view planned against an earlier definition of the type (dropped
/// and defined again since) is refused rather than trusted.
#[tokio::test]
async fn a_stale_view_from_an_earlier_definition_refuses_a_replace() {
    let ctx = facts_context_with(semcast_context(json_mock())).await;
    rows(
        &ctx,
        "CREATE SEMANTIC TYPE Ticket AS (stage TEXT 'the launch stage')",
    )
    .await;
    rows(&ctx, "CREATE TABLE copy AS SELECT * FROM meetings").await;
    rows(
        &ctx,
        "CREATE VIEW staged AS SELECT CAST(transcript AS Ticket).stage AS stage FROM copy",
    )
    .await;
    rows(&ctx, "DROP TABLE copy").await;
    rows(&ctx, "DROP SEMANTIC TYPE Ticket").await;
    rows(&ctx, "CREATE SEMANTIC TYPE Ticket AS (quote TEXT 'a line')").await;
    let replace =
        "CREATE OR REPLACE SEMANTIC TYPE Ticket AS (stage INT 'days', quote TEXT 'a line')";
    let error = semcast::sql(&ctx, replace)
        .await
        .expect_err(replace)
        .to_string();
    assert!(error.contains("staged"), "{error}");
}

/// `GROUP BY` an extracted field directly: the extraction runs below the
/// aggregate, once a row.
#[tokio::test]
async fn group_by_an_extracted_field() {
    let mock = json_mock();
    let ctx = facts_context_with(semcast_context(Arc::clone(&mock) as Arc<_>)).await;
    let batches = rows(
        &ctx,
        "SELECT CAST(transcript AS MeetingFacts).launch_stage AS stage, count(*) AS n
         FROM meetings
         GROUP BY CAST(transcript AS MeetingFacts).launch_stage
         ORDER BY stage",
    )
    .await;
    let out = datafusion::arrow::util::pretty::pretty_format_batches(&batches)
        .unwrap()
        .to_string();
    assert!(out.contains("| none    | 1 |"), "{out}");
    assert!(out.contains("| shipped | 1 |"), "{out}");
    assert!(
        out.contains("|         | 1 |"),
        "the NULL transcript: {out}"
    );
    assert_eq!(mock.completion_calls(), 2, "one call per non-NULL row");
}

/// A filter on an extracted field works in `WHERE`, over a grouped
/// subquery (the filter is pushed below the aggregate) and in `HAVING`.
#[tokio::test]
async fn filter_on_an_extracted_field() {
    let mock = json_mock();
    let ctx = facts_context_with(semcast_context(Arc::clone(&mock) as Arc<_>)).await;
    for sql in [
        "SELECT meeting_id FROM meetings
         WHERE CAST(transcript AS MeetingFacts).launch_stage = 'shipped'",
        "SELECT meeting_id FROM (
             SELECT meeting_id, CAST(transcript AS MeetingFacts).launch_stage AS stage
             FROM meetings) WHERE stage = 'shipped'",
        "SELECT count(*) AS meeting_id FROM meetings
         GROUP BY CAST(transcript AS MeetingFacts).launch_stage
         HAVING CAST(transcript AS MeetingFacts).launch_stage = 'shipped'",
        "SELECT n AS meeting_id FROM (
             SELECT CAST(transcript AS MeetingFacts).launch_stage AS stage, count(*) AS n
             FROM meetings GROUP BY 1) WHERE stage = 'shipped'",
    ] {
        let batches = rows(&ctx, sql).await;
        let out = datafusion::arrow::util::pretty::pretty_format_batches(&batches)
            .unwrap()
            .to_string();
        assert!(out.contains("| 1          |"), "{sql}\n{out}");
        assert_eq!(
            batches.iter().map(|b| b.num_rows()).sum::<usize>(),
            1,
            "{sql}\n{out}"
        );
        assert_eq!(
            batches[0].num_columns(),
            1,
            "extracted columns stay hidden: {sql}"
        );
    }
}

#[tokio::test]
async fn rollup_over_an_extracted_field_is_a_clear_error() {
    let ctx = facts_context().await;
    let err = semcast::sql(
        &ctx,
        "SELECT count(*) FROM meetings
         GROUP BY ROLLUP(CAST(transcript AS MeetingFacts).launch_stage)",
    )
    .await
    .unwrap()
    .into_optimized_plan()
    .unwrap_err();
    assert!(err.to_string().contains("ROLLUP"), "got: {err}");
}

/// Conditions that read no extraction run first: the row they drop is
/// never asked about.
#[tokio::test]
async fn a_cheap_condition_filters_before_extraction() {
    let mock = json_mock();
    let ctx = facts_context_with(semcast_context(Arc::clone(&mock) as Arc<_>)).await;
    let batches = rows(
        &ctx,
        "SELECT meeting_id FROM meetings
         WHERE meeting_id = 2 AND CAST(transcript AS MeetingFacts).launch_stage = 'none'",
    )
    .await;
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    assert_eq!(mock.completion_calls(), 1, "only meeting 2 is asked about");
}

/// A blank text answer says nothing: NULL.
#[tokio::test]
async fn a_blank_text_answer_is_null() {
    let mock = Arc::new(MockModel::answering_json_with(
        |_| serde_json::json!({"launch_stage": "none", "stage_quote": "  "}),
    ));
    let ctx = facts_context_with(semcast_context(mock)).await;
    let batches = rows(
        &ctx,
        "SELECT CAST(transcript AS MeetingFacts).stage_quote FROM meetings WHERE meeting_id = 1",
    )
    .await;
    assert_eq!(batches[0].column(0).null_count(), 1);
}

/// DELETE/UPDATE can't filter on an extraction: the table would get a
/// condition on a column it doesn't have.
#[tokio::test]
async fn dml_on_an_extracted_field_is_refused() {
    let ctx = facts_context().await;
    for sql in [
        "DELETE FROM meetings WHERE CAST(transcript AS MeetingFacts).launch_stage = 'none'",
        "UPDATE meetings SET meeting_id = 0
         WHERE CAST(transcript AS MeetingFacts).launch_stage = 'none'",
    ] {
        let err = semcast::sql(&ctx, sql).await.expect_err(sql).to_string();
        assert!(err.contains("extracted field"), "{sql}: {err}");
    }
}

/// `MEANS` prunes before an extracted field is checked: the extraction sits
/// above the `MEANS` stage, and only rows it passes are extracted.
#[tokio::test]
async fn means_filters_before_extraction() {
    let mock = Arc::new(
        MockModel::answering_json_with(
            |_| serde_json::json!({"launch_stage": "shipped", "stage_quote": "the line"}),
        )
        .also_answering_yes_to(["shipped"]),
    );
    let ctx = facts_context_with(semcast_context(Arc::clone(&mock) as Arc<_>)).await;
    let sql = "SELECT meeting_id FROM meetings
               WHERE transcript MEANS 'a launch' AND CAST(transcript AS MeetingFacts).launch_stage = 'shipped'";
    let plan = semcast::sql(&ctx, sql)
        .await
        .unwrap()
        .into_optimized_plan()
        .unwrap()
        .display_indent()
        .to_string();
    let extract = plan.find("SemExtract").expect(&plan);
    let means = plan.find("SemFilter").expect(&plan);
    assert!(extract < means, "extraction above MEANS:\n{plan}");
    let batches = rows(&ctx, sql).await;
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
    // MEANS asks both non-NULL rows; only the one it keeps is extracted.
    assert_eq!(mock.completion_calls(), 3);
}

/// A row the model fails on is dropped by a WHERE on its fields, as a
/// MEANS filter drops it, not passed as "not stated"; in the SELECT list it
/// reads NULL.
#[tokio::test]
async fn a_failed_row_does_not_pass_a_where_on_its_fields() {
    let mock = Arc::new(
        MockModel::answering_json_with(
            |_| serde_json::json!({"launch_stage": "none", "stage_quote": "the line"}),
        )
        .failing_on(["shipped"]),
    );
    let ctx = facts_context_with(semcast_context(Arc::clone(&mock) as Arc<_>)).await;
    let batches = rows(
        &ctx,
        "SELECT meeting_id FROM meetings
         WHERE CAST(transcript AS MeetingFacts).stage_quote IS NULL ORDER BY meeting_id",
    )
    .await;
    let ids: Vec<i64> = batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<datafusion::arrow::array::Int64Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect();
    assert_eq!(ids, [3], "meeting 1 failed, meeting 3 has no text");
    let all = rows(
        &ctx,
        "SELECT meeting_id, CAST(transcript AS MeetingFacts).stage_quote FROM meetings",
    )
    .await;
    assert_eq!(all.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
}

/// Under OR another branch may hold: a failed row is kept to be tested, as
/// MEANS keeps it. A field that fails to validate drops its row too.
#[tokio::test]
async fn a_failed_row_is_kept_under_or_and_a_partial_answer_drops() {
    let failing = Arc::new(
        MockModel::answering_json_with(
            |_| serde_json::json!({"launch_stage": "none", "stage_quote": "the line"}),
        )
        .failing_on(["shipped"]),
    );
    let ctx = facts_context_with(semcast_context(Arc::clone(&failing) as Arc<_>)).await;
    let batches = rows(
        &ctx,
        "SELECT meeting_id FROM meetings
         WHERE CAST(transcript AS MeetingFacts).launch_stage = 'shipped' OR meeting_id = 1",
    )
    .await;
    assert_eq!(
        batches.iter().map(|b| b.num_rows()).sum::<usize>(),
        1,
        "meeting 1"
    );

    // `stage_quote` missing from every answer: no row passes as "not stated".
    let partial = Arc::new(MockModel::answering_json_with(
        |_| serde_json::json!({"launch_stage": "none"}),
    ));
    let ctx = facts_context_with(semcast_context(Arc::clone(&partial) as Arc<_>)).await;
    let batches = rows(
        &ctx,
        "SELECT meeting_id FROM meetings
         WHERE CAST(transcript AS MeetingFacts).stage_quote IS NULL AND meeting_id < 3",
    )
    .await;
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 0);
}

/// Under OR a failed row's branch is unknown, not "not stated": it passes
/// only when another branch holds.
#[tokio::test]
async fn a_failed_row_is_unknown_under_or() {
    let mock = Arc::new(
        MockModel::answering_json_with(
            |_| serde_json::json!({"launch_stage": "none", "stage_quote": "the line"}),
        )
        .failing_on(["shipped"]),
    );
    let ctx = facts_context_with(semcast_context(Arc::clone(&mock) as Arc<_>)).await;
    for sql in [
        "SELECT meeting_id FROM meetings
         WHERE CAST(transcript AS MeetingFacts).stage_quote IS NULL OR meeting_id = 2
         ORDER BY meeting_id",
        "SELECT meeting_id FROM meetings
         WHERE COALESCE(CAST(transcript AS MeetingFacts).stage_quote, '?') = '?' OR meeting_id = 2
         ORDER BY meeting_id",
    ] {
        let batches = rows(&ctx, sql).await;
        let ids: Vec<i64> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<datafusion::arrow::array::Int64Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        assert_eq!(ids, [2, 3], "{sql}");
    }
}

/// Extracting from an extraction's answer is refused, not a planner panic.
#[tokio::test]
async fn nested_extraction_is_refused() {
    let ctx = facts_context_with(semcast_context(json_mock())).await;
    for sql in [
        "SELECT EXTRACT(tone TEXT 'the tone' FROM CAST(transcript AS MeetingFacts).stage_quote) FROM meetings",
        "SELECT count(*) FROM meetings
         GROUP BY MEANING OF CAST(transcript AS MeetingFacts).stage_quote FOR 'the tone'",
    ] {
        let result = async {
            let df = semcast::sql(&ctx, sql).await?;
            df.collect().await.map_err(semcast::SemcastError::from)
        }
        .await;
        let error = result.expect_err(sql).to_string();
        assert!(error.contains("another extraction"), "{sql}: {error}");
    }
}

/// A field that failed leaves the branches reading other fields be: one
/// that holds passes the row.
#[tokio::test]
async fn a_failed_field_leaves_other_fields_branches_be() {
    let mock = Arc::new(MockModel::answering_json_with(
        |_| serde_json::json!({"launch_stage": "none", "stage_quote": "the line", "products": 42}),
    ));
    let ctx = facts_context_with(semcast_context(Arc::clone(&mock) as Arc<_>)).await;
    let batches = rows(
        &ctx,
        "SELECT meeting_id FROM meetings
         WHERE CAST(transcript AS MeetingFacts).launch_stage = 'none'
            OR CAST(transcript AS MeetingFacts).products IS NULL
         ORDER BY meeting_id",
    )
    .await;
    assert_eq!(
        batches.iter().map(|b| b.num_rows()).sum::<usize>(),
        3,
        "1 and 2 by launch_stage, 3 has no text"
    );
    // `products` did fail: a branch on it alone holds for no row.
    let batches = rows(
        &ctx,
        "SELECT meeting_id FROM meetings
         WHERE CAST(transcript AS MeetingFacts).products IS NOT NULL",
    )
    .await;
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 0);
}

/// A TOGETHER sibling that was answered stands in a WHERE when another
/// member failed; a field failing on every row fails the statement loudly.
#[tokio::test]
async fn an_answered_sibling_stands_and_a_failing_field_fails_loudly() {
    let partial = Arc::new(MockModel::answering_json_with(
        |_| serde_json::json!({"launch_stage": "none"}),
    ));
    let ctx = facts_context_with(semcast_context(Arc::clone(&partial) as Arc<_>)).await;
    let batches = rows(
        &ctx,
        "SELECT meeting_id FROM meetings
         WHERE CAST(transcript AS MeetingFacts).launch_stage = 'none'",
    )
    .await;
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);

    rows(
        &ctx,
        "CREATE TABLE many AS SELECT value AS id, 'text ' || value AS transcript
         FROM generate_series(1, 12)",
    )
    .await;
    let sql = "SELECT id FROM many WHERE CAST(transcript AS MeetingFacts).stage_quote IS NULL";
    let result = async {
        let df = semcast::sql(&ctx, sql).await?;
        df.collect().await.map_err(semcast::SemcastError::from)
    }
    .await;
    let error = result.expect_err(sql).to_string();
    assert!(error.contains("failed"), "{error}");
}

/// Only the fields a WHERE reads are judged against the error ratio: a
/// TOGETHER sibling it never reads failing everywhere doesn't fail it.
#[tokio::test]
async fn an_unread_sibling_failing_everywhere_is_not_judged() {
    let partial = Arc::new(MockModel::answering_json_with(
        |_| serde_json::json!({"launch_stage": "none"}),
    ));
    let ctx = facts_context_with(semcast_context(Arc::clone(&partial) as Arc<_>)).await;
    rows(
        &ctx,
        "CREATE TABLE many AS SELECT value AS id, 'text ' || value AS transcript
         FROM generate_series(1, 12)",
    )
    .await;
    let batches = rows(
        &ctx,
        "SELECT id FROM many WHERE CAST(transcript AS MeetingFacts).launch_stage = 'none'",
    )
    .await;
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 12);
}

/// NOT of an unknown branch is unknown, and three-valued logic decides the
/// rest: NOT (unknown AND false) holds.
#[tokio::test]
async fn not_over_a_failed_branch_follows_three_valued_logic() {
    let mock = Arc::new(
        MockModel::answering_json_with(
            |_| serde_json::json!({"launch_stage": "none", "stage_quote": "the line"}),
        )
        .failing_on(["nothing notable"]),
    );
    let ctx = facts_context_with(semcast_context(Arc::clone(&mock) as Arc<_>)).await;
    let batches = rows(
        &ctx,
        "SELECT meeting_id FROM meetings
         WHERE NOT (CAST(transcript AS MeetingFacts).launch_stage = 'shipped' AND meeting_id = 1)",
    )
    .await;
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
}

/// `EXPLAIN` reads semantic casts like the query does, and every stage
/// above a `MEANS` filter still prices itself from the filter's input.
#[tokio::test]
async fn explain_prices_every_stage_above_a_filter() {
    let ctx = facts_context().await;
    let batches = rows(
        &ctx,
        "EXPLAIN SELECT CAST(transcript AS MeetingFacts).launch_stage AS stage,
                transcript MEANS 'someone shipped' AS shipped
         FROM meetings WHERE transcript MEANS 'a product meeting'",
    )
    .await;
    let display = datafusion::arrow::util::pretty::pretty_format_batches(&batches)
        .unwrap()
        .to_string();
    assert!(display.contains("SemExtractExec"), "{display}");
    assert!(display.contains("SemClassifyExec"), "{display}");
    assert!(!display.contains("calls unknown"), "{display}");
}
