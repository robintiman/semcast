//! `semcast_verdicts` lists stored answers; `INVALIDATE VERDICTS` deletes the
//! ones a predicate over it picks, so the next query asks again. Both caches.

use std::sync::Arc;

use datafusion::arrow::array::{Array, Int64Array, StringArray};
use datafusion::execution::context::SessionContext;
use semcast::SemcastContextBuilder;
use semcast::cache::{InMemoryCache, SemanticCache, sqlite::SqliteCache};
use semcast::model::{MockModel, ModelProvider};

const ANGRY: &str = "SELECT id FROM tickets WHERE body MEANS 'angry'";

async fn tickets(model: Arc<MockModel>, cache: Arc<dyn SemanticCache>) -> SessionContext {
    let ctx = SemcastContextBuilder::new(model as Arc<dyn ModelProvider>)
        .with_cache(cache)
        .build();
    ctx.sql(
        "CREATE TABLE tickets AS SELECT * FROM (VALUES (1, 'angry one'), (2, 'calm two'), \
         (3, 'angry three')) AS t(id, body)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    ctx
}

async fn count(ctx: &SessionContext, sql: &str) -> usize {
    let batches = semcast::sql(ctx, sql)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    batches.iter().map(|b| b.num_rows()).sum()
}

/// The single number an `INVALIDATE` answers with.
async fn invalidate(ctx: &SessionContext, sql: &str) -> i64 {
    let batches = semcast::sql(ctx, sql)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    batches[0]
        .column_by_name("invalidated")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0)
}

async fn round_trip(cache: Arc<dyn SemanticCache>) {
    let model = Arc::new(MockModel::answering_yes_to(["angry"]));
    let ctx = tickets(Arc::clone(&model), cache).await;
    assert_eq!(count(&ctx, ANGRY).await, 2);
    assert_eq!(model.completion_calls(), 3);

    // One verdict per row, each beside its probability.
    let batches = semcast::sql(
        &ctx,
        "SELECT value, expr_id, type_version, prompt_version, is_error, created_at \
         FROM semcast_verdicts WHERE field = 'means' AND model_id = 'mock' ORDER BY value",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let values: Vec<String> = batches
        .iter()
        .flat_map(|b| {
            let column = b.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            (0..column.len())
                .map(|i| column.value(i).to_owned())
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(values, ["no", "yes", "yes"]);
    assert_eq!(
        count(
            &ctx,
            "SELECT * FROM semcast_verdicts WHERE field = 'means.yes_probability'"
        )
        .await,
        3
    );
    assert_eq!(
        count(&ctx, "SELECT DISTINCT expr_id FROM semcast_verdicts").await,
        1,
        "one question"
    );

    // A predicate matching nothing deletes nothing; a re-run is free.
    assert_eq!(
        invalidate(&ctx, "INVALIDATE VERDICTS WHERE created_at > '2200-01-01'").await,
        0
    );
    count(&ctx, ANGRY).await;
    assert_eq!(model.completion_calls(), 3);

    // Invalidating by model forgets them all; the next run asks again.
    assert_eq!(
        invalidate(&ctx, "INVALIDATE VERDICTS WHERE model_id = 'mock'").await,
        6
    );
    assert_eq!(count(&ctx, "SELECT * FROM semcast_verdicts").await, 0);
    assert_eq!(count(&ctx, ANGRY).await, 2);
    assert_eq!(model.completion_calls(), 6);

    assert_eq!(invalidate(&ctx, "INVALIDATE ALL VERDICTS").await, 6);
    count(&ctx, ANGRY).await;
    assert_eq!(model.completion_calls(), 9);
}

#[tokio::test]
async fn in_memory_verdicts_are_listed_and_invalidated() {
    round_trip(Arc::new(InMemoryCache::default())).await;
}

#[tokio::test]
async fn stored_verdicts_are_listed_and_invalidated() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.sqlite");
    round_trip(Arc::new(SqliteCache::open(&path).unwrap())).await;
    // Gone from the file too, not only from the instance's memory.
    let reopened = SqliteCache::open(&path).unwrap();
    reopened.flush();
    assert_eq!(reopened.len().unwrap(), 6, "only the last run's answers");
}

#[tokio::test]
async fn invalidate_needs_a_where_or_all() {
    let ctx = tickets(
        Arc::new(MockModel::default()),
        Arc::new(InMemoryCache::default()),
    )
    .await;
    let error = semcast::sql(&ctx, "INVALIDATE VERDICTS")
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("WHERE is required"), "{error}");
}

/// The P("yes") entry goes with its verdict: left behind, it keeps its
/// first value, so a verdict that comes back different on re-asking leaves
/// `CONFIDENCE()` unscored for good.
async fn probability_follows_its_verdict(cache: Arc<dyn SemanticCache>) {
    let ctx = tickets(
        Arc::new(MockModel::answering_yes_to(["angry"])),
        Arc::clone(&cache),
    )
    .await;
    assert_eq!(count(&ctx, ANGRY).await, 2);
    // Only the "no" verdict is picked; its probability ("no 0.1") goes too.
    assert_eq!(
        invalidate(&ctx, "INVALIDATE VERDICTS WHERE value = 'no'").await,
        2
    );

    // The model (same id) now says yes to the calm one too.
    let ctx = tickets(
        Arc::new(MockModel::answering_yes_to(["angry", "calm"])),
        cache,
    )
    .await;
    let batches = semcast::sql(
        &ctx,
        "SELECT id, CONFIDENCE(body MEANS 'angry') AS c FROM tickets ORDER BY id",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let scores = batches[0]
        .column_by_name("c")
        .unwrap()
        .as_any()
        .downcast_ref::<datafusion::arrow::array::Float64Array>()
        .unwrap()
        .clone();
    assert!(scores.is_valid(1), "the re-asked row is scored: {scores:?}");
    assert!(scores.value(1) > 0.5, "{scores:?}");
}

#[tokio::test]
async fn in_memory_probability_follows_its_verdict() {
    probability_follows_its_verdict(Arc::new(InMemoryCache::default())).await;
}

#[tokio::test]
async fn stored_probability_follows_its_verdict() {
    let dir = tempfile::tempdir().unwrap();
    probability_follows_its_verdict(Arc::new(
        SqliteCache::open(dir.path().join("store.sqlite")).unwrap(),
    ))
    .await;
}
