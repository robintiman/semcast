//! End-to-end tests for `sem_agg(text, 'instruction')`: one call per group,
//! answers keyed by group membership, map-reduce over big groups, against
//! the deterministic mock model.

use std::sync::Arc;

use datafusion::arrow::array::{Array, Int64Array, RecordBatch, StringArray};
use datafusion::execution::context::SessionContext;
use datafusion::physical_plan::collect;
use semcast::SemcastContextBuilder;
use semcast::model::{CompletionRequest, MockModel};
use semcast::server::progress::{FunnelCounts, snapshot};

/// Answers with the sorted, distinct prefixes (text before `:`) of the texts
/// it reads — a group's product name, through any number of reduce steps.
fn prefixes(request: &CompletionRequest) -> String {
    let mut names: Vec<&str> = request
        .input
        .split("\n---\n")
        .flat_map(|text| text.split(','))
        .map(|text| text.split(':').next().unwrap_or("").trim())
        .collect();
    names.sort_unstable();
    names.dedup();
    names.join(",")
}

fn model() -> MockModel {
    MockModel::answering_text_with(prefixes)
}

fn context(model: Arc<MockModel>, budget: Option<usize>) -> SessionContext {
    let mut builder = SemcastContextBuilder::new(model);
    if let Some(chars) = budget {
        builder = builder.with_agg_char_budget(chars);
    }
    builder.build()
}

async fn table(ctx: &SessionContext, name: &str, rows: &[(&str, Option<&str>)]) {
    let values: Vec<String> = rows
        .iter()
        .map(|(product, text)| match text {
            Some(text) => format!("('{product}', '{text}')"),
            None => format!("('{product}', CAST(NULL AS VARCHAR))"),
        })
        .collect();
    ctx.sql(&format!(
        "CREATE TABLE {name} AS SELECT * FROM (VALUES {}) AS t(product, complaint)",
        values.join(", ")
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
}

const COMPLAINTS: [(&str, Option<&str>); 5] = [
    ("alpha", Some("alpha: the lid broke")),
    ("alpha", Some("alpha: arrived late")),
    ("alpha", Some("alpha: wrong colour")),
    ("beta", Some("beta: too loud")),
    ("beta", Some("beta: battery died")),
];

/// Runs `sql`, returning its batches and the operators' counters.
async fn run(ctx: &SessionContext, sql: &str) -> (Vec<RecordBatch>, FunnelCounts) {
    let frame = semcast::sql(ctx, sql).await.unwrap();
    let task = frame.task_ctx();
    let plan = frame.create_physical_plan().await.unwrap();
    let batches = collect(Arc::clone(&plan), Arc::new(task)).await.unwrap();
    (batches, snapshot(&plan))
}

/// `(first column, second column)` as strings, sorted; NULL is `None`.
fn pairs(batches: &[RecordBatch]) -> Vec<(String, Option<String>)> {
    let mut rows = Vec::new();
    for batch in batches {
        let keys = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let answers = batch
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            rows.push((
                keys.value(i).to_owned(),
                answers.is_valid(i).then(|| answers.value(i).to_owned()),
            ));
        }
    }
    rows.sort();
    rows
}

const BY_PRODUCT: &str = "SELECT product, sem_agg(complaint, 'the top complaint') AS top \
     FROM t GROUP BY product";

fn some(product: &str, answer: &str) -> (String, Option<String>) {
    (product.to_owned(), Some(answer.to_owned()))
}

#[tokio::test]
async fn one_call_per_group_mapped_to_its_group_and_free_on_rerun() {
    let model = Arc::new(model());
    let ctx = context(Arc::clone(&model), None);
    table(&ctx, "t", &COMPLAINTS).await;

    let (batches, counts) = run(&ctx, BY_PRODUCT).await;
    assert_eq!(
        pairs(&batches),
        vec![some("alpha", "alpha"), some("beta", "beta")]
    );
    assert_eq!(model.completion_calls(), 2);
    assert_eq!(counts.agg_groups, 2);
    assert_eq!(counts.agg_model_calls, 2);
    assert_eq!(counts.agg_partials, 0);

    let (batches, counts) = run(&ctx, BY_PRODUCT).await;
    assert_eq!(
        pairs(&batches),
        vec![some("alpha", "alpha"), some("beta", "beta")]
    );
    assert_eq!(
        model.completion_calls(),
        2,
        "a rerun is answered by the store"
    );
    assert_eq!(counts.agg_cache_hits, 2);
}

#[tokio::test]
async fn member_order_does_not_change_the_key_and_a_new_row_asks_only_its_group() {
    let model = Arc::new(model());
    let ctx = context(Arc::clone(&model), None);
    table(&ctx, "t", &COMPLAINTS).await;
    run(&ctx, BY_PRODUCT).await;
    assert_eq!(model.completion_calls(), 2);

    // The same rows, reversed, in another table: the same groups.
    let mut reversed = COMPLAINTS.to_vec();
    reversed.reverse();
    table(&ctx, "r", &reversed).await;
    run(&ctx, &BY_PRODUCT.replace("FROM t", "FROM r")).await;
    assert_eq!(model.completion_calls(), 2, "order is not membership");

    // One beta complaint more: beta is asked again, alpha is not.
    let mut grown = COMPLAINTS.to_vec();
    grown.push(("beta", Some("beta: cracked case")));
    table(&ctx, "g", &grown).await;
    run(&ctx, &BY_PRODUCT.replace("FROM t", "FROM g")).await;
    assert_eq!(model.completion_calls(), 3);
}

#[tokio::test]
async fn a_big_group_is_map_reduced_and_appending_reuses_partials() {
    let model = Arc::new(model());
    // Room for a few complaints per call.
    let ctx = context(Arc::clone(&model), Some(120));
    let rows: Vec<(String, String)> = (0..24)
        .map(|i| ("alpha".to_owned(), format!("alpha: complaint number {i}")))
        .collect();
    let refs: Vec<(&str, Option<&str>)> = rows
        .iter()
        .map(|(p, t)| (p.as_str(), Some(t.as_str())))
        .collect();
    table(&ctx, "t", &refs).await;

    let (batches, counts) = run(&ctx, BY_PRODUCT).await;
    assert_eq!(pairs(&batches), vec![some("alpha", "alpha")]);
    let first = model.completion_calls();
    assert!(counts.agg_partials >= 4, "{counts:?}");
    assert_eq!(
        first,
        counts.agg_partials + 1,
        "partials, then one reduce over them"
    );

    run(&ctx, BY_PRODUCT).await;
    assert_eq!(
        model.completion_calls(),
        first,
        "rerun: the whole answer is stored"
    );

    // One complaint more: only the part it lands in, and the reduce.
    let mut grown = refs.clone();
    grown.push(("alpha", Some("alpha: one more complaint")));
    table(&ctx, "g", &grown).await;
    let (batches, counts) = run(&ctx, &BY_PRODUCT.replace("FROM t", "FROM g")).await;
    assert_eq!(pairs(&batches), vec![some("alpha", "alpha")]);
    let appended = model.completion_calls() - first;
    assert!(
        appended < first / 2,
        "appending asked {appended} calls, a full run {first}: {counts:?}"
    );
    assert!(counts.agg_cache_hits > 0, "{counts:?}");
    assert_eq!(appended, counts.agg_model_calls);
}

#[tokio::test]
async fn null_texts_are_skipped_and_an_empty_group_is_null_without_a_call() {
    let model = Arc::new(model());
    let ctx = context(Arc::clone(&model), None);
    table(
        &ctx,
        "t",
        &[
            ("alpha", Some("alpha: the lid broke")),
            ("alpha", None),
            ("gamma", None),
        ],
    )
    .await;
    let (batches, _) = run(&ctx, BY_PRODUCT).await;
    assert_eq!(
        pairs(&batches),
        vec![some("alpha", "alpha"), ("gamma".to_owned(), None)]
    );
    assert_eq!(model.completion_calls(), 1);
    assert!(
        !model.completion_inputs()[0].contains("---"),
        "one text read"
    );
}

#[tokio::test]
async fn mixes_with_ordinary_aggregates() {
    let model = Arc::new(model());
    let ctx = context(Arc::clone(&model), None);
    table(&ctx, "t", &COMPLAINTS).await;
    let (batches, _) = run(
        &ctx,
        "SELECT product, count(*) AS n, sem_agg(complaint, 'the top complaint') AS top, \
         sem_agg(complaint, 'one-line summary') AS summary \
         FROM t GROUP BY product ORDER BY product",
    )
    .await;
    let batch = &batches[0];
    let n = batch
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let top = batch
        .column(2)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!((n.value(0), top.value(0)), (3, "alpha"));
    assert_eq!((n.value(1), top.value(1)), (2, "beta"));
    assert_eq!(model.completion_calls(), 4, "two groups, two instructions");
}

#[tokio::test]
async fn without_group_by_the_whole_table_is_one_group() {
    let model = Arc::new(model());
    let ctx = context(Arc::clone(&model), None);
    table(&ctx, "t", &COMPLAINTS).await;
    let (batches, _) = run(&ctx, "SELECT sem_agg(complaint, 'themes') FROM t").await;
    let answers = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(answers.value(0), "alpha,beta");
    assert_eq!(model.completion_calls(), 1);
}

#[tokio::test]
async fn a_failed_group_is_null_and_retried_next_run() {
    let model = Arc::new(model().failing_on(["beta"]));
    let ctx = context(Arc::clone(&model), None);
    table(&ctx, "t", &COMPLAINTS).await;
    let (batches, counts) = run(&ctx, BY_PRODUCT).await;
    assert_eq!(
        pairs(&batches),
        vec![some("alpha", "alpha"), ("beta".to_owned(), None)]
    );
    assert_eq!(counts.agg_groups_failed, 1);
    run(&ctx, BY_PRODUCT).await;
    assert_eq!(
        model.completion_calls(),
        3,
        "only the failed group is asked again"
    );
}

#[tokio::test]
async fn composes_with_group_by_meaning_of() {
    let model = Arc::new(model().embedding_by_theme(["alpha", "beta"]));
    let ctx = context(Arc::clone(&model), None);
    table(&ctx, "t", &COMPLAINTS).await;
    let (batches, counts) = run(
        &ctx,
        "SELECT topic, sem_agg(complaint, 'one-line summary') AS s FROM t \
         GROUP BY MEANING OF complaint INTO 2 AS topic",
    )
    .await;
    let mut summaries: Vec<String> = pairs(&batches)
        .into_iter()
        .map(|(_, s)| s.unwrap())
        .collect();
    summaries.sort();
    assert_eq!(summaries, vec!["alpha", "beta"]);
    assert!(counts.has_cluster && counts.has_agg);
    assert_eq!(counts.agg_model_calls, 2);
}

#[tokio::test]
async fn explain_shows_the_operator_and_its_calls() {
    let ctx = context(Arc::new(model()), None);
    table(&ctx, "t", &COMPLAINTS).await;
    let batches = semcast::sql(&ctx, &format!("EXPLAIN {BY_PRODUCT}"))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let text = datafusion::arrow::util::pretty::pretty_format_batches(&batches)
        .unwrap()
        .to_string();
    assert!(
        text.contains("SemAggregate: sem_agg('the top complaint')"),
        "{text}"
    );
    assert!(text.contains("SemAggregateExec"), "{text}");
    assert!(text.contains("model call"), "{text}");
}

#[tokio::test]
async fn the_instruction_must_be_a_literal() {
    let ctx = context(Arc::new(model()), None);
    table(&ctx, "t", &COMPLAINTS).await;
    let error = match semcast::sql(&ctx, "SELECT sem_agg(complaint, product) FROM t").await {
        Ok(frame) => frame.collect().await.unwrap_err().to_string(),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("string literal"), "{error}");
}
