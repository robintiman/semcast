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

/// The session's verdict store, to share with another session.
fn semcast_cache(ctx: &SessionContext) -> Arc<dyn semcast::cache::SemanticCache> {
    let runtime = ctx
        .state()
        .config()
        .get_extension::<semcast::index::registry::SemcastRuntime>()
        .unwrap();
    Arc::clone(runtime.cache())
}

/// The error `sql` fails with, at planning or at execution.
async fn error_of(ctx: &SessionContext, sql: &str) -> String {
    match semcast::sql(ctx, sql).await {
        Ok(frame) => frame.collect().await.unwrap_err().to_string(),
        Err(error) => error.to_string(),
    }
}

/// Answers can't depend on member order (they're keyed and packed by
/// digest), so an ORDER BY inside the call is refused, not ignored.
#[tokio::test]
async fn order_by_inside_sem_agg_is_refused_and_windows_too() {
    let model = Arc::new(model());
    let ctx = context(Arc::clone(&model), None);
    table(&ctx, "t", &COMPLAINTS).await;
    let error = error_of(
        &ctx,
        "SELECT product, sem_agg(complaint, 'x' ORDER BY complaint) FROM t GROUP BY product",
    )
    .await;
    assert!(error.contains("ORDER BY inside sem_agg"), "{error}");
    let error = error_of(
        &ctx,
        "SELECT product, sem_agg(complaint, 'x') OVER (PARTITION BY product) FROM t",
    )
    .await;
    assert!(error.contains("not as a window function"), "{error}");
    assert_eq!(model.completion_calls(), 0);
}

#[tokio::test]
async fn having_expressions_subqueries_and_rollup() {
    let model = Arc::new(model());
    let ctx = context(Arc::clone(&model), None);
    table(&ctx, "t", &COMPLAINTS).await;

    let (batches, _) = run(
        &ctx,
        "SELECT product, upper(sem_agg(complaint, 'x')) FROM t GROUP BY product \
         HAVING sem_agg(complaint, 'x') = 'alpha'",
    )
    .await;
    assert_eq!(pairs(&batches), vec![some("alpha", "ALPHA")]);
    assert_eq!(model.completion_calls(), 2, "one call per group, shared");

    let (batches, _) = run(
        &ctx,
        "SELECT * FROM (SELECT product, sem_agg(complaint, 'x') AS s FROM t \
         GROUP BY product) WHERE s = 'beta'",
    )
    .await;
    assert_eq!(pairs(&batches), vec![some("beta", "beta")]);
    assert_eq!(model.completion_calls(), 2, "stored");

    // ROLLUP: each grouping set is its own group; the grand total is new.
    let (batches, _) = run(
        &ctx,
        "SELECT coalesce(product, 'all'), sem_agg(complaint, 'x') FROM t \
         GROUP BY ROLLUP(product)",
    )
    .await;
    assert_eq!(
        pairs(&batches),
        vec![
            some("all", "alpha,beta"),
            some("alpha", "alpha"),
            some("beta", "beta")
        ]
    );
    assert_eq!(model.completion_calls(), 3);
}

/// Answers `MEANS` yes/no by `needle`, and `sem_agg` by [`prefixes`].
fn means_and_agg(needle: &'static str) -> MockModel {
    MockModel::answering_text_with(move |request| {
        if request.system.contains("yes or no") {
            if request.input.contains(needle) {
                "yes"
            } else {
                "no"
            }
            .to_owned()
        } else {
            prefixes(request)
        }
    })
}

#[tokio::test]
async fn composes_with_means_before_inside_and_after() {
    let model = Arc::new(means_and_agg("l"));
    let ctx = context(Arc::clone(&model), None);
    table(&ctx, "t", &COMPLAINTS).await;

    // "l" is in "the lid broke", "arrived late", "wrong colour", "too loud":
    // battery died is filtered out, so beta reads one text.
    let (batches, _) = run(
        &ctx,
        "SELECT product, sem_agg(complaint, 'x') FROM t \
         WHERE complaint MEANS 'l' GROUP BY product",
    )
    .await;
    assert_eq!(
        pairs(&batches),
        vec![some("alpha", "alpha"), some("beta", "beta")]
    );
    assert_eq!(model.completion_calls(), 5 + 2);
    let beta = model
        .completion_inputs()
        .into_iter()
        .find(|input| input.starts_with("beta") && !input.contains("battery"));
    assert!(beta.is_some(), "the filtered group read only its survivors");

    // FILTER (WHERE … MEANS …): the same verdicts, stored; the same groups.
    let (batches, _) = run(
        &ctx,
        "SELECT product, sem_agg(complaint, 'x') FILTER (WHERE complaint MEANS 'l') \
         FROM t GROUP BY product",
    )
    .await;
    assert_eq!(
        pairs(&batches),
        vec![some("alpha", "alpha"), some("beta", "beta")]
    );
    assert_eq!(model.completion_calls(), 7, "verdicts and answers stored");

    // MEANS over the answer: one verdict per group.
    let (batches, _) = run(
        &ctx,
        "SELECT product FROM (SELECT product, sem_agg(complaint, 'x') AS s FROM t \
         GROUP BY product) WHERE s MEANS 'l'",
    )
    .await;
    let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows, 1, "only 'alpha' holds an l");
    // Unfiltered, beta gains "battery died" (new members, asked again);
    // alpha's members are the same (stored). Then a verdict per group.
    assert_eq!(model.completion_calls(), 7 + 1 + 2);
}

/// Two-phase aggregation over several partitions merges each group's texts
/// before the one call: no group is split, none loses a member.
#[tokio::test]
async fn a_group_spread_over_partitions_is_asked_once_with_all_members() {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::MemTable;

    // Answers with how many texts it read.
    let model = Arc::new(MockModel::answering_text_with(|request| {
        request.input.split("\n---\n").count().to_string()
    }));
    let ctx = context(Arc::clone(&model), None);
    ctx.sql("SET datafusion.execution.target_partitions = 4")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("product", DataType::Utf8, false),
        Field::new("complaint", DataType::Utf8, false),
    ]));
    // 8 partitions, each holding rows of all 10 groups; group g has
    // 8 * (g + 1) members.
    let partitions: Vec<Vec<RecordBatch>> = (0..8)
        .map(|p| {
            let mut products = Vec::new();
            let mut complaints = Vec::new();
            for g in 0..10 {
                for i in 0..=g {
                    products.push(format!("g{g}"));
                    complaints.push(format!("g{g}: partition {p} row {i}"));
                }
            }
            vec![
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(StringArray::from(products)),
                        Arc::new(StringArray::from(complaints)),
                    ],
                )
                .unwrap(),
            ]
        })
        .collect();
    let table = MemTable::try_new(schema, partitions).unwrap();
    ctx.register_table("t", Arc::new(table)).unwrap();

    let (batches, counts) = run(&ctx, BY_PRODUCT).await;
    let expected: Vec<(String, Option<String>)> = {
        let mut rows: Vec<_> = (0..10)
            .map(|g| (format!("g{g}"), Some((8 * (g + 1)).to_string())))
            .collect();
        rows.sort();
        rows
    };
    assert_eq!(pairs(&batches), expected);
    assert_eq!(model.completion_calls(), 10);
    assert_eq!(counts.agg_groups, 10);
}

/// A partial is keyed by the budget it was packed under; the whole answer
/// is not, so changing the budget re-asks nothing already answered.
#[tokio::test]
async fn the_budget_keys_partials_but_not_whole_answers() {
    let model = Arc::new(model());
    let ctx = context(Arc::clone(&model), Some(120));
    let rows: Vec<(String, String)> = (0..24)
        .map(|i| ("alpha".to_owned(), format!("alpha: complaint number {i}")))
        .collect();
    let refs: Vec<(&str, Option<&str>)> = rows
        .iter()
        .map(|(p, t)| (p.as_str(), Some(t.as_str())))
        .collect();
    table(&ctx, "t", &refs).await;
    run(&ctx, BY_PRODUCT).await;
    let first = model.completion_calls();
    assert!(first > 1);

    // Same store, another budget: the whole answer is a hit.
    let cache = semcast_cache(&ctx);
    let other = SemcastContextBuilder::new(Arc::clone(&model) as _)
        .with_cache(cache)
        .with_agg_char_budget(200)
        .build();
    table(&other, "t", &refs).await;
    run(&other, BY_PRODUCT).await;
    assert_eq!(model.completion_calls(), first, "whole answer reused");

    // One row more under the other budget: none of the 120-budget partials
    // are read as its own.
    let mut grown = refs.clone();
    grown.push(("alpha", Some("alpha: one more complaint")));
    table(&other, "g", &grown).await;
    let (_, counts) = run(&other, &BY_PRODUCT.replace("FROM t", "FROM g")).await;
    assert_eq!(counts.agg_cache_hits, 0, "{counts:?}");
}

#[tokio::test]
async fn sem_agg_is_capped_by_max_calls() {
    let model = Arc::new(model());
    let ctx = context(Arc::clone(&model), None);
    table(&ctx, "complaints", &COMPLAINTS).await;
    let error = error_of(
        &ctx,
        "SELECT product, sem_agg(complaint, 'the top complaint') FROM complaints \
         GROUP BY product WITH MAX_CALLS 1",
    )
    .await;
    assert!(error.contains("budget exceeded"), "{error}");
    assert!(model.completion_calls() <= 1, "never more than the cap");
}

#[tokio::test]
async fn sem_agg_fails_loudly_when_its_calls_fail() {
    // Twelve groups, every call failing: past the minimum of 10 asked.
    let model = Arc::new(model().failing_on([":"]));
    let ctx = context(Arc::clone(&model), None);
    let products: Vec<String> = (0..12).map(|i| format!("p{i}")).collect();
    let texts: Vec<String> = products.iter().map(|p| format!("{p}: broke")).collect();
    let rows: Vec<(&str, Option<&str>)> = products
        .iter()
        .zip(&texts)
        .map(|(p, t)| (p.as_str(), Some(t.as_str())))
        .collect();
    table(&ctx, "complaints", &rows).await;
    let error = error_of(
        &ctx,
        "SELECT product, sem_agg(complaint, 'the top complaint') FROM complaints \
         GROUP BY product",
    )
    .await;
    assert!(error.contains("SemAggregateExec"), "{error}");
}
