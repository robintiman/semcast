//! End-to-end tests for the semantic join: `JOIN … ON a.x MEANS b.y [FOR
//! 'p'] [AT MOST n]` — every pair under the guard, top-k blocking by
//! embedding over it, refusal without an embedder, the store making a
//! repeat free, and failed pairs joining as no match.

use std::sync::Arc;

use datafusion::arrow::array::{Int64Array, RecordBatch};
use datafusion::execution::context::SessionContext;
use semcast::SemcastContextBuilder;
use semcast::model::MockModel;
use semcast::physical::join::pair_input;
use semcast::server::progress::FunnelCounts;

/// Short strings: the mock embeds by byte position, which only tells short
/// strings apart.
const COMPANIES: [(i64, &str); 3] = [(1, "Acme Inc"), (2, "Globex"), (3, "Initech")];
const VENDORS: [(i64, &str); 3] = [(10, "Acme Inc."), (20, "Globex Co"), (30, "Umbrella")];

/// The pairs that match, left (companies) first.
fn matches() -> Vec<String> {
    vec![
        pair_input("Acme Inc", "Acme Inc."),
        pair_input("Globex", "Globex Co"),
    ]
}

fn mock() -> MockModel {
    MockModel::answering_yes_to(matches())
}

async fn context(model: Arc<MockModel>, max_join_pairs: usize) -> SessionContext {
    let ctx = SemcastContextBuilder::new(model as _)
        .with_max_join_pairs(max_join_pairs)
        .build();
    for (table, columns, rows) in [
        ("companies", "id, name", COMPANIES),
        ("vendors", "vid, vname", VENDORS),
    ] {
        let values: Vec<String> = rows
            .iter()
            .map(|(id, text)| format!("({id}, '{text}')"))
            .collect();
        ctx.sql(&format!(
            "CREATE TABLE {table} AS SELECT * FROM (VALUES {}) AS t({columns})",
            values.join(", ")
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    }
    ctx
}

/// Four more vendors: seven, more than the default k of 5.
async fn more_vendors(ctx: &SessionContext) {
    ctx.sql(
        "INSERT INTO vendors VALUES (40, 'Hooli'), (50, 'Stark'), (60, 'Wayne'), (70, 'Wonka')",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
}

async fn run(ctx: &SessionContext, sql: &str) -> Vec<RecordBatch> {
    semcast::sql(ctx, sql)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap()
}

/// The first two columns as `(left id, right id)` pairs, sorted.
async fn pairs(ctx: &SessionContext, sql: &str) -> Vec<(i64, i64)> {
    let mut out: Vec<(i64, i64)> = run(ctx, sql)
        .await
        .iter()
        .flat_map(|b| {
            let ints = |i: usize| {
                b.column(i)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("Int64 id")
                    .clone()
            };
            let (a, c) = (ints(0), ints(1));
            (0..b.num_rows())
                .map(|row| (a.value(row), c.value(row)))
                .collect::<Vec<_>>()
        })
        .collect();
    out.sort_unstable();
    out
}

/// Runs `sql` and returns its funnel counts.
async fn funnel(ctx: &SessionContext, sql: &str) -> FunnelCounts {
    let plan = semcast::sql(ctx, sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    datafusion::physical_plan::collect(Arc::clone(&plan), ctx.task_ctx())
        .await
        .unwrap();
    semcast::server::progress::snapshot(&plan)
}

async fn error(ctx: &SessionContext, sql: &str) -> String {
    match semcast::sql(ctx, sql).await {
        Err(error) => error.to_string(),
        Ok(frame) => frame.collect().await.unwrap_err().to_string(),
    }
}

const JOIN: &str = "SELECT c.id, v.vid FROM companies c JOIN vendors v ON c.name MEANS v.vname";

#[tokio::test]
async fn every_pair_is_asked_once_then_the_store_answers() {
    let model = Arc::new(mock());
    let ctx = context(Arc::clone(&model), 10_000).await;
    assert_eq!(pairs(&ctx, JOIN).await, vec![(1, 10), (2, 20)]);
    assert_eq!(model.completion_calls(), 9, "3 × 3 pairs, each asked once");

    let counts = funnel(&ctx, JOIN).await;
    assert_eq!(model.completion_calls(), 9, "a repeat join is free");
    assert_eq!(counts.join_cache_hits, 9);
    assert_eq!(counts.join_model_calls, 0);
    assert_eq!(counts.join_pairs_considered, 9);
    assert_eq!(counts.join_pairs_blocked, 0);
}

#[tokio::test]
async fn a_where_over_a_cross_join_is_a_semantic_join() {
    let model = Arc::new(mock());
    let ctx = context(Arc::clone(&model), 10_000).await;
    let sql = "SELECT c.id, v.vid FROM companies c, vendors v WHERE c.name MEANS v.vname";
    assert_eq!(pairs(&ctx, sql).await, vec![(1, 10), (2, 20)]);
    assert_eq!(model.completion_calls(), 9);
}

#[tokio::test]
async fn the_pair_is_ordered_and_columns_keep_their_order() {
    // Only the vendor-first phrasing matches.
    let model = Arc::new(MockModel::answering_yes_to([pair_input(
        "Acme Inc.",
        "Acme Inc",
    )]));
    let ctx = context(Arc::clone(&model), 10_000).await;
    let sql = "SELECT * FROM companies c JOIN vendors v ON v.vname MEANS c.name";
    let batches = run(&ctx, sql).await;
    let schema = batches[0].schema();
    let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(names, ["id", "name", "vid", "vname"]);
    assert_eq!(
        pairs(
            &ctx,
            "SELECT c.id, v.vid FROM companies c JOIN vendors v ON v.vname MEANS c.name"
        )
        .await,
        vec![(1, 10)]
    );
    // The default direction is a different question: asked afresh.
    let before = model.completion_calls();
    assert_eq!(pairs(&ctx, JOIN).await, vec![]);
    assert_eq!(model.completion_calls() - before, 9);
}

#[tokio::test]
async fn other_on_conditions_drop_pairs_before_any_call() {
    let model = Arc::new(mock());
    let ctx = context(Arc::clone(&model), 10_000).await;
    let sql = "SELECT c.id, v.vid FROM companies c JOIN vendors v \
               ON c.id * 10 = v.vid AND c.name MEANS v.vname";
    let counts = funnel(&ctx, sql).await;
    assert_eq!(model.completion_calls(), 3, "only the key-matched pairs");
    assert_eq!(counts.join_pairs_considered, 3);
    assert_eq!(counts.join_pairs_blocked, 6);
    assert_eq!(pairs(&ctx, sql).await, vec![(1, 10), (2, 20)]);
}

#[tokio::test]
async fn at_most_blocks_by_embedding() {
    let model = Arc::new(mock());
    let ctx = context(Arc::clone(&model), 10_000).await;
    let sql = "SELECT c.id, v.vid FROM companies c JOIN vendors v \
               ON c.name MEANS v.vname AT MOST 1";
    let counts = funnel(&ctx, sql).await;
    assert_eq!(
        model.completion_calls(),
        3,
        "one candidate per company, not 9"
    );
    assert!(model.embed_calls() > 0);
    assert_eq!(counts.join_pairs_blocked, 6);
    assert_eq!(pairs(&ctx, sql).await, vec![(1, 10), (2, 20)]);
}

#[tokio::test]
async fn an_index_on_one_side_supplies_the_vectors() {
    let model = Arc::new(mock());
    let ctx = context(Arc::clone(&model), 10_000).await;
    semcast::create_semantic_index(&ctx, "vendors", "vname", Default::default())
        .await
        .unwrap();
    // Unaliased: the index registry knows tables by name.
    let sql = "SELECT companies.id, vendors.vid FROM companies JOIN vendors \
               ON companies.name MEANS vendors.vname AT MOST 1";
    let counts = funnel(&ctx, sql).await;
    assert_eq!(model.completion_calls(), 3);
    assert_eq!(counts.join_pairs_blocked, 6);
    assert_eq!(pairs(&ctx, sql).await, vec![(1, 10), (2, 20)]);
}

#[tokio::test]
async fn over_the_guard_the_join_blocks_by_default() {
    let model = Arc::new(mock());
    // 3 × 3 = 9 pairs over a guard of 4: the default k (5) covers all three
    // vendors, so add vendors until it doesn't.
    let ctx = context(Arc::clone(&model), 4).await;
    more_vendors(&ctx).await;
    let counts = funnel(&ctx, JOIN).await;
    assert_eq!(
        model.completion_calls(),
        15,
        "3 companies × top 5 of 7 vendors"
    );
    assert_eq!(counts.join_pairs_blocked, 21 - 15);
}

#[tokio::test]
async fn over_the_guard_without_an_embedder_the_join_is_refused() {
    let model = Arc::new(mock().without_embeddings());
    let ctx = context(Arc::clone(&model), 4).await;
    more_vendors(&ctx).await;
    let message = error(&ctx, JOIN).await;
    assert!(message.contains("max_join_pairs (4)"), "{message}");
    assert!(message.contains("no embedder"), "{message}");
    assert_eq!(model.completion_calls(), 0);
    // Under the guard, no embedder is needed.
    let ctx = context(Arc::clone(&model), 9).await;
    assert_eq!(model.completion_calls(), 0);
    assert_eq!(pairs(&ctx, JOIN).await, vec![(1, 10), (2, 20)]);
}

#[tokio::test]
async fn a_failed_pair_is_no_match() {
    let model = Arc::new(mock().failing_on([pair_input("Globex", "Globex Co")]));
    let ctx = context(Arc::clone(&model), 10_000).await;
    let counts = funnel(&ctx, JOIN).await;
    assert_eq!(counts.join_pairs_failed, 1);
    assert_eq!(model.completion_calls(), 9);
    // Not stored: the failed pair is asked again, and only it.
    assert_eq!(pairs(&ctx, JOIN).await, vec![(1, 10)]);
    assert_eq!(model.completion_calls(), 10);
}

#[tokio::test]
async fn for_names_another_question() {
    let model = Arc::new(mock());
    let ctx = context(Arc::clone(&model), 10_000).await;
    pairs(&ctx, JOIN).await;
    assert_eq!(model.completion_calls(), 9);
    let sql = "SELECT c.id, v.vid FROM companies c JOIN vendors v \
               ON c.name MEANS v.vname FOR 'B is a supplier of A'";
    assert_eq!(pairs(&ctx, sql).await, vec![(1, 10), (2, 20)]);
    assert_eq!(
        model.completion_calls(),
        18,
        "a new instruction is a new key"
    );
    pairs(&ctx, sql).await;
    assert_eq!(model.completion_calls(), 18);
}

#[tokio::test]
async fn explain_shows_the_mode_and_the_bill() {
    let ctx = context(Arc::new(mock()), 10_000).await;
    let text = datafusion::arrow::util::pretty::pretty_format_batches(
        &run(&ctx, &format!("EXPLAIN {JOIN}")).await,
    )
    .unwrap()
    .to_string();
    assert!(text.contains("SemJoin: "), "{text}");
    assert!(text.contains("mode=exhaustive"), "{text}");
    assert!(text.contains("9 model calls"), "{text}");
    let text = datafusion::arrow::util::pretty::pretty_format_batches(
        &run(&ctx, &format!("EXPLAIN {JOIN} AT MOST 2")).await,
    )
    .unwrap()
    .to_string();
    assert!(text.contains("mode=top-2"), "{text}");
    assert!(text.contains("6 model calls"), "{text}");
}

#[tokio::test]
async fn a_null_text_matches_nothing_and_costs_nothing() {
    let model = Arc::new(mock());
    let ctx = context(Arc::clone(&model), 10_000).await;
    ctx.sql("INSERT INTO companies VALUES (4, NULL)")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(pairs(&ctx, JOIN).await, vec![(1, 10), (2, 20)]);
    assert_eq!(model.completion_calls(), 9);
}

#[tokio::test]
async fn misplaced_join_clauses_are_refused() {
    let ctx = context(Arc::new(mock()), 10_000).await;
    let message = error(
        &ctx,
        "SELECT * FROM companies WHERE name MEANS name FOR 'x'",
    )
    .await;
    assert!(message.contains("semantic join"), "{message}");
    let message = error(
        &ctx,
        "SELECT * FROM companies c LEFT JOIN vendors v ON c.name MEANS v.vname",
    )
    .await;
    assert!(message.contains("inner join"), "{message}");
    // A literal MEANS in a JOIN ON still filters, as before.
    let rows = run(
        &ctx,
        "SELECT c.id FROM companies c JOIN vendors v ON c.id * 10 = v.vid \
         AND c.name MEANS 'is a company'",
    )
    .await;
    assert_eq!(rows.iter().map(|b| b.num_rows()).sum::<usize>(), 0);
}

/// Companies and suppliers keyed by org: each company's vendors in its own
/// org have other names, while suppliers in other orgs carry the company's
/// exact name, the nearest text there is.
async fn keyed(model: Arc<MockModel>, max_join_pairs: usize) -> SessionContext {
    let ctx = SemcastContextBuilder::new(model as _)
        .with_max_join_pairs(max_join_pairs)
        .build();
    for sql in [
        "CREATE TABLE corp AS SELECT * FROM (VALUES \
         (1, 'o1', 'Acme Inc'), (2, 'o2', 'Globex'), (3, NULL, 'Initech')) AS t(id, org, name)",
        "CREATE TABLE supplier AS SELECT * FROM (VALUES \
         (10, 'o1', 'Acme Inc.'), (11, 'o1', 'Zzzzzzzzzzzzzzzz'), \
         (20, 'o2', 'Globex Co'), \
         (30, 'o3', 'Acme Inc'), (31, 'o4', 'Acme Inc'), (32, 'o5', 'Globex'), \
         (33, 'o6', 'Globex'), (34, NULL, 'Initech')) AS t(vid, org, vname)",
    ] {
        ctx.sql(sql).await.unwrap().collect().await.unwrap();
    }
    ctx
}

#[tokio::test]
async fn equality_keys_partition_candidates_before_top_k() {
    let model = Arc::new(MockModel::answering_yes_to([
        pair_input("Acme Inc", "Acme Inc."),
        pair_input("Globex", "Globex Co"),
        // Identical names in other orgs would match too, if ever asked.
        pair_input("Acme Inc", "Acme Inc"),
        pair_input("Globex", "Globex"),
        pair_input("Initech", "Initech"),
    ]));
    let ctx = keyed(Arc::clone(&model), 10_000).await;
    // A global top-1 picks each company's identical name in another org,
    // which the key then drops: no row. Within key groups, top-1 finds the
    // key-matched supplier.
    let sql = "SELECT c.id, s.vid FROM corp c JOIN supplier s \
               ON c.org = s.org AND c.name MEANS s.vname AT MOST 1";
    let counts = funnel(&ctx, sql).await;
    assert_eq!(
        model.completion_calls(),
        2,
        "one candidate per keyed company; the NULL key asks nothing"
    );
    assert_eq!(counts.join_pairs_considered, 2);
    assert_eq!(pairs(&ctx, sql).await, vec![(1, 10), (2, 20)]);
    assert_eq!(model.completion_calls(), 2, "the repeat is stored");
}

#[tokio::test]
async fn the_guard_counts_pairs_within_key_groups() {
    // 3 × 7 distinct text pairs overall, 3 within groups: under a guard of
    // 3 every within-group pair is asked, no embedder needed.
    let model = Arc::new(
        MockModel::answering_yes_to([
            pair_input("Acme Inc", "Acme Inc."),
            pair_input("Globex", "Globex Co"),
        ])
        .without_embeddings(),
    );
    let ctx = keyed(Arc::clone(&model), 3).await;
    let sql = "SELECT c.id, s.vid FROM corp c JOIN supplier s \
               ON c.name MEANS s.vname AND s.org = c.org";
    let counts = funnel(&ctx, sql).await;
    assert_eq!(model.completion_calls(), 3, "o1: 1 × 2, o2: 1 × 1");
    assert_eq!(counts.join_pairs_considered, 3);
    assert_eq!(pairs(&ctx, sql).await, vec![(1, 10), (2, 20)]);
    // Over it, each group still fits the default top-k: asked in full,
    // with no embedder.
    let ctx = keyed(Arc::clone(&model), 2).await;
    assert_eq!(pairs(&ctx, sql).await, vec![(1, 10), (2, 20)]);
    assert_eq!(model.completion_calls(), 6);
    // Ranking within a group needs vectors: refused, by name.
    let message = error(
        &ctx,
        "SELECT c.id, s.vid FROM corp c JOIN supplier s \
         ON c.name MEANS s.vname AT MOST 1 AND s.org = c.org",
    )
    .await;
    assert!(message.contains("no embedder"), "{message}");
}

#[tokio::test]
async fn a_key_in_the_where_of_a_cross_join_partitions_too() {
    let model = Arc::new(MockModel::answering_yes_to([pair_input(
        "Acme Inc",
        "Acme Inc.",
    )]));
    let ctx = keyed(Arc::clone(&model), 10_000).await;
    // The MEANS reads the sides reversed: the keys follow, and the other
    // condition stays a condition.
    let sql = "SELECT c.id, s.vid FROM supplier s, corp c \
               WHERE s.org = c.org AND c.name MEANS s.vname AT MOST 1 AND s.vid < 20";
    assert_eq!(pairs(&ctx, sql).await, vec![(1, 10)]);
    assert_eq!(model.completion_calls(), 1);
}

#[tokio::test]
async fn texts_without_a_vector_are_bounded_by_the_guard() {
    // An index over vendors; the companies' embedding fails, so they have
    // no vector and would each be paired with every vendor.
    let model = Arc::new(mock().failing_embeds_on(["Initech"]));
    let ctx = context(Arc::clone(&model), 4).await;
    more_vendors(&ctx).await;
    semcast::create_semantic_index(&ctx, "vendors", "vname", Default::default())
        .await
        .unwrap();
    // Unaliased: the index registry knows tables by name.
    let sql = "SELECT companies.id, vendors.vid FROM companies JOIN vendors \
               ON companies.name MEANS vendors.vname AT MOST 1";
    let message = error(&ctx, sql).await;
    assert!(message.contains("no vector"), "{message}");
    assert!(message.contains("max_join_pairs"), "{message}");
    assert_eq!(model.completion_calls(), 0);
    // Within the guard they degrade to every pair, never dropped.
    let ctx = context(Arc::clone(&model), 10_000).await;
    more_vendors(&ctx).await;
    semcast::create_semantic_index(&ctx, "vendors", "vname", Default::default())
        .await
        .unwrap();
    assert_eq!(pairs(&ctx, sql).await, vec![(1, 10), (2, 20)]);
    assert_eq!(
        model.completion_calls(),
        21,
        "3 unvectored companies × 7 vendors"
    );
}

#[tokio::test]
async fn duplicate_texts_are_asked_once_and_joined_per_row() {
    let model = Arc::new(mock());
    let ctx = context(Arc::clone(&model), 10_000).await;
    ctx.sql("INSERT INTO companies VALUES (5, 'Acme Inc'), (6, 'Acme Inc')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(
        pairs(&ctx, JOIN).await,
        vec![(1, 10), (2, 20), (5, 10), (6, 10)]
    );
    assert_eq!(model.completion_calls(), 9, "3 distinct × 3, not 5 × 3");
}

#[tokio::test]
async fn a_join_is_capped_by_max_calls() {
    let model = Arc::new(mock());
    let ctx = context(Arc::clone(&model), 10_000).await;
    let error = semcast::sql(&ctx, &format!("{JOIN} WITH MAX_CALLS 4"))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("budget exceeded"), "{error}");
    assert_eq!(model.completion_calls(), 4, "never more than the cap");
}

#[tokio::test]
async fn a_join_whose_pairs_all_fail_fails_loudly() {
    // 3 × 7 = 21 pairs, every one failing: past the minimum of 10 asked.
    let model = Arc::new(mock().failing_on(["A: "]));
    let ctx = context(Arc::clone(&model), 10_000).await;
    more_vendors(&ctx).await;
    let error = semcast::sql(&ctx, JOIN)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("SemJoinExec"), "{error}");
    assert!(error.contains("max error ratio"), "{error}");
}
