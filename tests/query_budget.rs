//! Hard per-statement caps: `WITH MAX_CALLS n` and `WITH MAX_COST '$x'`.
//! A capped statement never sends more than its cap, and fails at it rather
//! than returning a short result.

use std::sync::Arc;

use datafusion::arrow::array::RecordBatch;
use datafusion::execution::context::SessionContext;
use semcast::SemcastContextBuilder;
use semcast::model::MockModel;

/// 20 tickets, single partition; every fifth is furious.
async fn tickets(model: Arc<MockModel>, scorer: Option<Arc<MockModel>>) -> SessionContext {
    let mut builder = SemcastContextBuilder::new(model);
    if let Some(scorer) = scorer {
        builder = builder.with_scorer(scorer);
    }
    let ctx = builder.build();
    ctx.sql(
        "CREATE TABLE tickets AS SELECT value AS id, \
             CASE WHEN value % 5 = 0 THEN 'ticket ' || value || ': I am furious' \
                  ELSE 'ticket ' || value || ': all good' END AS body \
         FROM generate_series(1, 20)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    ctx
}

async fn run(ctx: &SessionContext, sql: &str) -> semcast::Result<Vec<RecordBatch>> {
    Ok(semcast::sql(ctx, sql).await?.collect().await?)
}

fn rows(batches: &[RecordBatch]) -> usize {
    batches.iter().map(RecordBatch::num_rows).sum()
}

const QUERY: &str = "SELECT id FROM tickets WHERE body MEANS 'the customer is angry'";

#[tokio::test]
async fn a_cap_below_need_fails_after_exactly_the_cap() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    let error = run(&ctx, &format!("{QUERY} WITH MAX_CALLS 5"))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("budget exceeded"), "{error}");
    assert!(error.contains("MAX_CALLS 5"), "{error}");
    assert_eq!(model.completion_calls(), 5, "never more than the cap");
}

#[tokio::test]
async fn a_cap_above_need_changes_nothing() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    let batches = run(&ctx, &format!("{QUERY} WITH MAX_CALLS 20"))
        .await
        .unwrap();
    assert_eq!(rows(&batches), 4);
    assert_eq!(model.completion_calls(), 20);
}

#[tokio::test]
async fn stored_answers_are_free() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    run(&ctx, QUERY).await.unwrap();
    let before = model.completion_calls();
    let batches = run(&ctx, &format!("{QUERY} WITH MAX_CALLS 0"))
        .await
        .unwrap();
    assert_eq!(rows(&batches), 4);
    assert_eq!(model.completion_calls(), before, "the rerun sends nothing");
}

#[tokio::test]
async fn a_failed_statement_keeps_what_it_paid_for() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    run(&ctx, &format!("{QUERY} WITH MAX_CALLS 15"))
        .await
        .unwrap_err();
    // The 15 answers bought are stored: the rest costs 5.
    run(&ctx, &format!("{QUERY} WITH MAX_CALLS 5"))
        .await
        .unwrap();
    assert_eq!(model.completion_calls(), 20);
}

#[tokio::test]
async fn a_cost_cap_needs_a_priced_model() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    let error = run(&ctx, &format!("{QUERY} WITH MAX_COST '$1.00'"))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("list price for mock"), "{error}");
    assert_eq!(model.completion_calls(), 0, "refused before any call");
}

#[tokio::test]
async fn a_cost_cap_stops_a_priced_model() {
    let model =
        Arc::new(MockModel::answering_yes_to(["furious"]).with_id("anthropic/claude-haiku-4-5"));
    let ctx = tickets(Arc::clone(&model), None).await;
    // At $1/M in and $5/M out a verify call costs well under a cent.
    let batches = run(&ctx, &format!("{QUERY} WITH MAX_COST '$1'"))
        .await
        .unwrap();
    assert_eq!(rows(&batches), 4);

    let model =
        Arc::new(MockModel::answering_yes_to(["furious"]).with_id("anthropic/claude-haiku-4-5"));
    let ctx = tickets(Arc::clone(&model), None).await;
    let error = run(&ctx, &format!("{QUERY} WITH MAX_COST 0.0002"))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("budget exceeded"), "{error}");
    let sent = model.completion_calls();
    assert!(sent > 0 && sent < 20, "stopped part way: {sent}");
}

/// Calibration labels are calls like any other: the scorer reads all 200
/// rows first, then labels run into the cap — whichever order the clauses
/// come in.
#[tokio::test]
async fn the_cap_covers_calibration_labels() {
    for clauses in [
        "WITH RECALL 0.9 WITH MAX_CALLS 25",
        "WITH MAX_CALLS 25 WITH RECALL 0.9",
    ] {
        let model = Arc::new(MockModel::answering_yes_to(["furious"]).with_id("session"));
        let scorer = Arc::new(
            MockModel::answering_yes_to(["furious"])
                .with_id("scorer")
                .with_yes_probability(|input| if input.contains("furious") { 0.9 } else { 0.05 }),
        );
        let ctx = tickets(Arc::clone(&model), Some(Arc::clone(&scorer))).await;
        let error = run(&ctx, &format!("{QUERY} {clauses}"))
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("budget exceeded"), "{clauses}: {error}");
        assert_eq!(scorer.completion_calls(), 20, "{clauses}");
        assert_eq!(
            model.completion_calls(),
            5,
            "{clauses}: labels stop at the cap"
        );
    }
}

#[tokio::test]
async fn explain_says_when_the_estimate_passes_the_cap() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    let plan = |sql: String| {
        let ctx = ctx.clone();
        async move {
            let batches = run(&ctx, &sql).await.unwrap();
            datafusion::arrow::util::pretty::pretty_format_batches(&batches)
                .unwrap()
                .to_string()
        }
    };
    let over = plan(format!("EXPLAIN {QUERY} WITH MAX_CALLS 3")).await;
    assert!(over.contains("OVER MAX_CALLS 3"), "{over}");
    let under = plan(format!("EXPLAIN {QUERY} WITH MAX_CALLS 100")).await;
    assert!(!under.contains("OVER"), "{under}");
    assert_eq!(model.completion_calls(), 0);
}

#[tokio::test]
async fn connection_defaults_apply_unless_the_statement_overrides_them() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    let defaults = semcast::model::QueryCaps {
        max_calls: Some(2),
        max_cost_usd: None,
    };
    let error = semcast::sql_with_caps(&ctx, QUERY, defaults)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("MAX_CALLS 2"), "{error}");
    assert_eq!(model.completion_calls(), 2);
    let batches = semcast::sql_with_caps(&ctx, &format!("{QUERY} WITH MAX_CALLS 50"), defaults)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(rows(&batches), 4);
}

/// A label, a rank and an extraction stop at the cap too, not as failed rows.
#[tokio::test]
async fn other_operators_fail_at_the_cap_too() {
    for query in [
        "SELECT id, body MEANS 'angry' AS angry FROM tickets WITH MAX_CALLS 3",
        "SELECT id FROM tickets ORDER BY body RELEVANCE TO 'anger' LIMIT 3 WITH MAX_CALLS 3",
    ] {
        let model = Arc::new(MockModel::answering_yes_to(["furious"]));
        let ctx = tickets(Arc::clone(&model), None).await;
        let error = run(&ctx, query).await.unwrap_err().to_string();
        assert!(error.contains("budget exceeded"), "{query}: {error}");
        assert_eq!(model.completion_calls(), 3, "{query}");
    }
}

#[tokio::test]
async fn embeddings_count_as_calls() {
    let model = Arc::new(MockModel::default().embedding_by_theme(["furious", "good"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    let error = run(
        &ctx,
        "SELECT topic, count(*) FROM tickets GROUP BY MEANING OF body AS topic ORDER BY topic WITH MAX_CALLS 0",
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(error.contains("budget exceeded"), "{error}");
    assert_eq!(model.embed_calls(), 0);
}

/// An index's query embed is charged too.
#[tokio::test]
async fn an_index_embed_counts_as_a_call() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    semcast::sql(&ctx, "CREATE SEMANTIC INDEX ON tickets(body)")
        .await
        .unwrap();
    let embeds = model.embed_calls();
    let error = run(&ctx, &format!("{QUERY} WITH MAX_CALLS 0"))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("budget exceeded"), "{error}");
    assert_eq!(model.embed_calls(), embeds);
    assert_eq!(model.completion_calls(), 0);
}

fn capped(calls: u64) -> semcast::model::QueryCaps {
    semcast::model::QueryCaps {
        max_calls: Some(calls),
        max_cost_usd: None,
    }
}

/// The clauses follow a `GROUP BY` too, where sqlparser would read `WITH`
/// as the start of `WITH ROLLUP`.
#[tokio::test]
async fn the_clauses_follow_a_group_by() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    let grouped = "SELECT body MEANS 'angry' AS angry, count(*) FROM tickets GROUP BY 1";
    let error = run(&ctx, &format!("{grouped} WITH MAX_CALLS 3"))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("budget exceeded"), "{error}");
    assert_eq!(model.completion_calls(), 3);
    // A cost cap over the unpriced mock is refused, before any call.
    let error = run(
        &ctx,
        &format!("{grouped} WITH MAX_COST 0 WITH MAX_CALLS 20;"),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(error.contains("list price"), "{error}");
    let batches = run(&ctx, &format!("{grouped} WITH MAX_CALLS 20 -- done\n;"))
        .await
        .unwrap();
    assert_eq!(rows(&batches), 2);
    // WITH RECALL after a GROUP BY parses too.
    run(
        &ctx,
        "SELECT id, count(*) FROM tickets WHERE body MEANS 'angry' GROUP BY id WITH RECALL 0.9",
    )
    .await
    .unwrap();
}

/// `CREATE SEMANTIC INDEX` embeds: its clause, and a connection's default,
/// cap it. The index it leaves behind embeds uncharged.
#[tokio::test]
async fn an_index_build_is_capped() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    let error = run(
        &ctx,
        "CREATE SEMANTIC INDEX ON tickets(body) WITH MAX_CALLS 0",
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(error.contains("budget exceeded"), "{error}");
    assert_eq!(model.embed_calls(), 0);
    let error = semcast::sql_with_caps(&ctx, "CREATE SEMANTIC INDEX ON tickets(body)", capped(1))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("budget exceeded"), "{error}");
    assert_eq!(model.embed_calls(), 1, "the probe, then the cap");

    run(
        &ctx,
        "CREATE SEMANTIC INDEX ON tickets(body) WITH MAX_CALLS 50",
    )
    .await
    .unwrap();
    // A query after the build: the index embeds outside the build's budget.
    let batches = run(&ctx, QUERY).await.unwrap();
    assert_eq!(rows(&batches), 4);
}

/// `REFRESH SEMANTIC VIEW` pays for every question the view asks: capped.
#[tokio::test]
async fn a_view_refresh_is_capped() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    run(&ctx, &format!("CREATE VIEW angry AS {QUERY}"))
        .await
        .unwrap();
    let error = run(&ctx, "REFRESH SEMANTIC VIEW angry WITH MAX_CALLS 4")
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("budget exceeded"), "{error}");
    assert_eq!(model.completion_calls(), 4);
    let error = semcast::sql_with_caps(&ctx, "REFRESH SEMANTIC VIEW angry", capped(4))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("budget exceeded"), "{error}");
    assert_eq!(model.completion_calls(), 8);
    // EXPLAIN REFRESH asks nothing under any cap, and the rest fits.
    run(&ctx, "EXPLAIN REFRESH SEMANTIC VIEW angry WITH MAX_CALLS 0")
        .await
        .unwrap();
    run(&ctx, "REFRESH SEMANTIC VIEW angry WITH MAX_CALLS 12")
        .await
        .unwrap();
    assert_eq!(model.completion_calls(), 20);
}

#[tokio::test]
async fn a_column_refresh_is_capped() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    run(
        &ctx,
        "ALTER TABLE tickets ADD SEMANTIC COLUMN angry AS (body MEANS 'angry') WITH MAX_CALLS 0",
    )
    .await
    .unwrap();
    let error = run(
        &ctx,
        "REFRESH SEMANTIC COLUMN tickets(angry) WITH MAX_CALLS 3",
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(error.contains("budget exceeded"), "{error}");
    assert_eq!(model.completion_calls(), 3);
}

#[tokio::test]
async fn ddl_takes_only_the_caps() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    let error = run(
        &ctx,
        "CREATE SEMANTIC INDEX ON tickets(body) WITH RECALL 0.9",
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(error.contains("only WITH MAX_CALLS"), "{error}");
    assert_eq!(model.embed_calls(), 0);
}

/// A capped statement runs on a copy of the session state; what it
/// defines still lands in the session.
#[tokio::test]
async fn what_a_capped_statement_defines_outlives_it() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    run(
        &ctx,
        &format!("CREATE TABLE angry AS {QUERY} WITH MAX_CALLS 20"),
    )
    .await
    .unwrap();
    run(
        &ctx,
        &format!("CREATE VIEW angry_v AS {QUERY} WITH MAX_CALLS 1"),
    )
    .await
    .unwrap();
    assert_eq!(rows(&run(&ctx, "SELECT * FROM angry").await.unwrap()), 4);
    assert_eq!(rows(&run(&ctx, "SELECT * FROM angry_v").await.unwrap()), 4);

    // A setting changed under a connection's default cap stays changed.
    semcast::sql_with_caps(&ctx, "SET datafusion.execution.batch_size = 77", capped(5))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(ctx.state().config().options().execution.batch_size, 77);
}

#[tokio::test]
async fn a_budget_stop_is_not_counted_as_row_failures() {
    let model = Arc::new(MockModel::answering_yes_to(["furious"]));
    let ctx = tickets(Arc::clone(&model), None).await;
    for sql in [
        format!("{QUERY} WITH MAX_CALLS 5 WITH MAX_ERROR_RATIO 0"),
        "SELECT id, CASE WHEN body MEANS 'the customer is angry' THEN 'angry' ELSE 'calm' END \
         FROM tickets WITH MAX_CALLS 5 WITH MAX_ERROR_RATIO 0"
            .to_owned(),
    ] {
        let error = run(&ctx, &sql).await.unwrap_err().to_string();
        assert!(error.contains("budget exceeded"), "{sql}: {error}");
        assert!(!error.contains("max error ratio"), "{sql}: {error}");
    }
}
