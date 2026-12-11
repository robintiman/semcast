//! `WITH RECALL` certifies the whole funnel, not just the index floor: on an
//! indexed column verify reads chunks, and a match whose evidence sits
//! outside those chunks is lost however low the floor goes.

use std::sync::Arc;

use datafusion::arrow::array::Int64Array;
use datafusion::execution::context::SessionContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::MetricsSet;
use semcast::model::MockModel;
use semcast::{IndexOptions, create_semantic_index, semcast_context};

/// `matches` documents whose deciding word sits in their last chunk, plus
/// `negatives` without it. Under theme embedding against 'sync deadline',
/// every "sync" chunk scores 1.0 and the "other deadline" tail 0.0, so the
/// top three chunks verify reads never include the tail.
async fn tail_context(model: Arc<MockModel>, needle_in_tail: bool) -> SessionContext {
    let body = "sync ".repeat(1200);
    let (head, tail) = if needle_in_tail {
        (body.clone(), "other deadline ".repeat(300))
    } else {
        (format!("deadline {body}"), "other ".repeat(600))
    };
    let rows: Vec<String> = (1..=150)
        .map(|id| format!("({id}, 'id{id} {head}{tail}')"))
        .chain((151..=200).map(|id| format!("({id}, 'id{id} {body}{}')", "other ".repeat(600))))
        .collect();
    let ctx = semcast_context(model);
    ctx.sql(&format!(
        "CREATE TABLE docs AS SELECT * FROM (VALUES {}) AS t(id, body)",
        rows.join(", "),
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    create_semantic_index(&ctx, "docs", "body", IndexOptions::default())
        .await
        .unwrap();
    ctx
}

fn model() -> Arc<MockModel> {
    Arc::new(MockModel::answering_yes_to(["deadline"]).embedding_by_theme(["sync", "other"]))
}

const QUERY: &str = "SELECT id FROM docs WHERE body MEANS 'sync deadline' WITH RECALL 0.9";

/// The matching ids and the index scan's metrics.
async fn run(ctx: &SessionContext) -> (Vec<i64>, MetricsSet) {
    run_query(ctx, QUERY).await
}

async fn run_query(ctx: &SessionContext, query: &str) -> (Vec<i64>, MetricsSet) {
    let plan = semcast::sql(ctx, query)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let batches = datafusion::physical_plan::collect(Arc::clone(&plan), ctx.task_ctx())
        .await
        .unwrap();
    let mut ids: Vec<i64> = batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect();
    ids.sort_unstable();
    let scan = find_node(&plan, "IndexScanExec").expect("the funnel planned a scan");
    (ids, scan.metrics().unwrap())
}

fn count(metrics: &MetricsSet, name: &str) -> usize {
    metrics.sum_by_name(name).map_or(0, |m| m.as_usize())
}

fn find_node(plan: &Arc<dyn ExecutionPlan>, name: &str) -> Option<Arc<dyn ExecutionPlan>> {
    if plan.name() == name {
        return Some(Arc::clone(plan));
    }
    plan.children()
        .into_iter()
        .find_map(|child| find_node(child, name))
}

#[tokio::test]
async fn chunked_verify_that_misses_matches_switches_to_full_text() {
    let model = model();
    let ctx = tail_context(Arc::clone(&model), true).await;
    let (ids, metrics) = run(&ctx).await;
    // Every match comes back: verify read the full text, where the needle is.
    assert_eq!(ids, (1..=150).collect::<Vec<_>>());
    assert_eq!(count(&metrics, "calibration_full_text"), 1);
    assert!(count(&metrics, "calibration_verify_misses") > 0);
    // No verify input was a chunk excerpt: each unsampled row read its text.
    let excerpts = model
        .completion_inputs()
        .iter()
        .filter(|input| input.contains("\n---\n"))
        .count();
    let calibration_calls = count(&metrics, "calibration_model_calls");
    assert!(
        model.completion_calls() > calibration_calls,
        "verify asked the unsampled rows"
    );
    assert!(
        excerpts <= calibration_calls,
        "only calibration asked chunks"
    );
}

#[tokio::test]
async fn chunked_verify_that_finds_the_matches_keeps_reading_chunks() {
    let model = model();
    let ctx = tail_context(Arc::clone(&model), false).await;
    let (ids, metrics) = run(&ctx).await;
    assert_eq!(ids, (1..=150).collect::<Vec<_>>());
    assert_eq!(count(&metrics, "calibration_full_text"), 0);
    assert_eq!(count(&metrics, "calibration_verify_misses"), 0);
}

#[tokio::test]
async fn a_failed_chunked_answer_counts_as_a_miss() {
    // Every chunked request carries the separator; failing on it fails every
    // chunked check, and none of the full-text labels.
    let model = Arc::new(
        MockModel::answering_yes_to(["deadline"])
            .embedding_by_theme(["sync", "other"])
            .failing_on(["\n---\n"]),
    );
    let ctx = tail_context(Arc::clone(&model), false).await;
    let (ids, metrics) = run(&ctx).await;
    assert_eq!(ids, (1..=150).collect::<Vec<_>>());
    assert_eq!(count(&metrics, "calibration_full_text"), 1);
}

#[tokio::test]
async fn a_failed_label_chunks_would_reject_counts_as_a_miss() {
    // Every match's full-text label fails (its tail holds the failing
    // words), while its chunks, which lack the tail, are answered. The floor
    // keeps the failed documents, but verify reading chunks would drop them,
    // so they count as lost and verify reads the full text.
    let model = Arc::new(
        MockModel::answering_yes_to(["deadline"])
            .embedding_by_theme(["sync", "other"])
            .failing_on(["other deadline other deadline"]),
    );
    let ctx = tail_context(Arc::clone(&model), true).await;
    // Verify then fails on every match, three rows in four: past the default
    // max error ratio, which this test isn't about.
    let (_, metrics) = run_query(&ctx, &format!("{QUERY} WITH MAX_ERROR_RATIO 1")).await;
    assert!(count(&metrics, "calibration_label_errors") > 0);
    assert!(count(&metrics, "calibration_chunk_checks") > 0);
    assert_eq!(count(&metrics, "calibration_full_text"), 1);
}

#[tokio::test]
async fn an_index_that_cannot_prune_costs_no_more_than_verifying_everything() {
    // Every document scores alike, so no floor prunes: calibration keeps
    // labelling (a label is the full-text answer verify would pay for), and
    // the whole query costs one call per row plus the chunk checks that ruled
    // chunks out.
    let model = model();
    let ctx = tail_context(Arc::clone(&model), true).await;
    let (ids, metrics) = run_query(
        &ctx,
        "SELECT id FROM docs WHERE body MEANS 'sync deadline' \
         WITH RECALL 0.9 WITH CONFIDENCE 0.9",
    )
    .await;
    assert_eq!(ids, (1..=150).collect::<Vec<_>>());
    assert_eq!(count(&metrics, "calibration_full_text"), 1);
    assert!(
        model.completion_calls() <= 200 + count(&metrics, "calibration_chunk_checks"),
        "{} calls for 200 rows",
        model.completion_calls(),
    );
}

/// 600 matches, `tail` of them with the needle only in the tail, plus 200
/// non-matches.
async fn mixed_context(model: Arc<MockModel>, tail: usize) -> SessionContext {
    let body = "sync ".repeat(1200);
    let rows: Vec<String> = (1..=600)
        .map(|id| {
            if id <= tail {
                format!("({id}, 'id{id} {body}{}')", "other deadline ".repeat(300))
            } else {
                format!("({id}, 'id{id} deadline {body}{}')", "other ".repeat(600))
            }
        })
        .chain((601..=800).map(|id| format!("({id}, 'id{id} {body}{}')", "other ".repeat(600))))
        .collect();
    let ctx = semcast_context(model);
    ctx.sql(&format!(
        "CREATE TABLE docs AS SELECT * FROM (VALUES {}) AS t(id, body)",
        rows.join(", "),
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    create_semantic_index(&ctx, "docs", "body", IndexOptions::default())
        .await
        .unwrap();
    ctx
}

/// Chunks that lose a few matches but stay well above the target are short
/// of labels, not wrong: the certified loop keeps drawing on chunks instead
/// of settling every survivor on full text after one tranche.
#[tokio::test]
async fn chunks_above_the_target_keep_drawing_instead_of_switching() {
    // Twelve of 600 matches keep their needle in the tail: chunks lose 2%,
    // well inside the target even at the chunks' share of the budget.
    let ctx = mixed_context(model(), 12).await;
    let (_, metrics) = run_query(
        &ctx,
        "SELECT id FROM docs WHERE body MEANS 'sync deadline' \
         WITH RECALL 0.9 WITH CONFIDENCE 0.9",
    )
    .await;
    assert_eq!(count(&metrics, "calibration_full_text"), 0, "{metrics}");
    assert!(count(&metrics, "calibration_sampled_rows") > 64);
}

#[tokio::test]
async fn chunk_checks_stop_once_chunks_are_ruled_out() {
    // Every match's needle is in its tail: after the first tranche the
    // chunks clearly can't keep enough matches, so no more are checked.
    let model = model();
    let ctx = tail_context(Arc::clone(&model), true).await;
    let (_, metrics) = run_query(
        &ctx,
        "SELECT id FROM docs WHERE body MEANS 'sync deadline' \
         WITH RECALL 0.9 WITH CONFIDENCE 0.9",
    )
    .await;
    assert!(
        count(&metrics, "calibration_chunk_checks") < 64,
        "{metrics}"
    );
    assert_eq!(count(&metrics, "calibration_full_text"), 1);
}
