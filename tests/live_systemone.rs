//! Live tests of a decision model behind `/v1/systemone` as the session's
//! decider. Ignored by default:
//!
//! ```sh
//! ollama pull d3    # or any decision model; export SEMCAST_DECISION_MODEL=<model>
//! # another server: export SEMCAST_DECISION_URL=http://127.0.0.1:8080
//! cargo test --test live_systemone -- --ignored --nocapture
//! ```
//!
//! The session model is a mock that answers nothing closed: every verdict
//! and score below comes from the decision model.

use std::sync::Arc;

use datafusion::arrow::array::{Array, Float64Array, Int64Array, StringArray};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::execution::context::SessionContext;
use semcast::SemcastContextBuilder;
use semcast::model::{MockModel, SystemOneProvider};

async fn context() -> (SessionContext, Arc<MockModel>) {
    let url = std::env::var("SEMCAST_DECISION_URL")
        .unwrap_or_else(|_| semcast::model::DEFAULT_OLLAMA_URL.to_owned());
    let model = std::env::var("SEMCAST_DECISION_MODEL").unwrap_or_else(|_| "d3".to_owned());
    let session = Arc::new(MockModel::default());
    let ctx = SemcastContextBuilder::new(Arc::clone(&session) as _)
        .with_decider(Arc::new(SystemOneProvider::new(url, model).unwrap()))
        .build();
    run(
        &ctx,
        "CREATE TABLE tickets AS SELECT * FROM (VALUES
             (1, 'This is the third time my order is late. I want a refund now.'),
             (2, 'Thanks, the replacement arrived and works great.'),
             (3, 'How do I change the email address on my account?')
         ) AS t(id, body)",
    )
    .await;
    (ctx, session)
}

async fn run(ctx: &SessionContext, sql: &str) -> Vec<RecordBatch> {
    semcast::sql(ctx, sql)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap()
}

fn ids(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|b| {
            let column = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            (0..b.num_rows())
                .map(|i| column.value(i))
                .collect::<Vec<_>>()
        })
        .collect()
}

#[tokio::test]
#[ignore = "requires a /v1/systemone server (Ollama) with a decision model"]
async fn means_filter_against_a_live_decision_model() {
    let (ctx, session) = context().await;
    let batches = run(
        &ctx,
        "SELECT id FROM tickets WHERE body MEANS 'the customer is angry' ORDER BY id",
    )
    .await;
    assert_eq!(ids(&batches), vec![1]);
    assert_eq!(session.completion_calls(), 0);
}

#[tokio::test]
#[ignore = "requires a /v1/systemone server (Ollama) with a decision model"]
async fn case_labels_and_confidence_against_a_live_decision_model() {
    let (ctx, _) = context().await;
    let batches = run(
        &ctx,
        "SELECT id,
                CASE WHEN body MEANS 'the customer is angry' THEN 'escalate'
                     WHEN body MEANS 'asks how to change account settings' THEN 'support'
                     ELSE 'other' END,
                CONFIDENCE(body MEANS 'the customer is angry')
         FROM tickets ORDER BY id",
    )
    .await;
    let routes = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let routes: Vec<&str> = (0..routes.len()).map(|i| routes.value(i)).collect();
    assert_eq!(routes, vec!["escalate", "other", "support"]);
    let confidence = batches[0]
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert!(confidence.value(0) > 0.5 && confidence.value(1) < 0.5);
}

#[tokio::test]
#[ignore = "requires a /v1/systemone server (Ollama) with a decision model"]
async fn relevance_against_a_live_decision_model() {
    let (ctx, _) = context().await;
    let batches = run(
        &ctx,
        "SELECT id FROM tickets ORDER BY body RELEVANCE TO 'late delivery complaint' LIMIT 1",
    )
    .await;
    assert_eq!(ids(&batches), vec![1]);
}
