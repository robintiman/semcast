//! The decider: a second model for closed questions. `MEANS` verdicts,
//! `CASE` labels, `CONFIDENCE()`, join pairs and relevance scores go to it;
//! `CAST` stays with the session model. A decision model answers from each
//! request's `Decision`; a chat model in the role answers its prompt.

use std::sync::Arc;

use datafusion::arrow::array::{Float64Array, Int64Array, StringArray};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::execution::context::SessionContext;
use semcast::SemcastContextBuilder;
use semcast::model::{Decision, MockModel, means_question};
use serde_json::json;

const TICKETS: &[(i64, &str)] = &[
    (1, "I am furious, refund me"),
    (2, "thanks, all good"),
    (3, "furious again, third late order"),
    (4, "how do I reset my password"),
];

/// A context whose session model and decider are both mocks saying yes to
/// "furious"; the session model also extracts.
async fn context(session: Arc<MockModel>, decider: Arc<MockModel>) -> SessionContext {
    let ctx = SemcastContextBuilder::new(session as _)
        .with_decider(decider as _)
        .build();
    let values: Vec<String> = TICKETS
        .iter()
        .map(|(id, body)| format!("({id}, '{body}')"))
        .collect();
    run(
        &ctx,
        &format!(
            "CREATE TABLE tickets AS SELECT * FROM (VALUES {}) AS t(id, body)",
            values.join(", ")
        ),
    )
    .await;
    ctx
}

fn session() -> Arc<MockModel> {
    Arc::new(
        MockModel::answering_json_with(|_| json!({ "mood": "angry" }))
            .also_answering_yes_to(["furious"])
            .with_id("session"),
    )
}

fn decision_model() -> Arc<MockModel> {
    Arc::new(
        MockModel::answering_yes_to(["furious"])
            .deciding()
            .with_id("decider"),
    )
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
    let mut ids: Vec<i64> = batches
        .iter()
        .flat_map(|b| {
            let column = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            (0..b.num_rows())
                .map(|i| column.value(i))
                .collect::<Vec<_>>()
        })
        .collect();
    ids.sort_unstable();
    ids
}

#[tokio::test]
async fn means_goes_to_the_decider_and_its_verdicts_are_stored_under_it() {
    let (session, decider) = (session(), decision_model());
    let ctx = context(Arc::clone(&session), Arc::clone(&decider)).await;
    let sql = "SELECT id FROM tickets WHERE body MEANS 'the customer is angry'";
    assert_eq!(ids(&run(&ctx, sql).await), vec![1, 3]);
    assert_eq!(decider.completion_calls(), 4);
    assert_eq!(session.completion_calls(), 0);
    assert_eq!(
        decider.completion_decisions()[0],
        Some(Decision::YesNo {
            question: means_question("the customer is angry", false)
        })
    );
    // Asked once: the store answers the repeat.
    run(&ctx, sql).await;
    assert_eq!(decider.completion_calls(), 4);
    // EXPLAIN names the model that decides.
    let plan = run(&ctx, &format!("EXPLAIN {sql}")).await;
    let text = format!(
        "{}",
        datafusion::arrow::util::pretty::pretty_format_batches(&plan).unwrap()
    );
    assert!(text.contains("model=decider"), "{text}");
}

#[tokio::test]
async fn cast_stays_with_the_session_model() {
    let (session, decider) = (session(), decision_model());
    let ctx = context(Arc::clone(&session), Arc::clone(&decider)).await;
    run(
        &ctx,
        "CREATE SEMANTIC TYPE Mood AS (mood ONEOF(angry, calm) 'the customer''s mood')",
    )
    .await;
    let batches = run(
        &ctx,
        "SELECT id, CAST(body AS Mood).mood FROM tickets \
         WHERE body MEANS 'the customer is angry'",
    )
    .await;
    assert_eq!(ids(&batches), vec![1, 3]);
    assert_eq!(decider.completion_calls(), 4, "the filter");
    assert_eq!(
        session.completion_calls(),
        2,
        "extraction, for the survivors"
    );
    assert!(
        decider.completion_decisions().iter().all(Option::is_some),
        "a decision model is only asked closed questions"
    );
}

#[tokio::test]
async fn case_labels_ask_every_condition_of_a_row_in_one_request() {
    let (session, decider) = (session(), decision_model());
    let ctx = context(Arc::clone(&session), Arc::clone(&decider)).await;
    let batches = run(
        &ctx,
        "SELECT id, CASE WHEN body MEANS 'the customer is angry' THEN 'escalate' \
                         WHEN body MEANS 'asks about an account' THEN 'support' \
                         ELSE 'other' END AS route \
         FROM tickets ORDER BY id",
    )
    .await;
    let routes = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    // The mock says yes to "furious" for every question it is asked, so
    // the first arm wins for those rows.
    assert_eq!(routes.value(0), "escalate");
    assert_eq!(routes.value(1), "other");
    assert_eq!(decider.completion_calls(), 4, "one request per row");
    assert_eq!(session.completion_calls(), 0);
    let fields = decider
        .completion_decisions()
        .into_iter()
        .flatten()
        .find(|d| matches!(d, Decision::YesNoFields(_)))
        .expect("a fused request carries its named questions");
    let Decision::YesNoFields(fields) = fields else {
        unreachable!()
    };
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[0].0, "c0");
}

#[tokio::test]
async fn confidence_reads_the_deciders_probability() {
    let (session, decider) = (session(), decision_model());
    let ctx = context(Arc::clone(&session), Arc::clone(&decider)).await;
    let batches = run(
        &ctx,
        "SELECT id, CONFIDENCE(body MEANS 'the customer is angry') FROM tickets ORDER BY id",
    )
    .await;
    let scores = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert!((scores.value(0) - 0.9).abs() < 1e-6);
    assert!((scores.value(1) - 0.1).abs() < 1e-6);
    assert_eq!(session.completion_calls(), 0);
}

#[tokio::test]
async fn relevance_is_scored_on_the_deciders_scale() {
    let (session, decider) = (session(), decision_model());
    let ctx = context(Arc::clone(&session), Arc::clone(&decider)).await;
    let batches = run(
        &ctx,
        "SELECT id FROM tickets ORDER BY body RELEVANCE TO 'an angry customer' LIMIT 2",
    )
    .await;
    assert_eq!(ids(&batches), vec![1, 3]);
    assert_eq!(session.completion_calls(), 0);
    assert!(
        decider
            .completion_decisions()
            .iter()
            .all(|d| matches!(d, Some(Decision::Scale { levels, .. }) if levels.len() == 4))
    );
}

#[tokio::test]
async fn join_pairs_go_to_the_decider() {
    let (session, decider) = (session(), decision_model());
    let ctx = context(Arc::clone(&session), Arc::clone(&decider)).await;
    run(
        &ctx,
        "CREATE TABLE moods AS SELECT * FROM (VALUES (10, 'furious'), (20, 'calm')) AS t(mid, mood)",
    )
    .await;
    let batches = run(
        &ctx,
        "SELECT t.id FROM tickets t JOIN moods m ON t.body MEANS m.mood",
    )
    .await;
    // Every pair holding "furious" matches, so every ticket pairs with the
    // furious mood; and tickets 1 and 3 with the calm one too.
    assert!(!batches.is_empty());
    assert_eq!(decider.completion_calls(), 8, "4 tickets x 2 moods");
    assert_eq!(session.completion_calls(), 0);
    assert!(
        decider.completion_decisions().iter().all(
            |d| matches!(d, Some(Decision::YesNo { question }) if question.contains("A and B"))
        )
    );
}

#[tokio::test]
async fn a_chat_model_can_be_the_decider() {
    let session = session();
    // A plain chat mock: it answers the prompt, not the decision.
    let decider = Arc::new(MockModel::answering_yes_to(["furious"]).with_id("small-chat"));
    let ctx = context(Arc::clone(&session), Arc::clone(&decider)).await;
    let sql = "SELECT id FROM tickets WHERE body MEANS 'the customer is angry'";
    assert_eq!(ids(&run(&ctx, sql).await), vec![1, 3]);
    assert_eq!(decider.completion_calls(), 4);
    assert_eq!(session.completion_calls(), 0);
}

#[tokio::test]
async fn without_a_decider_the_session_model_answers_everything() {
    let session = session();
    let ctx = SemcastContextBuilder::new(Arc::clone(&session) as _).build();
    run(
        &ctx,
        "CREATE TABLE tickets AS SELECT * FROM (VALUES (1, 'furious'), (2, 'calm')) AS t(id, body)",
    )
    .await;
    let batches = run(&ctx, "SELECT id FROM tickets WHERE body MEANS 'angry'").await;
    assert_eq!(ids(&batches), vec![1]);
    assert_eq!(session.completion_calls(), 2);
}

#[tokio::test]
async fn fallbacks_cover_the_decider() {
    let session = session();
    let decider = Arc::new(
        MockModel::answering_yes_to(["furious"])
            .deciding()
            .failing_on(["third late order"])
            .with_id("decider"),
    );
    let fallback = Arc::new(MockModel::answering_yes_to(["furious"]).with_id("fallback"));
    let ctx = SemcastContextBuilder::new(Arc::clone(&session) as _)
        .with_decider(Arc::clone(&decider) as _)
        .with_fallback_models(vec![Arc::clone(&fallback) as _])
        .build();
    let values: Vec<String> = TICKETS
        .iter()
        .map(|(id, body)| format!("({id}, '{body}')"))
        .collect();
    run(
        &ctx,
        &format!(
            "CREATE TABLE tickets AS SELECT * FROM (VALUES {}) AS t(id, body)",
            values.join(", ")
        ),
    )
    .await;
    let sql = "SELECT id FROM tickets WHERE body MEANS 'the customer is angry'";
    // Ticket 3 fails at the decider and the fallback answers it.
    assert_eq!(ids(&run(&ctx, sql).await), vec![1, 3]);
    assert_eq!(fallback.completion_calls(), 1);
    assert_eq!(session.completion_calls(), 0);
    let plan = run(&ctx, &format!("EXPLAIN {sql}")).await;
    let text = format!(
        "{}",
        datafusion::arrow::util::pretty::pretty_format_batches(&plan).unwrap()
    );
    assert!(text.contains("model=decider+fallback"), "{text}");
}
