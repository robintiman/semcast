//! Fail loudly: a statement whose operator's model calls fail on more than
//! the max error ratio of the rows it asked fails, rather than returning
//! the survivors as if nothing were wrong. Against `MockModel::failing_on`.

use std::sync::Arc;

use datafusion::execution::context::SessionContext;
use semcast::SemcastContextBuilder;
use semcast::model::{MockModel, ModelProvider};

const ROWS: usize = 20;

/// tickets(id, body): `ROWS` tickets; the first `failing` contain "outage",
/// which the mock fails on, and every even one is "angry".
async fn tickets(model: Arc<MockModel>, ratio: Option<f64>, failing: usize) -> SessionContext {
    let mut builder = SemcastContextBuilder::new(model as Arc<dyn ModelProvider>);
    if let Some(ratio) = ratio {
        builder = builder.with_max_error_ratio(ratio);
    }
    let ctx = builder.build();
    let rows: Vec<String> = (0..ROWS)
        .map(|id| {
            let mood = if id % 2 == 0 { "angry" } else { "calm" };
            let outage = if id < failing { " outage" } else { "" };
            format!("({id}, 'ticket {id} {mood}{outage}')")
        })
        .collect();
    ctx.sql(&format!(
        "CREATE TABLE tickets AS SELECT * FROM (VALUES {}) AS t(id, body)",
        rows.join(", ")
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    ctx
}

fn failing_model() -> Arc<MockModel> {
    Arc::new(MockModel::answering_yes_to(["angry"]).failing_on(["outage"]))
}

async fn rows(ctx: &SessionContext, sql: &str) -> semcast::Result<usize> {
    let batches = semcast::sql(ctx, sql).await?.collect().await?;
    Ok(batches.iter().map(|b| b.num_rows()).sum())
}

const ANGRY: &str = "SELECT id FROM tickets WHERE body MEANS 'angry'";

#[tokio::test]
async fn an_outage_fails_the_statement_naming_the_operator() {
    let model = failing_model();
    let ctx = tickets(Arc::clone(&model), None, ROWS).await;
    let error = rows(&ctx, ANGRY).await.unwrap_err().to_string();
    assert!(error.contains("VerifyExec"), "{error}");
    assert!(error.contains("20 of 20 rows"), "{error}");
    assert!(error.contains("mock failure configured"), "{error}");
    assert_eq!(model.completion_calls(), ROWS);
}

#[tokio::test]
async fn failures_below_the_ratio_drop_their_rows() {
    let model = failing_model();
    let ctx = tickets(Arc::clone(&model), None, 4).await;
    // 4 of 20 fail (two angry, two calm): the 8 other angry rows return.
    assert_eq!(rows(&ctx, ANGRY).await.unwrap(), 8);
    assert_eq!(model.completion_calls(), ROWS);
}

/// Four partitions of five failing rows: no partition alone reaches the
/// minimum, but the operator's tally is shared, so the statement fails.
#[tokio::test]
async fn partitions_share_one_tally() {
    use datafusion::arrow::array::{Int64Array, RecordBatch, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::MemTable;

    let model = failing_model();
    let ctx = SemcastContextBuilder::new(Arc::clone(&model) as Arc<dyn ModelProvider>).build();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("body", DataType::Utf8, false),
    ]));
    let partitions: Vec<Vec<RecordBatch>> = (0..4_i64)
        .map(|p| {
            let ids: Vec<i64> = (p * 5..p * 5 + 5).collect();
            let bodies: Vec<String> = ids
                .iter()
                .map(|id| format!("ticket {id} angry outage"))
                .collect();
            vec![
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(ids)),
                        Arc::new(StringArray::from(bodies)),
                    ],
                )
                .unwrap(),
            ]
        })
        .collect();
    ctx.register_table(
        "tickets",
        Arc::new(MemTable::try_new(schema, partitions).unwrap()),
    )
    .unwrap();
    let error = rows(&ctx, ANGRY).await.unwrap_err().to_string();
    assert!(error.contains("VerifyExec"), "{error}");
}

#[tokio::test]
async fn a_small_query_is_not_judged() {
    let model = failing_model();
    let ctx = tickets(Arc::clone(&model), None, ROWS).await;
    let small = "SELECT id FROM tickets WHERE id < 5 AND body MEANS 'angry'";
    assert_eq!(rows(&ctx, small).await.unwrap(), 0);
    assert_eq!(model.completion_calls(), 5);
}

#[tokio::test]
async fn the_statement_sets_its_own_cap_without_touching_the_session() {
    let model = failing_model();
    let ctx = tickets(Arc::clone(&model), None, 4).await;
    let strict = format!("{ANGRY} WITH MAX_ERROR_RATIO 0.1");
    let error = rows(&ctx, &strict).await.unwrap_err().to_string();
    assert!(error.contains("4 of 20"), "{error}");
    assert!(error.contains("0.1"), "{error}");

    // 1 never fails; the next statement is back on the session's cap.
    let ctx = tickets(Arc::clone(&model), None, ROWS).await;
    let lenient = format!("{ANGRY} WITH MAX_ERROR_RATIO 1");
    assert_eq!(rows(&ctx, &lenient).await.unwrap(), 0);
    assert!(
        rows(&ctx, ANGRY).await.is_err(),
        "no cap leaked into the session"
    );
}

#[tokio::test]
async fn the_session_sets_a_default() {
    let model = failing_model();
    let ctx = tickets(Arc::clone(&model), Some(0.1), 4).await;
    assert!(rows(&ctx, ANGRY).await.is_err());
    let ctx = tickets(Arc::clone(&model), Some(1.0), ROWS).await;
    assert_eq!(rows(&ctx, ANGRY).await.unwrap(), 0);
}

#[tokio::test]
async fn a_label_fails_loudly_too() {
    let model = failing_model();
    let ctx = tickets(Arc::clone(&model), None, ROWS).await;
    let error = rows(&ctx, "SELECT id, body MEANS 'angry' AS angry FROM tickets")
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("SemClassifyExec"), "{error}");
    assert_eq!(model.completion_calls(), ROWS);
}

#[tokio::test]
async fn a_ranking_fails_loudly_too() {
    let model = failing_model();
    let ctx = tickets(Arc::clone(&model), None, ROWS).await;
    let error = rows(
        &ctx,
        "SELECT id FROM tickets ORDER BY body RELEVANCE TO 'angry' LIMIT 3",
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(error.contains("SemRankExec"), "{error}");
    assert_eq!(model.completion_calls(), ROWS);
}

#[tokio::test]
async fn an_extraction_fails_loudly_too() {
    let model = failing_model();
    let ctx = tickets(Arc::clone(&model), None, ROWS).await;
    rows(
        &ctx,
        "CREATE SEMANTIC TYPE Mood AS (mood ONEOF(angry, calm) 'how the customer feels')",
    )
    .await
    .unwrap();
    let error = rows(&ctx, "SELECT id, CAST(body AS Mood).mood FROM tickets")
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("SemExtractExec"), "{error}");
    assert_eq!(model.completion_calls(), ROWS);
}

#[tokio::test]
async fn a_failing_scorer_fails_loudly_too() {
    let model = Arc::new(MockModel::answering_yes_to(["angry"]));
    let scorer = Arc::new(
        MockModel::default()
            .with_id("scorer")
            .failing_on(["ticket"]),
    );
    let ctx = SemcastContextBuilder::new(Arc::clone(&model) as Arc<dyn ModelProvider>)
        .with_scorer(Arc::clone(&scorer) as Arc<dyn ModelProvider>)
        .build();
    let rows_sql: Vec<String> = (0..ROWS)
        .map(|id| format!("({id}, 'ticket {id}')"))
        .collect();
    ctx.sql(&format!(
        "CREATE TABLE tickets AS SELECT * FROM (VALUES {}) AS t(id, body)",
        rows_sql.join(", ")
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let error = rows(&ctx, &format!("{ANGRY} WITH RECALL 0.9"))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("ScoreScanExec"), "{error}");
    assert_eq!(scorer.completion_calls(), ROWS);
}

#[tokio::test]
async fn ddl_refuses_a_statement_cap() {
    let ctx = tickets(failing_model(), None, 0).await;
    let error = rows(
        &ctx,
        "CREATE TABLE angry AS SELECT id FROM tickets WHERE body MEANS 'angry' \
         WITH MAX_ERROR_RATIO 0.1",
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(error.contains("--max-error-ratio"), "{error}");
}
