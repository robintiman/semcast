//! Live end-to-end tests against a local Ollama server. Ignored by default:
//!
//! ```sh
//! ollama pull qwen3.8:27b       # or export SEMCAST_OLLAMA_MODEL=<model>
//! ollama pull nomic-embed-text  # embeddings, for the index test
//! cargo test --test live_ollama -- --ignored --nocapture
//! ```

use std::sync::Arc;

use semcast::model::OllamaProvider;
use semcast::{IndexOptions, create_semantic_index, semcast_context};

#[tokio::test]
#[ignore = "requires a running Ollama server with a pulled model"]
async fn means_filter_against_live_ollama() {
    let model = std::env::var("SEMCAST_OLLAMA_MODEL")
        .unwrap_or_else(|_| semcast::model::DEFAULT_CHAT_MODEL.to_owned());
    let ctx = semcast_context(Arc::new(OllamaProvider::new(model)));

    ctx.sql(
        "CREATE TABLE meetings AS
         SELECT * FROM (VALUES
             (1, 'we agreed to ship offline sync in the third quarter'),
             (2, 'status round about the cafeteria menu, nothing else')
         ) AS t(meeting_id, transcript)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    let batches = semcast::sql(
        &ctx,
        "SELECT meeting_id FROM meetings
         WHERE transcript MEANS 'discussed shipping an offline sync feature'
         ORDER BY meeting_id",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    println!("live ollama verify kept {rows} of 2 rows");
    // Meeting 1 unambiguously matches; any reasonable model keeps it and
    // drops the cafeteria meeting.
    assert_eq!(
        rows, 1,
        "expected exactly the offline-sync meeting to survive"
    );
}

/// Real embeddings end-to-end: build a semantic index with nomic-embed-text,
/// plan the funnel, and verify the right row survives it.
#[tokio::test]
#[ignore = "requires a running Ollama server with the default chat model and nomic-embed-text pulled"]
async fn semantic_index_funnel_against_live_ollama() {
    let model = std::env::var("SEMCAST_OLLAMA_MODEL")
        .unwrap_or_else(|_| semcast::model::DEFAULT_CHAT_MODEL.to_owned());
    let ctx = semcast_context(Arc::new(OllamaProvider::new(model)));

    ctx.sql(
        "CREATE TABLE meetings AS
         SELECT * FROM (VALUES
             (1, 'we agreed to ship offline sync in the third quarter'),
             (2, 'status round about the cafeteria menu, nothing else'),
             (3, 'the quarterly budget review ran long, no engineering topics')
         ) AS t(meeting_id, transcript)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    create_semantic_index(
        &ctx,
        "meetings",
        "transcript",
        IndexOptions {
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let df = semcast::sql(
        &ctx,
        "SELECT meeting_id FROM meetings
         WHERE transcript MEANS 'discussed shipping an offline sync feature'",
    )
    .await
    .unwrap();

    let physical = df.clone().create_physical_plan().await.unwrap();
    let display = datafusion::physical_plan::displayable(physical.as_ref())
        .indent(true)
        .to_string();
    println!("physical plan:\n{display}");
    assert!(display.contains("IndexScanExec"), "plan:\n{display}");

    let batches = df.collect().await.unwrap();
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    println!("live ollama funnel kept {rows} of 3 rows");
    assert_eq!(
        rows, 1,
        "expected exactly the offline-sync meeting to survive the funnel"
    );
}

/// `WITH RECALL` end-to-end: the scan labels a sample with the live model
/// and calibrates its floor before pruning.
#[tokio::test]
#[ignore = "requires a running Ollama server with the default chat model and nomic-embed-text pulled"]
async fn calibrated_funnel_against_live_ollama() {
    let model = std::env::var("SEMCAST_OLLAMA_MODEL")
        .unwrap_or_else(|_| semcast::model::DEFAULT_CHAT_MODEL.to_owned());
    let ctx = semcast_context(Arc::new(OllamaProvider::new(model)));

    ctx.sql(
        "CREATE TABLE meetings AS
         SELECT * FROM (VALUES
             (1, 'we agreed to ship offline sync in the third quarter'),
             (2, 'status round about the cafeteria menu, nothing else'),
             (3, 'the quarterly budget review ran long, no engineering topics')
         ) AS t(meeting_id, transcript)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    create_semantic_index(
        &ctx,
        "meetings",
        "transcript",
        IndexOptions {
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let df = semcast::sql(
        &ctx,
        "SELECT meeting_id FROM meetings
         WHERE transcript MEANS 'discussed shipping an offline sync feature'
         WITH RECALL 0.9",
    )
    .await
    .unwrap();

    let physical = df.clone().create_physical_plan().await.unwrap();
    let display = datafusion::physical_plan::displayable(physical.as_ref())
        .indent(true)
        .to_string();
    println!("physical plan:\n{display}");
    assert!(
        display.contains("floor=calibrated(recall≥0.90"),
        "plan:\n{display}"
    );

    let batches = df.collect().await.unwrap();
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    println!("live ollama calibrated funnel kept {rows} of 3 rows");
    assert_eq!(
        rows, 1,
        "expected exactly the offline-sync meeting to survive the calibrated funnel"
    );
}

/// `RELEVANCE TO` end-to-end: real embeddings pick the candidates, a real
/// model scores them, and the best match sorts first.
#[tokio::test]
#[ignore = "requires a running Ollama server with the default chat model and nomic-embed-text pulled"]
async fn rank_against_live_ollama() {
    let model = std::env::var("SEMCAST_OLLAMA_MODEL")
        .unwrap_or_else(|_| semcast::model::DEFAULT_CHAT_MODEL.to_owned());
    let ctx = semcast_context(Arc::new(OllamaProvider::new(model)));

    ctx.sql(
        "CREATE TABLE meetings AS
         SELECT * FROM (VALUES
             (1, 'we agreed to ship offline sync in the third quarter'),
             (2, 'status round about the cafeteria menu, nothing else'),
             (3, 'the quarterly budget review ran long, no engineering topics')
         ) AS t(meeting_id, transcript)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    create_semantic_index(
        &ctx,
        "meetings",
        "transcript",
        IndexOptions {
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let df = semcast::sql(
        &ctx,
        "SELECT meeting_id, relevance(transcript, 'shipping an offline sync feature') AS score
         FROM meetings
         ORDER BY score DESC LIMIT 3",
    )
    .await
    .unwrap();

    let physical = df.clone().create_physical_plan().await.unwrap();
    let display = datafusion::physical_plan::displayable(physical.as_ref())
        .indent(true)
        .to_string();
    println!("physical plan:\n{display}");
    assert!(display.contains("SemRankExec"), "plan:\n{display}");

    let batches = df.collect().await.unwrap();
    println!(
        "live ollama ranking:\n{}",
        datafusion::arrow::util::pretty::pretty_format_batches(&batches).unwrap()
    );
    let ids: Vec<i64> = batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<datafusion::arrow::array::Int64Array>()
                .expect("meeting_id is Int64")
                .values()
                .to_vec()
        })
        .collect();
    assert_eq!(
        ids.first(),
        Some(&1),
        "the offline-sync meeting must rank first"
    );
}

/// Classify end-to-end: a three-branch `CASE` costs one real model call per
/// row, and each row lands in the branch it belongs to.
#[tokio::test]
#[ignore = "requires a running Ollama server with the default chat model and nomic-embed-text pulled"]
async fn classify_against_live_ollama() {
    let model = std::env::var("SEMCAST_OLLAMA_MODEL")
        .unwrap_or_else(|_| semcast::model::DEFAULT_CHAT_MODEL.to_owned());
    let ctx = semcast_context(Arc::new(OllamaProvider::new(model)));

    ctx.sql(
        "CREATE TABLE tickets AS
         SELECT * FROM (VALUES
             (1, 'this is completely unacceptable, I demand a refund immediately'),
             (2, 'what does the enterprise plan cost per seat per month?'),
             (3, 'thanks for your help, that answered my question')
         ) AS t(id, body)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    let df = semcast::sql(
        &ctx,
        "SELECT id, CASE WHEN body MEANS 'the customer is angry or upset' THEN 'escalate'
                         WHEN body MEANS 'asks about pricing or cost'     THEN 'sales'
                         ELSE 'other' END AS route
         FROM tickets",
    )
    .await
    .unwrap();

    let physical = df.clone().create_physical_plan().await.unwrap();
    let display = datafusion::physical_plan::displayable(physical.as_ref())
        .indent(true)
        .to_string();
    println!("physical plan:\n{display}");
    assert!(display.contains("SemClassifyExec"), "plan:\n{display}");

    let batches = df.collect().await.unwrap();
    println!(
        "live ollama routing:\n{}",
        datafusion::arrow::util::pretty::pretty_format_batches(&batches).unwrap()
    );

    let routes: Vec<String> = batches
        .iter()
        .flat_map(|b| {
            let labels = b
                .column(1)
                .as_any()
                .downcast_ref::<datafusion::arrow::array::StringArray>()
                .expect("route is Utf8");
            (0..b.num_rows())
                .map(|i| labels.value(i).to_owned())
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(routes[0], "escalate");
    assert_eq!(routes[1], "sales");
    assert_eq!(routes[2], "other");
}

/// Clustering end-to-end: real embeddings group two obvious themes apart, and
/// a real model names each group.
#[tokio::test]
#[ignore = "requires a running Ollama server with the default chat model and nomic-embed-text pulled"]
async fn cluster_against_live_ollama() {
    let model = std::env::var("SEMCAST_OLLAMA_MODEL")
        .unwrap_or_else(|_| semcast::model::DEFAULT_CHAT_MODEL.to_owned());
    let ctx = semcast_context(Arc::new(OllamaProvider::new(model)));

    ctx.sql(
        "CREATE TABLE notes AS
         SELECT * FROM (VALUES
             (1, 'the invoice was wrong and I want a refund for the billing error'),
             (2, 'billing charged my card twice, please refund the duplicate invoice'),
             (3, 'the refund for the incorrect invoice has not arrived yet'),
             (4, 'we agreed to ship offline sync in the third quarter launch'),
             (5, 'the launch of offline sync is scheduled for the third quarter'),
             (6, 'offline sync ships at the quarterly product launch as agreed')
         ) AS t(id, body)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    create_semantic_index(
        &ctx,
        "notes",
        "body",
        IndexOptions {
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let df = semcast::sql(
        &ctx,
        "SELECT topic, count(*) AS n FROM notes GROUP BY MEANING OF body INTO 2 AS topic",
    )
    .await
    .unwrap();

    let physical = df.clone().create_physical_plan().await.unwrap();
    let display = datafusion::physical_plan::displayable(physical.as_ref())
        .indent(true)
        .to_string();
    println!("physical plan:\n{display}");
    assert!(display.contains("SemClusterExec"), "plan:\n{display}");

    let batches = df.collect().await.unwrap();
    println!(
        "live ollama grouping:\n{}",
        datafusion::arrow::util::pretty::pretty_format_batches(&batches).unwrap()
    );

    let counts: Vec<i64> = batches
        .iter()
        .flat_map(|b| {
            b.column(1)
                .as_any()
                .downcast_ref::<datafusion::arrow::array::Int64Array>()
                .expect("count is Int64")
                .values()
                .to_vec()
        })
        .collect();
    assert_eq!(counts.len(), 2, "two themes, two groups");
    assert_eq!(
        counts.iter().sum::<i64>(),
        6,
        "every row lands in exactly one group"
    );
    assert!(
        counts.iter().all(|&n| n == 3),
        "the two themes should split evenly: {counts:?}"
    );
}

/// Dedupe end-to-end: real embeddings collapse three phrasings of one
/// complaint, and spend no model calls doing it.
#[tokio::test]
#[ignore = "requires a running Ollama server with the default chat model and nomic-embed-text pulled"]
async fn semantic_distinct_against_live_ollama() {
    let model = std::env::var("SEMCAST_OLLAMA_MODEL")
        .unwrap_or_else(|_| semcast::model::DEFAULT_CHAT_MODEL.to_owned());
    let ctx = semcast_context(Arc::new(OllamaProvider::new(model)));

    ctx.sql(
        "CREATE TABLE notes AS
         SELECT * FROM (VALUES
             (1, 'my refund has still not arrived'),
             (2, 'the refund has not arrived yet'),
             (3, 'still waiting for my refund to arrive'),
             (4, 'the product launch slipped to the fourth quarter'),
             (5, 'an outage took the dashboard down for an hour')
         ) AS t(id, body)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    create_semantic_index(
        &ctx,
        "notes",
        "body",
        IndexOptions {
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let df = semcast::sql(
        &ctx,
        "SELECT SEMANTIC DISTINCT ON (body) id, body FROM notes WITH SIMILARITY 0.8",
    )
    .await
    .unwrap();

    let physical = df.clone().create_physical_plan().await.unwrap();
    let display = datafusion::physical_plan::displayable(physical.as_ref())
        .indent(true)
        .to_string();
    println!("physical plan:\n{display}");
    assert!(display.contains("SemDistinctExec"), "plan:\n{display}");

    let batches = df.collect().await.unwrap();
    println!(
        "live ollama dedupe:\n{}",
        datafusion::arrow::util::pretty::pretty_format_batches(&batches).unwrap()
    );

    let ids: Vec<i64> = batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<datafusion::arrow::array::Int64Array>()
                .expect("id is Int64")
                .values()
                .to_vec()
        })
        .collect();
    assert_eq!(
        ids.len(),
        3,
        "three refund phrasings collapse to one, plus two distinct rows: {ids:?}"
    );
    assert!(ids.contains(&4) && ids.contains(&5), "{ids:?}");
}

/// `CONFIDENCE()` reads a real P("yes") off Ollama's logprobs: high for the
/// clear match, low for the clear miss.
#[tokio::test]
#[ignore = "requires a running Ollama server with a pulled model"]
async fn confidence_against_live_ollama() {
    use datafusion::arrow::array::{Array, Float64Array};

    let model = std::env::var("SEMCAST_OLLAMA_MODEL")
        .unwrap_or_else(|_| semcast::model::DEFAULT_CHAT_MODEL.to_owned());
    let ctx = semcast_context(Arc::new(OllamaProvider::new(model)));
    ctx.sql(
        "CREATE TABLE tickets AS SELECT * FROM (VALUES
             (1, 'This is the third outage this week. I am furious and want my money back.'),
             (2, 'Thanks for the quick fix, everything works great now!')
         ) AS t(id, body)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    let batches = semcast::sql(
        &ctx,
        "SELECT id, CONFIDENCE(body MEANS 'the customer is angry') FROM tickets ORDER BY id",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let scores: Vec<Option<f64>> = batches
        .iter()
        .flat_map(|b| {
            let column = b.column(1).as_any().downcast_ref::<Float64Array>().unwrap();
            column.iter().collect::<Vec<_>>()
        })
        .collect();
    println!("live ollama CONFIDENCE: {scores:?}");
    let [Some(angry), Some(happy)] = scores[..] else {
        panic!("expected a probability for both rows, got {scores:?}");
    };
    assert!(angry > 0.5, "{angry}");
    assert!(happy < 0.5, "{happy}");
}

/// The scorer role against real logprobs: a second Ollama model scores every
/// row, the session model labels a sample and verifies the rows above the
/// calibrated floor. Defaults to the default chat model for both; to see a
/// cheap scorer spare the bigger default:
///
/// ```sh
/// SEMCAST_OLLAMA_SCORER=gemma4:e4b \
///   cargo test --test live_ollama scorer -- --ignored --nocapture
/// ```
#[tokio::test]
#[ignore = "requires a running Ollama server with a pulled model"]
async fn scorer_against_live_ollama() {
    use datafusion::arrow::array::Int64Array;

    let model = std::env::var("SEMCAST_OLLAMA_MODEL")
        .unwrap_or_else(|_| semcast::model::DEFAULT_CHAT_MODEL.to_owned());
    let scorer = std::env::var("SEMCAST_OLLAMA_SCORER").unwrap_or_else(|_| model.clone());
    let ctx = semcast::SemcastContextBuilder::new(Arc::new(OllamaProvider::new(model)))
        .with_scorer(Arc::new(OllamaProvider::new(scorer)))
        .build();
    ctx.sql(
        "CREATE TABLE tickets AS SELECT * FROM (VALUES
             (1, 'Third outage this week. I am furious and want a refund.'),
             (2, 'Thanks, the fix works great.'),
             (3, 'How do I export my data to CSV?'),
             (4, 'This is unacceptable, your support has ignored me for days!'),
             (5, 'Love the new dashboard.'),
             (6, 'Can you add dark mode?')
         ) AS t(id, body)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    let batches = semcast::sql(
        &ctx,
        "SELECT id FROM tickets WHERE body MEANS 'the customer is angry' WITH RECALL 0.9",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let mut ids: Vec<i64> = batches
        .iter()
        .flat_map(|b| {
            let column = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            column.iter().map(|v| v.unwrap()).collect::<Vec<_>>()
        })
        .collect();
    ids.sort_unstable();
    println!("live ollama scorer kept {ids:?}");
    assert_eq!(ids, [1, 4]);
}

/// A document longer than the context is refused, not answered from its
/// last pages; with room for it, the start of the document is read. The
/// input is only a little too long for the small context (about 20k tokens
/// against 16k), so it is Ollama that refuses it, not a guess made here.
///
/// ```sh
/// cargo test --test live_ollama -- --ignored long_document
/// ```
#[tokio::test]
#[ignore = "requires a running Ollama server with a pulled model"]
async fn long_document_is_refused_or_read_whole() {
    use semcast::model::{CompletionRequest, ModelProvider, OllamaProvider};
    let model = std::env::var("SEMCAST_OLLAMA_MODEL")
        .unwrap_or_else(|_| semcast::model::DEFAULT_CHAT_MODEL.to_owned());
    // The answer is on the first page; ~20k tokens of filler follow it.
    let input = format!(
        "The secret word is PELICAN.\n{}",
        "The parties agree to the terms herein. ".repeat(2500)
    );
    let request = || CompletionRequest {
        system: "Answer with one word: the secret word in the document.".to_owned(),
        input: input.clone(),
        max_tokens: 8,
        schema: None,
        logprobs: false,
        decision: None,
    };

    let small = OllamaProvider::new(&model).with_num_ctx(16_384);
    let refused = small.complete(vec![request()]).await.remove(0);
    assert!(
        refused.is_err(),
        "answered from a truncated input: {refused:?}"
    );

    let large = OllamaProvider::new(&model).with_num_ctx(32_768);
    let answer = large.complete(vec![request()]).await.remove(0).unwrap();
    assert!(
        answer.text.to_uppercase().contains("PELICAN"),
        "{}",
        answer.text
    );
}

/// A chunk that tokenizes past the embedder's context (form-filler runs do)
/// is embedded whole, in halves, not cut: a clause at its end, which a cut
/// would drop, still moves its vector toward a query about it.
///
/// ```sh
/// cargo test --test live_ollama -- --ignored an_over_long_chunk
/// ```
#[tokio::test]
#[ignore = "requires a running Ollama server with nomic-embed-text pulled"]
async fn an_over_long_chunk_is_embedded_whole() {
    use semcast::model::ModelProvider;
    let ollama = OllamaProvider::new(semcast::model::DEFAULT_CHAT_MODEL);
    // ~400 words, but the dotted leaders push it far past 2048 tokens; the
    // clause about audits sits at the end, where a cut would drop it.
    let filler = "SECTION.................................................... ".repeat(300);
    let clause = "The licensor may audit the licensee's books and records once a year.";
    let chunk = format!("{filler}{clause}");
    let vectors = ollama
        .embed(vec![chunk, clause.to_owned(), filler.clone()])
        .await
        .expect("an over-long chunk embeds instead of failing the batch");
    let cosine = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let norm = vectors[0].iter().map(|x| x * x).sum::<f32>();
    assert!((norm - 1.0).abs() < 1e-3, "unit length: {norm}");
    let query = ollama
        .embed_queries(vec!["audit rights".to_owned()])
        .await
        .unwrap();
    let (whole, filler) = (
        cosine(&query[0], &vectors[0]),
        cosine(&query[0], &vectors[2]),
    );
    assert!(
        whole > filler,
        "the clause at the end counts: whole {whole:.3}, filler alone {filler:.3}"
    );
}
