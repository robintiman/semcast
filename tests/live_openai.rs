//! Live tests against an OpenAI-compatible server (OpenAI, Azure, vLLM,
//! llama.cpp, LiteLLM, Ollama's `/v1`, ...). Ignored by default:
//!
//! ```sh
//! export OPENAI_API_KEY=...                       # unset for a keyless local server
//! export SEMCAST_OPENAI_BASE_URL=http://localhost:11434/v1   # default https://api.openai.com/v1
//! export SEMCAST_OPENAI_MODEL=gemma4:e4b
//! export SEMCAST_OPENAI_EMBED_MODEL=nomic-embed-text         # for the embed test
//! cargo test --test live_openai -- --ignored --nocapture
//! ```

use std::sync::Arc;

use semcast::model::{CompletionRequest, ModelProvider, OpenAiProvider};

fn provider() -> OpenAiProvider {
    let base_url = std::env::var("SEMCAST_OPENAI_BASE_URL")
        .unwrap_or_else(|_| semcast::model::DEFAULT_OPENAI_URL.to_owned());
    let model = std::env::var("SEMCAST_OPENAI_MODEL")
        .expect("export SEMCAST_OPENAI_MODEL=<a model the server knows>");
    OpenAiProvider::from_env(base_url, model).unwrap()
}

#[tokio::test]
#[ignore = "requires an OpenAI-compatible server and SEMCAST_OPENAI_MODEL"]
async fn means_filter_against_live_openai() {
    let ctx = semcast::semcast_context(Arc::new(provider()));
    ctx.sql(
        "CREATE TABLE meetings AS SELECT * FROM (VALUES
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
        "SELECT meeting_id, CONFIDENCE(transcript MEANS 'discussed shipping an offline sync feature') AS p
         FROM meetings
         WHERE transcript MEANS 'discussed shipping an offline sync feature'",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    println!(
        "{}",
        datafusion::arrow::util::pretty::pretty_format_batches(&batches).unwrap()
    );
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, 1, "expected exactly the offline-sync meeting");
}

/// A probability, when the server reports logprobs (a reasoning model
/// doesn't: then `None`, and the row still answers).
#[tokio::test]
#[ignore = "requires an OpenAI-compatible server and SEMCAST_OPENAI_MODEL"]
async fn yes_probability_against_live_openai() {
    let completion = provider()
        .complete(vec![CompletionRequest {
            system: "Answer with exactly one word: yes or no.".to_owned(),
            input: "Is the sky blue on a clear day?".to_owned(),
            max_tokens: 8,
            schema: None,
            logprobs: true,
            decision: None,
        }])
        .await
        .remove(0)
        .unwrap();
    println!(
        "answer {:?}, P(yes) {:?}",
        completion.text, completion.yes_probability
    );
    assert!(completion.text.to_lowercase().contains("yes"));
}

#[tokio::test]
#[ignore = "requires an OpenAI-compatible server and SEMCAST_OPENAI_EMBED_MODEL"]
async fn embeds_texts_against_live_openai() {
    let embed_model = std::env::var("SEMCAST_OPENAI_EMBED_MODEL")
        .expect("export SEMCAST_OPENAI_EMBED_MODEL=<an embedding model>");
    let provider = provider().with_embed_model(embed_model);
    let vectors = provider
        .embed(vec![
            "we agreed to ship offline sync in the third quarter".to_owned(),
            "status round about the cafeteria menu, nothing else".to_owned(),
        ])
        .await
        .unwrap();
    assert_eq!(vectors.len(), 2);
    println!("live embedding dimension: {}", vectors[0].len());
    assert!(!vectors[0].is_empty());
    assert_eq!(vectors[0].len(), vectors[1].len());
    assert_ne!(vectors[0], vectors[1]);
}
