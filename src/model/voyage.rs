//! [Voyage AI] provider — hosted embeddings over raw HTTP.
//!
//! The mirror image of [`AnthropicProvider`]: embeddings only, no chat models.
//! Pair it with an Ollama or Anthropic session model — the semantic index
//! embeds through this provider while `MEANS` verify calls go elsewhere.
//!
//! Voyage embeds the two sides of a search differently: documents go out with
//! `input_type: "document"` ([`ModelProvider::embed`]), queries with `"query"`
//! ([`ModelProvider::embed_queries`]). Builds before 0.6 sent neither, so
//! their stored vectors differ from today's: document vectors are keyed under
//! [`DOCUMENT_EMBED_SUFFIX`] ([`ModelProvider::embed_id`]) and never mixed
//! with those, and an index saved under the old id is rebuilt on restore.
//!
//! [Voyage AI]: https://docs.voyageai.com
//! [`AnthropicProvider`]: super::AnthropicProvider

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use super::{Completion, CompletionRequest, Embedding, ModelId, ModelProvider};
use crate::{Result, SemcastError};

pub const DEFAULT_VOYAGE_URL: &str = "https://api.voyageai.com";
pub const DEFAULT_VOYAGE_MODEL: &str = "voyage-4-large";
/// Appended to the model id to key document vectors embedded with
/// `input_type: "document"`. Durable: it names every stored Voyage vector.
pub const DOCUMENT_EMBED_SUFFIX: &str = "@document";
/// Voyage caps `input` at 1000 texts per request.
const MAX_BATCH: usize = 1000;
/// Texts per embed request the index should aim for. Sized against Voyage's
/// 120K-token/request cap for `voyage-4-large`: at ~512-token chunks that is
/// ~234 texts, so 128 keeps clear headroom while roughly halving the request
/// count versus the index's default of 64. The hard 1000-text API cap is still
/// enforced by `MAX_BATCH` in `embed`.
const EMBED_TEXTS_PER_REQUEST: usize = 128;

pub struct VoyageProvider {
    base_url: String,
    api_key: String,
    model: String,
    client: reqwest::Client,
}

impl VoyageProvider {
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: DEFAULT_VOYAGE_URL.to_owned(),
            api_key: api_key.into(),
            model: model.into(),
            client: reqwest::Client::new(),
        }
    }

    /// Reads `VOYAGE_API_KEY` and uses the default general-purpose model.
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("VOYAGE_API_KEY").map_err(|_| {
            SemcastError::Model(
                "VOYAGE_API_KEY is not set; export it or use OllamaProvider for embeddings"
                    .to_owned(),
            )
        })?;
        Ok(Self::new(api_key, DEFAULT_VOYAGE_MODEL))
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self.base_url
            .truncate(self.base_url.trim_end_matches('/').len());
        self
    }

    async fn embed_batch(&self, texts: &[String], input_type: &str) -> Result<Vec<Embedding>> {
        let response = super::send_with_retry("voyage", || {
            self.client
                .post(format!("{}/v1/embeddings", self.base_url))
                .header("Authorization", format!("Bearer {}", self.api_key))
                .json(&EmbedRequest {
                    input: texts,
                    model: &self.model,
                    input_type,
                })
        })
        .await?;

        let embed: EmbedResponse = response
            .json()
            .await
            .map_err(|e| SemcastError::Model(format!("invalid voyage embed response: {e}")))?;
        if embed.data.len() != texts.len() {
            return Err(SemcastError::Model(format!(
                "voyage returned {} embeddings for {} inputs",
                embed.data.len(),
                texts.len()
            )));
        }
        tracing::debug!(
            target: "semcast::model",
            model = %self.model,
            texts = texts.len(),
            total_tokens = embed.usage.total_tokens,
            "embed response"
        );
        let mut data = embed.data;
        data.sort_by_key(|d| d.index);
        Ok(data.into_iter().map(|d| d.embedding).collect())
    }
}

// Manual impl: never print the API key.
impl std::fmt::Debug for VoyageProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoyageProvider")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &"[redacted]")
            .finish()
    }
}

#[async_trait]
impl ModelProvider for VoyageProvider {
    fn id(&self) -> ModelId {
        ModelId(format!("voyage/{}", self.model))
    }

    fn embed_batch_size(&self) -> usize {
        EMBED_TEXTS_PER_REQUEST
    }

    async fn complete(&self, requests: Vec<CompletionRequest>) -> Vec<Result<Completion>> {
        requests
            .iter()
            .map(|_| {
                Err(SemcastError::Model(
                    "voyage has no chat models; use OllamaProvider or AnthropicProvider \
                     for completions"
                        .to_owned(),
                ))
            })
            .collect()
    }

    async fn embed(&self, texts: Vec<String>) -> Result<Vec<Embedding>> {
        self.embed_as(texts, "document").await
    }

    async fn embed_queries(&self, texts: Vec<String>) -> Result<Vec<Embedding>> {
        self.embed_as(texts, "query").await
    }

    /// The document vectors' key: they are embedded as documents, unlike
    /// those of builds before 0.6 under the bare id.
    fn embed_id(&self) -> ModelId {
        ModelId(format!("voyage/{}{DOCUMENT_EMBED_SUFFIX}", self.model))
    }
}

impl VoyageProvider {
    async fn embed_as(&self, texts: Vec<String>, input_type: &str) -> Result<Vec<Embedding>> {
        let mut embeddings = Vec::with_capacity(texts.len());
        for batch in texts.chunks(MAX_BATCH) {
            embeddings.extend(self.embed_batch(batch, input_type).await?);
        }
        Ok(embeddings)
    }
}

#[derive(Serialize)]
struct EmbedRequest<'a> {
    input: &'a [String],
    model: &'a str,
    /// `"document"` or `"query"`.
    input_type: &'a str,
}

#[derive(Deserialize)]
struct EmbedResponse {
    data: Vec<EmbedDatum>,
    usage: Usage,
}

#[derive(Deserialize)]
struct EmbedDatum {
    embedding: Embedding,
    index: usize,
}

#[derive(Deserialize)]
struct Usage {
    total_tokens: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_embeddings_response_ordered_by_index() {
        // `data` deliberately out of index order: outputs must follow inputs.
        let json = r#"{
            "object": "list",
            "data": [
                {"object": "embedding", "embedding": [0.3, 0.4], "index": 1},
                {"object": "embedding", "embedding": [0.1, -0.2], "index": 0}
            ],
            "model": "voyage-4-large",
            "usage": {"total_tokens": 10}
        }"#;
        let parsed: EmbedResponse = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.usage.total_tokens, 10);
        let mut data = parsed.data;
        data.sort_by_key(|d| d.index);
        let embeddings: Vec<Embedding> = data.into_iter().map(|d| d.embedding).collect();
        assert_eq!(embeddings, vec![vec![0.1, -0.2], vec![0.3, 0.4]]);
    }

    /// A server that records each request body and answers with one
    /// two-dimensional vector per input.
    async fn embed_server() -> (
        String,
        std::sync::Arc<std::sync::Mutex<Vec<serde_json::Value>>>,
    ) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = std::sync::Arc::clone(&bodies);
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                let mut buf = [0u8; 4096];
                let body = loop {
                    let n = socket.read(&mut buf).await.unwrap();
                    if n == 0 {
                        break None;
                    }
                    request.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&request).to_string();
                    if let Some(end) = text.find("\r\n\r\n") {
                        let length: usize = text[..end]
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse().unwrap())
                            })
                            .unwrap_or(0);
                        if request.len() >= end + 4 + length {
                            break Some(
                                serde_json::from_slice::<serde_json::Value>(
                                    &request[end + 4..end + 4 + length],
                                )
                                .unwrap(),
                            );
                        }
                    }
                };
                let Some(body) = body else { continue };
                let inputs = body["input"].as_array().unwrap().len();
                seen.lock().unwrap().push(body);
                let data: Vec<serde_json::Value> = (0..inputs)
                    .map(|i| serde_json::json!({"embedding": [1.0, 0.0], "index": i}))
                    .collect();
                let reply =
                    serde_json::json!({"data": data, "usage": {"total_tokens": 1}}).to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}",
                    reply.len()
                );
                socket.write_all(response.as_bytes()).await.unwrap();
            }
        });
        (url, bodies)
    }

    #[tokio::test]
    async fn documents_and_queries_are_embedded_as_what_they_are() {
        let (url, bodies) = embed_server().await;
        let voyage = VoyageProvider::new("pa-test", DEFAULT_VOYAGE_MODEL).with_base_url(&url);
        voyage.embed(vec!["a contract".to_owned()]).await.unwrap();
        voyage
            .embed_queries(vec!["non-compete".to_owned()])
            .await
            .unwrap();
        let bodies = bodies.lock().unwrap().clone();
        assert_eq!(bodies.len(), 2);
        assert_eq!(bodies[0]["input"], serde_json::json!(["a contract"]));
        assert_eq!(bodies[0]["model"], DEFAULT_VOYAGE_MODEL);
        assert_eq!(bodies[0]["input_type"], "document");
        assert_eq!(bodies[1]["input"], serde_json::json!(["non-compete"]));
        assert_eq!(bodies[1]["input_type"], "query");
    }

    /// Document vectors changed when `input_type` started being sent, so
    /// they are keyed apart from the ones stored before.
    #[test]
    fn document_vectors_are_keyed_apart_from_unlabelled_ones() {
        let voyage = VoyageProvider::new("pa-test", "voyage-4-large");
        assert_eq!(voyage.id(), ModelId("voyage/voyage-4-large".into()));
        assert_eq!(
            voyage.embed_id(),
            ModelId("voyage/voyage-4-large@document".into())
        );
    }

    #[test]
    fn debug_redacts_api_key() {
        let provider = VoyageProvider::new("pa-secret", DEFAULT_VOYAGE_MODEL);
        let debug = format!("{provider:?}");
        assert!(!debug.contains("secret"), "{debug}");
    }
}
