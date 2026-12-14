//! Anthropic provider — the Messages API over raw HTTP (there is no official
//! Rust SDK). Default model is Claude Haiku: the cheapest, fastest tier, which
//! is exactly right for one-word yes/no verify calls.
//!
//! No embeddings — Anthropic doesn't offer embedding models, so the semantic
//! index needs a different provider ([`OllamaProvider`] or [`VoyageProvider`])
//! for that half.
//!
//! [`OllamaProvider`]: super::OllamaProvider
//! [`VoyageProvider`]: super::VoyageProvider

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{Completion, CompletionRequest, Embedding, ModelId, ModelProvider};
use crate::{Result, SemcastError};

pub const DEFAULT_ANTHROPIC_URL: &str = "https://api.anthropic.com";
pub const DEFAULT_ANTHROPIC_MODEL: &str = "claude-haiku-5-5";
const ANTHROPIC_VERSION: &str = "2023-06-01";

pub struct AnthropicProvider {
    base_url: String,
    api_key: String,
    model: String,
    client: reqwest::Client,
}

impl AnthropicProvider {
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: DEFAULT_ANTHROPIC_URL.to_owned(),
            api_key: api_key.into(),
            model: model.into(),
            client: reqwest::Client::new(),
        }
    }

    /// Reads `ANTHROPIC_API_KEY` and uses the default (Haiku) verify model.
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("ANTHROPIC_API_KEY").map_err(|_| {
            SemcastError::Model(
                "ANTHROPIC_API_KEY is not set; export it or use OllamaProvider".to_owned(),
            )
        })?;
        Ok(Self::new(api_key, DEFAULT_ANTHROPIC_MODEL))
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

    async fn complete_one(&self, request: CompletionRequest) -> Result<Completion> {
        let body = request_body(&self.model, &request);
        tracing::debug!(
            target: "semcast::model",
            model = %self.model,
            system = %request.system,
            input = %request.input,
            "llm request"
        );
        let response = super::send_with_retry("anthropic", || {
            self.client
                .post(format!("{}/v1/messages", self.base_url))
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", ANTHROPIC_VERSION)
                .json(&body)
        })
        .await?;

        let message: MessagesResponse = response
            .json()
            .await
            .map_err(|e| SemcastError::Model(format!("invalid anthropic response: {e}")))?;

        // A refusal is a row-level failure: the row gets dropped and counted,
        // never treated as a "no".
        if message.stop_reason.as_deref() == Some("refusal") {
            return Err(SemcastError::Model(
                "anthropic refused the request".to_owned(),
            ));
        }
        let text = message
            .content
            .iter()
            .find_map(|block| match block {
                ContentBlock::Text { text } => Some(text.clone()),
                ContentBlock::Other => None,
            })
            .ok_or_else(|| {
                SemcastError::Model("anthropic response contained no text block".to_owned())
            })?;
        tracing::debug!(
            target: "semcast::model",
            model = %self.model,
            input_tokens = message.usage.input_tokens,
            output_tokens = message.usage.output_tokens,
            response = %text,
            "llm response"
        );
        Ok(Completion {
            text,
            input_tokens: message.usage.input_tokens,
            output_tokens: message.usage.output_tokens,
            yes_probability: None,
            merged: false,
        })
    }
}

/// The Messages API request body. When `request.schema` is present, adds the
/// structured-output surface: `output_config.format` with `type: json_schema`.
/// The schema is a single JSON object with `additionalProperties: false` and
/// every field `required` (both demanded by the API); it carries no numeric
/// bounds, so `RealBounded` ranges are validated client-side at decode time.
fn request_body(model: &str, request: &CompletionRequest) -> serde_json::Value {
    let mut body = json!({
        "model": model,
        "max_tokens": request.max_tokens,
        "system": request.system,
        "messages": [{"role": "user", "content": request.input}],
        // Haiku 5.5 thinks by default, and thinking counts against
        // max_tokens: a one-word verdict budget is spent before any text.
        "thinking": {"type": "disabled"},
    });
    if let Some(schema) = &request.schema {
        body["output_config"] = json!({
            "format": {"type": "json_schema", "schema": schema},
        });
    }
    body
}

// Manual impl: never print the API key.
impl std::fmt::Debug for AnthropicProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnthropicProvider")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &"[redacted]")
            .finish()
    }
}

#[async_trait]
impl ModelProvider for AnthropicProvider {
    fn id(&self) -> ModelId {
        ModelId(format!("anthropic/{}", self.model))
    }

    async fn complete(&self, requests: Vec<CompletionRequest>) -> Vec<Result<Completion>> {
        super::complete_concurrently(requests, |req| self.complete_one(req)).await
    }

    fn embeds(&self) -> bool {
        false
    }

    async fn embed(&self, _texts: Vec<String>) -> Result<Vec<Embedding>> {
        Err(SemcastError::Model(
            "the Anthropic API has no embedding models; use OllamaProvider or \
             VoyageProvider for the semantic index"
                .to_owned(),
        ))
    }
}

#[derive(Deserialize)]
struct MessagesResponse {
    content: Vec<ContentBlock>,
    stop_reason: Option<String>,
    usage: Usage,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ContentBlock {
    Text {
        text: String,
    },
    #[serde(other)]
    Other,
}

#[derive(Deserialize, Serialize)]
struct Usage {
    input_tokens: usize,
    output_tokens: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_messages_response() {
        let json = r#"{
            "id": "msg_01",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "text", "text": "yes"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 212, "output_tokens": 1}
        }"#;
        let parsed: MessagesResponse = serde_json::from_str(json).unwrap();
        assert!(matches!(&parsed.content[0], ContentBlock::Text { text } if text == "yes"));
        assert_eq!(parsed.usage.input_tokens, 212);
        assert_eq!(parsed.stop_reason.as_deref(), Some("end_turn"));
    }

    #[test]
    fn skips_non_text_blocks() {
        let json = r#"{
            "content": [
                {"type": "thinking", "thinking": "", "signature": "abc"},
                {"type": "text", "text": "no"}
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 1}
        }"#;
        let parsed: MessagesResponse = serde_json::from_str(json).unwrap();
        let text = parsed.content.iter().find_map(|b| match b {
            ContentBlock::Text { text } => Some(text.as_str()),
            ContentBlock::Other => None,
        });
        assert_eq!(text, Some("no"));
    }

    #[test]
    fn debug_redacts_api_key() {
        let provider = AnthropicProvider::new("sk-ant-secret", DEFAULT_ANTHROPIC_MODEL);
        let debug = format!("{provider:?}");
        assert!(!debug.contains("secret"), "{debug}");
    }

    #[test]
    fn request_body_without_schema_has_no_output_config() {
        let request = CompletionRequest {
            system: "sys".to_owned(),
            input: "in".to_owned(),
            max_tokens: 8,
            schema: None,
            logprobs: false,
            decision: None,
        };
        let body = request_body("claude-haiku-4-5", &request);
        assert_eq!(body["model"], "claude-haiku-4-5");
        assert_eq!(body["system"], "sys");
        assert_eq!(body["thinking"]["type"], "disabled");
        assert!(body.get("output_config").is_none());
    }

    #[test]
    fn request_body_with_schema_injects_json_schema_format() {
        let schema = json!({"type": "object", "properties": {"stage": {"type": "string"}}});
        let request = CompletionRequest {
            system: "sys".to_owned(),
            input: "in".to_owned(),
            max_tokens: 2048,
            schema: Some(schema.clone()),
            logprobs: false,
            decision: None,
        };
        let body = request_body("claude-haiku-4-5", &request);
        assert_eq!(body["output_config"]["format"]["type"], "json_schema");
        assert_eq!(body["output_config"]["format"]["schema"], schema);
    }
}
