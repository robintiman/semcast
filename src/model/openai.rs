//! OpenAI-compatible provider — `/chat/completions` and `/embeddings` over
//! raw HTTP, for every server that speaks that API: OpenAI, Azure OpenAI
//! (the v1 API at `https://<resource>.openai.azure.com/openai/v1`, with the
//! `api-key` header or a bearer token), vLLM, llama.cpp's `llama-server`,
//! LiteLLM, Bedrock's and Vertex's OpenAI-compatible endpoints. One provider:
//! a base URL, a model, and a key sent in a header of your choosing.
//!
//! **Ids.** Verdicts are cached under [`ModelProvider::id`], and the same
//! model name means different weights behind different gateways (a vLLM
//! `qwen3` is not OpenRouter's). So the id names the endpoint:
//! `openai/<host[:port]><path>/<model>`, e.g.
//! `openai/api.openai.com/gpt-4.1-mini`, `openai/localhost:8080/qwen3` or
//! `openai/gateway.ai.cloudflare.com/v1/acct/gw/groq/llama`. The host is
//! lowercased; the port is left out only when it is 443, so plain-HTTP port
//! 80 shows; the path drops trailing slashes and one trailing `/v1`, and is
//! otherwise kept, since one gateway host serves different backends under
//! different paths. The scheme is left out. Moving a server to a new host
//! or path invalidates its verdicts honestly. Embeddings are keyed the
//! same way by [`embed_id`](ModelProvider::embed_id), with the embed model.
//!
//! **Requests.** `temperature: 0`, so a cached verdict is not one sample
//! among several; `max_completion_tokens`; reasoning off
//! (`reasoning_effort: "none"`, and `chat_template_kwargs.enable_thinking:
//! false` for Qwen-style templates on vLLM and llama.cpp), because a
//! thinking phase spends a one-word verdict's budget before any text;
//! `response_format: json_schema` with `strict: true` for typed answers
//! (semcast's schemas already meet strict mode: every property required,
//! `additionalProperties: false`); `logprobs` with `top_logprobs: 5` when
//! P("yes") is asked for.
//!
//! **Servers differ.** Each of those parameters is refused by some server
//! or model (OpenAI's reasoning models take no `temperature` or `logprobs`;
//! OpenAI rejects `chat_template_kwargs`; older servers know only
//! `max_tokens`). A 400 naming one of them is answered by asking again
//! without it, one step down its ladder (`reasoning_effort` tries
//! `"minimal"` before going; strict schemas go non-strict, then go;
//! `max_completion_tokens` becomes `max_tokens`), and the provider remembers
//! for every later request. A refused `logprobs` costs the probability, not
//! the row: `CONFIDENCE()` reads NULL and the scorer turns itself off. The
//! steps are logged once each, at `warn`.
//!
//! **Length.** An answer that stopped at a limit (`finish_reason: "length"`)
//! fails its row when nothing visible came back (a reasoning model spent the
//! budget thinking), when it stopped short of its own cap (the context ran
//! out), or when it was a typed answer, which is cut-off JSON. A free-form
//! verdict cut at its own cap is kept, as on Ollama: its first word is the
//! verdict.

use std::sync::Mutex;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Completion, CompletionRequest, Embedding, HttpFailure, ModelId, ModelProvider};
use crate::{Result, SemcastError};

pub const DEFAULT_OPENAI_URL: &str = "https://api.openai.com/v1";

/// Alternatives asked for at each token when logprobs are wanted: enough to
/// see both answers in their usual spellings.
const TOP_LOGPROBS: usize = 5;

/// Texts per `/embeddings` request: OpenAI takes up to 2048 inputs and
/// 300k tokens per request; at ~512-token chunks 128 stays well inside both
/// and inside what a self-hosted server batches comfortably.
const EMBED_TEXTS_PER_REQUEST: usize = 128;

/// The name `response_format.json_schema` carries; any `[a-zA-Z0-9_-]+`.
const SCHEMA_NAME: &str = "answer";

/// Most times one request is re-sent without a refused parameter. Every
/// ladder is finite, so this only bounds a server that refuses forever.
const MAX_ADAPTATIONS: usize = 8;

pub struct OpenAiProvider {
    base_url: String,
    /// `host[:port]` of `base_url`, part of every id (see the module docs).
    authority: String,
    /// `authority` plus the base URL's path, as every id names it (see the
    /// module docs).
    endpoint: String,
    model: String,
    embed_model: Option<String>,
    api_key: Option<String>,
    /// Header the key goes in: `Authorization` sends `Bearer <key>`, any
    /// other (Azure's `api-key`) sends the key as is.
    auth_header: String,
    /// What this server has refused so far; read per request, lowered on
    /// a refusal.
    compat: Mutex<Compat>,
    client: reqwest::Client,
}

impl OpenAiProvider {
    /// A provider for `model` at `base_url` (`.../v1`, without
    /// `/chat/completions`), sending no key.
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Result<Self> {
        let mut base_url = base_url.into();
        base_url.truncate(base_url.trim_end_matches('/').len());
        let authority = authority_of(&base_url)?;
        let endpoint = endpoint_of(&base_url, &authority)?;
        Ok(Self {
            base_url,
            authority,
            endpoint,
            model: model.into(),
            embed_model: None,
            api_key: None,
            auth_header: "Authorization".to_owned(),
            compat: Mutex::new(Compat::default()),
            client: reqwest::Client::new(),
        })
    }

    /// [`new`](Self::new) with the key from `OPENAI_API_KEY`. Required for
    /// OpenAI itself; a self-hosted server without one is asked keyless.
    pub fn from_env(base_url: impl Into<String>, model: impl Into<String>) -> Result<Self> {
        let provider = Self::new(base_url, model)?;
        match std::env::var("OPENAI_API_KEY") {
            // A key read from a file keeps its newline, which no header value
            // may carry: every request would fail, retried as transport errors.
            Ok(key) if !key.trim().is_empty() => Ok(provider.with_api_key(key.trim())),
            _ if provider.authority == "api.openai.com" => Err(SemcastError::Model(
                "OPENAI_API_KEY is not set; export it, or point --openai-base-url at a \
                 server that needs no key"
                    .to_owned(),
            )),
            _ => Ok(provider),
        }
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Send the key in `header` (`api-key` for Azure) instead of as a bearer
    /// token in `Authorization`.
    pub fn with_auth_header(mut self, header: impl Into<String>) -> Self {
        self.auth_header = header.into();
        self
    }

    /// Embed through `model`. Without one the provider doesn't embed
    /// ([`ModelProvider::embeds`] is false).
    pub fn with_embed_model(mut self, model: impl Into<String>) -> Self {
        self.embed_model = Some(model.into());
        self
    }

    fn post(&self, path: &str) -> reqwest::RequestBuilder {
        let request = self.client.post(format!("{}{path}", self.base_url));
        match &self.api_key {
            Some(key) if self.auth_header.eq_ignore_ascii_case("authorization") => {
                request.header("Authorization", format!("Bearer {key}"))
            }
            Some(key) => request.header(self.auth_header.as_str(), key),
            None => request,
        }
    }

    fn compat(&self) -> Compat {
        *self.compat.lock().unwrap_or_else(|e| e.into_inner())
    }

    async fn complete_one(&self, request: CompletionRequest) -> Result<Completion> {
        tracing::debug!(
            target: "semcast::model",
            model = %self.model,
            system = %request.system,
            input = %request.input,
            "llm request"
        );
        let mut adaptations = 0;
        let (response, sent) = loop {
            let sent = self.compat();
            let body = request_body(&self.model, &request, sent);
            match super::send_with_retry_detailed("openai", || {
                self.post("/chat/completions").json(&body)
            })
            .await
            {
                Ok(response) => break (response, sent),
                Err(HttpFailure::Status { status, detail, .. })
                    if status == reqwest::StatusCode::BAD_REQUEST
                        && adaptations < MAX_ADAPTATIONS =>
                {
                    let Some(next) = self.step_down(sent, &request, &detail) else {
                        return Err(HttpFailure::Status {
                            label: "openai".to_owned(),
                            status,
                            detail,
                        }
                        .into_error());
                    };
                    tracing::debug!(target: "semcast::model", ?next, "asking again");
                    adaptations += 1;
                }
                Err(failure) => return Err(failure.into_error()),
            }
        };
        let chat: ChatResponse = response
            .json()
            .await
            .map_err(|e| SemcastError::Model(format!("invalid openai response: {e}")))?;
        completion_of(chat, &request, sent, &self.model)
    }

    /// Lower the parameter `detail` says the server refused, one step from
    /// what `sent` used, and remember it. `None` when the refusal names no
    /// parameter that has a step left: the row fails.
    fn step_down(&self, sent: Compat, request: &CompletionRequest, detail: &str) -> Option<Compat> {
        let feature = refused_feature(detail, sent, request)?;
        let lowered = sent.lowered(feature)?;
        let mut compat = self.compat.lock().unwrap_or_else(|e| e.into_inner());
        let before = *compat;
        *compat = compat.at_most(lowered);
        if *compat != before {
            tracing::warn!(
                target: "semcast::model",
                model = %self.model,
                endpoint = %self.authority,
                parameter = feature.name(),
                now = ?*compat,
                "openai-compatible server refused a parameter; asking without it from now on",
            );
        }
        Some(*compat)
    }

    async fn embed_batch(&self, model: &str, texts: &[String]) -> Result<Vec<Embedding>> {
        let response = super::send_with_retry("openai", || {
            self.post("/embeddings").json(&EmbedRequest {
                model,
                input: texts,
                encoding_format: "float",
            })
        })
        .await?;
        let embed: EmbedResponse = response
            .json()
            .await
            .map_err(|e| SemcastError::Model(format!("invalid openai embed response: {e}")))?;
        if embed.data.len() != texts.len() {
            return Err(SemcastError::Model(format!(
                "openai returned {} embeddings for {} inputs",
                embed.data.len(),
                texts.len()
            )));
        }
        let mut data = embed.data;
        data.sort_by_key(|d| d.index);
        Ok(data.into_iter().map(|d| d.embedding).collect())
    }
}

// Manual impl: never print the API key.
impl std::fmt::Debug for OpenAiProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiProvider")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("embed_model", &self.embed_model)
            .field("auth_header", &self.auth_header)
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .finish()
    }
}

#[async_trait]
impl ModelProvider for OpenAiProvider {
    fn id(&self) -> ModelId {
        ModelId(format!("openai/{}/{}", self.endpoint, self.model))
    }

    async fn complete(&self, requests: Vec<CompletionRequest>) -> Vec<Result<Completion>> {
        super::complete_concurrently(requests, |req| self.complete_one(req)).await
    }

    fn embeds(&self) -> bool {
        self.embed_model.is_some()
    }

    /// The embed model, not the chat model: it made the vectors.
    fn embed_id(&self) -> ModelId {
        match &self.embed_model {
            Some(model) => ModelId(format!("openai/{}/{model}", self.endpoint)),
            None => self.id(),
        }
    }

    fn embed_batch_size(&self) -> usize {
        EMBED_TEXTS_PER_REQUEST
    }

    /// Queries are embedded like documents: the OpenAI embeddings API has
    /// no query/document distinction (the trait's default, stated here).
    async fn embed_queries(&self, texts: Vec<String>) -> Result<Vec<Embedding>> {
        self.embed(texts).await
    }

    async fn embed(&self, texts: Vec<String>) -> Result<Vec<Embedding>> {
        let Some(model) = &self.embed_model else {
            return Err(SemcastError::Model(
                "this OpenAI-compatible provider has no embed model; set one \
                 (--openai-embed-model) to embed"
                    .to_owned(),
            ));
        };
        let mut embeddings = Vec::with_capacity(texts.len());
        for batch in texts.chunks(EMBED_TEXTS_PER_REQUEST) {
            embeddings.extend(self.embed_batch(model, batch).await?);
        }
        Ok(embeddings)
    }
}

/// `host[:port]` of a base URL, lowercased, without a trailing dot. The
/// port is the one requests go to, left out only for 443: `https://h` and
/// `https://h:443` share an id, while `http://h` (port 80) and `https://h`
/// (two listeners, maybe two servers) don't.
pub(super) fn authority_of(base_url: &str) -> Result<String> {
    let url = reqwest::Url::parse(base_url)
        .map_err(|e| SemcastError::Model(format!("invalid OpenAI base URL {base_url:?}: {e}")))?;
    let host = url
        .host_str()
        .ok_or_else(|| SemcastError::Model(format!("OpenAI base URL {base_url:?} has no host")))?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    Ok(match url.port_or_known_default() {
        Some(443) | None => host,
        Some(port) => format!("{host}:{port}"),
    })
}

/// `authority` plus the base URL's path, as ids name it: trailing slashes
/// and one trailing `/v1` (the conventional default) dropped, the rest kept
/// as written, since a gateway serves different backends under different
/// paths (`.../openai` vs `.../groq`).
pub(super) fn endpoint_of(base_url: &str, authority: &str) -> Result<String> {
    let url = reqwest::Url::parse(base_url)
        .map_err(|e| SemcastError::Model(format!("invalid OpenAI base URL {base_url:?}: {e}")))?;
    let path = url.path().trim_end_matches('/');
    let path = path
        .strip_suffix("/v1")
        .unwrap_or(path)
        .trim_end_matches('/');
    Ok(format!("{authority}{path}"))
}

/// Which optional parameters a server accepts, as far as its refusals have
/// shown. Every field only ever steps down.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Compat {
    temperature: bool,
    logprobs: bool,
    /// `max_completion_tokens`, or the older `max_tokens`.
    max_completion_tokens: bool,
    reasoning: Reasoning,
    template_kwargs: bool,
    schema: SchemaMode,
}

impl Default for Compat {
    fn default() -> Self {
        Self {
            temperature: true,
            logprobs: true,
            max_completion_tokens: true,
            reasoning: Reasoning::None,
            template_kwargs: true,
            schema: SchemaMode::Strict,
        }
    }
}

/// `reasoning_effort`: `"none"` (GPT-5.1 and later), `"minimal"` (GPT-5),
/// or not sent (models without reasoning).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Reasoning {
    None,
    Minimal,
    Omit,
}

/// How a typed answer's schema is sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SchemaMode {
    Strict,
    Loose,
    Omit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Feature {
    Temperature,
    Logprobs,
    MaxCompletionTokens,
    Reasoning,
    TemplateKwargs,
    Schema,
}

impl Feature {
    fn name(self) -> &'static str {
        match self {
            Feature::Temperature => "temperature",
            Feature::Logprobs => "logprobs",
            Feature::MaxCompletionTokens => "max_completion_tokens",
            Feature::Reasoning => "reasoning_effort",
            Feature::TemplateKwargs => "chat_template_kwargs",
            Feature::Schema => "response_format",
        }
    }

    /// Words a refusal of this parameter contains.
    fn words(self) -> &'static [&'static str] {
        match self {
            Feature::Temperature => &["temperature"],
            Feature::Logprobs => &["logprobs", "top_logprobs"],
            Feature::MaxCompletionTokens => &["max_completion_tokens"],
            Feature::Reasoning => &["reasoning_effort", "reasoning"],
            Feature::TemplateKwargs => &["chat_template_kwargs"],
            Feature::Schema => &["response_format", "json_schema", "strict"],
        }
    }
}

impl Compat {
    /// `self` with `feature` one step lower, or `None` if it has no step left.
    fn lowered(self, feature: Feature) -> Option<Compat> {
        let mut next = self;
        match feature {
            Feature::Temperature if self.temperature => next.temperature = false,
            Feature::Logprobs if self.logprobs => next.logprobs = false,
            Feature::MaxCompletionTokens if self.max_completion_tokens => {
                next.max_completion_tokens = false;
            }
            Feature::Reasoning => {
                next.reasoning = match self.reasoning {
                    Reasoning::None => Reasoning::Minimal,
                    Reasoning::Minimal => Reasoning::Omit,
                    Reasoning::Omit => return None,
                };
            }
            Feature::TemplateKwargs if self.template_kwargs => next.template_kwargs = false,
            Feature::Schema => {
                next.schema = match self.schema {
                    SchemaMode::Strict => SchemaMode::Loose,
                    SchemaMode::Loose => SchemaMode::Omit,
                    SchemaMode::Omit => return None,
                };
            }
            _ => return None,
        }
        Some(next)
    }

    /// The lower of the two on every field: what both refusals allow.
    fn at_most(self, other: Compat) -> Compat {
        Compat {
            temperature: self.temperature && other.temperature,
            logprobs: self.logprobs && other.logprobs,
            max_completion_tokens: self.max_completion_tokens && other.max_completion_tokens,
            reasoning: self.reasoning.max(other.reasoning),
            template_kwargs: self.template_kwargs && other.template_kwargs,
            schema: self.schema.max(other.schema),
        }
    }

    /// The parameters a request sent under `self` carried, which a refusal
    /// can name. `max_tokens` is the last resort and has no step below it.
    fn sent(self, request: &CompletionRequest) -> Vec<Feature> {
        let mut sent = Vec::new();
        if self.temperature {
            sent.push(Feature::Temperature);
        }
        if request.logprobs && self.logprobs {
            sent.push(Feature::Logprobs);
        }
        if self.max_completion_tokens {
            sent.push(Feature::MaxCompletionTokens);
        }
        if self.reasoning != Reasoning::Omit {
            sent.push(Feature::Reasoning);
        }
        if self.template_kwargs {
            sent.push(Feature::TemplateKwargs);
        }
        if request.schema.is_some() && self.schema != SchemaMode::Omit {
            sent.push(Feature::Schema);
        }
        sent
    }
}

/// The parameter a 400 body refuses, among those the request sent: the one
/// in its `param` field, else the first its message names. `None` for a
/// refusal of the prompt itself (too long for the context, say), which no
/// parameter change fixes.
fn refused_feature(detail: &str, sent: Compat, request: &CompletionRequest) -> Option<Feature> {
    let body: Value = serde_json::from_str(detail).unwrap_or(Value::Null);
    let error = body.get("error").unwrap_or(&body);
    let message = match error.get("message").and_then(Value::as_str) {
        Some(message) => message.to_ascii_lowercase(),
        None => match error.as_str() {
            Some(message) => message.to_ascii_lowercase(),
            None => detail.to_ascii_lowercase(),
        },
    };
    if message.contains("context length")
        || message.contains("context_length")
        || message.contains("maximum context")
    {
        return None;
    }
    let candidates = sent.sent(request);
    if let Some(param) = error.get("param").and_then(Value::as_str) {
        let param = param.to_ascii_lowercase();
        if let Some(feature) = candidates
            .iter()
            .find(|f| f.words().iter().any(|w| find_word(&param, w).is_some()))
        {
            return Some(*feature);
        }
    }
    candidates
        .into_iter()
        .filter_map(|f| {
            f.words()
                .iter()
                .filter_map(|w| find_word(&message, w))
                .min()
                .map(|at| (at, f))
        })
        .min_by_key(|(at, _)| *at)
        .map(|(_, f)| f)
}

/// Where `word` first stands as a whole parameter name in `text`: not
/// inside a longer identifier (`strict` in "restricted", `logprobs` in
/// `top_logprobs` are no match).
fn find_word(text: &str, word: &str) -> Option<usize> {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    text.match_indices(word).map(|(at, _)| at).find(|&at| {
        let before = text[..at].chars().next_back();
        let after = text[at + word.len()..].chars().next();
        !before.is_some_and(ident) && !after.is_some_and(ident)
    })
}

/// The `/chat/completions` body for `request` under what the server takes.
fn request_body(model: &str, request: &CompletionRequest, compat: Compat) -> Value {
    let mut body = json!({
        "model": model,
        "messages": [
            {"role": "system", "content": request.system},
            {"role": "user", "content": request.input},
        ],
    });
    let token_field = if compat.max_completion_tokens {
        "max_completion_tokens"
    } else {
        "max_tokens"
    };
    body[token_field] = json!(request.max_tokens);
    if compat.temperature {
        // Greedy: a cached verdict must not be one sample among several.
        body["temperature"] = json!(0);
    }
    match compat.reasoning {
        Reasoning::None => body["reasoning_effort"] = json!("none"),
        Reasoning::Minimal => body["reasoning_effort"] = json!("minimal"),
        Reasoning::Omit => {}
    }
    if compat.template_kwargs {
        body["chat_template_kwargs"] = json!({"enable_thinking": false});
    }
    if request.logprobs && compat.logprobs {
        body["logprobs"] = json!(true);
        body["top_logprobs"] = json!(TOP_LOGPROBS);
    }
    if let Some(schema) = &request.schema {
        let strict = match compat.schema {
            SchemaMode::Strict => Some(true),
            SchemaMode::Loose => Some(false),
            SchemaMode::Omit => None,
        };
        if let Some(strict) = strict {
            body["response_format"] = json!({
                "type": "json_schema",
                "json_schema": {"name": SCHEMA_NAME, "schema": schema, "strict": strict},
            });
        }
    }
    body
}

/// Read one chat response into a [`Completion`], failing the row on a
/// refusal, a filtered answer, or an answer cut short (see the module docs).
fn completion_of(
    chat: ChatResponse,
    request: &CompletionRequest,
    sent: Compat,
    model: &str,
) -> Result<Completion> {
    let choice = chat
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| SemcastError::Model("openai response had no choices".to_owned()))?;
    let reported = chat.usage.is_some();
    let usage = chat.usage.unwrap_or_default();
    if let Some(refusal) = choice.message.refusal.filter(|r| !r.is_empty()) {
        return Err(SemcastError::Model(format!(
            "openai refused the request: {refusal}"
        )));
    }
    let text = choice.message.content.unwrap_or_default();
    tracing::debug!(
        target: "semcast::model",
        model = %model,
        input_tokens = usage.prompt_tokens,
        output_tokens = usage.completion_tokens,
        finish_reason = ?choice.finish_reason,
        response = %text,
        "llm response"
    );
    match choice.finish_reason.as_deref() {
        Some("content_filter") => {
            return Err(SemcastError::Model(
                "openai filtered the answer (finish_reason content_filter)".to_owned(),
            ));
        }
        Some("length") => {
            let typed = request.schema.is_some();
            let empty = text.trim().is_empty();
            // Without usage, "short" is unknown: keep a verdict with text
            // rather than fail every row that reached its cap.
            let short = reported && usage.completion_tokens < request.max_tokens;
            if typed || empty || short {
                return Err(SemcastError::Model(format!(
                    "the answer stopped at a length limit after {} tokens{}: a cut-off \
                     answer is not used",
                    usage.completion_tokens,
                    if empty {
                        " with no visible text (did the model spend them reasoning?)"
                    } else {
                        ""
                    },
                )));
            }
        }
        _ => {}
    }
    let yes_probability = if request.logprobs && sent.logprobs {
        choice
            .logprobs
            .and_then(|l| l.content)
            .as_deref()
            .and_then(first_answer_token)
            .and_then(|token| {
                let alternatives: Vec<(&str, f32)> = token
                    .top_logprobs
                    .iter()
                    .map(|alt| (alt.token.as_str(), alt.logprob))
                    .collect();
                super::yes_probability(&alternatives)
            })
    } else {
        None
    };
    Ok(Completion {
        text,
        input_tokens: usage.prompt_tokens,
        output_tokens: usage.completion_tokens,
        yes_probability,
        merged: false,
    })
}

/// The first token that carries text: some models open with whitespace,
/// which says nothing about the answer.
fn first_answer_token(tokens: &[TokenLogprobs]) -> Option<&TokenLogprobs> {
    tokens.iter().find(|token| !token.token.trim().is_empty())
}

#[derive(Deserialize)]
struct ChatResponse {
    #[serde(default)]
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct Choice {
    message: ResponseMessage,
    #[serde(default)]
    finish_reason: Option<String>,
    /// A shape we don't know reads as none: a missing probability must not
    /// cost the answer.
    #[serde(default, deserialize_with = "lenient")]
    logprobs: Option<ChoiceLogprobs>,
}

fn lenient<'de, D, T>(deserializer: D) -> std::result::Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    let value = Value::deserialize(deserializer)?;
    Ok(serde_json::from_value(value).ok())
}

#[derive(Deserialize)]
struct ResponseMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    refusal: Option<String>,
}

#[derive(Deserialize)]
struct ChoiceLogprobs {
    #[serde(default)]
    content: Option<Vec<TokenLogprobs>>,
}

#[derive(Deserialize)]
struct TokenLogprobs {
    token: String,
    #[serde(default)]
    top_logprobs: Vec<Alternative>,
}

#[derive(Deserialize)]
struct Alternative {
    token: String,
    logprob: f32,
}

#[derive(Deserialize, Default)]
struct Usage {
    #[serde(default)]
    prompt_tokens: usize,
    #[serde(default)]
    completion_tokens: usize,
}

#[derive(Serialize)]
struct EmbedRequest<'a> {
    model: &'a str,
    input: &'a [String],
    encoding_format: &'a str,
}

#[derive(Deserialize)]
struct EmbedResponse {
    data: Vec<EmbedDatum>,
}

#[derive(Deserialize)]
struct EmbedDatum {
    embedding: Embedding,
    index: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(schema: Option<Value>, logprobs: bool) -> CompletionRequest {
        CompletionRequest {
            system: "sys".to_owned(),
            input: "in".to_owned(),
            max_tokens: 8,
            schema,
            logprobs,
            decision: None,
        }
    }

    #[test]
    fn id_names_the_endpoint_host_port_and_path() {
        let id = |url: &str| OpenAiProvider::new(url, "m").unwrap().id().0;
        assert_eq!(id("https://api.openai.com/v1"), "openai/api.openai.com/m");
        assert_eq!(id("https://API.openai.com/v1/"), "openai/api.openai.com/m");
        assert_eq!(id("http://localhost:8080/v1"), "openai/localhost:8080/m");
        // The port requests go to, written out or not; 443 left out.
        assert_eq!(
            id("https://api.openai.com:443/v1"),
            "openai/api.openai.com/m"
        );
        assert_eq!(id("https://api.openai.com./v1"), "openai/api.openai.com/m");
        assert_eq!(id("http://vllm.lan/v1"), "openai/vllm.lan:80/m");
        assert_eq!(id("http://vllm.lan:80/v1"), "openai/vllm.lan:80/m");
        assert_ne!(id("http://vllm.lan/v1"), id("https://vllm.lan/v1"));
        assert_eq!(
            id("https://res.openai.azure.com/openai/v1"),
            "openai/res.openai.azure.com/openai/m"
        );
        // A path past `/v1` names a backend: a gateway's routes differ.
        assert_eq!(
            id("https://gateway.ai.cloudflare.com/v1/acct/gw/openai"),
            "openai/gateway.ai.cloudflare.com/v1/acct/gw/openai/m"
        );
        assert_ne!(
            id("https://gateway.ai.cloudflare.com/v1/acct/gw/openai"),
            id("https://gateway.ai.cloudflare.com/v1/acct/gw/groq")
        );
        assert_eq!(id("http://localhost:4000"), "openai/localhost:4000/m");
        assert_eq!(id("http://localhost:4000/v1//"), "openai/localhost:4000/m");
        assert!(OpenAiProvider::new("not a url", "m").is_err());
    }

    #[test]
    fn embed_id_names_the_embed_model() {
        let provider = OpenAiProvider::new("http://localhost:8080/v1", "chat")
            .unwrap()
            .with_embed_model("emb");
        assert_eq!(provider.embed_id().0, "openai/localhost:8080/emb");
        assert!(provider.embeds());
        let chat_only = OpenAiProvider::new("http://localhost:8080/v1", "chat").unwrap();
        assert!(!chat_only.embeds());
    }

    #[test]
    fn default_body_is_greedy_capped_and_unthinking() {
        let body = request_body("m", &request(None, false), Compat::default());
        assert_eq!(body["temperature"], 0);
        assert_eq!(body["max_completion_tokens"], 8);
        assert!(body.get("max_tokens").is_none());
        assert_eq!(body["reasoning_effort"], "none");
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
        assert!(body.get("logprobs").is_none());
        assert!(body.get("response_format").is_none());
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][1]["content"], "in");
    }

    #[test]
    fn schema_goes_strict_then_loose_then_away() {
        let schema = json!({"type": "object"});
        let req = request(Some(schema.clone()), false);
        let strict = request_body("m", &req, Compat::default());
        assert_eq!(strict["response_format"]["type"], "json_schema");
        assert_eq!(strict["response_format"]["json_schema"]["schema"], schema);
        assert_eq!(strict["response_format"]["json_schema"]["strict"], true);
        let loose = Compat::default().lowered(Feature::Schema).unwrap();
        assert_eq!(
            request_body("m", &req, loose)["response_format"]["json_schema"]["strict"],
            false
        );
        let none = loose.lowered(Feature::Schema).unwrap();
        assert!(
            request_body("m", &req, none)
                .get("response_format")
                .is_none()
        );
        assert!(none.lowered(Feature::Schema).is_none());
    }

    #[test]
    fn refusals_name_the_parameter_to_drop() {
        let req = request(None, true);
        let all = Compat::default();
        let openai = |param: &str, message: &str| {
            json!({"error": {"message": message, "type": "invalid_request_error",
                             "param": param, "code": "unsupported_parameter"}})
            .to_string()
        };
        assert_eq!(
            refused_feature(
                &openai(
                    "temperature",
                    "Unsupported value: 'temperature' does not support 0 with this model."
                ),
                all,
                &req
            ),
            Some(Feature::Temperature)
        );
        assert_eq!(
            refused_feature(
                &openai("logprobs", "logprobs is not supported with this model"),
                all,
                &req
            ),
            Some(Feature::Logprobs)
        );
        // No `param`: the first parameter the message names.
        assert_eq!(
            refused_feature(
                r#"{"error":"Unrecognized request argument supplied: chat_template_kwargs"}"#,
                all,
                &req
            ),
            Some(Feature::TemplateKwargs)
        );
        // Words count whole: "restricted" is no refusal of `strict`, while
        // a named `strict` or `top_logprobs` is.
        let typed = request(Some(json!({"type": "object"})), true);
        assert_eq!(
            refused_feature(
                r#"{"error":{"message":"Access to this model is restricted for your organization."}}"#,
                all,
                &typed
            ),
            None
        );
        assert_eq!(
            refused_feature(r#"{"error":"'strict' is not supported here"}"#, all, &typed),
            Some(Feature::Schema)
        );
        assert_eq!(
            refused_feature(
                &openai("top_logprobs", "top_logprobs must be at most 0"),
                all,
                &typed
            ),
            Some(Feature::Logprobs)
        );
        assert_eq!(
            refused_feature(
                &openai(
                    "response_format.json_schema.strict",
                    "Invalid schema for response_format 'answer'"
                ),
                all,
                &typed
            ),
            Some(Feature::Schema)
        );
        // A prompt too long names token fields, but no step down fixes it.
        assert_eq!(
            refused_feature(
                r#"{"object":"error","message":"'max_completion_tokens' is too large: 8. This model's maximum context length is 4096 tokens."}"#,
                all,
                &req
            ),
            None
        );
        // A parameter the request didn't send isn't the culprit.
        assert_eq!(
            refused_feature(
                &openai("logprobs", "logprobs is not supported"),
                all,
                &request(None, false)
            ),
            None
        );
    }

    #[test]
    fn steps_only_go_down() {
        let lowered = Compat::default().lowered(Feature::Reasoning).unwrap();
        assert_eq!(lowered.reasoning, Reasoning::Minimal);
        let other = Compat::default().lowered(Feature::Logprobs).unwrap();
        let both = lowered.at_most(other);
        assert_eq!(both.reasoning, Reasoning::Minimal);
        assert!(!both.logprobs);
        assert!(both.temperature);
        let gone = both.lowered(Feature::Logprobs);
        assert!(gone.is_none(), "nothing left to drop");
    }

    #[test]
    fn debug_redacts_api_key() {
        let provider = OpenAiProvider::new(DEFAULT_OPENAI_URL, "m")
            .unwrap()
            .with_api_key("sk-secret");
        let debug = format!("{provider:?}");
        assert!(!debug.contains("secret"), "{debug}");
    }
}
