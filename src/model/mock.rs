//! Deterministic in-process model for tests and the eval baseline.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;

use super::{Completion, CompletionRequest, Decision, Embedding, ModelId, ModelProvider};
use crate::Result;

type JsonResponder = Box<dyn Fn(&CompletionRequest) -> Value + Send + Sync>;
type TextResponder = Box<dyn Fn(&CompletionRequest) -> String + Send + Sync>;

/// Answers "yes" to a completion iff the input contains one of the configured
/// substrings; embeds by byte histogram. Deterministic and free. For typed
/// extraction (`request.schema.is_some()`), a configured JSON responder
/// produces the object instead.
#[derive(Default)]
pub struct MockModel {
    truthy: Vec<String>,
    /// Serves typed-extraction requests: input+schema → the JSON object the
    /// "model" returns. `None` falls back to the yes/no path.
    json: Option<JsonResponder>,
    /// Serves schemaless requests instead of the yes/no path; see
    /// [`MockModel::answering_text_with`].
    text: Option<TextResponder>,
    calls: AtomicUsize,
    inputs: Mutex<Vec<String>>,
    schemas: Mutex<Vec<Option<Value>>>,
    embed_calls: AtomicUsize,
    /// Themes for [`MockModel::embedding_by_theme`]; empty means embed by
    /// byte position instead.
    themes: Vec<String>,
    /// Artificial per-call delay; see [`MockModel::with_latency`].
    latency: Option<Duration>,
    /// Inputs containing any of these fail; see [`MockModel::failing_on`].
    failing: Vec<String>,
    /// See [`MockModel::failing_embeds_on`].
    failing_embeds: Vec<String>,
    /// See [`MockModel::with_yes_probability`].
    yes_probability: Option<YesProbability>,
    /// See [`MockModel::with_id`]; `None` is "mock".
    id: Option<String>,
    /// See [`MockModel::with_embed_id`]; `None` is the model id.
    embed_id: Option<String>,
    query_embeds: AtomicUsize,
    /// See [`MockModel::without_embeddings`].
    chat_only: bool,
    /// See [`MockModel::deciding`].
    decides_only: bool,
    decisions: Mutex<Vec<Option<Decision>>>,
}

type YesProbability = Arc<dyn Fn(&str) -> f32 + Send + Sync>;

impl std::fmt::Debug for MockModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockModel")
            .field("truthy", &self.truthy)
            .field("json", &self.json.as_ref().map(|_| "<responder>"))
            .field("calls", &self.calls)
            .finish_non_exhaustive()
    }
}

impl MockModel {
    /// A mock that answers "yes" whenever the input text contains any of
    /// `needles`, and "no" otherwise. `MockModel::default()` always says "no".
    pub fn answering_yes_to<I, S>(needles: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            truthy: needles.into_iter().map(Into::into).collect(),
            ..Default::default()
        }
    }

    /// A mock that answers typed-extraction requests (`schema.is_some()`) by
    /// calling `f` with the request; the returned JSON object is serialized as
    /// the completion text. Requests without a schema still use the yes/no
    /// path (so a `MEANS` + `CAST` query exercises both).
    pub fn answering_json_with<F>(f: F) -> Self
    where
        F: Fn(&CompletionRequest) -> Value + Send + Sync + 'static,
    {
        Self {
            json: Some(Box::new(f)),
            ..Default::default()
        }
    }

    /// A mock that answers every schemaless request with `f(request)` — free
    /// text, as `sem_agg` asks for.
    pub fn answering_text_with<F>(f: F) -> Self
    where
        F: Fn(&CompletionRequest) -> String + Send + Sync + 'static,
    {
        Self {
            text: Some(Box::new(f)),
            ..Default::default()
        }
    }

    /// Also answer schemaless (`MEANS`) requests "yes" for these needles — so
    /// one mock can gate a filter *and* serve typed extraction on the
    /// survivors.
    pub fn also_answering_yes_to<I, S>(mut self, needles: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.truthy = needles.into_iter().map(Into::into).collect();
        self
    }

    /// A decision model's answer: the needles' verdict in the request's
    /// own contract, as [`crate::model::SystemOneProvider`] gives it.
    fn decide(&self, req: &CompletionRequest, matched: bool) -> Result<Completion> {
        let Some(decision) = &req.decision else {
            return Err(crate::SemcastError::Model(
                "mock decision model asked an open question".to_owned(),
            ));
        };
        let p = match &self.yes_probability {
            Some(probability) => probability(&req.input),
            None if matched => 0.9,
            None => 0.1,
        };
        let (text, yes_probability) = match decision {
            Decision::YesNo { .. } => (if p >= 0.5 { "yes" } else { "no" }.to_owned(), Some(p)),
            Decision::Scale { .. } => (serde_json::json!({ "score": p }).to_string(), None),
            Decision::YesNoFields(fields) => (
                Value::Object(
                    fields
                        .iter()
                        .map(|(name, _)| (name.clone(), Value::Bool(p >= 0.5)))
                        .collect(),
                )
                .to_string(),
                None,
            ),
        };
        Ok(Completion {
            text,
            input_tokens: req.input.len() / 4,
            output_tokens: 0,
            yes_probability,
            merged: false,
        })
    }

    /// A mock decision model: it answers only requests carrying a
    /// [`Decision`] (from the needles, as the yes/no path does) and fails
    /// the rest, as [`crate::model::SystemOneProvider`] does. Embeds nothing.
    pub fn deciding(mut self) -> Self {
        self.decides_only = true;
        self.chat_only = true;
        self
    }

    /// The decision every completion request carried, in order.
    pub fn completion_decisions(&self) -> Vec<Option<Decision>> {
        self.decisions.lock().expect("decisions poisoned").clone()
    }

    /// Completion requests served so far — lets tests assert what the cache
    /// saved, and the eval harness report calls against the baseline.
    pub fn completion_calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }

    /// The input of every completion request served, in order — lets tests
    /// assert what the model actually read (full text vs. chunks).
    pub fn completion_inputs(&self) -> Vec<String> {
        self.inputs.lock().expect("inputs poisoned").clone()
    }

    /// The schema of every completion request served, in order — lets tests
    /// assert field pushdown by inspecting which fields the request carried.
    pub fn completion_schemas(&self) -> Vec<Option<Value>> {
        self.schemas.lock().expect("schemas poisoned").clone()
    }

    /// `embed` requests served so far (one per call, however many texts).
    pub fn embed_calls(&self) -> usize {
        self.embed_calls.load(Ordering::Relaxed)
    }

    /// Embed by theme rather than by bytes: dimension `i` is set when the
    /// text contains `themes[i]`.
    ///
    /// The default embedding sums bytes by position, which after
    /// normalization points almost every English sentence the same way — fine
    /// for "is this document the query?", useless for "are these two
    /// documents about the same thing". Tests that exercise *geometry*
    /// (clustering, dedupe) need vectors that actually separate.
    pub fn embedding_by_theme<I, S>(mut self, themes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.themes = themes.into_iter().map(Into::into).collect();
        self
    }

    /// Fail the completion of any input containing one of `needles`, as a
    /// provider outage or a refusal would. The failed request still counts
    /// as a call: it was sent.
    pub fn failing_on<I, S>(mut self, needles: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.failing = needles.into_iter().map(Into::into).collect();
        self
    }

    /// Fail an embed call whose texts include one containing any of
    /// `needles`, as an embedder outage would. It still counts as a call.
    pub fn failing_embeds_on<I, S>(mut self, needles: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.failing_embeds = needles.into_iter().map(Into::into).collect();
        self
    }

    /// Report `probability(input)` as P("yes") for yes/no requests that ask
    /// for logprobs, instead of 0.9 for a yes and 0.1 for a no. The verdict
    /// itself still follows the needles.
    pub fn with_yes_probability(
        mut self,
        probability: impl Fn(&str) -> f32 + Send + Sync + 'static,
    ) -> Self {
        self.yes_probability = Some(Arc::new(probability));
        self
    }

    /// Report this model id instead of "mock", so a test can stand up a
    /// second model (a scorer, say) that the engine tells apart.
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// How many [`ModelProvider::embed_queries`] calls were made (each also
    /// counts in [`MockModel::embed_calls`]).
    pub fn query_embed_calls(&self) -> usize {
        self.query_embeds.load(Ordering::Relaxed)
    }

    /// Report this embedder id instead of the model id, as a provider that
    /// chats and embeds with different models does.
    pub fn with_embed_id(mut self, id: impl Into<String>) -> Self {
        self.embed_id = Some(id.into());
        self
    }

    /// Chat only, as Anthropic is: [`ModelProvider::embeds`] says no and
    /// every embed call fails.
    pub fn without_embeddings(mut self) -> Self {
        self.chat_only = true;
        self
    }

    /// Sleep this long in every `complete` call. Real providers take seconds
    /// per batch; tests that need to observe a query *while it runs* — batch
    /// job progress, cancellation — need a mock that isn't instantaneous.
    pub fn with_latency(mut self, latency: Duration) -> Self {
        self.latency = Some(latency);
        self
    }
}

#[async_trait]
impl ModelProvider for MockModel {
    fn id(&self) -> ModelId {
        ModelId(self.id.clone().unwrap_or_else(|| "mock".to_owned()))
    }

    fn embed_id(&self) -> ModelId {
        self.embed_id
            .clone()
            .map(ModelId)
            .unwrap_or_else(|| self.id())
    }

    fn embeds(&self) -> bool {
        !self.chat_only
    }

    async fn embed_queries(&self, texts: Vec<String>) -> Result<Vec<Embedding>> {
        self.query_embeds.fetch_add(1, Ordering::Relaxed);
        self.embed(texts).await
    }

    async fn complete(&self, requests: Vec<CompletionRequest>) -> Vec<Result<Completion>> {
        if let Some(latency) = self.latency {
            tokio::time::sleep(latency).await;
        }
        self.calls.fetch_add(requests.len(), Ordering::Relaxed);
        {
            let mut inputs = self.inputs.lock().expect("inputs poisoned");
            let mut schemas = self.schemas.lock().expect("schemas poisoned");
            let mut decisions = self.decisions.lock().expect("decisions poisoned");
            for req in &requests {
                inputs.push(req.input.clone());
                schemas.push(req.schema.clone());
                decisions.push(req.decision.clone());
            }
        }
        requests
            .into_iter()
            .map(|req| {
                if self.failing.iter().any(|n| req.input.contains(n.as_str())) {
                    return Err(crate::SemcastError::Model(
                        "mock failure configured for this input".to_owned(),
                    ));
                }
                let matched = || self.truthy.iter().any(|n| req.input.contains(n.as_str()));
                if self.decides_only {
                    return self.decide(&req, matched());
                }
                let text = match (&self.json, &req.schema) {
                    (Some(responder), Some(_)) => responder(&req).to_string(),
                    (_, None) if self.text.is_some() => {
                        (self.text.as_ref().expect("checked"))(&req)
                    }
                    // A fused classify asks for one boolean per condition. The
                    // needles say whether *this document* is truthy, so every
                    // condition gets that same answer — the same verdict the
                    // schemaless arm below would give, in the shape asked for.
                    (None, Some(schema)) => match boolean_keys(schema) {
                        Some(keys) => {
                            let answer = Value::Bool(matched());
                            Value::Object(
                                keys.into_iter().map(|key| (key, answer.clone())).collect(),
                            )
                            .to_string()
                        }
                        None => if matched() { "yes" } else { "no" }.to_owned(),
                    },
                    _ => if matched() { "yes" } else { "no" }.to_owned(),
                };
                // A yes/no request with logprobs gets a probability that
                // agrees with the verdict: 0.9 for yes, 0.1 for no, unless a
                // test set its own.
                let yes_probability =
                    (req.logprobs && req.schema.is_none()).then(|| match &self.yes_probability {
                        Some(probability) => probability(&req.input),
                        None if matched() => 0.9,
                        None => 0.1,
                    });
                Ok(Completion {
                    output_tokens: text.len() / 4 + 1,
                    yes_probability,
                    merged: false,
                    input_tokens: req.input.len() / 4,
                    text,
                })
            })
            .collect()
    }

    async fn embed(&self, texts: Vec<String>) -> Result<Vec<Embedding>> {
        self.embed_calls.fetch_add(1, Ordering::Relaxed);
        if self.chat_only {
            return Err(crate::SemcastError::Model(
                "this mock is chat only: it cannot embed".to_owned(),
            ));
        }
        if texts.iter().any(|text| {
            self.failing_embeds
                .iter()
                .any(|n| text.contains(n.as_str()))
        }) {
            return Err(crate::SemcastError::Model(
                "mock embed failure configured for this input".to_owned(),
            ));
        }
        Ok(texts
            .iter()
            .map(|t| {
                if self.themes.is_empty() {
                    byte_histogram(t)
                } else {
                    theme_vector(t, &self.themes)
                }
            })
            .collect())
    }
}

/// The property names of an all-boolean object schema — the shape a fused
/// classify asks for. `None` for any other schema (typed extraction), whose
/// fields a bare yes/no mock has no business inventing values for.
fn boolean_keys(schema: &Value) -> Option<Vec<String>> {
    let properties = schema.get("properties")?.as_object()?;
    if properties.is_empty() {
        return None;
    }
    properties
        .values()
        .all(|field| field.get("type").and_then(Value::as_str) == Some("boolean"))
        .then(|| properties.keys().cloned().collect())
}

const MOCK_EMBEDDING_DIM: usize = 16;

/// One dimension per theme, set when the text mentions it. A text matching
/// nothing lands on its own axis so it never silently joins a theme.
fn theme_vector(text: &str, themes: &[String]) -> Embedding {
    let mut v = vec![0.0_f32; MOCK_EMBEDDING_DIM];
    let mut matched = false;
    for (i, theme) in themes.iter().take(MOCK_EMBEDDING_DIM - 1).enumerate() {
        if text.contains(theme.as_str()) {
            v[i] = 1.0;
            matched = true;
        }
    }
    if !matched {
        v[MOCK_EMBEDDING_DIM - 1] = 1.0;
    }
    v
}

fn byte_histogram(text: &str) -> Embedding {
    let mut v = vec![0.0_f32; MOCK_EMBEDDING_DIM];
    for (i, b) in text.bytes().enumerate() {
        v[i % MOCK_EMBEDDING_DIM] += f32::from(b) / 255.0;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(input: &str, schema: Option<Value>) -> CompletionRequest {
        CompletionRequest {
            system: "sys".to_owned(),
            input: input.to_owned(),
            max_tokens: 64,
            schema,
            logprobs: false,
            decision: None,
        }
    }

    #[tokio::test]
    async fn json_responder_serves_schema_requests_and_records_schemas() {
        let mock = MockModel::answering_json_with(|req| serde_json::json!({"echo": req.input}));
        let schema = serde_json::json!({"type": "object"});
        let out = mock
            .complete(vec![
                request("has schema", Some(schema.clone())),
                request("no schema", None),
            ])
            .await;
        // Schema request → JSON object; schemaless request → yes/no path.
        assert_eq!(out[0].as_ref().unwrap().text, r#"{"echo":"has schema"}"#);
        assert_eq!(out[1].as_ref().unwrap().text, "no");
        assert_eq!(
            mock.completion_schemas(),
            vec![Some(schema), None],
            "schemas recorded in order for pushdown assertions",
        );
    }
}
