//! A decision model behind `/v1/systemone`, the closed-question endpoint
//! Ollama and llama.cpp's `llama-server` serve (Span-02, d3, openjev and
//! other Jev-style models).
//!
//! A decision model reads a text (the *state*) and answers questions whose
//! answers are fixed in advance: `noul` (yes/no, as P(yes)), `choice` (one
//! of named options) and `score` (an expected level over ordered levels).
//! It never generates, so it answers only a request carrying a
//! [`Decision`], and refuses the rest: route only closed questions to it
//! (`SemcastContextBuilder::with_decider`).
//!
//! The answer comes back as the text the request's own contract expects
//! (`"yes"`/`"no"`, `{"score": s}`, a JSON object of booleans), so operators
//! parse it as they parse a chat model's. A request's questions go in one
//! call, over one reading of the state.
//!
//! A state longer than the provider's limit ([`DEFAULT_MAX_STATE_BYTES`]
//! unless set: servers cap a request, and Ollama refuses past 64 KiB) fails
//! its row without a call. It is never cut or read in parts: a verdict on
//! part of a document is wrong for any condition about the whole of it
//! ("has no termination clause"), and a join pair split in two loses one
//! side. Raise the limit to what the server and model take, or give the
//! role to a chat model with a longer context.
//!
//! The wording of the questions ([`means_question`], [`match_question`],
//! [`relevance_question`]) is part of every answer this provider gives, so
//! it is versioned in the provider's id ([`DECISION_PROMPT_VERSION`]):
//! change a wording and bump it, and stored answers are asked afresh.

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{Completion, CompletionRequest, Decision, Embedding, ModelId, ModelProvider};
use crate::{Result, SemcastError};

/// Version of the question wording below. Part of the provider's id, which
/// keys every answer it stores.
pub const DECISION_PROMPT_VERSION: &str = "decide-v1";

/// The longest state sent in one request, in bytes. Below Ollama's 64 KiB
/// cap on a request's text, with room for the questions.
pub const DEFAULT_MAX_STATE_BYTES: usize = 48 * 1024;

/// The yes/no question a `MEANS` condition asks. `chunked`: the state is a
/// document's best excerpts, separated by `---`, not its whole text.
pub fn means_question(condition: &str, chunked: bool) -> String {
    if chunked {
        format!(
            "The state holds excerpts from a document, separated by `---`. The excerpts \
             may be partial. Do the excerpts show the document satisfies this predicate: \
             {condition}?"
        )
    } else {
        format!(
            "The state holds a document, or part of one. Does it show the document \
             satisfies this predicate: {condition}?"
        )
    }
}

/// The yes/no question a semantic join asks of one pair (`A: …\nB: …`).
pub fn match_question(instruction: &str) -> String {
    format!(
        "The state holds two items, labeled A and B. Does this relation hold between A \
         and B: {instruction}?"
    )
}

/// The scale `RELEVANCE TO` scores on, and its question. `chunked`: the
/// state is a document's best excerpts, separated by `---`.
pub fn relevance_question(query: &str, chunked: bool) -> Decision {
    let state = if chunked {
        "The state holds a document's most relevant excerpts, separated by `---`; they \
         may be partial."
    } else {
        "The state holds a document, or part of one."
    };
    Decision::Scale {
        question: format!("{state} How well does the document match this search query: {query}"),
        levels: [
            "unrelated to the query",
            "touches on the query",
            "relevant to the query",
            "exactly what the query asks for",
        ]
        .map(str::to_owned)
        .to_vec(),
    }
}

/// A decision model at an endpoint serving `/v1/systemone`.
#[derive(Debug, Clone)]
pub struct SystemOneProvider {
    base_url: String,
    endpoint: String,
    model: String,
    max_state_bytes: usize,
    client: reqwest::Client,
}

impl SystemOneProvider {
    /// `base_url` is the server's root (`http://localhost:11434` for Ollama,
    /// `http://localhost:8080` for `llama-server`); a trailing `/v1` is
    /// accepted. `model` is sent with every request (Ollama needs it;
    /// `llama-server` serves one model and ignores it) and names the
    /// provider's answers.
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Result<Self> {
        let mut base_url = base_url.into();
        base_url.truncate(base_url.trim_end_matches('/').len());
        if let Some(root) = base_url.strip_suffix("/v1") {
            base_url = root.to_owned();
        }
        let authority = super::openai::authority_of(&base_url)?;
        let endpoint = super::openai::endpoint_of(&base_url, &authority)?;
        Ok(Self {
            base_url,
            endpoint,
            model: model.into(),
            max_state_bytes: DEFAULT_MAX_STATE_BYTES,
            client: reqwest::Client::new(),
        })
    }

    /// Refuse states longer than `bytes` (their rows fail), rather than
    /// [`DEFAULT_MAX_STATE_BYTES`].
    pub fn with_max_state_bytes(mut self, bytes: usize) -> Self {
        self.max_state_bytes = bytes;
        self
    }

    async fn complete_one(&self, request: CompletionRequest) -> Result<Completion> {
        let decision = request.decision.as_ref().ok_or_else(|| {
            SemcastError::Model(format!(
                "{} is a decision model: it answers yes/no and score questions only",
                self.id()
            ))
        })?;
        if request.input.len() > self.max_state_bytes {
            return Err(SemcastError::Model(format!(
                "{} reads at most {} bytes per text (--decision-max-bytes); this one has {}",
                self.id(),
                self.max_state_bytes,
                request.input.len()
            )));
        }
        let questions = questions_of(decision);
        let (answers, input_tokens) = self.ask(&request.input, &questions).await?;
        Ok(answer_of(decision, &answers, input_tokens))
    }

    /// One call: every question over one state, each answer as a number
    /// (P(yes) for a yes/no question, the level rescaled to 0–1 for a
    /// scale), in question order.
    async fn ask(&self, state: &str, questions: &[Value]) -> Result<(Vec<f64>, usize)> {
        let body = json!({
            "model": self.model,
            "state": state,
            "questions": questions
                .iter()
                .enumerate()
                .map(|(i, question)| (format!("q{i}"), question.clone()))
                .collect::<Map<String, Value>>(),
        });
        tracing::debug!(target: "semcast::model", model = %self.model, %body, "decision request");
        let response = super::send_with_retry("systemone", || {
            self.client
                .post(format!("{}/v1/systemone", self.base_url))
                .json(&body)
        })
        .await?;
        let reply: Reply = response
            .json()
            .await
            .map_err(|e| SemcastError::Model(format!("invalid systemone response: {e}")))?;
        tracing::debug!(target: "semcast::model", answers = ?reply.answers, "decision response");
        let answers = (0..questions.len())
            .map(|i| {
                let answer = reply.answers.get(&format!("q{i}")).ok_or_else(|| {
                    SemcastError::Model(format!("systemone response has no answer q{i}"))
                })?;
                number_of(answer, &questions[i])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((answers, reply.usage.map_or(0, |u| u.input_tokens)))
    }
}

#[derive(Debug, Deserialize)]
struct Reply {
    answers: Map<String, Value>,
    usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
struct Usage {
    #[serde(default)]
    input_tokens: usize,
}

/// The wire form of a decision's questions, in order.
fn questions_of(decision: &Decision) -> Vec<Value> {
    let noul = |question: &str| json!({ "type": "noul", "instructions": question });
    match decision {
        Decision::YesNo { question } => vec![noul(question)],
        Decision::Scale { question, levels } => vec![json!({
            "type": "score",
            "instructions": question,
            "criteria": levels,
        })],
        Decision::YesNoFields(fields) => fields.iter().map(|(_, q)| noul(q)).collect(),
    }
}

/// An answer as a number: P(yes) for `noul`, the expected level over the
/// levels' span (0–1) for `score`.
fn number_of(answer: &Value, question: &Value) -> Result<f64> {
    let bad = || SemcastError::Model(format!("unreadable systemone answer {answer}"));
    let number = match question["type"].as_str() {
        Some("noul") => answer["noul"].as_f64().ok_or_else(bad)?,
        Some("score") => {
            let span = question["criteria"].as_array().map_or(0, Vec::len);
            let level = answer["score"].as_f64().ok_or_else(bad)?;
            if span < 2 {
                return Err(bad());
            }
            level / (span - 1) as f64
        }
        _ => return Err(bad()),
    };
    if number.is_nan() {
        return Err(bad());
    }
    Ok(number.clamp(0.0, 1.0))
}

/// The completion a decision's answers make, in the text its request
/// expects.
fn answer_of(decision: &Decision, numbers: &[f64], input_tokens: usize) -> Completion {
    let (text, yes_probability) = match decision {
        Decision::YesNo { .. } => {
            let p = numbers[0];
            let verdict = if p >= 0.5 { "yes" } else { "no" };
            (verdict.to_owned(), Some(p as f32))
        }
        Decision::Scale { .. } => (json!({ "score": numbers[0] }).to_string(), None),
        Decision::YesNoFields(fields) => (
            Value::Object(
                fields
                    .iter()
                    .zip(numbers)
                    .map(|((name, _), p)| (name.clone(), Value::Bool(*p >= 0.5)))
                    .collect(),
            )
            .to_string(),
            None,
        ),
    };
    Completion {
        text,
        input_tokens,
        output_tokens: 0,
        yes_probability,
        merged: false,
    }
}

#[async_trait]
impl ModelProvider for SystemOneProvider {
    /// Names the endpoint, the model and the question wording.
    fn id(&self) -> ModelId {
        ModelId(format!(
            "systemone/{}/{}@{DECISION_PROMPT_VERSION}",
            self.endpoint, self.model
        ))
    }

    async fn complete(&self, requests: Vec<CompletionRequest>) -> Vec<Result<Completion>> {
        super::complete_concurrently(requests, |request| self.complete_one(request)).await
    }

    async fn embed(&self, _texts: Vec<String>) -> Result<Vec<Embedding>> {
        Err(SemcastError::Model(format!(
            "{} is a decision model and cannot embed",
            self.id()
        )))
    }

    fn embeds(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_in_the_requests_own_contract() {
        let yes = answer_of(
            &Decision::YesNo {
                question: "q".into(),
            },
            &[0.8],
            10,
        );
        assert_eq!(yes.text, "yes");
        assert_eq!(yes.yes_probability, Some(0.8));
        let fields = answer_of(
            &Decision::YesNoFields(vec![("c0".into(), "a".into()), ("c1".into(), "b".into())]),
            &[0.9, 0.1],
            0,
        );
        assert_eq!(fields.text, r#"{"c0":true,"c1":false}"#);
        let scale = relevance_question("q", false);
        assert_eq!(answer_of(&scale, &[0.5], 0).text, r#"{"score":0.5}"#);
    }

    #[test]
    fn a_score_is_its_level_over_the_span() {
        let question = &questions_of(&relevance_question("q", true))[0];
        let answer = json!({ "type": "score", "score": 1.5 });
        assert_eq!(number_of(&answer, question).unwrap(), 0.5);
    }

    #[test]
    fn the_id_names_endpoint_model_and_wording() {
        let provider = SystemOneProvider::new("http://localhost:11434/v1/", "d3").unwrap();
        assert_eq!(
            provider.id().0,
            format!("systemone/localhost:11434/d3@{DECISION_PROMPT_VERSION}")
        );
    }
}
