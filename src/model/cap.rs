//! Hard per-statement caps on model spend: `WITH MAX_CALLS n` and
//! `WITH MAX_COST '$x'`.
//!
//! The session's [`Scheduler`](super::Scheduler) is shared by every query, so
//! a statement's cap can't live there. [`CallBudget`] is one statement's
//! ledger; the physical planner wraps every model a statement's operators
//! hold (session model, scorer, embedder, an index's embedder) in a
//! [`BudgetedProvider`] over it. The wrapper sits above the scheduler, so
//! what it counts is what the statement asks for after the verdict store
//! (a stored answer never reaches a model, and costs nothing).
//!
//! What counts as a call: each completion request and each `embed` /
//! `embed_queries` request. A request the scheduler merges onto an
//! identical one in flight sent nothing, and is refunded; a failed request
//! was sent, and counts. A fallback chain's retries ride their request's
//! one reservation.
//!
//! Guarantees. Calls: a reservation is taken atomically before a request
//! goes out, so the statement never sends more than `MAX_CALLS`. Cost: a
//! completion reserves its estimate (prompt characters / 4 in, `max_tokens`
//! out, at list price from [`pricing`](super::pricing)) and settles at the
//! tokens the provider reports; it is refused when settled spend plus open
//! reservations plus its own estimate would pass the cap. So settled spend
//! exceeds `MAX_COST` only by how far in-flight requests' input estimates
//! undershoot their real token counts. Embeddings report no tokens and are
//! priced at the estimate. A model with no list price can't be capped:
//! `MAX_COST` over one is refused when the plan is built.
//!
//! A refused request fails with [`SemcastError::BudgetExceeded`], which every
//! operator re-raises instead of counting a failed row: a budget stop fails
//! the statement, never quietly shortens its result.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use super::{Completion, CompletionRequest, Embedding, ModelId, ModelProvider, pricing};
use crate::{Result, SemcastError};

/// A statement's caps, from its trailing clauses or the connection's
/// defaults. Both unset means no cap.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QueryCaps {
    /// `WITH MAX_CALLS n`.
    pub max_calls: Option<u64>,
    /// `WITH MAX_COST '$x'`, in USD.
    pub max_cost_usd: Option<f64>,
}

impl QueryCaps {
    pub fn is_set(&self) -> bool {
        self.max_calls.is_some() || self.max_cost_usd.is_some()
    }

    /// These caps, each falling back to `defaults` where unset.
    pub fn or(self, defaults: QueryCaps) -> QueryCaps {
        QueryCaps {
            max_calls: self.max_calls.or(defaults.max_calls),
            max_cost_usd: self.max_cost_usd.or(defaults.max_cost_usd),
        }
    }
}

/// What a statement has spent so far.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BudgetUsage {
    /// Requests sent or reserved to be sent.
    pub calls: u64,
    /// Settled spend, USD.
    pub cost_usd: f64,
}

#[derive(Debug, Default)]
struct Ledger {
    calls: u64,
    spent: f64,
    reserved: f64,
}

/// One statement's ledger. Lives as a `SessionConfig` extension on the
/// statement's own state (see [`crate::sql_with_caps`]), where the physical
/// planner and the server's progress reporting find it.
#[derive(Debug)]
pub struct CallBudget {
    caps: QueryCaps,
    ledger: Mutex<Ledger>,
}

impl CallBudget {
    pub fn new(caps: QueryCaps) -> Self {
        Self {
            caps,
            ledger: Mutex::new(Ledger::default()),
        }
    }

    pub fn caps(&self) -> QueryCaps {
        self.caps
    }

    pub fn usage(&self) -> BudgetUsage {
        let ledger = self.ledger.lock().expect("budget lock poisoned");
        BudgetUsage {
            calls: ledger.calls,
            cost_usd: ledger.spent,
        }
    }

    /// `inner`, charging this budget. `chat`/`embeds` say which prices the
    /// plan will need: under a cost cap, a model with no list price for
    /// either is refused here, at plan time, rather than run uncapped.
    pub fn wrap(
        self: &Arc<Self>,
        inner: Arc<dyn ModelProvider>,
        chat: bool,
        embeds: bool,
    ) -> Result<Arc<dyn ModelProvider>> {
        let chat_price = chain_price(&inner.id());
        let embed_price = chain_price(&inner.embed_id());
        if self.caps.max_cost_usd.is_some() {
            let unpriced = if chat && chat_price.is_none() {
                Some(inner.id())
            } else if embeds && embed_price.is_none() {
                Some(inner.embed_id())
            } else {
                None
            };
            if let Some(model) = unpriced {
                return Err(unpriced_error(&model));
            }
        }
        Ok(Arc::new(BudgetedProvider {
            inner,
            budget: Arc::clone(self),
            chat_price,
            embed_price,
        }))
    }

    /// Take one call and `estimate` USD, or refuse.
    fn reserve(&self, estimate: f64) -> Result<()> {
        let mut ledger = self.ledger.lock().expect("budget lock poisoned");
        if let Some(max) = self.caps.max_calls
            && ledger.calls >= max
        {
            return Err(self.exceeded(&ledger, format!("MAX_CALLS {max} reached")));
        }
        if let Some(max) = self.caps.max_cost_usd
            && ledger.spent + ledger.reserved + estimate > max
        {
            return Err(self.exceeded(
                &ledger,
                format!("the next call (~${estimate:.4}) would pass MAX_COST ${max:.4}"),
            ));
        }
        ledger.calls += 1;
        ledger.reserved += estimate;
        Ok(())
    }

    /// Close a reservation: `actual` USD were spent, or nothing was sent
    /// (`sent` false: merged onto a call in flight).
    fn settle(&self, estimate: f64, actual: f64, sent: bool) {
        let mut ledger = self.ledger.lock().expect("budget lock poisoned");
        ledger.reserved = (ledger.reserved - estimate).max(0.0);
        if sent {
            ledger.spent += actual;
        } else {
            ledger.calls = ledger.calls.saturating_sub(1);
        }
    }

    fn exceeded(&self, ledger: &Ledger, why: String) -> SemcastError {
        SemcastError::BudgetExceeded(format!(
            "{why}: {} calls / ${:.4} spent of cap {}",
            ledger.calls,
            ledger.spent,
            describe(self.caps)
        ))
    }
}

/// `MAX_CALLS 10, MAX_COST $0.50`.
pub fn describe(caps: QueryCaps) -> String {
    let mut parts = Vec::new();
    if let Some(calls) = caps.max_calls {
        parts.push(format!("MAX_CALLS {calls}"));
    }
    if let Some(cost) = caps.max_cost_usd {
        parts.push(format!("MAX_COST ${}", dollars(cost)));
    }
    parts.join(", ")
}

/// `usd` to the cent, or to a hundredth of a cent when a cent would round
/// it away: a `$0.005` cap reads as such, not as `$0.01`.
pub fn dollars(usd: f64) -> String {
    let cents = format!("{usd:.2}");
    if (cents.parse::<f64>().unwrap_or(usd) - usd).abs() < 1e-9 {
        cents
    } else {
        format!("{usd:.4}")
    }
}

fn unpriced_error(model: &ModelId) -> SemcastError {
    SemcastError::DataFusion(datafusion::error::DataFusionError::Plan(format!(
        "MAX_COST needs a list price for {model}, and semcast has none (see \
         model::pricing); cap it with MAX_CALLS instead"
    )))
}

/// What a request may cost on `model`: a fallback chain (`a+b`) may answer
/// on any member, so it is priced at its dearest, and is unpriced if any
/// member is. (Estimates price a chain by its primary; a cap can't.)
fn chain_price(model: &ModelId) -> Option<(f64, f64)> {
    model
        .0
        .split('+')
        .map(|member| pricing::price_per_mtok(&ModelId(member.to_owned())))
        .try_fold((0.0f64, 0.0f64), |(input, output), price| {
            price.map(|(i, o)| (input.max(i), output.max(o)))
        })
}

fn usd(tokens_in: usize, tokens_out: usize, (input, output): (f64, f64)) -> f64 {
    (tokens_in as f64 * input + tokens_out as f64 * output) / 1_000_000.0
}

/// Characters per token, for estimating what a request will cost.
const CHARS_PER_TOKEN: usize = 4;

/// The first budget refusal among `results`, for an operator to re-raise
/// instead of failing the row.
pub fn budget_error<'a, T: 'a>(
    results: impl IntoIterator<Item = &'a Result<T>>,
) -> Option<SemcastError> {
    results.into_iter().find_map(|result| match result {
        Err(SemcastError::BudgetExceeded(message)) => {
            Some(SemcastError::BudgetExceeded(message.clone()))
        }
        _ => None,
    })
}

/// A model charging one statement's [`CallBudget`]. Forwards everything
/// that names or shapes the model, so cache keys and vectors are unchanged.
#[derive(Debug)]
pub struct BudgetedProvider {
    inner: Arc<dyn ModelProvider>,
    budget: Arc<CallBudget>,
    chat_price: Option<(f64, f64)>,
    embed_price: Option<(f64, f64)>,
}

impl BudgetedProvider {
    fn price(&self, price: Option<(f64, f64)>, model: ModelId) -> Result<(f64, f64)> {
        match (price, self.budget.caps.max_cost_usd) {
            (Some(price), _) => Ok(price),
            (None, None) => Ok((0.0, 0.0)),
            (None, Some(_)) => Err(unpriced_error(&model)),
        }
    }

    async fn embed_with(&self, texts: Vec<String>, queries: bool) -> Result<Vec<Embedding>> {
        let price = self.price(self.embed_price, self.inner.embed_id())?;
        let tokens = texts.iter().map(String::len).sum::<usize>() / CHARS_PER_TOKEN;
        let estimate = usd(tokens, 0, price);
        self.budget.reserve(estimate)?;
        let result = if queries {
            self.inner.embed_queries(texts).await
        } else {
            self.inner.embed(texts).await
        };
        self.budget.settle(estimate, estimate, true);
        result
    }
}

#[async_trait]
impl ModelProvider for BudgetedProvider {
    fn id(&self) -> ModelId {
        self.inner.id()
    }

    async fn complete(&self, requests: Vec<CompletionRequest>) -> Vec<Result<Completion>> {
        let price = match self.price(self.chat_price, self.inner.id()) {
            Ok(price) => price,
            Err(error) => {
                let message = error.to_string();
                return requests
                    .iter()
                    .map(|_| Err(SemcastError::BudgetExceeded(message.clone())))
                    .collect();
            }
        };
        // Reserve the whole batch first: what fits goes out, the rest is
        // refused without being sent.
        let mut results: Vec<Option<Result<Completion>>> = Vec::with_capacity(requests.len());
        let mut sending = Vec::new();
        let mut estimates = Vec::new();
        for request in requests {
            let tokens_in = (request.system.len() + request.input.len()) / CHARS_PER_TOKEN;
            let estimate = usd(tokens_in, request.max_tokens, price);
            match self.budget.reserve(estimate) {
                Ok(()) => {
                    results.push(None);
                    sending.push(request);
                    estimates.push(estimate);
                }
                Err(error) => results.push(Some(Err(error))),
            }
        }
        let mut answers = if sending.is_empty() {
            Vec::new()
        } else {
            self.inner.complete(sending).await
        }
        .into_iter();
        let mut estimates = estimates.into_iter();
        for slot in results.iter_mut().filter(|slot| slot.is_none()) {
            let estimate = estimates.next().unwrap_or(0.0);
            let answer = answers.next().unwrap_or_else(|| {
                Err(SemcastError::Model(format!(
                    "{} returned too few results",
                    self.inner.id()
                )))
            });
            match &answer {
                Ok(completion) => self.budget.settle(
                    estimate,
                    usd(completion.input_tokens, completion.output_tokens, price),
                    !completion.merged,
                ),
                Err(SemcastError::MergedModel(_)) => self.budget.settle(estimate, 0.0, false),
                // Sent and failed: no tokens reported, so the estimate stands.
                Err(_) => self.budget.settle(estimate, estimate, true),
            }
            *slot = Some(answer);
        }
        results.into_iter().flatten().collect()
    }

    async fn embed(&self, texts: Vec<String>) -> Result<Vec<Embedding>> {
        self.embed_with(texts, false).await
    }

    fn embed_id(&self) -> ModelId {
        self.inner.embed_id()
    }

    fn embeds(&self) -> bool {
        self.inner.embeds()
    }

    async fn embed_queries(&self, texts: Vec<String>) -> Result<Vec<Embedding>> {
        self.embed_with(texts, true).await
    }

    fn embed_batch_size(&self) -> usize {
        self.inner.embed_batch_size()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MockModel;

    fn ask(input: &str) -> CompletionRequest {
        CompletionRequest {
            system: "Answer yes or no.".to_owned(),
            input: input.to_owned(),
            max_tokens: 4,
            schema: None,
            logprobs: false,
            decision: None,
        }
    }

    #[tokio::test]
    async fn sends_up_to_the_call_cap_and_refuses_the_rest() {
        let mock = Arc::new(MockModel::default());
        let budget = Arc::new(CallBudget::new(QueryCaps {
            max_calls: Some(2),
            max_cost_usd: None,
        }));
        let model = budget.wrap(mock.clone(), true, false).unwrap();
        let answers = model.complete(vec![ask("a"), ask("b"), ask("c")]).await;
        assert_eq!(mock.completion_calls(), 2);
        assert!(answers[0].is_ok() && answers[1].is_ok());
        assert!(matches!(answers[2], Err(SemcastError::BudgetExceeded(_))));
        assert!(budget_error(&answers).is_some());
        assert!(model.embed(vec!["x".to_owned()]).await.is_err());
        assert_eq!(mock.embed_calls(), 0);
        assert_eq!(budget.usage().calls, 2);
    }

    #[tokio::test]
    async fn merged_requests_are_free() {
        let mock: Arc<dyn ModelProvider> = Arc::new(MockModel::default());
        let scheduler: Arc<dyn ModelProvider> = Arc::new(crate::model::Scheduler::new(mock, 8));
        let budget = Arc::new(CallBudget::new(QueryCaps {
            max_calls: Some(5),
            max_cost_usd: None,
        }));
        let model = budget.wrap(scheduler, true, false).unwrap();
        let answers = model.complete(vec![ask("same"), ask("same")]).await;
        assert!(answers.iter().all(Result::is_ok));
        let merged = answers
            .iter()
            .filter(|a| a.as_ref().unwrap().merged)
            .count();
        assert_eq!(budget.usage().calls, 2 - merged as u64);
    }

    #[test]
    fn a_cost_cap_over_an_unpriced_model_is_refused() {
        let budget = Arc::new(CallBudget::new(QueryCaps {
            max_calls: None,
            max_cost_usd: Some(1.0),
        }));
        let error = budget
            .wrap(Arc::new(MockModel::default()), true, false)
            .unwrap_err();
        assert!(error.to_string().contains("list price for mock"), "{error}");
    }

    #[tokio::test]
    async fn a_cost_cap_stops_before_passing_the_cap() {
        let mock = Arc::new(MockModel::default().with_id("anthropic/claude-haiku-4-5"));
        // Each request: ~(17 + 4000)/4 ≈ 1004 tokens in at $1/M ≈ $0.001.
        let budget = Arc::new(CallBudget::new(QueryCaps {
            max_calls: None,
            max_cost_usd: Some(0.0025),
        }));
        let model = budget.wrap(mock.clone(), true, false).unwrap();
        let text = "x".repeat(4000);
        let answers = model
            .complete(vec![ask(&text), ask(&text), ask(&text)])
            .await;
        assert_eq!(mock.completion_calls(), 2);
        assert!(matches!(answers[2], Err(SemcastError::BudgetExceeded(_))));
        assert!(budget.usage().cost_usd <= 0.0025);
    }

    #[test]
    fn a_chain_is_capped_at_its_dearest_member() {
        let id = |s: &str| ModelId(s.to_owned());
        assert_eq!(
            chain_price(&id("ollama/gemma+anthropic/claude-haiku-4-5")),
            Some((1.0, 5.0))
        );
        assert_eq!(chain_price(&id("ollama/gemma")), Some((0.0, 0.0)));
        assert_eq!(chain_price(&id("anthropic/claude-haiku-4-5+mock")), None);
    }

    #[test]
    fn dollars_keep_sub_cent_caps() {
        assert_eq!(dollars(0.5), "0.50");
        assert_eq!(dollars(5.0), "5.00");
        assert_eq!(dollars(0.005), "0.0050");
    }
}
