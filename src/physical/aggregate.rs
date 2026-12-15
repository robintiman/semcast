//! The semantic aggregate stage — one question per group (`sem_agg`).
//!
//! Its input is an ordinary aggregate's output, each `sem_agg` column a list
//! of its group's texts (`ARRAY_AGG`). Per group and call it asks
//! `ASK(group, instruction, TEXT)` and replaces the list with the answer.
//! Streaming: each output batch needs only its own groups.
//!
//! The answer is keyed by the group's members ([`semir::members_digest`] of
//! each text's digest): the same set of texts, in any order, is a store hit;
//! one row more or less asks again. NULL texts are skipped; a group with
//! none is NULL without a call.
//!
//! A group too big for one call (the session's character budget,
//! [`DEFAULT_AGG_CHAR_BUDGET`] unless set) is map-reduced. Members, sorted
//! by digest, are packed into parts under the budget; each part's answer is
//! a *partial*, stored under its own members; a reduce call combines the
//! partials, repacking and recursing while they still don't fit. Part
//! boundaries fall on content (an anchor digest once a part is half full),
//! so a new row reshapes only the part it lands in: appending to a big group
//! costs that part's partial and the reduce, the other partials are store
//! hits. A text longer than half the budget is truncated, so any two fit in
//! one call and every level at least halves the count. The budget is counted
//! in UTF-8 bytes (`str::len`), never fewer than characters, so it errs on
//! the side of fitting.
//!
//! A whole group's answer is keyed by its members alone, however it was
//! computed (one call or a map-reduce, under any budget); partials are keyed
//! by the budget too ([`semir::aggregate_answer_key`]).
//!
//! Memory: `ARRAY_AGG` materializes every text of a group before the first
//! call, so a group's texts must fit in memory (the session memory limit
//! applies to the gather like any aggregate state).
//!
//! Rows fail, queries don't: a group whose call fails is NULL, counted in
//! `groups_failed`, and nothing failed is stored, so the next run retries.
//!
//! [`semir::members_digest`]: crate::semir::members_digest
//! [`semir::aggregate_answer_key`]: crate::semir::aggregate_answer_key

use std::fmt;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, StringArray, StringBuilder};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::Statistics;
use datafusion::common::stats::Precision;
use datafusion::error::Result;
use datafusion::execution::TaskContext;
use datafusion::physical_expr::EquivalenceProperties;
use datafusion::physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
};
use futures::TryStreamExt;

use crate::cache::{CacheKey, CachedValue, SemanticCache};
use crate::model::{CompletionRequest, ModelId, ModelProvider};
use crate::physical::errors::{DEFAULT_MAX_ERROR_RATIO, ErrorTally};
use crate::semir::{aggregate_answer_key, input_digest, members_digest};

/// Version of the synthesized `sem_agg` prompts. Participates in cache keys:
/// bump it and every stored answer is honestly invalidated.
pub const AGG_PROMPT_VERSION: &str = "agg-v1";

/// Characters of member text one call reads when the provider's context is
/// unknown: about 12k tokens, which every supported chat model holds.
pub const DEFAULT_AGG_CHAR_BUDGET: usize = 48_000;

/// The budget for a model with a context of `tokens`: what is left after the
/// answer ([`AGG_MAX_TOKENS`]) and the instruction prompt, at 2.5 bytes a
/// token — under the ~4 of English prose, so code and non-Latin scripts
/// (fewer bytes a token) still fit. Never below the 12-byte floor
/// [`SemAggregateExec`] applies anyway.
pub fn agg_char_budget_for_context(tokens: usize) -> usize {
    tokens
        .saturating_sub(AGG_MAX_TOKENS + AGG_PROMPT_TOKENS)
        .saturating_mul(5)
        / 2
}

/// Enough for a paragraph-long answer.
const AGG_MAX_TOKENS: usize = 512;

/// Room for the synthesized prompt around the members: about 100 tokens of
/// boilerplate plus a long instruction.
const AGG_PROMPT_TOKENS: usize = 256;

/// Separates the texts one call reads.
const MEMBER_SEPARATOR: &str = "\n---\n";

/// A part ends at a member whose digest is divisible by this, once at least
/// half full: boundaries follow content, not position.
const ANCHOR: u128 = 4;

/// Which of the three prompts a call uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// The whole group, in one call.
    Whole,
    /// One part of the group's texts.
    Part,
    /// Answers about parts, combined into the answer for the group they
    /// cover (`final` when that is the whole group).
    Reduce { last: bool },
}

/// The instruction the model sees. Users write only `instruction`.
pub fn synthesize_agg_prompt(instruction: &str) -> String {
    prompt(instruction, Step::Whole)
}

fn prompt(instruction: &str, step: Step) -> String {
    let what = match step {
        Step::Whole => "You are given a group of documents, separated by `---`. \
             Follow the instruction for the group as a whole."
            .to_owned(),
        Step::Part => "You are given one part of a larger group of documents, separated \
             by `---`. Follow the instruction for this part; a later step combines \
             your answer with the other parts', so keep what it needs (counts, \
             recurring points)."
            .to_owned(),
        Step::Reduce { last } => format!(
            "You are given answers to the instruction, each about one part of a group \
             of documents, separated by `---`. Combine them into the answer for {}.",
            if last {
                "the whole group"
            } else {
                "all of these parts together; a later step combines it further, so keep \
                 what it needs (counts, recurring points)"
            }
        ),
    };
    format!("{what}\n\nInstruction: {instruction}\n\nReply with the answer only.")
}

/// One `sem_agg` call as planned: which input column holds its groups.
#[derive(Debug, Clone)]
pub struct AggCall {
    pub column: usize,
    pub instruction: String,
}

/// Replaces each call's list column with the answer about that group.
#[derive(Debug)]
pub struct SemAggregateExec {
    input: Arc<dyn ExecutionPlan>,
    calls: Vec<AggCall>,
    char_budget: usize,
    model: Arc<dyn ModelProvider>,
    cache: Arc<dyn SemanticCache>,
    /// Failed calls, judged against the max error ratio.
    errors: Arc<ErrorTally>,
    output_schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl SemAggregateExec {
    pub fn new(
        input: Arc<dyn ExecutionPlan>,
        calls: Vec<AggCall>,
        char_budget: usize,
        model: Arc<dyn ModelProvider>,
        cache: Arc<dyn SemanticCache>,
    ) -> Result<Self> {
        let fields = input
            .schema()
            .fields()
            .iter()
            .enumerate()
            .map(|(i, field)| {
                if calls.iter().any(|call| call.column == i) {
                    Arc::new(Field::new(field.name(), DataType::Utf8, true))
                } else {
                    Arc::clone(field)
                }
            })
            .collect::<Vec<_>>();
        let output_schema = Arc::new(Schema::new(fields));
        let input_properties = input.properties();
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&output_schema)),
            // Row for row: the group columns, and so the partitioning, stay.
            input_properties.output_partitioning().clone(),
            input_properties.emission_type,
            input_properties.boundedness,
        ));
        Ok(Self {
            input,
            calls,
            // Two texts must always fit one call (see the module docs).
            char_budget: char_budget.max(2 * MEMBER_SEPARATOR.len() + 2),
            model,
            cache,
            errors: Arc::new(ErrorTally::new("SemAggregateExec", DEFAULT_MAX_ERROR_RATIO)),
            output_schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// Fail the statement once more than `ratio` of the calls asked fail
    /// ([`crate::physical::errors`]).
    pub fn with_max_error_ratio(mut self, ratio: f64) -> Self {
        self.errors = Arc::new(ErrorTally::new("SemAggregateExec", ratio));
        self
    }
}

impl DisplayAs for SemAggregateExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "SemAggregateExec:")?;
        for (i, call) in self.calls.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}sem_agg('{}')", call.instruction)?;
        }
        write!(f, " model={}", self.model.id())?;
        let groups = self
            .input
            .partition_statistics(None)
            .ok()
            .and_then(|s| match s.num_rows {
                Precision::Exact(rows) | Precision::Inexact(rows) => Some(rows),
                Precision::Absent => None,
            });
        match groups {
            Some(groups) => write!(
                f,
                "   ≈{} model calls (1 per group per sem_agg)",
                groups * self.calls.len()
            )?,
            None => write!(f, "   1 model call per group per sem_agg")?,
        }
        write!(
            f,
            ", plus partials for groups over {} chars",
            self.char_budget
        )
    }
}

impl ExecutionPlan for SemAggregateExec {
    fn name(&self) -> &str {
        "SemAggregateExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(
            Self::new(
                Arc::clone(&children[0]),
                self.calls.clone(),
                self.char_budget,
                Arc::clone(&self.model),
                Arc::clone(&self.cache),
            )?
            .with_max_error_ratio(self.errors.max_ratio()),
        ))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let counter =
            |name: &'static str| MetricBuilder::new(&self.metrics).counter(name, partition);
        let asker = Arc::new(Asker {
            calls: self.calls.clone(),
            char_budget: self.char_budget,
            model_id: self.model.id(),
            model: Arc::clone(&self.model),
            cache: Arc::clone(&self.cache),
            errors: Arc::clone(&self.errors),
            output_schema: Arc::clone(&self.output_schema),
            groups: counter("groups"),
            groups_failed: counter("groups_failed"),
            model_calls: counter("model_calls"),
            model_calls_merged: counter("model_calls_merged"),
            cache_hits: counter("cache_hits"),
            partials: counter("partials"),
        });
        let stream = input.and_then(move |batch| {
            let asker = Arc::clone(&asker);
            async move { asker.answer_batch(batch).await }
        });
        let output = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.output_schema),
            stream,
        ));
        Ok(crate::physical::trace::trace_stage(
            "SemAggregateExec",
            partition,
            output,
        ))
    }

    /// One output row per input row.
    fn partition_statistics(&self, partition: Option<usize>) -> Result<Arc<Statistics>> {
        let input_rows = self.input.partition_statistics(partition)?.num_rows;
        let mut statistics = Statistics::new_unknown(&self.output_schema);
        statistics.num_rows = input_rows;
        Ok(Arc::new(statistics))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

/// One text to read: a group member, or an answer about a part.
#[derive(Debug, Clone)]
struct Item {
    /// A member's [`input_digest`], or the [`members_digest`] of the part an
    /// answer covers.
    digest: u128,
    text: String,
}

struct Asker {
    calls: Vec<AggCall>,
    char_budget: usize,
    model_id: ModelId,
    model: Arc<dyn ModelProvider>,
    cache: Arc<dyn SemanticCache>,
    errors: Arc<ErrorTally>,
    output_schema: SchemaRef,
    /// Groups with at least one text, asked or read from the store.
    groups: Count,
    groups_failed: Count,
    model_calls: Count,
    /// Of `model_calls`, those the scheduler answered from an identical
    /// request already in flight: no call of their own.
    model_calls_merged: Count,
    /// Answers read from the store, whole-group or partial.
    cache_hits: Count,
    /// Of `model_calls`, those that answered one part of a big group.
    partials: Count,
}

impl Asker {
    async fn answer_batch(&self, batch: RecordBatch) -> Result<RecordBatch> {
        let mut columns: Vec<ArrayRef> = batch.columns().to_vec();
        let list_type = DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true)));
        for call in &self.calls {
            let lists = cast(batch.column(call.column), &list_type)?;
            let lists = lists.as_list::<i32>();
            let groups = (0..lists.len()).map(|row| {
                let members: Vec<String> = if lists.is_valid(row) {
                    let values = lists.value(row);
                    let values = values
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .expect("list cast to Utf8");
                    values.iter().flatten().map(str::to_owned).collect()
                } else {
                    Vec::new()
                };
                self.answer_group(&call.instruction, members)
            });
            let answers = futures::future::join_all(groups).await;
            let mut builder = StringBuilder::with_capacity(answers.len(), 0);
            for answer in answers {
                builder.append_option(answer?);
            }
            columns[call.column] = Arc::new(builder.finish());
        }
        Ok(RecordBatch::try_new(
            Arc::clone(&self.output_schema),
            columns,
        )?)
    }

    /// The answer about one group, `None` when it has no text or a call
    /// failed; an error when the statement must fail (a budget stop, or
    /// past the max error ratio).
    async fn answer_group(
        &self,
        instruction: &str,
        members: Vec<String>,
    ) -> Result<Option<String>> {
        if members.is_empty() {
            return Ok(None);
        }
        self.groups.add(1);
        let cap = self.char_budget / 2 - MEMBER_SEPARATOR.len();
        let mut items: Vec<Item> = members
            .iter()
            .map(|text| Item {
                digest: input_digest(text),
                text: truncate(text, cap).to_owned(),
            })
            .collect();
        items.sort_by_key(|item| item.digest);
        let digests: Vec<u128> = items.iter().map(|item| item.digest).collect();
        let whole = self.key(instruction, members_digest(&digests), false);
        if let Some(CachedValue::Value(answer)) = self.cache.get(&whole) {
            self.cache_hits.add(1);
            return Ok(Some(answer));
        }
        let mut first = true;
        loop {
            let parts = pack(&items, self.char_budget);
            if parts.len() == 1 {
                let step = if first {
                    Step::Whole
                } else {
                    Step::Reduce { last: true }
                };
                let answer = self.ask(instruction, step, &items, &parts[0]).await?;
                let Some(answer) = answer.into_iter().next().flatten() else {
                    self.groups_failed.add(1);
                    return Ok(None);
                };
                self.cache.put(whole, CachedValue::Value(answer.clone()));
                return Ok(Some(answer));
            }
            let step = if first {
                Step::Part
            } else {
                Step::Reduce { last: false }
            };
            let mut next = Vec::with_capacity(parts.len());
            let mut keys = Vec::with_capacity(parts.len());
            for part in &parts {
                let digests: Vec<u128> = part.iter().map(|&i| items[i].digest).collect();
                let digest = members_digest(&digests);
                keys.push(self.key(instruction, digest, true));
                next.push(Item {
                    digest,
                    text: String::new(),
                });
            }
            let stored = self.cache.get_many(&keys);
            let mut missing = Vec::new();
            for (i, value) in stored.into_iter().enumerate() {
                match value {
                    Some(CachedValue::Value(answer)) => {
                        self.cache_hits.add(1);
                        next[i].text = truncate(&answer, cap).to_owned();
                    }
                    _ => missing.push(i),
                }
            }
            let asked: Vec<&[usize]> = missing.iter().map(|&i| parts[i].as_slice()).collect();
            self.partials.add(asked.len());
            let answers = self.ask_many(instruction, step, &items, &asked).await?;
            let mut failed = false;
            for (&i, answer) in missing.iter().zip(answers) {
                match answer {
                    Some(answer) => {
                        next[i].text = truncate(&answer, cap).to_owned();
                        self.cache.put(keys[i].clone(), CachedValue::Value(answer));
                    }
                    None => failed = true,
                }
            }
            if failed {
                self.groups_failed.add(1);
                return Ok(None);
            }
            items = next;
            first = false;
        }
    }

    async fn ask(
        &self,
        instruction: &str,
        step: Step,
        items: &[Item],
        part: &[usize],
    ) -> Result<Vec<Option<String>>> {
        self.ask_many(instruction, step, items, &[part]).await
    }

    /// One call per part, sent together; `None` where a call failed. A
    /// budget stop, or failures past the max error ratio, fail the
    /// statement.
    async fn ask_many(
        &self,
        instruction: &str,
        step: Step,
        items: &[Item],
        parts: &[&[usize]],
    ) -> Result<Vec<Option<String>>> {
        if parts.is_empty() {
            return Ok(Vec::new());
        }
        let system = prompt(instruction, step);
        let requests: Vec<CompletionRequest> = parts
            .iter()
            .map(|part| CompletionRequest {
                system: system.clone(),
                input: part
                    .iter()
                    .map(|&i| items[i].text.as_str())
                    .collect::<Vec<_>>()
                    .join(MEMBER_SEPARATOR),
                max_tokens: AGG_MAX_TOKENS,
                schema: None,
                logprobs: false,
                decision: None,
            })
            .collect();
        // Counted as sent, so progress shows calls while they run.
        self.model_calls.add(requests.len());
        let completions = self.model.complete(requests).await;
        self.model_calls_merged
            .add(crate::physical::verify::merged_calls(&completions));
        // A budget stop is no failed group: it fails the statement, since a
        // short result would be a wrong one.
        if let Some(error) = crate::model::cap::budget_error(&completions) {
            return Err(error.into());
        }
        let failures: Vec<String> = completions
            .iter()
            .filter_map(|completion| completion.as_ref().err().map(ToString::to_string))
            .collect();
        self.errors.record(completions.len(), failures)?;
        Ok(completions
            .into_iter()
            .map(|completion| match completion {
                Ok(completion) => Some(completion.text.trim().to_owned()),
                Err(error) => {
                    tracing::warn!(target: "semcast::agg", %error, "sem_agg call failed");
                    None
                }
            })
            .collect())
    }

    fn key(&self, instruction: &str, members: u128, partial: bool) -> CacheKey {
        aggregate_answer_key(
            instruction,
            members,
            partial.then_some(self.char_budget),
            &self.model_id,
            AGG_PROMPT_VERSION,
        )
    }
}

/// Split `items`, in order, into parts of at most `budget` characters (with
/// separators). A part ends early at an anchor — a member whose digest is a
/// multiple of [`ANCHOR`] — once it holds two members and half the budget,
/// so a new member moves boundaries only near where it lands.
fn pack(items: &[Item], budget: usize) -> Vec<Vec<usize>> {
    let mut parts = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut size = 0;
    for (i, item) in items.iter().enumerate() {
        let len = item.text.len() + MEMBER_SEPARATOR.len();
        if !current.is_empty() && size + len > budget {
            parts.push(std::mem::take(&mut current));
            size = 0;
        }
        current.push(i);
        size += len;
        if current.len() >= 2 && size >= budget / 2 && item.digest % ANCHOR == 0 {
            parts.push(std::mem::take(&mut current));
            size = 0;
        }
    }
    if !current.is_empty() {
        parts.push(current);
    }
    parts
}

/// At most `max` bytes of `text`, cut on a character boundary.
fn truncate(text: &str, max: usize) -> &str {
    if text.len() <= max {
        return text;
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn items(texts: &[&str]) -> Vec<Item> {
        let mut items: Vec<Item> = texts
            .iter()
            .map(|t| Item {
                digest: input_digest(t),
                text: (*t).to_owned(),
            })
            .collect();
        items.sort_by_key(|item| item.digest);
        items
    }

    #[test]
    fn everything_fits_in_one_part() {
        assert_eq!(pack(&items(&["a", "b", "c"]), 1000).len(), 1);
    }

    #[test]
    fn parts_respect_the_budget_and_keep_every_member() {
        let texts: Vec<String> = (0..40).map(|i| format!("member number {i}")).collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let items = items(&refs);
        let parts = pack(&items, 80);
        assert!(parts.len() > 1);
        let mut seen: Vec<usize> = parts.iter().flatten().copied().collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..40).collect::<Vec<_>>());
        for part in &parts {
            let size: usize = part
                .iter()
                .map(|&i| items[i].text.len() + MEMBER_SEPARATOR.len())
                .sum();
            assert!(size <= 80 || part.len() == 1, "{size}");
        }
        // Every part but the last holds two members, so each level shrinks.
        assert!(parts.len() <= 40_usize.div_ceil(2) + 1);
    }

    #[test]
    fn context_budget_leaves_room_for_prompt_and_answer() {
        // 32k tokens: (32768 - 768) * 2.5 bytes.
        assert_eq!(agg_char_budget_for_context(32_768), 80_000);
        // A context smaller than the reserve leaves nothing (the exec's
        // floor still lets two texts through).
        assert_eq!(agg_char_budget_for_context(512), 0);
    }

    /// Termination: with any budget, even below the floor, and any texts
    /// (multi-byte included), every pack level strictly shrinks.
    #[test]
    fn every_level_shrinks_for_any_budget() {
        for budget in [0, 1, 12, 13, 40, 101] {
            let budget = budget.max(2 * MEMBER_SEPARATOR.len() + 2);
            let cap = budget / 2 - MEMBER_SEPARATOR.len();
            for n in 2..30 {
                let texts: Vec<String> = (0..n).map(|i| "é".repeat(i * 7)).collect();
                let items: Vec<Item> = texts
                    .iter()
                    .map(|t| Item {
                        digest: input_digest(t),
                        text: truncate(t, cap).to_owned(),
                    })
                    .collect();
                let parts = pack(&items, budget);
                assert!(parts.len() < n, "budget {budget}, {n} items: {parts:?}");
            }
        }
    }

    #[test]
    fn truncation_respects_char_boundaries() {
        assert_eq!(truncate("héllo", 2), "h");
        assert_eq!(truncate("hello", 10), "hello");
    }
}
