//! The semantic join — `JOIN b ON a.x MEANS b.y [FOR 'p'] [AT MOST n]`,
//! one yes/no call per candidate pair.
//!
//! Which pairs are candidates is the whole cost question:
//!
//! - **every pair**, when the distinct texts' cross product fits the
//!   session's `max_join_pairs` guard (and no `AT MOST` narrows it);
//! - **top-k blocking** otherwise: both sides' document vectors
//!   ([`DocVectors`] — an index over either column, else the session
//!   embedder, vectors stored for the next query), and each left text is
//!   asked only about its `k` nearest right texts by cosine (`k` from
//!   `AT MOST`, default [`DEFAULT_AT_MOST`]). A text with no vector (an index
//!   gap whose embedding failed) is paired exhaustively rather than dropped.
//!   Over the guard with no embedder, the join is refused rather than run as
//!   an enormous cross product.
//!
//! The join's other conditions drop candidate pairs before any call. Then
//! the store answers what it can ([`crate::semir::pair_answer_key`], one
//! read for every pair), and the model the rest. A pair asked once is free
//! in every later join. Rows fail, queries don't: a pair the model fails on
//! is no match, counted in `pairs_failed`.
//!
//! Blocking: the operator reads both inputs to the end, then emits. Texts are
//! asked about once per distinct pair, however many rows repeat them.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, UInt32Array};
use datafusion::arrow::compute::{cast, concat_batches, take};
use datafusion::arrow::datatypes::{DataType, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::stats::Precision;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{Distribution, EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
};
use futures::TryStreamExt;

use crate::cache::{CacheKey, CachedValue, SemanticCache};
use crate::index::doc_hash;
use crate::model::{CompletionRequest, Embedding, ModelId, ModelProvider};
use crate::physical::doc_vectors::{DocVectors, VectorCounts};
use crate::physical::verify::{VERIFY_MAX_TOKENS, cache_verdict, merged_calls, parse_verdict};

/// Version of the synthesized pair prompt. Part of every pair's answer key:
/// bump it when [`synthesize_match_prompt`] or [`pair_input`] changes.
pub const MATCH_PROMPT_VERSION: &str = "match-v1";

/// The default guard: a join whose distinct text pairs number more than
/// this blocks by embedding instead of asking every pair.
pub const DEFAULT_MAX_JOIN_PAIRS: usize = 10_000;

/// Candidates per left text when the guard forces blocking and the query
/// gave no `AT MOST`.
pub const DEFAULT_AT_MOST: usize = 5;

/// Pairs per `complete` call: progress moves between them.
const PAIRS_PER_WAVE: usize = 1024;

/// The instruction the model sees for each pair. Users never write this.
pub fn synthesize_match_prompt(instruction: &str) -> String {
    format!(
        "You are comparing two items, A and B. \
         Answer with exactly one word: yes or no.\n\n\
         Relation: {instruction}\n\n\
         Does the relation hold between A and B?"
    )
}

/// The input sent for one ordered pair.
pub fn pair_input(left: &str, right: &str) -> String {
    format!("A: {left}\nB: {right}")
}

/// Which pairs a join asks about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Exhaustive,
    TopK(usize),
}

/// Inner semantic join of two inputs; output is the left input's columns,
/// then the right's, for every row pair whose texts the model matched.
#[derive(Debug)]
pub struct SemJoinExec {
    left: Arc<dyn ExecutionPlan>,
    right: Arc<dyn ExecutionPlan>,
    left_text: Arc<dyn PhysicalExpr>,
    right_text: Arc<dyn PhysicalExpr>,
    /// The join's other conditions, over the output schema.
    residual: Option<Arc<dyn PhysicalExpr>>,
    instruction: String,
    at_most: Option<usize>,
    max_pairs: usize,
    /// Where vectors for blocking come from; `None`: no embedder.
    vectors: Option<DocVectors>,
    model: Arc<dyn ModelProvider>,
    cache: Arc<dyn SemanticCache>,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl SemJoinExec {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        left_text: Arc<dyn PhysicalExpr>,
        right_text: Arc<dyn PhysicalExpr>,
        residual: Option<Arc<dyn PhysicalExpr>>,
        instruction: impl Into<String>,
        at_most: Option<usize>,
        max_pairs: usize,
        vectors: Option<DocVectors>,
        model: Arc<dyn ModelProvider>,
        cache: Arc<dyn SemanticCache>,
    ) -> Self {
        let fields: Vec<_> = left
            .schema()
            .fields()
            .iter()
            .chain(right.schema().fields().iter())
            .cloned()
            .collect();
        let schema = Arc::new(Schema::new(fields));
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Self {
            left,
            right,
            left_text,
            right_text,
            residual,
            instruction: crate::semir::normalize_instruction(&instruction.into()),
            at_most,
            max_pairs,
            vectors,
            model,
            cache,
            schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    fn mode(&self, left: usize, right: usize) -> Result<Mode> {
        choose_mode(
            self.at_most,
            self.max_pairs,
            self.vectors.is_some(),
            left,
            right,
        )
    }
}

/// The mode for `left` × `right` distinct texts, or why the join is refused.
fn choose_mode(
    at_most: Option<usize>,
    max_pairs: usize,
    has_vectors: bool,
    left: usize,
    right: usize,
) -> Result<Mode> {
    let pairs = left.saturating_mul(right);
    let k = match at_most {
        Some(k) => k,
        None if pairs <= max_pairs => return Ok(Mode::Exhaustive),
        None => DEFAULT_AT_MOST,
    };
    // Every right text is among the k nearest anyway.
    if right <= k {
        return Ok(Mode::Exhaustive);
    }
    if !has_vectors {
        return Err(DataFusionError::Execution(match at_most {
            Some(k) => format!(
                "semantic join: AT MOST {k} picks each left row's nearest right rows by \
                 embedding, and this session has no embedder. Configure one, or drop \
                 AT MOST to ask every pair (up to max_join_pairs, {max_pairs})"
            ),
            None => format!(
                "semantic join: {left} × {right} = {pairs} distinct text pairs exceeds \
                 max_join_pairs ({max_pairs}), and with no embedder there is no way to pick \
                 candidates. Raise max_join_pairs, narrow the inputs, or configure an \
                 embedder so AT MOST n can block"
            ),
        }));
    }
    Ok(Mode::TopK(k))
}

impl DisplayAs for SemJoinExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "SemJoinExec: MEANS FOR '{}' model={}",
            self.instruction,
            self.model.id()
        )?;
        let rows = |plan: &Arc<dyn ExecutionPlan>| match plan
            .partition_statistics(None)
            .map(|s| s.num_rows)
        {
            Ok(Precision::Exact(rows)) => Some((rows, true)),
            Ok(Precision::Inexact(rows)) => Some((rows, false)),
            _ => None,
        };
        let embed = || {
            self.vectors
                .as_ref()
                .map_or("none".to_owned(), |v| v.embed_model_id().to_string())
        };
        match (rows(&self.left), rows(&self.right)) {
            (Some((l, l_exact)), Some((r, r_exact))) => {
                let bound = if l_exact && r_exact { "≤" } else { "~" };
                match self.mode(l, r) {
                    Ok(Mode::Exhaustive) => write!(
                        f,
                        " mode=exhaustive   {bound}{} model calls",
                        l.saturating_mul(r)
                    ),
                    Ok(Mode::TopK(k)) => write!(
                        f,
                        " mode=top-{k} embed_model={}   {bound}{} model calls",
                        embed(),
                        l.saturating_mul(k)
                    ),
                    Err(_) => write!(
                        f,
                        " mode=refused ({l} × {r} pairs over max_join_pairs {}, no embedder)",
                        self.max_pairs
                    ),
                }
            }
            _ => match self.at_most {
                Some(k) => write!(
                    f,
                    " mode=top-{k} embed_model={}   model calls unknown",
                    embed()
                ),
                None => write!(
                    f,
                    " mode=exhaustive up to {} pairs, else top-{DEFAULT_AT_MOST}   model calls unknown",
                    self.max_pairs
                ),
            },
        }
    }
}

impl ExecutionPlan for SemJoinExec {
    fn name(&self) -> &str {
        "SemJoinExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.left, &self.right]
    }

    /// Candidates span each whole input.
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::SinglePartition, Distribution::SinglePartition]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [left, right] = children.as_slice() else {
            return Err(DataFusionError::Internal(
                "SemJoinExec takes two children".to_owned(),
            ));
        };
        Ok(Arc::new(Self::new(
            Arc::clone(left),
            Arc::clone(right),
            Arc::clone(&self.left_text),
            Arc::clone(&self.right_text),
            self.residual.clone(),
            self.instruction.clone(),
            self.at_most,
            self.max_pairs,
            self.vectors.clone(),
            Arc::clone(&self.model),
            Arc::clone(&self.cache),
        )))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let left = self.left.execute(0, Arc::clone(&context))?;
        let right = self.right.execute(0, Arc::clone(&context))?;
        let counter =
            |name: &'static str| MetricBuilder::new(&self.metrics).counter(name, partition);
        let joiner = Joiner {
            left_text: Arc::clone(&self.left_text),
            right_text: Arc::clone(&self.right_text),
            residual: self.residual.clone(),
            prompt: synthesize_match_prompt(&self.instruction),
            instruction: self.instruction.clone(),
            model_id: self.model.id(),
            model: Arc::clone(&self.model),
            cache: Arc::clone(&self.cache),
            vectors: self.vectors.clone(),
            schema: Arc::clone(&self.schema),
            batch_size: context.session_config().batch_size(),
            model_calls: counter("model_calls"),
            model_calls_merged: counter("model_calls_merged"),
            cache_hits: counter("cache_hits"),
            pairs_considered: counter("pairs_considered"),
            pairs_blocked: counter("pairs_blocked"),
            pairs_failed: counter("pairs_failed"),
            counts: VectorCounts::new(&self.metrics, partition),
        };
        let (at_most, max_pairs, has_vectors) =
            (self.at_most, self.max_pairs, self.vectors.is_some());
        let mode = move |l: usize, r: usize| choose_mode(at_most, max_pairs, has_vectors, l, r);
        let schema = Arc::clone(&self.schema);
        let stream = futures::stream::once(async move { joiner.run(left, right, mode).await })
            .map_ok(|batches| futures::stream::iter(batches.into_iter().map(Ok)))
            .try_flatten();
        let output = Box::pin(RecordBatchStreamAdapter::new(schema, stream));
        Ok(crate::physical::trace::trace_stage(
            "SemJoinExec",
            partition,
            output,
        ))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

/// One side of the join, read to the end.
struct Side {
    batch: RecordBatch,
    /// Distinct non-NULL texts, first-seen order.
    texts: Vec<String>,
    /// The rows holding each text.
    rows: Vec<Vec<u32>>,
}

impl Side {
    async fn read(
        mut input: SendableRecordBatchStream,
        text: &Arc<dyn PhysicalExpr>,
    ) -> Result<Self> {
        let schema = input.schema();
        let mut batches = Vec::new();
        while let Some(batch) = input.try_next().await? {
            batches.push(batch);
        }
        let batch = concat_batches(&schema, &batches)?;
        let values = text.evaluate(&batch)?.into_array(batch.num_rows())?;
        let values = cast(&values, &DataType::Utf8)?;
        let values = values.as_string::<i32>();
        let mut texts = Vec::new();
        let mut rows: Vec<Vec<u32>> = Vec::new();
        let mut seen: HashMap<&str, usize> = HashMap::new();
        for row in 0..values.len() {
            // A NULL text matches nothing and costs nothing.
            if !values.is_valid(row) {
                continue;
            }
            let value = values.value(row);
            let id = *seen.entry(value).or_insert_with(|| {
                texts.push(value.to_owned());
                rows.push(Vec::new());
                texts.len() - 1
            });
            rows[id].push(row as u32);
        }
        Ok(Self { batch, texts, rows })
    }
}

/// Everything the output stream needs.
struct Joiner {
    left_text: Arc<dyn PhysicalExpr>,
    right_text: Arc<dyn PhysicalExpr>,
    residual: Option<Arc<dyn PhysicalExpr>>,
    instruction: String,
    prompt: String,
    model_id: ModelId,
    model: Arc<dyn ModelProvider>,
    cache: Arc<dyn SemanticCache>,
    vectors: Option<DocVectors>,
    schema: SchemaRef,
    batch_size: usize,
    model_calls: Count,
    model_calls_merged: Count,
    cache_hits: Count,
    /// Distinct text pairs decided, by the store or a call.
    pairs_considered: Count,
    /// Distinct text pairs never asked: outside the top-k, or dropped by
    /// the join's other conditions.
    pairs_blocked: Count,
    /// Pairs the model failed on: no match.
    pairs_failed: Count,
    counts: VectorCounts,
}

impl Joiner {
    async fn run(
        self,
        left: SendableRecordBatchStream,
        right: SendableRecordBatchStream,
        mode: impl Fn(usize, usize) -> Result<Mode>,
    ) -> Result<Vec<RecordBatch>> {
        let left = Side::read(left, &self.left_text).await?;
        let right = Side::read(right, &self.right_text).await?;
        if left.texts.is_empty() || right.texts.is_empty() {
            return Ok(vec![]);
        }
        let total = left.texts.len() * right.texts.len();
        let candidates = match mode(left.texts.len(), right.texts.len())? {
            Mode::Exhaustive => (0..left.texts.len())
                .flat_map(|l| (0..right.texts.len()).map(move |r| (l, r)))
                .collect(),
            Mode::TopK(k) => self.top_k(&left, &right, k).await?,
        };
        // Every row pair of every candidate text pair, in output order.
        let mut row_pairs: Vec<(u32, u32, usize)> = Vec::new();
        for (pair, &(l, r)) in candidates.iter().enumerate() {
            for &lrow in &left.rows[l] {
                for &rrow in &right.rows[r] {
                    row_pairs.push((lrow, rrow, pair));
                }
            }
        }
        row_pairs.sort_unstable();
        // The join's other conditions, before any call.
        if let Some(residual) = &self.residual {
            let mut kept = Vec::with_capacity(row_pairs.len());
            for chunk in row_pairs.chunks(self.batch_size.max(1)) {
                let batch = self.assemble(&left, &right, chunk)?;
                let mask = residual.evaluate(&batch)?.into_array(batch.num_rows())?;
                let mask = mask.as_boolean();
                for (i, row_pair) in chunk.iter().enumerate() {
                    if mask.is_valid(i) && mask.value(i) {
                        kept.push(*row_pair);
                    }
                }
            }
            row_pairs = kept;
        }
        let mut needed: Vec<usize> = row_pairs.iter().map(|&(_, _, pair)| pair).collect();
        needed.sort_unstable();
        needed.dedup();
        self.pairs_blocked.add(total - needed.len());
        self.pairs_considered.add(needed.len());
        let verdicts = self.decide(&left, &right, &candidates, &needed).await;
        let matched: Vec<(u32, u32, usize)> = row_pairs
            .into_iter()
            .filter(|(_, _, pair)| verdicts.get(pair).copied().unwrap_or(false))
            .collect();
        matched
            .chunks(self.batch_size.max(1))
            .map(|chunk| self.assemble(&left, &right, chunk))
            .collect()
    }

    /// Each left text's `k` nearest right texts by cosine. A text with no
    /// vector is paired with every text of the other side.
    async fn top_k(&self, left: &Side, right: &Side, k: usize) -> Result<Vec<(usize, usize)>> {
        let vectors = self
            .vectors
            .as_ref()
            .expect("top-k is chosen only with vectors");
        let mut hashes = Vec::new();
        let mut texts: HashMap<u64, String> = HashMap::new();
        let mut rows: HashMap<u64, usize> = HashMap::new();
        for side in [left, right] {
            for (text, side_rows) in side.texts.iter().zip(&side.rows) {
                let hash = doc_hash(text);
                *rows.entry(hash).or_default() += side_rows.len();
                if texts.insert(hash, text.clone()).is_none() {
                    hashes.push(hash);
                }
            }
        }
        let built = vectors
            .for_documents(&hashes, &texts, &rows, &self.counts, "semantic join")
            .await?;
        let vector_of = |text: &str| built.get(&doc_hash(text));
        let right_vectors: Vec<Option<&Embedding>> =
            right.texts.iter().map(|t| vector_of(t)).collect();
        let mut candidates = Vec::new();
        for (l, text) in left.texts.iter().enumerate() {
            let Some(query) = vector_of(text) else {
                // An index gap degrades, never drops.
                candidates.extend((0..right.texts.len()).map(|r| (l, r)));
                continue;
            };
            let mut scored: Vec<(f32, usize)> = Vec::new();
            for (r, vector) in right_vectors.iter().enumerate() {
                match vector {
                    Some(vector) => scored.push((cosine(query, vector), r)),
                    None => candidates.push((l, r)),
                }
            }
            // Best first; ties by position, so a run is reproducible.
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            candidates.extend(scored.into_iter().take(k).map(|(_, r)| (l, r)));
        }
        candidates.sort_unstable();
        Ok(candidates)
    }

    /// The verdict for every `needed` candidate: the store's, else the
    /// model's. A failed pair is absent, which reads as no match.
    async fn decide(
        &self,
        left: &Side,
        right: &Side,
        candidates: &[(usize, usize)],
        needed: &[usize],
    ) -> HashMap<usize, bool> {
        let keys: Vec<CacheKey> = needed
            .iter()
            .map(|&pair| {
                let (l, r) = candidates[pair];
                crate::semir::pair_answer_key(
                    &self.instruction,
                    &left.texts[l],
                    &right.texts[r],
                    &self.model_id,
                    MATCH_PROMPT_VERSION,
                )
            })
            .collect();
        let stored = self.cache.get_many(&keys);
        let mut verdicts = HashMap::with_capacity(needed.len());
        let mut asks: Vec<(usize, CacheKey)> = Vec::new();
        for ((&pair, key), stored) in needed.iter().zip(keys).zip(stored) {
            match stored {
                Some(CachedValue::Value(verdict)) => {
                    self.cache_hits.add(1);
                    verdicts.insert(pair, verdict == "yes");
                }
                _ => asks.push((pair, key)),
            }
        }
        for wave in asks.chunks(PAIRS_PER_WAVE) {
            let requests: Vec<CompletionRequest> = wave
                .iter()
                .map(|(pair, _)| {
                    let (l, r) = candidates[*pair];
                    CompletionRequest {
                        system: self.prompt.clone(),
                        input: pair_input(&left.texts[l], &right.texts[r]),
                        max_tokens: VERIFY_MAX_TOKENS,
                        schema: None,
                        logprobs: true,
                    }
                })
                .collect();
            // Counted as sent, so progress shows calls while they run.
            self.model_calls.add(requests.len());
            let answers = self.model.complete(requests).await;
            self.model_calls_merged.add(merged_calls(&answers));
            for ((pair, key), answer) in wave.iter().zip(answers) {
                match answer.map(|c| (parse_verdict(&c.text), c.yes_probability)) {
                    Ok((Some(matched), yes_probability)) => {
                        cache_verdict(self.cache.as_ref(), key.clone(), matched, yes_probability);
                        verdicts.insert(*pair, matched);
                    }
                    // Rows fail, queries don't: no match, counted.
                    Ok((None, _)) | Err(_) => self.pairs_failed.add(1),
                }
            }
        }
        verdicts
    }

    /// The output rows for `row_pairs`: the left row's columns, then the
    /// right's.
    fn assemble(
        &self,
        left: &Side,
        right: &Side,
        row_pairs: &[(u32, u32, usize)],
    ) -> Result<RecordBatch> {
        let left_rows = UInt32Array::from_iter_values(row_pairs.iter().map(|p| p.0));
        let right_rows = UInt32Array::from_iter_values(row_pairs.iter().map(|p| p.1));
        let mut columns: Vec<ArrayRef> = Vec::with_capacity(self.schema.fields().len());
        for column in left.batch.columns() {
            columns.push(take(column.as_ref(), &left_rows, None)?);
        }
        for column in right.batch.columns() {
            columns.push(take(column.as_ref(), &right_rows, None)?);
        }
        Ok(RecordBatch::try_new_with_options(
            Arc::clone(&self.schema),
            columns,
            &datafusion::arrow::record_batch::RecordBatchOptions::new()
                .with_row_count(Some(row_pairs.len())),
        )?)
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let denominator = norm(a) * norm(b);
    if denominator == 0.0 {
        0.0
    } else {
        dot / denominator
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pair_prompt_names_the_relation() {
        let prompt = synthesize_match_prompt("B answers A");
        assert!(prompt.contains("Relation: B answers A"), "{prompt}");
        assert_eq!(pair_input("x", "y"), "A: x\nB: y");
    }

    #[test]
    fn cosine_of_parallel_and_zero_vectors() {
        assert!((cosine(&[1.0, 0.0], &[2.0, 0.0]) - 1.0).abs() < 1e-6);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
    }
}
