//! The semantic join — `JOIN b ON a.x MEANS b.y [FOR 'p'] [AT MOST n]`,
//! one yes/no call per candidate pair.
//!
//! Which pairs are candidates is the whole cost question:
//!
//! - **key groups first**: with equality keys (`ON a.k = b.k AND …`), both
//!   inputs are partitioned by key and candidates are only ever chosen
//!   within a group, so a key-matched pair is never lost to a global top-k.
//!   The guard counts the text pairs within groups;
//! - **every pair**, when those fit the session's `max_join_pairs` guard
//!   (and no `AT MOST` narrows it);
//! - **top-k blocking** otherwise, within each group: both sides' document
//!   vectors ([`DocVectors`] — an index over either column, else the
//!   session embedder, vectors stored for the next query), and each left
//!   text is asked only about its `k` nearest right texts by cosine (`k`
//!   from `AT MOST`, default [`DEFAULT_AT_MOST`]). A group with at most `k`
//!   right texts is asked in full. A text with no vector (an index gap
//!   whose embedding failed) is paired with its whole group rather than
//!   dropped, while the candidates stay within the larger of the guard and
//!   the top-k budget; past that the join is refused. Over the guard with no
//!   embedder, the join is refused rather than run as an enormous cross
//!   product.
//!
//! The join's other conditions drop candidate pairs before any call. Then
//! the store answers what it can ([`crate::semir::pair_answer_key`], one
//! read for every pair), and the model the rest. A pair asked once is free
//! in every later join. Rows fail, queries don't: a pair the model fails on
//! is no match, counted in `pairs_failed`.
//!
//! Blocking: the operator reads both inputs to the end, then emits. Texts are
//! asked about once per distinct pair, however many rows repeat them; row
//! pairs are expanded a batch at a time to apply the other conditions, and
//! kept only for the output.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, BooleanArray, UInt32Array};
use datafusion::arrow::compute::{cast, concat_batches, take};
use datafusion::arrow::datatypes::{DataType, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::row::{RowConverter, Rows, SortField};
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
use crate::physical::errors::{DEFAULT_MAX_ERROR_RATIO, ErrorTally, describe};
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

/// Which pairs a join asks about, before it sees its texts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Exhaustive,
    /// Each left text's `k` nearest right texts, within its key group.
    TopK(usize),
}

/// The mode for `pairs` distinct text pairs within key groups.
fn choose_mode(at_most: Option<usize>, max_pairs: usize, pairs: usize) -> Mode {
    match at_most {
        Some(k) => Mode::TopK(k),
        None if pairs <= max_pairs => Mode::Exhaustive,
        None => Mode::TopK(DEFAULT_AT_MOST),
    }
}

/// Equality keys: `(over the left input, over the right input)`.
pub type JoinKeys = Vec<(Arc<dyn PhysicalExpr>, Arc<dyn PhysicalExpr>)>;

/// Inner semantic join of two inputs; output is the left input's columns,
/// then the right's, for every row pair whose texts the model matched.
#[derive(Debug)]
pub struct SemJoinExec {
    left: Arc<dyn ExecutionPlan>,
    right: Arc<dyn ExecutionPlan>,
    left_text: Arc<dyn PhysicalExpr>,
    right_text: Arc<dyn PhysicalExpr>,
    /// Equality keys: candidates are chosen within each key group.
    on: JoinKeys,
    /// Whether a NULL key equals a NULL key.
    nulls_equal: bool,
    /// The join's other conditions, over the output schema.
    residual: Option<Arc<dyn PhysicalExpr>>,
    instruction: String,
    at_most: Option<usize>,
    max_pairs: usize,
    /// Where vectors for blocking come from; `None`: no embedder.
    vectors: Option<DocVectors>,
    model: Arc<dyn ModelProvider>,
    cache: Arc<dyn SemanticCache>,
    /// Failed pair asks, judged against the max error ratio.
    errors: Arc<ErrorTally>,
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
        on: JoinKeys,
        nulls_equal: bool,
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
            on,
            nulls_equal,
            residual,
            instruction: crate::semir::normalize_instruction(&instruction.into()),
            at_most,
            max_pairs,
            vectors,
            model,
            cache,
            errors: Arc::new(ErrorTally::new("SemJoinExec", DEFAULT_MAX_ERROR_RATIO)),
            schema,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Fail the statement once more than `ratio` of the pairs asked fail
    /// ([`crate::physical::errors`]).
    pub fn with_max_error_ratio(mut self, ratio: f64) -> Self {
        self.errors = Arc::new(ErrorTally::new("SemJoinExec", ratio));
        self
    }
}

impl DisplayAs for SemJoinExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "SemJoinExec: MEANS FOR '{}' model={}",
            self.instruction,
            self.model.id()
        )?;
        if !self.on.is_empty() {
            let keys: Vec<String> = self.on.iter().map(|(l, r)| format!("{l} = {r}")).collect();
            write!(f, " on=[{}]", keys.join(", "))?;
        }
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
        // Row counts bound distinct texts, and key groups only narrow the
        // pairs, so `l × r` bounds an exhaustive join; the mode itself is
        // decided on distinct texts within groups when the join runs.
        let Some(((l, l_exact), (r, r_exact))) = rows(&self.left).zip(rows(&self.right)) else {
            return match self.at_most {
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
            };
        };
        let bound = if l_exact && r_exact { "≤" } else { "~" };
        let all = l.saturating_mul(r);
        match self.at_most {
            None if all <= self.max_pairs => {
                write!(f, " mode=exhaustive   {bound}{all} model calls")
            }
            None if self.vectors.is_none() => write!(
                f,
                " mode=exhaustive up to {} pairs, else refused (no embedder)   {bound}{} model calls",
                self.max_pairs,
                all.min(self.max_pairs)
            ),
            None => write!(
                f,
                " mode=exhaustive up to {} pairs, else top-{DEFAULT_AT_MOST} embed_model={}   \
                 {bound}{} model calls",
                self.max_pairs,
                embed(),
                all.min(self.max_pairs.max(l.saturating_mul(DEFAULT_AT_MOST)))
            ),
            Some(k) => write!(
                f,
                " mode=top-{k} embed_model={}   {bound}{} model calls, more for texts \
                 without a vector",
                embed(),
                all.min(l.saturating_mul(k))
            ),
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
        Ok(Arc::new(
            Self::new(
                Arc::clone(left),
                Arc::clone(right),
                Arc::clone(&self.left_text),
                Arc::clone(&self.right_text),
                self.on.clone(),
                self.nulls_equal,
                self.residual.clone(),
                self.instruction.clone(),
                self.at_most,
                self.max_pairs,
                self.vectors.clone(),
                Arc::clone(&self.model),
                Arc::clone(&self.cache),
            )
            .with_max_error_ratio(self.errors.max_ratio()),
        ))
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
        // Keys compare in the left key's type.
        let key_types = self
            .on
            .iter()
            .map(|(l, _)| l.data_type(&self.left.schema()))
            .collect::<Result<Vec<_>>>()?;
        let joiner = Joiner {
            left_text: Arc::clone(&self.left_text),
            right_text: Arc::clone(&self.right_text),
            left_keys: self.on.iter().map(|(l, _)| Arc::clone(l)).collect(),
            right_keys: self.on.iter().map(|(_, r)| Arc::clone(r)).collect(),
            key_types,
            nulls_equal: self.nulls_equal,
            residual: self.residual.clone(),
            prompt: synthesize_match_prompt(&self.instruction),
            decision: crate::model::Decision::YesNo {
                question: crate::model::match_question(&self.instruction),
            },
            instruction: self.instruction.clone(),
            at_most: self.at_most,
            max_pairs: self.max_pairs,
            model_id: self.model.id(),
            model: Arc::clone(&self.model),
            cache: Arc::clone(&self.cache),
            errors: Arc::clone(&self.errors),
            vectors: self.vectors.clone(),
            schema: Arc::clone(&self.schema),
            batch_size: context.session_config().batch_size().max(1),
            model_calls: counter("model_calls"),
            model_calls_merged: counter("model_calls_merged"),
            cache_hits: counter("cache_hits"),
            pairs_considered: counter("pairs_considered"),
            pairs_blocked: counter("pairs_blocked"),
            pairs_failed: counter("pairs_failed"),
            counts: VectorCounts::new(&self.metrics, partition),
        };
        let schema = Arc::clone(&self.schema);
        let stream = futures::stream::once(async move { joiner.run(left, right).await })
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

/// The rows of one key group holding one text: `(text id, rows)`.
type Entry = (usize, Vec<u32>);

/// One side of the join, read to the end.
struct Side {
    batch: RecordBatch,
    /// Distinct non-NULL texts, first-seen order.
    texts: Vec<String>,
    /// Key groups, first-seen order: each a list of entries, one per
    /// distinct text in it. Without keys, one group holds every row.
    groups: Vec<Vec<Entry>>,
    /// Each group's encoded key, by position in `groups`.
    keys: Vec<Vec<u8>>,
    group_of: HashMap<Vec<u8>, usize>,
}

impl Side {
    async fn read(
        mut input: SendableRecordBatchStream,
        text: &Arc<dyn PhysicalExpr>,
        keys: &[Arc<dyn PhysicalExpr>],
        key_types: &[DataType],
        nulls_equal: bool,
    ) -> Result<Self> {
        let schema = input.schema();
        let mut batches = Vec::new();
        while let Some(batch) = input.try_next().await? {
            batches.push(batch);
        }
        let batch = concat_batches(&schema, &batches)?;
        drop(batches);
        let rows = batch.num_rows();
        let values = text.evaluate(&batch)?.into_array(rows)?;
        let values = cast(&values, &DataType::Utf8)?;
        let values = values.as_string::<i32>();
        let key_columns = keys
            .iter()
            .zip(key_types)
            .map(|(key, data_type)| {
                let column = key.evaluate(&batch)?.into_array(rows)?;
                Ok(if column.data_type() == data_type {
                    column
                } else {
                    cast(&column, data_type)?
                })
            })
            .collect::<Result<Vec<ArrayRef>>>()?;
        let encoded: Option<Rows> = if key_columns.is_empty() {
            None
        } else {
            let converter = RowConverter::new(
                key_types
                    .iter()
                    .map(|t| SortField::new(t.clone()))
                    .collect(),
            )?;
            Some(converter.convert_columns(&key_columns)?)
        };
        let mut texts = Vec::new();
        let mut seen: HashMap<&str, usize> = HashMap::new();
        let mut groups: Vec<Vec<Entry>> = Vec::new();
        let mut group_keys: Vec<Vec<u8>> = Vec::new();
        let mut group_of: HashMap<Vec<u8>, usize> = HashMap::new();
        let mut entry_of: HashMap<(usize, usize), usize> = HashMap::new();
        for row in 0..rows {
            // A NULL text matches nothing and costs nothing.
            if !values.is_valid(row) {
                continue;
            }
            // Nor does a NULL key, unless the join says NULL equals NULL.
            if !nulls_equal && key_columns.iter().any(|column| column.is_null(row)) {
                continue;
            }
            let key: &[u8] = encoded.as_ref().map_or(&[], |rows| rows.row(row).data());
            let group = match group_of.get(key) {
                Some(&group) => group,
                None => {
                    group_of.insert(key.to_vec(), groups.len());
                    group_keys.push(key.to_vec());
                    groups.push(Vec::new());
                    groups.len() - 1
                }
            };
            let value = values.value(row);
            let id = *seen.entry(value).or_insert_with(|| {
                texts.push(value.to_owned());
                texts.len() - 1
            });
            let entry = *entry_of.entry((group, id)).or_insert_with(|| {
                groups[group].push((id, Vec::new()));
                groups[group].len() - 1
            });
            groups[group][entry].1.push(row as u32);
        }
        Ok(Self {
            batch,
            texts,
            groups,
            keys: group_keys,
            group_of,
        })
    }
}

/// One candidate: entry `l` of the left side's group and entry `r` of the
/// right side's, in matched group `group`.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    group: usize,
    l: usize,
    r: usize,
}

/// Everything the output stream needs.
struct Joiner {
    left_text: Arc<dyn PhysicalExpr>,
    right_text: Arc<dyn PhysicalExpr>,
    left_keys: Vec<Arc<dyn PhysicalExpr>>,
    right_keys: Vec<Arc<dyn PhysicalExpr>>,
    key_types: Vec<DataType>,
    nulls_equal: bool,
    residual: Option<Arc<dyn PhysicalExpr>>,
    instruction: String,
    prompt: String,
    /// The pair question in closed form, for a decision model.
    decision: crate::model::Decision,
    at_most: Option<usize>,
    max_pairs: usize,
    model_id: ModelId,
    model: Arc<dyn ModelProvider>,
    cache: Arc<dyn SemanticCache>,
    errors: Arc<ErrorTally>,
    vectors: Option<DocVectors>,
    schema: SchemaRef,
    batch_size: usize,
    model_calls: Count,
    model_calls_merged: Count,
    cache_hits: Count,
    /// Distinct text pairs decided, by the store or a call.
    pairs_considered: Count,
    /// Distinct text pairs never asked: in different key groups, outside
    /// the top-k, or dropped by the join's other conditions.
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
    ) -> Result<Vec<RecordBatch>> {
        let left = Side::read(
            left,
            &self.left_text,
            &self.left_keys,
            &self.key_types,
            self.nulls_equal,
        )
        .await?;
        let right = Side::read(
            right,
            &self.right_text,
            &self.right_keys,
            &self.key_types,
            self.nulls_equal,
        )
        .await?;
        // Key groups present on both sides: `(left group, right group)`.
        let groups: Vec<(usize, usize)> = left
            .keys
            .iter()
            .enumerate()
            .filter_map(|(lg, key)| right.group_of.get(key).map(|&rg| (lg, rg)))
            .collect();
        let pairs = group_pairs(&left, &right, &groups, usize::MAX);
        let total = left.texts.len().saturating_mul(right.texts.len());
        if pairs == 0 {
            self.pairs_blocked.add(total);
            return Ok(vec![]);
        }
        let mode = choose_mode(self.at_most, self.max_pairs, pairs);
        let candidates = self.candidates(&left, &right, &groups, mode).await?;

        // Distinct text pairs: each is asked about once, whatever its rows
        // and groups.
        let mut text_pairs: Vec<(usize, usize)> = Vec::new();
        let mut pair_of: HashMap<(usize, usize), usize> = HashMap::new();
        let candidate_pair: Vec<usize> = candidates
            .iter()
            .map(|c| {
                let (lg, rg) = groups[c.group];
                let texts = (left.groups[lg][c.l].0, right.groups[rg][c.r].0);
                *pair_of.entry(texts).or_insert_with(|| {
                    text_pairs.push(texts);
                    text_pairs.len() - 1
                })
            })
            .collect();
        drop(pair_of);

        // The join's other conditions, before any call: a text pair is asked
        // only if one of its row pairs passes them.
        let mut live = vec![self.residual.is_none(); text_pairs.len()];
        if self.residual.is_some() {
            let mut buffer = Vec::with_capacity(self.batch_size);
            for (c, candidate) in candidates.iter().enumerate() {
                if live[candidate_pair[c]] {
                    continue;
                }
                for (l, r) in row_pairs(&left, &right, &groups, candidate) {
                    buffer.push((l, r, c));
                    if buffer.len() >= self.batch_size {
                        self.filter(&left, &right, &mut buffer, |(_, _, c)| {
                            live[candidate_pair[c]] = true
                        })?;
                    }
                }
            }
            self.filter(&left, &right, &mut buffer, |(_, _, c)| {
                live[candidate_pair[c]] = true
            })?;
        }
        let needed: Vec<usize> = (0..text_pairs.len()).filter(|&p| live[p]).collect();
        self.pairs_blocked.add(total.saturating_sub(needed.len()));
        self.pairs_considered.add(needed.len());
        let asked: Vec<(usize, usize)> = needed.iter().map(|&p| text_pairs[p]).collect();
        let answers = self.decide(&left, &right, &asked).await?;
        let mut matched_pair = vec![false; text_pairs.len()];
        for (&p, answer) in needed.iter().zip(answers) {
            matched_pair[p] = answer == Some(true);
        }

        // The output: row pairs of matched text pairs only.
        let mut matched: Vec<(u32, u32, usize)> = Vec::new();
        let mut buffer = Vec::with_capacity(self.batch_size);
        for (c, candidate) in candidates.iter().enumerate() {
            if !matched_pair[candidate_pair[c]] {
                continue;
            }
            for (l, r) in row_pairs(&left, &right, &groups, candidate) {
                if self.residual.is_none() {
                    matched.push((l, r, c));
                    continue;
                }
                buffer.push((l, r, c));
                if buffer.len() >= self.batch_size {
                    self.filter(&left, &right, &mut buffer, |p| matched.push(p))?;
                }
            }
        }
        self.filter(&left, &right, &mut buffer, |p| matched.push(p))?;
        matched.sort_unstable();
        matched
            .chunks(self.batch_size)
            .map(|chunk| self.assemble(&left, &right, chunk))
            .collect()
    }

    /// The candidates of every matched key group under `mode`.
    async fn candidates(
        &self,
        left: &Side,
        right: &Side,
        groups: &[(usize, usize)],
        mode: Mode,
    ) -> Result<Vec<Candidate>> {
        let k = match mode {
            Mode::Exhaustive => usize::MAX,
            Mode::TopK(k) => k,
        };
        // Groups whose right side has more than k texts are ranked by
        // cosine; the rest are asked in full, which top-k would pick anyway.
        let ranked = |rg: usize| right.groups[rg].len() > k;
        let needs_ranking = groups.iter().any(|&(_, rg)| ranked(rg));
        if needs_ranking && self.vectors.is_none() {
            return Err(DataFusionError::Execution(match self.at_most {
                Some(k) => format!(
                    "semantic join: AT MOST {k} picks each left row's nearest right rows by \
                     embedding, and this session has no embedder. Configure one, or drop \
                     AT MOST to ask every pair (up to max_join_pairs, {})",
                    self.max_pairs
                ),
                None => format!(
                    "semantic join: {} distinct text pairs{} exceeds max_join_pairs ({}), \
                     and with no embedder there is no way to pick candidates. Raise \
                     max_join_pairs, narrow the inputs, or configure an embedder so AT \
                     MOST n can block",
                    group_pairs(left, right, groups, usize::MAX),
                    if self.left_keys.is_empty() {
                        ""
                    } else {
                        " within key groups"
                    },
                    self.max_pairs
                ),
            }));
        }
        let built = if needs_ranking {
            self.vectors_of(left, right, groups, ranked).await?
        } else {
            HashMap::new()
        };
        // Texts without a vector are paired with their whole group; that
        // may not grow the join past what the guard or the top-k allows.
        let limit = group_pairs(left, right, groups, k).max(self.max_pairs);
        let mut unvectored = 0_usize;
        let mut out = Vec::new();
        for (group, &(lg, rg)) in groups.iter().enumerate() {
            let (ls, rs) = (&left.groups[lg], &right.groups[rg]);
            if !ranked(rg) {
                for l in 0..ls.len() {
                    out.extend((0..rs.len()).map(|r| Candidate { group, l, r }));
                }
                continue;
            }
            let vector_of = |text: usize, side: &Side| built.get(&doc_hash(&side.texts[text]));
            let right_vectors: Vec<Option<&Embedding>> =
                rs.iter().map(|(t, _)| vector_of(*t, right)).collect();
            unvectored += right_vectors.iter().filter(|v| v.is_none()).count();
            for (l, (text, _)) in ls.iter().enumerate() {
                match vector_of(*text, left) {
                    None => {
                        // An index gap degrades, never drops.
                        unvectored += 1;
                        out.extend((0..rs.len()).map(|r| Candidate { group, l, r }));
                    }
                    Some(query) => {
                        let mut scored: Vec<(f32, usize)> = Vec::new();
                        for (r, vector) in right_vectors.iter().enumerate() {
                            match vector {
                                Some(vector) => scored.push((cosine(query, vector), r)),
                                None => out.push(Candidate { group, l, r }),
                            }
                        }
                        // Best first; ties by position, so a run is
                        // reproducible.
                        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                        out.extend(scored.into_iter().take(k).map(|(_, r)| Candidate {
                            group,
                            l,
                            r,
                        }));
                    }
                }
                if out.len() > limit {
                    return Err(DataFusionError::Execution(format!(
                        "semantic join: {unvectored} or more texts have no vector (their \
                         embedding failed), and pairing each with every text of its group \
                         would ask more than {limit} pairs (the larger of max_join_pairs, \
                         {}, and the top-{k} budget). Check the embedder, or raise \
                         max_join_pairs",
                        self.max_pairs
                    )));
                }
            }
        }
        Ok(out)
    }

    /// The vectors of every text in a ranked group, by `doc_hash`.
    async fn vectors_of(
        &self,
        left: &Side,
        right: &Side,
        groups: &[(usize, usize)],
        ranked: impl Fn(usize) -> bool,
    ) -> Result<HashMap<u64, Embedding>> {
        let vectors = self
            .vectors
            .as_ref()
            .expect("ranking is chosen only with vectors");
        let mut hashes = Vec::new();
        let mut texts: HashMap<u64, String> = HashMap::new();
        let mut rows: HashMap<u64, usize> = HashMap::new();
        for &(lg, rg) in groups {
            if !ranked(rg) {
                continue;
            }
            for (side, group) in [(left, &left.groups[lg]), (right, &right.groups[rg])] {
                for (text, side_rows) in group {
                    let text = &side.texts[*text];
                    let hash = doc_hash(text);
                    *rows.entry(hash).or_default() += side_rows.len();
                    if texts.insert(hash, text.clone()).is_none() {
                        hashes.push(hash);
                    }
                }
            }
        }
        vectors
            .for_documents(&hashes, &texts, &rows, &self.counts, "semantic join")
            .await
    }

    /// Apply the join's other conditions to `buffer`, handing each passing
    /// row pair to `keep`, and empty it.
    fn filter(
        &self,
        left: &Side,
        right: &Side,
        buffer: &mut Vec<(u32, u32, usize)>,
        mut keep: impl FnMut((u32, u32, usize)),
    ) -> Result<()> {
        if buffer.is_empty() {
            return Ok(());
        }
        let Some(residual) = &self.residual else {
            buffer.drain(..).for_each(keep);
            return Ok(());
        };
        let batch = self.assemble(left, right, buffer)?;
        let mask = residual.evaluate(&batch)?.into_array(batch.num_rows())?;
        let mask: &BooleanArray = mask.as_boolean();
        for (i, row_pair) in buffer.drain(..).enumerate() {
            if mask.is_valid(i) && mask.value(i) {
                keep(row_pair);
            }
        }
        Ok(())
    }

    /// The verdict for each `asked` text pair: the store's, else the
    /// model's. A failed pair is `None`, which reads as no match.
    async fn decide(
        &self,
        left: &Side,
        right: &Side,
        asked: &[(usize, usize)],
    ) -> Result<Vec<Option<bool>>> {
        let keys: Vec<CacheKey> = asked
            .iter()
            .map(|&(l, r)| {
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
        let mut verdicts = vec![None; asked.len()];
        let mut asks: Vec<(usize, CacheKey)> = Vec::new();
        for ((i, key), stored) in keys.into_iter().enumerate().zip(stored) {
            match stored {
                Some(CachedValue::Value(verdict)) => {
                    self.cache_hits.add(1);
                    verdicts[i] = Some(verdict == "yes");
                }
                _ => asks.push((i, key)),
            }
        }
        for wave in asks.chunks(PAIRS_PER_WAVE) {
            let requests: Vec<CompletionRequest> = wave
                .iter()
                .map(|(i, _)| {
                    let (l, r) = asked[*i];
                    CompletionRequest {
                        system: self.prompt.clone(),
                        input: pair_input(&left.texts[l], &right.texts[r]),
                        max_tokens: VERIFY_MAX_TOKENS,
                        schema: None,
                        logprobs: true,
                        decision: Some(self.decision.clone()),
                    }
                })
                .collect();
            // Counted as sent, so progress shows calls while they run.
            self.model_calls.add(requests.len());
            let answers = self.model.complete(requests).await;
            self.model_calls_merged.add(merged_calls(&answers));
            let mut failures = Vec::new();
            for ((i, key), answer) in wave.iter().zip(&answers) {
                match answer
                    .as_ref()
                    .map(|c| (parse_verdict(&c.text), c.yes_probability))
                {
                    Ok((Some(matched), yes_probability)) => {
                        cache_verdict(self.cache.as_ref(), key.clone(), matched, yes_probability);
                        verdicts[*i] = Some(matched);
                    }
                    // A budget stop fails the statement, below.
                    Err(error) if error.is_budget_exceeded() => {}
                    // Rows fail, queries don't: no match, counted, until
                    // more than the max error ratio of pairs fail.
                    Ok((None, _)) | Err(_) => {
                        self.pairs_failed.add(1);
                        failures.push(describe(answer, |c| {
                            format!("unparseable answer {:?}", c.text)
                        }));
                    }
                }
            }
            // What was paid for is stored above.
            if let Some(error) = crate::model::cap::budget_error(&answers) {
                return Err(error.into());
            }
            self.errors.record(wave.len(), failures)?;
        }
        Ok(verdicts)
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

/// Text pairs within the matched key groups, each left text taking at most
/// `k` right texts of its group.
fn group_pairs(left: &Side, right: &Side, groups: &[(usize, usize)], k: usize) -> usize {
    groups
        .iter()
        .map(|&(lg, rg)| {
            left.groups[lg]
                .len()
                .saturating_mul(right.groups[rg].len().min(k))
        })
        .fold(0, usize::saturating_add)
}

/// Every `(left row, right row)` of one candidate.
fn row_pairs<'a>(
    left: &'a Side,
    right: &'a Side,
    groups: &[(usize, usize)],
    candidate: &Candidate,
) -> impl Iterator<Item = (u32, u32)> + 'a {
    let (lg, rg) = groups[candidate.group];
    let lrows = &left.groups[lg][candidate.l].1;
    let rrows = &right.groups[rg][candidate.r].1;
    lrows
        .iter()
        .flat_map(move |&l| rrows.iter().map(move |&r| (l, r)))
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
