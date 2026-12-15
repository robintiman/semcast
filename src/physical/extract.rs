//! The typed-extraction physical operator — spends one model call per input
//! row to fill the extracted columns, then caches per generation unit so a
//! re-run (or a query sharing a field) is free.
//!
//! Modeled on [`VerifyExec`]: it reads the source text, batches one
//! `complete` call over the rows with pending fields, decodes and validates
//! the JSON, and passes the input columns through with the new field columns
//! appended.
//!
//! [`VerifyExec`]: crate::physical::verify::VerifyExec

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, StringArray};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::ScalarValue;
use datafusion::common::Statistics;
use datafusion::common::stats::Precision;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    SendableRecordBatchStream,
};
use futures::TryStreamExt;
use serde_json::Value;

use crate::cache::{CacheKey, CachedValue, SemanticCache};
use crate::logical::sem_extract::output_column_name;
use crate::model::{CompletionRequest, ModelId, ModelProvider};
use crate::physical::errors::{DEFAULT_MAX_ERROR_RATIO, ErrorTally, describe};
use crate::semir::{typed_answer_key, typed_unit};
use crate::types::{EXTRACT_PROMPT_VERSION, FieldSpec, FieldType, SemanticType, unit_hash};

/// Per-row `max_tokens` for an extraction request. Typed JSON is compact; this
/// is a ceiling, not a target.
const EXTRACT_MAX_TOKENS: usize = 2048;

/// Extends the input with one nullable column per extracted field, then fills
/// them with a model call per row (cached per generation unit).
#[derive(Debug)]
pub struct SemExtractExec {
    input: Arc<dyn ExecutionPlan>,
    /// Evaluates to the source text, against input batches.
    source: Arc<dyn PhysicalExpr>,
    /// The pruned extraction spec — exactly the fields this node produces.
    target: SemanticType,
    /// Disambiguates the output column names (`__sem_{id}_{field}`).
    id: usize,
    model: Arc<dyn ModelProvider>,
    cache: Arc<dyn SemanticCache>,
    output_schema: SchemaRef,
    /// Failed rows across partitions; fails the statement past its cap.
    errors: Arc<ErrorTally>,
    /// Add a column true for a row the model failed on (it feeds a `WHERE`).
    flag_failed: bool,
    /// The fields the `WHERE` reads, each judged against the error ratio.
    judged: Vec<String>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl SemExtractExec {
    pub fn new(
        input: Arc<dyn ExecutionPlan>,
        source: Arc<dyn PhysicalExpr>,
        target: SemanticType,
        id: usize,
        model: Arc<dyn ModelProvider>,
        cache: Arc<dyn SemanticCache>,
    ) -> Result<Self> {
        let output_schema = extend_schema(&input.schema(), &target, id)?;
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&output_schema)),
            input.output_partitioning().clone(),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Ok(Self {
            input,
            source,
            target,
            id,
            model,
            cache,
            output_schema,
            errors: Arc::new(ErrorTally::new("SemExtractExec", DEFAULT_MAX_ERROR_RATIO)),
            flag_failed: false,
            judged: Vec::new(),
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// Fail the statement once more than `ratio` of the rows asked fail.
    pub fn with_max_error_ratio(mut self, ratio: f64) -> Self {
        self.errors = Arc::new(ErrorTally::new("SemExtractExec", ratio));
        self
    }

    /// Add the failed-row column
    /// per field ([`failed_column_name`](crate::logical::sem_extract::failed_column_name)).
    pub fn flagging_failed(mut self, flag: bool) -> Result<Self> {
        if flag && !self.flag_failed {
            let mut fields: Vec<Field> = self
                .output_schema
                .fields()
                .iter()
                .map(|f| f.as_ref().clone())
                .collect();
            for spec in &self.target.fields {
                fields.push(Field::new(
                    crate::logical::sem_extract::failed_column_name(self.id, &spec.name),
                    DataType::Boolean,
                    false,
                ));
            }
            self.output_schema = Arc::new(Schema::new(fields));
            self.properties = Arc::new(PlanProperties::new(
                EquivalenceProperties::new(Arc::clone(&self.output_schema)),
                self.input.output_partitioning().clone(),
                EmissionType::Incremental,
                Boundedness::Bounded,
            ));
        }
        self.flag_failed = flag;
        Ok(self)
    }

    /// The fields the `WHERE` reads, judged against the error ratio.
    pub fn judging(mut self, judged: Vec<String>) -> Self {
        self.judged = judged;
        self
    }
}

/// Input schema + one nullable column per extracted field.
fn extend_schema(input: &SchemaRef, target: &SemanticType, id: usize) -> Result<SchemaRef> {
    let mut fields: Vec<Field> = input.fields().iter().map(|f| f.as_ref().clone()).collect();
    for spec in &target.fields {
        let arrow = spec.ty.arrow_type().map_err(DataFusionError::from)?;
        fields.push(Field::new(output_column_name(id, &spec.name), arrow, true));
    }
    Ok(Arc::new(Schema::new(fields)))
}

impl DisplayAs for SemExtractExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "SemExtractExec: {} [{} field(s)] model={}",
            self.target.name,
            self.target.fields.len(),
            self.model.id()
        )?;
        // The bill before you run: one call per surviving row, worst case.
        match self.input.partition_statistics(None).map(|s| s.num_rows) {
            Ok(Precision::Exact(rows)) => write!(f, "   ≤{rows} model calls"),
            Ok(Precision::Inexact(rows)) => write!(f, "   ~{rows} model calls"),
            _ => write!(f, "   model calls unknown"),
        }
    }
}

impl ExecutionPlan for SemExtractExec {
    fn name(&self) -> &str {
        "SemExtractExec"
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
                Arc::clone(&self.source),
                self.target.clone(),
                self.id,
                Arc::clone(&self.model),
                Arc::clone(&self.cache),
            )?
            .with_max_error_ratio(self.errors.max_ratio())
            .flagging_failed(self.flag_failed)?
            .judging(self.judged.clone()),
        ))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let extractor = Arc::new(Extractor {
            source: Arc::clone(&self.source),
            target: self.target.clone(),
            model_id: self.model.id(),
            model: Arc::clone(&self.model),
            cache: Arc::clone(&self.cache),
            output_schema: Arc::clone(&self.output_schema),
            model_calls: MetricBuilder::new(&self.metrics).counter("model_calls", partition),
            model_calls_merged: MetricBuilder::new(&self.metrics)
                .counter("model_calls_merged", partition),
            cache_hits: MetricBuilder::new(&self.metrics).counter("cache_hits", partition),
            rows_failed: MetricBuilder::new(&self.metrics).counter("rows_failed", partition),
            fields_failed: MetricBuilder::new(&self.metrics).counter("fields_failed", partition),
            flag_failed: self.flag_failed,
            judged: self.judged.clone(),
            errors: Arc::clone(&self.errors),
        });
        let stream = input.and_then(move |batch| {
            let extractor = Arc::clone(&extractor);
            async move { extractor.extract_batch(batch).await }
        });
        let output = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.output_schema),
            stream,
        ));
        Ok(crate::physical::trace::trace_stage(
            "SemExtractExec",
            partition,
            output,
        ))
    }

    /// One output row per input row.
    fn partition_statistics(&self, partition: Option<usize>) -> Result<Arc<Statistics>> {
        let input_rows = self.input.partition_statistics(partition)?.num_rows;
        let mut statistics = Statistics::new_unknown(&self.schema());
        statistics.num_rows = input_rows;
        Ok(Arc::new(statistics))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

/// Everything one partition's stream needs, bundled so the closure stays cheap
/// to clone.
struct Extractor {
    source: Arc<dyn PhysicalExpr>,
    target: SemanticType,
    model_id: ModelId,
    model: Arc<dyn ModelProvider>,
    cache: Arc<dyn SemanticCache>,
    output_schema: SchemaRef,
    model_calls: Count,
    /// Of `model_calls`, those the scheduler answered from an identical
    /// request already in flight: no call of their own.
    model_calls_merged: Count,
    cache_hits: Count,
    rows_failed: Count,
    fields_failed: Count,
    flag_failed: bool,
    judged: Vec<String>,
    errors: Arc<ErrorTally>,
}

/// A row that needs a model call, plus which units are still pending.
struct PendingRow {
    row: usize,
    text: String,
    pending_units: Vec<usize>,
}

impl Extractor {
    async fn extract_batch(&self, batch: RecordBatch) -> Result<RecordBatch> {
        let rows = batch.num_rows();
        if rows == 0 {
            return Ok(RecordBatch::new_empty(Arc::clone(&self.output_schema)));
        }
        let texts = self.source.evaluate(&batch)?.into_array(rows)?;
        let texts = cast(&texts, &DataType::Utf8)?;
        let texts = texts
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("source cast to Utf8");

        // One column of decoded values per field, initialized to typed NULL.
        let mut values: HashMap<&str, Vec<ScalarValue>> = HashMap::new();
        for spec in &self.target.fields {
            let arrow = spec.ty.arrow_type().map_err(DataFusionError::from)?;
            values.insert(
                spec.name.as_str(),
                vec![ScalarValue::try_from(&arrow)?; rows],
            );
        }

        let units = self.target.generation_units();
        let unit_ids: Vec<String> = units
            .iter()
            .map(|unit| typed_unit(&self.target.name, unit_hash(unit)))
            .collect();
        // Every field of every unit of every row, in one store read. NULL
        // source never reaches the model — all its fields stay NULL.
        let asked: Vec<usize> = (0..rows).filter(|&row| texts.is_valid(row)).collect();
        let keys: Vec<CacheKey> = asked
            .iter()
            .flat_map(|&row| {
                let text = texts.value(row);
                units.iter().zip(&unit_ids).flat_map(move |(unit, id)| {
                    unit.iter()
                        .map(move |spec| self.cache_key(id, &spec.name, text))
                })
            })
            .collect();
        // The store read can block on disk: keep it off the async workers.
        let cache = Arc::clone(&self.cache);
        let expected = keys.len();
        let stored = tokio::task::spawn_blocking(move || cache.get_many(&keys))
            .await
            .map_err(|error| DataFusionError::External(Box::new(error)))?;
        // A store that breaks one answer per key can't be lined up with the
        // keys at all: ask everything rather than misread a field.
        let stored = if stored.len() == expected {
            stored
        } else {
            tracing::warn!(
                "store answered {} of {expected} extraction keys; asking the model",
                stored.len()
            );
            vec![None; expected]
        };
        let mut stored = stored.into_iter();
        let mut requests = Vec::new();
        let mut pending: Vec<PendingRow> = Vec::new();

        for row in asked {
            let text = texts.value(row);
            let mut pending_units = Vec::new();
            for (unit_idx, unit) in units.iter().enumerate() {
                let answers: Vec<Option<CachedValue>> = stored.by_ref().take(unit.len()).collect();
                match decode_unit(unit, answers) {
                    Some(hits) => {
                        self.cache_hits.add(unit.len());
                        for (name, scalar) in hits {
                            values.get_mut(name).expect("field initialized")[row] = scalar;
                        }
                    }
                    None => pending_units.push(unit_idx),
                }
            }
            if pending_units.is_empty() {
                continue;
            }
            let pending_fields: Vec<&str> = pending_units
                .iter()
                .flat_map(|&i| units[i].iter().map(|s| s.name.as_str()))
                .collect();
            requests.push(CompletionRequest {
                system: self
                    .target
                    .synthesize_prompt(&pending_fields)
                    .map_err(DataFusionError::from)?,
                input: text.to_owned(),
                max_tokens: EXTRACT_MAX_TOKENS,
                schema: Some(
                    self.target
                        .json_schema(&pending_fields)
                        .map_err(DataFusionError::from)?,
                ),
                logprobs: false,
                decision: None,
            });
            pending.push(PendingRow {
                row,
                text: text.to_owned(),
                pending_units,
            });
        }
        // Counted as sent, so progress shows calls while they run; merges
        // are known only once they answer.
        self.model_calls.add(requests.len());
        let completions = self.model.complete(requests).await;
        self.model_calls_merged
            .add(crate::physical::verify::merged_calls(&completions));
        debug_assert_eq!(completions.len(), pending.len());
        let mut failures = Vec::new();
        // Field → the rows it failed on.
        let mut failed: HashMap<String, Vec<usize>> = HashMap::new();
        for (pending_row, completion) in pending.iter().zip(&completions) {
            let mut fail_unit = |unit: &[&FieldSpec]| {
                for spec in unit {
                    failed
                        .entry(spec.name.clone())
                        .or_default()
                        .push(pending_row.row);
                }
            };
            let object = completion
                .as_ref()
                .ok()
                .and_then(|c| parse_json_object(&c.text));
            let Some(object) = object else {
                // Model error or unparseable response: all pending fields stay
                // NULL for this row.
                self.rows_failed.add(1);
                for &unit_idx in &pending_row.pending_units {
                    fail_unit(&units[unit_idx]);
                }
                failures.push(describe(completion, |c| {
                    format!("unparseable answer {:?}", c.text)
                }));
                continue;
            };
            for &unit_idx in &pending_row.pending_units {
                // Only the fields that failed read NULL; under a WHERE they
                // are unknown, and every field answered stands.
                let invalid = self.apply_unit(
                    &units[unit_idx],
                    &unit_ids[unit_idx],
                    &object,
                    pending_row,
                    &mut values,
                );
                for name in invalid {
                    failed.entry(name).or_default().push(pending_row.row);
                }
            }
        }
        // Under a WHERE, a field it reads failing on more than the error
        // ratio of the rows fails the statement, as an outage does, rather
        // than quietly filtering everything out: each such field is judged
        // on its own, whole-row failures included.
        if self.flag_failed {
            let whole = failures.len();
            let worst = self
                .judged
                .iter()
                .map(|field| failed.get(field).map_or(0, Vec::len))
                .max()
                .unwrap_or(0);
            for _ in whole..worst {
                failures.push("an answer field failed to validate".to_owned());
            }
        }
        // A budget stop fails the statement; what was answered is stored.
        if let Some(error) = crate::model::cap::budget_error(&completions) {
            return Err(error.into());
        }

        self.errors.record(pending.len(), failures)?;
        let mut columns: Vec<ArrayRef> = batch.columns().to_vec();
        for spec in &self.target.fields {
            let column = values
                .remove(spec.name.as_str())
                .expect("field initialized");
            columns.push(ScalarValue::iter_to_array(column)?);
        }
        if self.flag_failed {
            for spec in &self.target.fields {
                let mut column = vec![false; rows];
                for &row in failed.get(&spec.name).into_iter().flatten() {
                    column[row] = true;
                }
                columns.push(Arc::new(datafusion::arrow::array::BooleanArray::from(
                    column,
                )));
            }
        }
        Ok(RecordBatch::try_new(
            Arc::clone(&self.output_schema),
            columns,
        )?)
    }

    /// Decode and validate one unit's fields from the model's JSON object,
    /// writing the values and caching the unit only if every member validated;
    /// whether every member did.
    fn apply_unit(
        &self,
        unit: &[&FieldSpec],
        unit_id: &str,
        object: &serde_json::Map<String, Value>,
        pending_row: &PendingRow,
        values: &mut HashMap<&str, Vec<ScalarValue>>,
    ) -> Vec<String> {
        let mut decoded: Vec<(&FieldSpec, Value)> = Vec::with_capacity(unit.len());
        let mut invalid = Vec::new();
        for spec in unit {
            match object
                .get(&spec.name)
                .and_then(|v| validate_field(&spec.ty, v))
            {
                Some(normalized) => decoded.push((spec, normalized)),
                None => {
                    invalid.push(spec.name.clone());
                    self.fields_failed.add(1);
                }
            }
        }
        let all_valid = invalid.is_empty();
        for (spec, normalized) in &decoded {
            values
                .get_mut(spec.name.as_str())
                .expect("field initialized")[pending_row.row] =
                scalar_from_normalized(&spec.ty, normalized);
        }
        // Cache the unit atomically: only when every member validated, so a
        // transient partial failure never permanently NULLs a sibling, and
        // as one group, so a durable cache never holds half a unit.
        if all_valid {
            self.cache.put_many(
                decoded
                    .iter()
                    .map(|(spec, normalized)| {
                        (
                            self.cache_key(unit_id, &spec.name, &pending_row.text),
                            CachedValue::Value(normalized.to_string()),
                        )
                    })
                    .collect(),
            );
        }
        invalid
    }

    /// One field of the typed `ASK` for `unit_id` ([`typed_unit`]) about `text`.
    fn cache_key(&self, unit_id: &str, field: &str, text: &str) -> CacheKey {
        typed_answer_key(unit_id, field, text, &self.model_id, EXTRACT_PROMPT_VERSION)
    }
}

/// A whole unit from its stored answers, one per member in order — all
/// must be present, or it is pending. The decoded `(field, value)` pairs on
/// a full hit.
fn decode_unit<'f>(
    unit: &[&'f FieldSpec],
    answers: Vec<Option<CachedValue>>,
) -> Option<Vec<(&'f str, ScalarValue)>> {
    // A store that answered short has not answered the whole unit.
    if answers.len() != unit.len() {
        return None;
    }
    unit.iter()
        .zip(answers)
        .map(|(spec, answer)| match answer {
            Some(CachedValue::Value(raw)) => {
                let normalized: Value = serde_json::from_str(&raw).ok()?;
                Some((
                    spec.name.as_str(),
                    scalar_from_normalized(&spec.ty, &normalized),
                ))
            }
            _ => None,
        })
        .collect()
}

/// Parse the model's response into a JSON object, tolerating a Markdown code
/// fence some local models wrap around JSON.
pub(crate) fn parse_json_object(text: &str) -> Option<serde_json::Map<String, Value>> {
    let trimmed = strip_code_fence(text.trim());
    serde_json::from_str::<Value>(trimmed)
        .ok()?
        .as_object()
        .cloned()
}

fn strip_code_fence(text: &str) -> &str {
    let Some(rest) = text.strip_prefix("```") else {
        return text;
    };
    // Drop the ```lang line and the trailing ```.
    let body = rest.split_once('\n').map_or(rest, |(_, body)| body);
    body.strip_suffix("```").unwrap_or(body).trim()
}

/// Validate a raw JSON value against a field type, returning the *normalized*
/// value (enum casing folded, bounds checked) or `None` if it doesn't fit.
///
/// `null` fits every type: the model's answer that the document lacks the
/// fact, stored like any answer so it isn't asked again. So does a text
/// or category `"null"`, which a model that can't write `null` writes
/// instead, and a blank text, which says nothing.
fn validate_field(ty: &FieldType, value: &Value) -> Option<Value> {
    if value.is_null() {
        return Some(Value::Null);
    }
    match ty {
        FieldType::Text => value.as_str().map(|s| {
            if s.trim().is_empty() || s.trim().eq_ignore_ascii_case("null") {
                Value::Null
            } else {
                Value::from(s.to_owned())
            }
        }),
        FieldType::Int => value.as_i64().map(Value::from),
        FieldType::Real => value.as_f64().map(Value::from),
        FieldType::RealBounded { min, max } => {
            let f = value.as_f64()?;
            (f >= min.0 && f <= max.0).then(|| Value::from(f))
        }
        FieldType::Bool => value.as_bool().map(Value::from),
        FieldType::OneOf(variants) | FieldType::Level(variants) => {
            let got = value.as_str()?;
            match variants.iter().find(|v| v.eq_ignore_ascii_case(got)) {
                Some(v) => Some(Value::from(v.clone())),
                // The schema's way for a category to say "not stated".
                None => got
                    .trim()
                    .eq_ignore_ascii_case("null")
                    .then_some(Value::Null),
            }
        }
        FieldType::List(inner) => {
            let array = value.as_array()?;
            let normalized: Vec<Value> = array
                .iter()
                .filter_map(|v| validate_field(inner, v))
                // A list holds what was found: a null item is nothing.
                .filter(|v| !v.is_null())
                .collect();
            Some(Value::Array(normalized))
        }
        FieldType::Nested(_) => None,
    }
}

/// Convert an already-normalized JSON value into the field's Arrow scalar.
/// A blank or `"null"` text: no answer, as [`validate_field`] reads it.
fn says_nothing(ty: &FieldType, value: &Value) -> bool {
    matches!(ty, FieldType::Text)
        && value
            .as_str()
            .is_some_and(|s| s.trim().is_empty() || s.trim().eq_ignore_ascii_case("null"))
}

fn scalar_from_normalized(ty: &FieldType, value: &Value) -> ScalarValue {
    // A blank or `"null"` text says nothing, as `validate_field` reads it;
    // an answer stored before it did is read the same way.
    let blank = says_nothing(ty, value);
    // A null of the column's own type: an untyped one can't share an array
    // with a list.
    if value.is_null() || blank {
        return ty
            .arrow_type()
            .ok()
            .and_then(|arrow| ScalarValue::try_from(&arrow).ok())
            .unwrap_or(ScalarValue::Null);
    }
    match ty {
        FieldType::Text | FieldType::OneOf(_) | FieldType::Level(_) => {
            ScalarValue::Utf8(value.as_str().map(str::to_owned))
        }
        FieldType::Int => ScalarValue::Int64(value.as_i64()),
        FieldType::Real | FieldType::RealBounded { .. } => ScalarValue::Float64(value.as_f64()),
        FieldType::Bool => ScalarValue::Boolean(value.as_bool()),
        FieldType::List(inner) => match value.as_array() {
            Some(items) => {
                let inner_arrow = inner.arrow_type().unwrap_or(DataType::Utf8);
                // Items that say nothing are dropped, as `validate_field`
                // drops them from a fresh answer.
                let scalars: Vec<ScalarValue> = items
                    .iter()
                    .filter(|v| !v.is_null() && !says_nothing(inner, v))
                    .map(|v| scalar_from_normalized(inner, v))
                    .collect();
                ScalarValue::List(ScalarValue::new_list(&scalars, &inner_arrow, true))
            }
            None => ScalarValue::Null,
        },
        FieldType::Nested(_) => ScalarValue::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A blank text answer stored before it was read as NULL reads as NULL.
    #[test]
    fn a_stored_blank_text_reads_as_null() {
        for stored in ["", "  ", "null"] {
            let scalar = scalar_from_normalized(&FieldType::Text, &Value::from(stored));
            assert!(scalar.is_null(), "{stored:?}: {scalar:?}");
        }
        let scalar = scalar_from_normalized(&FieldType::Text, &Value::from("shipped"));
        assert_eq!(scalar, ScalarValue::Utf8(Some("shipped".to_owned())));
        // In a list, such an item is dropped, as from a fresh answer.
        let list = FieldType::List(Box::new(FieldType::Text));
        let scalar = scalar_from_normalized(&list, &serde_json::json!(["", "x", null]));
        let ScalarValue::List(array) = scalar else {
            panic!("a list: {scalar:?}");
        };
        assert_eq!(array.value(0).len(), 1);
    }
}
