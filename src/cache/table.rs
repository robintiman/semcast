//! `semcast_verdicts`: the verdict store as a read-only table, and
//! `INVALIDATE VERDICTS`, which deletes what a predicate over it selects.
//!
//! One row per stored answer: the parts of its key except the input (which
//! the store keeps only as a digest inside `key`), the question it answers
//! (`expr_id`, as `EXPLAIN` prints it), the answer, and when it was stored.
//! Each scan reads the store afresh. Statistics and pruning curves are not
//! answers and are not listed.

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::array::TimestampSecondArray;
use datafusion::arrow::array::{ArrayRef, BooleanArray, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use datafusion::catalog::memory::MemTable;
use datafusion::catalog::{Session, TableProvider};
use datafusion::error::{DataFusionError, Result as DfResult};
use datafusion::logical_expr::{Expr, TableType};
use datafusion::physical_plan::ExecutionPlan;

use super::{CachedValue, SemanticCache, StoredVerdict};

/// The table's name in every semcast session.
pub const TABLE_NAME: &str = "semcast_verdicts";

#[derive(Debug)]
pub struct VerdictsTable {
    cache: Arc<dyn SemanticCache>,
    schema: SchemaRef,
}

impl VerdictsTable {
    pub fn new(cache: Arc<dyn SemanticCache>) -> Self {
        Self {
            cache,
            schema: Arc::new(Schema::new(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("expr_id", DataType::Utf8, false),
                Field::new("type_version", DataType::Utf8, false),
                Field::new("field", DataType::Utf8, false),
                Field::new("value", DataType::Utf8, false),
                Field::new("model_id", DataType::Utf8, false),
                Field::new("prompt_version", DataType::Utf8, false),
                Field::new("is_error", DataType::Boolean, false),
                Field::new(
                    "created_at",
                    DataType::Timestamp(TimeUnit::Second, None),
                    false,
                ),
            ])),
        }
    }

    fn batch(&self, verdicts: &[StoredVerdict]) -> DfResult<RecordBatch> {
        let text = |f: &dyn Fn(&StoredVerdict) -> String| -> ArrayRef {
            Arc::new(verdicts.iter().map(|v| Some(f(v))).collect::<StringArray>())
        };
        let columns: Vec<ArrayRef> = vec![
            text(&|v| hex(&v.row_key)),
            text(&|v| {
                crate::semir::question_of(&v.type_version, &v.field, &v.model_id, &v.prompt_version)
                    .to_string()
            }),
            text(&|v| v.type_version.clone()),
            text(&|v| v.field.clone()),
            text(&|v| match &v.value {
                CachedValue::Value(value) | CachedValue::Error(value) => value.clone(),
            }),
            text(&|v| v.model_id.clone()),
            text(&|v| v.prompt_version.clone()),
            Arc::new(
                verdicts
                    .iter()
                    .map(|v| Some(matches!(v.value, CachedValue::Error(_))))
                    .collect::<BooleanArray>(),
            ),
            Arc::new(
                verdicts
                    .iter()
                    .map(|v| Some(v.created_at))
                    .collect::<TimestampSecondArray>(),
            ),
        ];
        RecordBatch::try_new(Arc::clone(&self.schema), columns)
            .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
    }
}

#[async_trait]
impl TableProvider for VerdictsTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::View
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let cache = Arc::clone(&self.cache);
        let verdicts = tokio::task::spawn_blocking(move || cache.entries())
            .await
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        let table =
            MemTable::try_new(Arc::clone(&self.schema), vec![vec![self.batch(&verdicts)?]])?;
        table.scan(state, projection, filters, limit).await
    }
}

/// The row keys `INVALIDATE VERDICTS` forgets for the `selected` ones: each
/// with every answer given in the same call, so none outlives the one it came
/// with. Those share instruction, input, model and prompt: a `MEANS` verdict
/// and its P("yes") entry, a typed unit's fields. Left behind, a P("yes")
/// measured with the old verdict would leave `CONFIDENCE` unscored for good
/// once the new verdict differs (each entry keeps its first value), and a
/// unit would mix two calls' fields.
///
/// A row stored before the store kept input digests can't be paired by
/// input; such a verdict takes every undigested P("yes") entry of its
/// question along, which costs a call where `CONFIDENCE` reads one again
/// but never misreads one.
pub fn with_companions(
    entries: &[StoredVerdict],
    selected: &std::collections::HashSet<[u8; 16]>,
) -> Vec<[u8; 16]> {
    use std::collections::HashSet;
    let mut calls: HashSet<(&str, u128, &str, &str)> = HashSet::new();
    let mut undigested: HashSet<(&str, String, &str, &str)> = HashSet::new();
    for entry in entries.iter().filter(|e| selected.contains(&e.row_key)) {
        match entry.input_digest {
            Some(digest) => {
                calls.insert((
                    &entry.type_version,
                    digest,
                    &entry.model_id,
                    &entry.prompt_version,
                ));
            }
            None if !entry.field.ends_with(PROBABILITY_SUFFIX) => {
                undigested.insert((
                    &entry.type_version,
                    format!("{}{PROBABILITY_SUFFIX}", entry.field),
                    &entry.model_id,
                    &entry.prompt_version,
                ));
            }
            None => {}
        }
    }
    entries
        .iter()
        .filter(|e| {
            selected.contains(&e.row_key)
                || e.input_digest.is_some_and(|digest| {
                    calls.contains(&(
                        e.type_version.as_str(),
                        digest,
                        e.model_id.as_str(),
                        e.prompt_version.as_str(),
                    ))
                })
                || (e.input_digest.is_none()
                    && undigested.contains(&(
                        e.type_version.as_str(),
                        e.field.clone(),
                        e.model_id.as_str(),
                        e.prompt_version.as_str(),
                    )))
        })
        .map(|e| e.row_key)
        .collect()
}

/// The field suffix of a verdict's P("yes") entry
/// ([`crate::semir::probability_key`]).
const PROBABILITY_SUFFIX: &str = ".yes_probability";

/// A row key as `semcast_verdicts` prints it: 32 lowercase hex digits.
pub fn hex(key: &[u8; 16]) -> String {
    key.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The inverse of [`hex`].
pub fn parse_hex(text: &str) -> Option<[u8; 16]> {
    if text.len() != 32 {
        return None;
    }
    let mut key = [0_u8; 16];
    for (i, slot) in key.iter_mut().enumerate() {
        *slot = u8::from_str_radix(text.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verdict(field: &str, digest: Option<u128>, value: &str) -> StoredVerdict {
        let key = crate::cache::CacheKey {
            type_version: "angry".into(),
            field: field.into(),
            input_digest: digest.unwrap_or(0),
            model_id: crate::model::ModelId("m".into()),
            prompt_version: "means-v2".into(),
        };
        StoredVerdict {
            row_key: crate::cache::row_key(&key),
            type_version: key.type_version,
            field: key.field,
            model_id: key.model_id.0,
            prompt_version: key.prompt_version,
            input_digest: digest,
            value: CachedValue::Value(value.into()),
            created_at: 0,
        }
    }

    #[test]
    fn a_verdict_takes_the_answers_of_its_call_along() {
        let entries = vec![
            verdict("means", Some(1), "no"),
            verdict("means.yes_probability", Some(1), "no 0.1"),
            verdict("means", Some(2), "no"),
            verdict("means.yes_probability", Some(2), "no 0.2"),
        ];
        let selected = std::collections::HashSet::from([entries[0].row_key]);
        let doomed = with_companions(&entries, &selected);
        assert_eq!(doomed.len(), 2, "{doomed:?}");
        assert!(doomed.contains(&entries[1].row_key));
        assert!(!doomed.contains(&entries[2].row_key));
    }

    #[test]
    fn an_undigested_verdict_takes_its_questions_undigested_probabilities() {
        let entries = vec![
            verdict("means", None, "no"),
            verdict("means.yes_probability", None, "no 0.1"),
            verdict("means.yes_probability", Some(3), "no 0.3"),
        ];
        let selected = std::collections::HashSet::from([entries[0].row_key]);
        let doomed = with_companions(&entries, &selected);
        assert_eq!(doomed.len(), 2, "{doomed:?}");
        assert!(!doomed.contains(&entries[2].row_key));
    }

    #[test]
    fn hex_round_trips() {
        let key = [0xab_u8; 16];
        assert_eq!(parse_hex(&hex(&key)), Some(key));
        assert_eq!(parse_hex("zz"), None);
    }
}
