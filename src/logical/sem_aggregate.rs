//! The semantic aggregate as a logical operator — the node `sem_agg(text,
//! 'instruction')` desugars to, via [`SemAggregateRewriteRule`].
//!
//! It sits directly above an ordinary `Aggregate` that gathers each group's
//! texts with `ARRAY_AGG`, and replaces each such list column with the
//! model's answer about it: one `ASK(group, instruction, TEXT)` per group.
//! Gathering stays DataFusion's (two-phase aggregation merges lists, so a
//! group is never split), and every column keeps its name, so nothing above
//! notices the swap but the type.
//!
//! [`SemAggregateRewriteRule`]: crate::optimizer::aggregate::SemAggregateRewriteRule

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field};
use datafusion::common::{Column, DFSchema, DFSchemaRef, Result, internal_err};
use datafusion::logical_expr::{Expr, LogicalPlan, UserDefinedLogicalNodeCore};

/// One `sem_agg` call: the input column holding its group's texts (a list),
/// and the normalized instruction.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd)]
pub struct SemAggCall {
    pub column: Column,
    pub instruction: String,
}

/// Replaces each call's list column with the answer about it (`Utf8`).
#[derive(Debug, Clone)]
pub struct SemAggregateNode {
    pub input: LogicalPlan,
    pub calls: Vec<SemAggCall>,
    /// Input schema, the calls' columns retyped to nullable `Utf8`.
    pub output_schema: DFSchemaRef,
}

impl SemAggregateNode {
    pub fn try_new(input: LogicalPlan, calls: Vec<SemAggCall>) -> Result<Self> {
        let input_schema = input.schema();
        let mut fields = Vec::with_capacity(input_schema.fields().len());
        for (qualifier, field) in input_schema.iter() {
            let answered = calls.iter().any(|call| {
                call.column.name == *field.name() && call.column.relation.as_ref() == qualifier
            });
            let field = if answered {
                Arc::new(Field::new(field.name(), DataType::Utf8, true))
            } else {
                Arc::clone(field)
            };
            fields.push((qualifier.cloned(), field));
        }
        for call in &calls {
            if !input_schema.has_column(&call.column) {
                return internal_err!("sem_agg column {} not in its input", call.column);
            }
        }
        let output_schema =
            DFSchema::new_with_metadata(fields, input_schema.metadata().clone())?
                .with_functional_dependencies(input_schema.functional_dependencies().clone())?;
        Ok(Self {
            input,
            calls,
            output_schema: Arc::new(output_schema),
        })
    }
}

// `output_schema` is derived from the other fields.
impl PartialEq for SemAggregateNode {
    fn eq(&self, other: &Self) -> bool {
        self.input == other.input && self.calls == other.calls
    }
}

impl Eq for SemAggregateNode {}

impl PartialOrd for SemAggregateNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (&self.input, &self.calls).partial_cmp(&(&other.input, &other.calls))
    }
}

impl Hash for SemAggregateNode {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.input.hash(state);
        self.calls.hash(state);
    }
}

impl UserDefinedLogicalNodeCore for SemAggregateNode {
    fn name(&self) -> &str {
        "SemAggregate"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.input]
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.output_schema
    }

    fn expressions(&self) -> Vec<Expr> {
        self.calls
            .iter()
            .map(|call| Expr::Column(call.column.clone()))
            .collect()
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "SemAggregate:")?;
        for (i, call) in self.calls.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}sem_agg('{}')", call.instruction)?;
        }
        write!(
            f,
            "   1 model call per group per sem_agg, more for big groups"
        )
    }

    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        mut inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        if exprs.len() != self.calls.len() || inputs.len() != 1 {
            return internal_err!(
                "SemAggregate expects {} expressions and 1 input, got {} and {}",
                self.calls.len(),
                exprs.len(),
                inputs.len()
            );
        }
        let calls = exprs
            .into_iter()
            .zip(&self.calls)
            .map(|(expr, call)| match expr {
                Expr::Column(column) => Ok(SemAggCall {
                    column,
                    instruction: call.instruction.clone(),
                }),
                other => internal_err!("SemAggregate expects a column, got {other}"),
            })
            .collect::<Result<Vec<_>>>()?;
        Self::try_new(inputs.swap_remove(0), calls)
    }
}
