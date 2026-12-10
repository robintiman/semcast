//! Turns `sem_agg()` markers into a gather and an ask: the aggregate keeps
//! grouping, collecting each group's texts with `ARRAY_AGG`, and a
//! [`SemAggregateNode`] above it answers the instruction once per group.
//!
//! Why not an accumulator: a model call per partial state would split one
//! group's question across partitions, and DataFusion's two-phase
//! aggregation merges lists for free. Ordinary aggregates beside `sem_agg`
//! (`COUNT`, `SUM`) are untouched.
//!
//! Each replaced call is aliased back to the name the marker had, so the
//! aggregate's output schema keeps its names and the node only changes the
//! column's type back to `Utf8`.
//!
//! [`SemAggregateNode`]: crate::logical::SemAggregateNode

use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{Column, Result, plan_err};
use datafusion::functions_aggregate::array_agg::array_agg_udaf;
use datafusion::logical_expr::expr::{AggregateFunction, WindowFunction};
use datafusion::logical_expr::{Aggregate, Expr, Extension, LogicalPlan, WindowFunctionDefinition};
use datafusion::optimizer::optimizer::ApplyOrder;
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};

use crate::logical::{SemAggCall, SemAggregateNode};
use crate::sql::agg_udf::SEM_AGG_UDF_NAME;

const NOT_AN_AGGREGATE: &str = "sem_agg(text, 'instruction') is an aggregate: use it in a \
     SELECT list with or without GROUP BY, not as a window function";

/// Rewrites an `Aggregate` holding `sem_agg()` calls into `ARRAY_AGG`s under
/// a `SemAggregate` node.
#[derive(Debug, Default)]
pub struct SemAggregateRewriteRule;

impl OptimizerRule for SemAggregateRewriteRule {
    fn name(&self) -> &str {
        "semcast_sem_agg_rewrite"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        match plan {
            LogicalPlan::Aggregate(aggregate) => rewrite_aggregate(aggregate),
            other => {
                for expr in other.expressions() {
                    if expr.exists(|e| Ok(is_window_marker(e)))? {
                        return plan_err!("{NOT_AN_AGGREGATE}");
                    }
                }
                Ok(Transformed::no(other))
            }
        }
    }
}

fn rewrite_aggregate(aggregate: Aggregate) -> Result<Transformed<LogicalPlan>> {
    if !aggregate.aggr_expr.iter().any(|e| marker(e).is_some()) {
        return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
    }
    let offset = aggregate.group_expr_len()?;
    let mut calls = Vec::new();
    let mut aggr_expr = Vec::with_capacity(aggregate.aggr_expr.len());
    for (i, expr) in aggregate.aggr_expr.iter().enumerate() {
        let Some(call) = marker(expr) else {
            aggr_expr.push(expr.clone());
            continue;
        };
        let (qualifier, field) = aggregate.schema.qualified_field(offset + i);
        let params = &call.params;
        if params.args.len() != 2 {
            return plan_err!(
                "sem_agg takes a text and an instruction, got {} arguments",
                params.args.len()
            );
        }
        let instruction = match &params.args[1] {
            Expr::Literal(value, _) => value.try_as_str().flatten(),
            _ => None,
        };
        let Some(instruction) = instruction else {
            return plan_err!(
                "sem_agg's instruction must be a string literal, got {}",
                params.args[1]
            );
        };
        // A group is its members as a multiset: answers are keyed and texts
        // packed in digest order, so an ORDER BY would be silently ignored.
        if !params.order_by.is_empty() {
            return plan_err!(
                "sem_agg reads its group as an unordered set of texts; ORDER BY inside \
                 sem_agg(...) is not supported (put the order into the instruction or \
                 the text itself)"
            );
        }
        let instruction = crate::semir::normalize_instruction(instruction);
        if instruction.is_empty() {
            return plan_err!("sem_agg's instruction is empty");
        }
        let gather = Expr::AggregateFunction(AggregateFunction::new_udf(
            array_agg_udaf(),
            vec![params.args[0].clone()],
            params.distinct,
            params.filter.clone(),
            Vec::new(),
            None,
        ));
        aggr_expr.push(gather.alias_qualified(qualifier.cloned(), field.name()));
        calls.push(SemAggCall {
            column: Column::new(qualifier.cloned(), field.name()),
            instruction,
        });
    }
    let gathered = Aggregate::try_new(aggregate.input, aggregate.group_expr, aggr_expr)?;
    let node = SemAggregateNode::try_new(LogicalPlan::Aggregate(gathered), calls)?;
    Ok(Transformed::yes(LogicalPlan::Extension(Extension {
        node: Arc::new(node),
    })))
}

/// The `sem_agg` call an aggregate expression is, through any alias.
fn marker(expr: &Expr) -> Option<&AggregateFunction> {
    match expr {
        Expr::Alias(alias) => marker(&alias.expr),
        Expr::AggregateFunction(call) if call.func.name() == SEM_AGG_UDF_NAME => Some(call),
        _ => None,
    }
}

fn is_window_marker(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::WindowFunction(window) if matches!(
            window.as_ref(),
            WindowFunction { fun: WindowFunctionDefinition::AggregateUDF(udaf), .. }
                if udaf.name() == SEM_AGG_UDF_NAME
        )
    )
}
