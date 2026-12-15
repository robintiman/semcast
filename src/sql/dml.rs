//! The DML dbt sends that DataFusion can't run: `DELETE`/`UPDATE` whose
//! predicate holds a subquery (dbt's `delete+insert` incremental),
//! `UPDATE ... FROM` (snapshots) and `MERGE` (the `merge` incremental).
//!
//! DataFusion hands a table's `delete_from`/`update` only plain filters, so
//! a subquery predicate would reach the table as nothing and touch every
//! row. An uncorrelated subquery has one answer for the whole statement:
//! it is run first and its answer written into the plan as literals
//! ([`resolve_subqueries`]), and the statement is then an ordinary one.
//!
//! `UPDATE ... FROM` and `MERGE` join the target to other tables, which no
//! table provider can do in place. So the target's rows are numbered, the
//! join finds the rows each statement touches and what they become, and
//! the table is written back whole, through the same provider (`DELETE`
//! then `INSERT`), so whatever holds it (views, a connection that owns it
//! as a temporary table) still does. Like any semcast run, it is not a
//! transaction: a statement that fails midway leaves what it did.

use std::collections::HashSet;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use datafusion::arrow::array::{Array, ArrayRef, BooleanArray, RecordBatch, UInt64Array};
use datafusion::arrow::compute::filter_record_batch;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{ScalarValue, TableReference};
use datafusion::dataframe::DataFrame;
use datafusion::datasource::MemTable;
use datafusion::error::DataFusionError;
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::expr::{Exists, InList, InSubquery};
use datafusion::logical_expr::{Expr, LogicalPlan, Subquery, lit};
use datafusion::sql::sqlparser::ast::{
    self, Assignment, AssignmentTarget, Ident, MergeAction, MergeClauseKind, MergeInsertKind,
    ObjectName, TableFactor, TableWithJoins, UpdateTableFromKind, VisitMut, VisitorMut,
};

use crate::Result;

/// A statement this module runs itself, in place of planning it.
#[derive(Debug, Clone)]
pub enum CompatDml {
    /// `UPDATE target SET ... FROM ... [WHERE ...]`
    UpdateFrom(Box<ast::Update>),
    /// `MERGE INTO target USING source ON ... WHEN ...`
    Merge(Box<ast::Merge>),
    /// `DELETE FROM target USING ... [WHERE ...]`: dbt's `delete+insert`
    /// with a key of several columns.
    DeleteUsing(Box<ast::Delete>),
}

/// The statement, if it is one DataFusion can't run and this module can.
pub fn take(statement: &datafusion::sql::parser::Statement) -> Option<CompatDml> {
    let datafusion::sql::parser::Statement::Statement(inner) = statement else {
        return None;
    };
    match inner.as_ref() {
        ast::Statement::Update(update) if update.from.is_some() => {
            Some(CompatDml::UpdateFrom(Box::new(update.clone())))
        }
        ast::Statement::Merge(merge) => Some(CompatDml::Merge(Box::new(merge.clone()))),
        ast::Statement::Delete(delete) if delete.using.is_some() => {
            Some(CompatDml::DeleteUsing(Box::new(delete.clone())))
        }
        _ => None,
    }
}

fn plan_error(message: impl Into<String>) -> crate::SemcastError {
    DataFusionError::Plan(message.into()).into()
}

/// Run `dml`; one row, the count of rows it wrote, as DataFusion's DML
/// reports it.
pub async fn execute(ctx: &SessionContext, dml: CompatDml) -> Result<DataFrame> {
    // Run as its own task: a cancelled client must not stop a statement
    // halfway through its write-back, nor free the table's turn while
    // that write runs.
    let owned = ctx.clone();
    let task = tokio::spawn(async move {
        let ctx = &owned;
        Ok::<_, crate::SemcastError>(match dml {
            CompatDml::UpdateFrom(update) => (update_from(ctx, *update).await?, "UPDATE"),
            CompatDml::Merge(merge) => (merge_into(ctx, *merge).await?, "MERGE"),
            CompatDml::DeleteUsing(delete) => (delete_using(ctx, *delete).await?, "DELETE"),
        })
    });
    let (count, verb) = task
        .await
        .map_err(|error| DataFusionError::External(Box::new(error)))??;
    count_frame(ctx, count, verb)
}

/// Marks a result as a write that already happened, so the server tags it
/// `<verb> <count>` as Postgres does, not as rows: its state carries this.
#[derive(Debug)]
pub struct CompletedWrite(pub &'static str);

/// One row, `count`: what a DML statement reports, tagged as `verb`.
pub fn count_frame(ctx: &SessionContext, count: u64, verb: &'static str) -> Result<DataFrame> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "count",
        DataType::UInt64,
        false,
    )]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(UInt64Array::from(vec![count])) as ArrayRef],
    )
    .map_err(DataFusionError::from)?;
    let (mut state, plan) = ctx.read_batch(batch)?.into_parts();
    state
        .config_mut()
        .set_extension(Arc::new(CompletedWrite(verb)));
    Ok(DataFrame::new(state, plan))
}

/// What each `$n` of `dml` takes, for Describe: a probe query is planned
/// with the statement's tables, conditions and assignments (as
/// `<column> = <value>`, so a value is typed by its column).
pub async fn parameter_types(
    ctx: &SessionContext,
    dml: &CompatDml,
) -> Result<std::collections::HashMap<String, Option<DataType>>> {
    let column = |table: &TableFactor, name: &ObjectName| -> String {
        let column = name.0.last().map(|p| p.to_string()).unwrap_or_default();
        match table {
            TableFactor::Table {
                alias: Some(alias), ..
            } => format!("{}.{column}", alias.name),
            TableFactor::Table { name, .. } => format!("{name}.{column}"),
            _ => column,
        }
    };
    let assigned = |table: &TableFactor, assignments: &[Assignment]| -> Vec<String> {
        assignments
            .iter()
            .filter_map(|a| match &a.target {
                AssignmentTarget::ColumnName(name) => {
                    Some(format!("{} = {}", column(table, name), a.value))
                }
                AssignmentTarget::Tuple(_) => None,
            })
            .collect()
    };
    let (mut selected, from, mut conditions) = match dml {
        CompatDml::UpdateFrom(update) => {
            let tables = match &update.from {
                Some(UpdateTableFromKind::BeforeSet(t) | UpdateTableFromKind::AfterSet(t)) => {
                    t.clone()
                }
                None => Vec::new(),
            };
            let from = std::iter::once(update.table.to_string())
                .chain(tables.iter().map(ToString::to_string))
                .collect::<Vec<_>>()
                .join(", ");
            (
                assigned(&update.table.relation, &update.assignments),
                from,
                update.selection.iter().map(ToString::to_string).collect(),
            )
        }
        CompatDml::DeleteUsing(delete) => {
            let tables = match &delete.from {
                ast::FromTable::WithFromKeyword(t) | ast::FromTable::WithoutKeyword(t) => t,
            };
            let from = tables
                .iter()
                .chain(delete.using.iter().flatten())
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            (
                Vec::new(),
                from,
                delete.selection.iter().map(ToString::to_string).collect(),
            )
        }
        CompatDml::Merge(merge) => {
            let mut selected = Vec::new();
            let mut conditions = Vec::new();
            for clause in &merge.clauses {
                conditions.extend(clause.predicate.iter().map(ToString::to_string));
                match &clause.action {
                    MergeAction::Update(update) => {
                        selected.extend(assigned(&merge.table, &update.assignments));
                    }
                    MergeAction::Insert(insert) => {
                        if let MergeInsertKind::Values(values) = &insert.kind {
                            for row in &values.rows {
                                for (name, value) in insert.columns.iter().zip(row.iter()) {
                                    selected
                                        .push(format!("{} = {value}", column(&merge.table, name)));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            let from = format!("{} JOIN {} ON {}", merge.table, merge.source, merge.on);
            (selected, from, conditions)
        }
    };
    if selected.is_empty() {
        selected.push("1".to_owned());
    }
    conditions.retain(|c| !c.is_empty());
    // Named apart: two assignments may read the same.
    let selected: Vec<String> = selected
        .iter()
        .enumerate()
        .map(|(i, expr)| format!("{expr} AS \"__semcast_probe_{i}\""))
        .collect();
    let mut probe = format!("SELECT {} FROM {from}", selected.join(", "));
    if !conditions.is_empty() {
        probe.push_str(&format!(" WHERE ({})", conditions.join(") AND (")));
    }
    let crate::Planned::Plan(plan, _) = Box::pin(crate::plan(ctx, &probe)).await? else {
        return Ok(Default::default());
    };
    Ok(plan.get_parameter_types()?)
}

// ---------------------------------------------------------------- subqueries

/// Write every uncorrelated subquery in a `DELETE`/`UPDATE` predicate into
/// `plan` as its answer: `x IN (SELECT ...)` as a literal list, `EXISTS`
/// as a boolean, a scalar subquery as its value. Correlated ones stay, and
/// are refused as before. Other plans are returned unchanged.
pub async fn resolve_subqueries(ctx: &SessionContext, plan: LogicalPlan) -> Result<LogicalPlan> {
    use datafusion::logical_expr::WriteOp;
    if !matches!(&plan, LogicalPlan::Dml(dml) if matches!(dml.op, WriteOp::Delete | WriteOp::Update))
    {
        return Ok(plan);
    }
    // Async can't run inside a tree rewrite: collect, answer, then rewrite.
    // Each with whether it is an EXISTS, which asks only for a row.
    let mut subqueries: Vec<(Subquery, bool)> = Vec::new();
    plan.apply(|node| {
        for expr in node.expressions() {
            expr.apply(|e| {
                let asked = match e {
                    Expr::InSubquery(InSubquery { subquery, .. }) => (subquery.clone(), false),
                    Expr::ScalarSubquery(subquery) => (subquery.clone(), false),
                    Expr::Exists(Exists { subquery, .. }) => (subquery.clone(), true),
                    _ => return Ok(TreeNodeRecursion::Continue),
                };
                if asked.0.outer_ref_columns.is_empty() && !subqueries.contains(&asked) {
                    subqueries.push(asked);
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if subqueries.is_empty() {
        return Ok(plan);
    }
    let mut answers: Vec<((Subquery, bool), Vec<ScalarValue>)> =
        Vec::with_capacity(subqueries.len());
    for (subquery, exists) in subqueries {
        let mut query = subquery.subquery.as_ref().clone();
        if exists {
            query = datafusion::logical_expr::LogicalPlanBuilder::from(query)
                .limit(0, Some(1))?
                .build()?;
        }
        let batches = collect_strictly(ctx, query).await?;
        let mut values = Vec::new();
        for batch in &batches {
            if exists {
                // Any row will do; what it holds doesn't matter.
                values.extend((0..batch.num_rows()).map(|_| ScalarValue::Null));
                continue;
            }
            if batch.num_columns() != 1 {
                return Err(plan_error(
                    "a subquery in DELETE or UPDATE must return one column",
                ));
            }
            for row in 0..batch.num_rows() {
                values.push(ScalarValue::try_from_array(batch.column(0), row)?);
            }
        }
        answers.push(((subquery, exists), values));
    }
    let answer = |subquery: &Subquery, exists: bool| {
        answers
            .iter()
            .find(|((asked, was_exists), _)| asked == subquery && *was_exists == exists)
            .map(|(_, values)| values.clone())
    };
    let rewritten = plan.transform_up(|node| {
        node.map_expressions(|expr| {
            expr.transform_up(|e| {
                let replacement = match &e {
                    Expr::InSubquery(InSubquery {
                        expr,
                        subquery,
                        negated,
                    }) => answer(subquery, false).map(|values| {
                        if values.is_empty() {
                            // `x IN ()` is false and `x NOT IN ()` true,
                            // even for a NULL `x`.
                            lit(*negated)
                        } else {
                            Expr::InList(InList::new(
                                expr.clone(),
                                values.into_iter().map(lit).collect(),
                                *negated,
                            ))
                        }
                    }),
                    Expr::Exists(Exists { subquery, negated }) => {
                        answer(subquery, true).map(|values| lit(values.is_empty() == *negated))
                    }
                    Expr::ScalarSubquery(subquery) => match answer(subquery, false) {
                        Some(values) if values.len() > 1 => {
                            return Err(DataFusionError::Plan(
                                "a scalar subquery in DELETE or UPDATE returned more than \
                                 one row"
                                    .to_owned(),
                            ));
                        }
                        Some(values) => Some(match values.into_iter().next() {
                            Some(value) => lit(value),
                            None => {
                                let ty = subquery.subquery.schema().field(0).data_type().clone();
                                lit(ScalarValue::try_from(&ty)?)
                            }
                        }),
                        None => None,
                    },
                    _ => None,
                };
                Ok(match replacement {
                    Some(replacement) => Transformed::yes(replacement),
                    None => Transformed::no(e),
                })
            })
        })
    })?;
    Ok(rewritten.data)
}

/// Run `plan` to the end, refusing the statement if the model failed on any
/// row of it. A DML statement acts on what its queries answer: a row left
/// out of an answer (or NULL in one) because the model failed would be
/// touched, or spared, by mistake, under `NOT` or otherwise.
async fn collect_strictly(ctx: &SessionContext, plan: LogicalPlan) -> Result<Vec<RecordBatch>> {
    let frame = ctx.execute_logical_plan(plan).await?;
    let task = frame.task_ctx();
    let plan = frame.create_physical_plan().await?;
    let batches = datafusion::physical_plan::collect(Arc::clone(&plan), Arc::new(task)).await?;
    if failed_rows(plan.as_ref()) > 0 {
        return Err(plan_error(
            "the model failed on a row this statement reads; acting on the rest could touch \
             or spare that row by mistake. Nothing was changed: run it again",
        ));
    }
    // Not a failure, and asking again won't help: say what is missing.
    if counted(plan.as_ref(), "rows_unscored") > 0 {
        return Err(plan_error(
            "CONFIDENCE() has no probability for a row this statement reads (the model reports \
             none, or its stored verdict differs), so the row's condition is unknown. Nothing \
             was changed: decide by MEANS instead",
        ));
    }
    Ok(batches)
}

/// The metric `name` summed over `plan` and everything below it.
fn counted(plan: &dyn datafusion::physical_plan::ExecutionPlan, name: &str) -> usize {
    plan.metrics()
        .and_then(|metrics| metrics.sum_by_name(name))
        .map_or(0, |value| value.as_usize())
        + plan
            .children()
            .into_iter()
            .map(|child| counted(child.as_ref(), name))
            .sum::<usize>()
}

/// Rows the model failed on anywhere in `plan`, as its operators count them.
fn failed_rows(plan: &dyn datafusion::physical_plan::ExecutionPlan) -> usize {
    let own = plan.metrics().map_or(0, |metrics| {
        [
            "rows_dropped",
            "rows_failed",
            "pairs_failed",
            "branches_failed",
            "fields_failed",
            "groups_failed",
            "labels_failed",
            "docs_unembedded",
        ]
        .iter()
        .filter_map(|name| metrics.sum_by_name(name))
        .map(|value| value.as_usize())
        .sum()
    });
    own + plan
        .children()
        .into_iter()
        .map(|child| failed_rows(child.as_ref()))
        .sum::<usize>()
}

// ------------------------------------------------------- constant conditions

/// Settle the conditions of a `DELETE`/`UPDATE` that name no column. A
/// table gets only conditions on its own columns (DataFusion's
/// `extract_dml_filters`), so a constant one would be dropped and the
/// statement would touch every row: `DELETE FROM t WHERE false` empties
/// `t`. A true one is dropped here; a false or NULL one means the
/// statement touches nothing, and `None` is returned. Other plans are
/// returned unchanged.
pub async fn settle_constant_conditions(
    ctx: &SessionContext,
    plan: LogicalPlan,
) -> Result<Option<LogicalPlan>> {
    use datafusion::logical_expr::utils::{conjunction, split_conjunction};
    use datafusion::logical_expr::{Filter, LogicalPlanBuilder, WriteOp};
    let LogicalPlan::Dml(dml) = &plan else {
        return Ok(Some(plan));
    };
    if !matches!(dml.op, WriteOp::Delete | WriteOp::Update) {
        return Ok(Some(plan));
    }
    // The statement's one condition: a Filter, under UPDATE's assignments.
    let mut filter = None;
    plan.apply(|node| {
        if let LogicalPlan::Filter(found) = node {
            filter = Some(found.clone());
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let Some(filter) = filter else {
        return Ok(Some(plan));
    };
    let mut kept = Vec::new();
    let mut settled = false;
    for condition in split_conjunction(&filter.predicate) {
        let subquery = condition.exists(|e| {
            Ok(matches!(
                e,
                Expr::InSubquery(_) | Expr::Exists(_) | Expr::ScalarSubquery(_)
            ))
        })?;
        if subquery || !condition.column_refs().is_empty() {
            kept.push(condition.clone());
            continue;
        }
        // `random() < 0.5` names no column but is asked per row: DataFusion
        // would drop it, and settling it once would touch all rows or none.
        if condition.is_volatile() {
            return Err(plan_error(
                "a DELETE or UPDATE condition that names no column must not be volatile \
                 (random() and the like): it would be decided once for every row",
            ));
        }

        settled = true;
        let batches = DataFrame::new(
            ctx.state(),
            LogicalPlanBuilder::empty(true)
                .project(vec![condition.clone().alias("holds")])?
                .build()?,
        )
        .collect()
        .await?;
        let holds = batches
            .first()
            .filter(|batch| batch.num_rows() == 1)
            .and_then(|batch| batch.column(0).as_any().downcast_ref::<BooleanArray>())
            .is_some_and(|holds| holds.is_valid(0) && holds.value(0));
        if !holds {
            return Ok(None);
        }
    }
    if !settled {
        return touches_something(ctx, plan);
    }
    let rewritten = plan.transform_down(|node| match node {
        LogicalPlan::Filter(found) if found == filter => Ok(Transformed::new(
            match conjunction(kept.clone()) {
                Some(predicate) => LogicalPlan::Filter(Filter::try_new(predicate, found.input)?),
                None => Arc::unwrap_or_clone(found.input),
            },
            true,
            TreeNodeRecursion::Stop,
        )),
        other => Ok(Transformed::no(other)),
    })?;
    touches_something(ctx, rewritten.data)
}

/// `plan`, unless its condition can never hold. A subquery that answered
/// only NULL leaves `id IN (NULL)`, which DataFusion folds to NULL and then
/// drops with its filter, so the table would get no condition at all and
/// the statement would touch every row: such a statement touches nothing.
fn touches_something(ctx: &SessionContext, plan: LogicalPlan) -> Result<Option<LogicalPlan>> {
    let optimized = ctx.state().optimize(&plan)?;
    let mut never = false;
    optimized.apply(|node| {
        if let LogicalPlan::EmptyRelation(empty) = node
            && !empty.produce_one_row
        {
            never = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok((!never).then_some(plan))
}

// ------------------------------------------------------------- the target

/// Where a statement writes, and the name its other clauses call it by.
struct Target {
    /// As written, for SQL text.
    name: ObjectName,
    reference: TableReference,
    /// The alias, or else the last part of the name.
    alias: Ident,
    /// The table's full name, `catalog.schema.table`, whichever way it was
    /// written: what its turn is keyed by.
    resolved: String,
    /// Whether the statement gave an alias: then only it names the table,
    /// as in Postgres, and the bare name may be another table's.
    aliased: bool,
    schema: SchemaRef,
    /// Columns with a DEFAULT, and its expression: an INSERT may leave
    /// them out.
    defaults: std::collections::HashMap<String, Expr>,
}

impl Target {
    async fn resolve(ctx: &SessionContext, factor: &TableFactor) -> Result<Self> {
        let TableFactor::Table { name, alias, .. } = factor else {
            return Err(plan_error("the target of UPDATE or MERGE must be a table"));
        };
        let reference = object_reference(name)?;
        let provider = ctx.table_provider(reference.clone()).await?;
        if provider
            .downcast_ref::<crate::semantic_column::SemanticColumnsTable>()
            .is_some()
        {
            return Err(plan_error(format!(
                "{name} has semantic columns, which are computed, not stored: \
                 UPDATE ... FROM and MERGE can't write it"
            )));
        }
        let aliased = alias.is_some();
        let alias = match alias {
            Some(alias) => alias.name.clone(),
            None => name
                .0
                .last()
                .and_then(|part| part.as_ident())
                .cloned()
                .ok_or_else(|| plan_error(format!("{name} is not a table name")))?,
        };
        let resolved = {
            let state = ctx.state();
            let defaults = &state.config_options().catalog;
            reference
                .clone()
                .resolve(&defaults.default_catalog, &defaults.default_schema)
                .to_string()
        };
        Ok(Self {
            resolved,
            name: name.clone(),
            reference,
            alias,
            aliased,
            defaults: provider
                .schema()
                .fields()
                .iter()
                .filter_map(|f| {
                    provider
                        .get_column_default(f.name())
                        .map(|default| (f.name().clone(), default.clone()))
                })
                .collect(),
            schema: provider.schema(),
        })
    }

    /// The parts a qualified column can name this table by: the alias, or
    /// any suffix of its name (`t`, `public.t`, `datafusion.public.t`).
    fn names_it(&self, qualifier: &[Ident]) -> bool {
        // As DataFusion resolves them: `"T"` and `t` are two tables.
        let same = |a: &Ident, b: &Ident| normalized(a) == normalized(b);
        if let [only] = qualifier
            && same(only, &self.alias)
        {
            return true;
        }
        if self.aliased {
            return false;
        }
        let parts: Vec<&Ident> = self.name.0.iter().filter_map(|p| p.as_ident()).collect();
        qualifier.len() <= parts.len()
            && qualifier
                .iter()
                .zip(&parts[parts.len() - qualifier.len()..])
                .all(|(a, b)| same(a, b))
    }
}

/// An identifier as DataFusion resolves it: lowercased unless quoted.
fn normalized(ident: &Ident) -> String {
    match ident.quote_style {
        Some(_) => ident.value.clone(),
        None => ident.value.to_lowercase(),
    }
}

fn object_reference(name: &ObjectName) -> Result<TableReference> {
    let parts: Vec<String> = name
        .0
        .iter()
        .map(|part| {
            part.as_ident()
                .map(normalized)
                .ok_or_else(|| plan_error(format!("{name} is not a table name")))
        })
        .collect::<Result<_>>()?;
    Ok(match parts.as_slice() {
        [table] => TableReference::bare(table.as_str()),
        [schema, table] => TableReference::partial(schema.as_str(), table.as_str()),
        [catalog, schema, table] => {
            TableReference::full(catalog.as_str(), schema.as_str(), table.as_str())
        }
        _ => return Err(plan_error(format!("{name} is not a table name"))),
    })
}

/// Rewrite every column qualified by the target's full or partial name to
/// one qualified by its alias: the statements below read a numbered copy
/// of the target under that alias. Only at the statement's own level: a
/// nested query's `t.col` may be its own `FROM t`.
struct QualifyByAlias<'a> {
    target: &'a Target,
    /// How many queries deep the visit is.
    depth: usize,
}

impl VisitorMut for QualifyByAlias<'_> {
    type Break = ();

    fn pre_visit_query(&mut self, _: &mut ast::Query) -> ControlFlow<()> {
        self.depth += 1;
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _: &mut ast::Query) -> ControlFlow<()> {
        self.depth -= 1;
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &mut ast::Expr) -> ControlFlow<()> {
        if self.depth > 0 {
            return ControlFlow::Continue(());
        }
        if let ast::Expr::CompoundIdentifier(parts) = expr
            && parts.len() >= 2
            && self.target.names_it(&parts[..parts.len() - 1])
        {
            let column = parts.last().expect("two parts or more").clone();
            *parts = vec![self.target.alias.clone(), column];
        }
        ControlFlow::Continue(())
    }
}

fn qualify<T: VisitMut>(target: &Target, mut node: T) -> T {
    let _ = node.visit(&mut QualifyByAlias { target, depth: 0 });
    node
}

/// Temporary tables a statement registers, gone when it is.
struct Scratch<'a> {
    ctx: &'a SessionContext,
    prefix: String,
    names: Vec<String>,
}

impl<'a> Scratch<'a> {
    fn new(ctx: &'a SessionContext) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            ctx,
            prefix: format!("__semcast_dml_{}", NEXT.fetch_add(1, Ordering::Relaxed)),
            names: Vec::new(),
        }
    }

    /// Register `batches` (of `schema`) under a fresh name; that name,
    /// quoted for SQL.
    fn register(
        &mut self,
        what: &str,
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
    ) -> Result<String> {
        let table = MemTable::try_new(schema, vec![batches])?;
        self.register_table(what, table)
    }

    /// Register `table` under a fresh name; that name, quoted for SQL.
    fn register_table(&mut self, what: &str, table: MemTable) -> Result<String> {
        let name = format!("{}_{what}", self.prefix);
        self.ctx.register_table(name.as_str(), Arc::new(table))?;
        self.names.push(name.clone());
        Ok(quote(&name))
    }
}

impl Drop for Scratch<'_> {
    fn drop(&mut self) {
        for name in &self.names {
            let _ = self.ctx.deregister_table(name.as_str());
        }
    }
}

fn quote(name: &str) -> String {
    Ident::with_quote('"', name).to_string()
}

const ROW: &str = "__semcast_row";

/// The target's rows, in order, each with its number in [`ROW`]: the name
/// of the table holding them, and the rows as read.
async fn number_rows(
    ctx: &SessionContext,
    target: &Target,
    scratch: &mut Scratch<'_>,
) -> Result<(String, Vec<RecordBatch>)> {
    let batches = ctx.table(target.reference.clone()).await?.collect().await?;
    let read = batches.clone();
    let mut fields: Vec<Arc<Field>> = target.schema.fields().iter().cloned().collect();
    fields.push(Arc::new(Field::new(ROW, DataType::UInt64, false)));
    let schema = Arc::new(Schema::new(fields));
    let mut numbered = Vec::with_capacity(batches.len());
    let mut next = 0u64;
    for batch in batches {
        let rows = batch.num_rows() as u64;
        let mut columns = batch.columns().to_vec();
        columns.push(Arc::new(UInt64Array::from_iter_values(next..next + rows)));
        next += rows;
        numbered.push(
            RecordBatch::try_new(Arc::clone(&schema), columns).map_err(DataFusionError::from)?,
        );
    }
    Ok((scratch.register("rows", schema, numbered)?, read))
}

/// Run query `sql` with semcast's syntax (a `MEANS` in a condition, say).
/// Planned and run here, not through [`crate::sql`]: that runs this.
async fn collect(ctx: &SessionContext, sql: &str) -> Result<Vec<RecordBatch>> {
    // Boxed to erase the future's type: nested inside a statement's own
    // future, it makes the compiler's auto-trait checks crawl.
    let planned: std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<crate::Planned>> + Send + '_>,
    > = Box::pin(crate::plan(ctx, sql));
    let crate::Planned::Plan(plan, _) = planned.await? else {
        return Err(plan_error(format!("not a query: {sql}")));
    };
    collect_strictly(ctx, *plan).await
}

/// What becomes of a target row a statement matched.
enum Action<'a> {
    Update(&'a [Assignment]),
    Delete,
}

/// How a statement takes a target row that matches more than once.
#[derive(Clone, Copy, PartialEq)]
enum Repeats {
    /// `UPDATE ... FROM`: its first match, as Postgres does.
    FirstMatch,
    /// `MERGE`: an error, as Postgres raises.
    Refuse,
}

/// Apply `action` to the target rows that `FROM <from> WHERE <selection>`
/// matches, the target read under its alias; how many rows it changed.
async fn rewrite_rows(
    ctx: &SessionContext,
    target: &Target,
    from: &str,
    selection: Option<&str>,
    action: Action<'_>,
    repeats: Repeats,
    inserting: Option<&Inserting>,
) -> Result<u64> {
    let mut scratch = Scratch::new(ctx);
    let (rows, read) = number_rows(ctx, target, &mut scratch).await?;
    // Decided on the same rows the write-back checks are still there.
    let inserted = match inserting {
        Some(inserting) => insert_rows(ctx, target, &mut scratch, inserting, &rows).await?,
        None => Vec::new(),
    };
    let inserted_count = inserted.iter().map(|b| b.num_rows() as u64).sum::<u64>();
    let alias = target.alias.to_string();
    let row = quote(ROW);

    // Which column each assignment sets, and the value it computes.
    let mut assigned: Vec<(usize, String)> = Vec::new();
    if let Action::Update(assignments) = &action {
        for assignment in *assignments {
            let AssignmentTarget::ColumnName(column) = &assignment.target else {
                return Err(plan_error("a tuple assignment in UPDATE is not supported"));
            };
            let column = column
                .0
                .last()
                .and_then(|part| part.as_ident())
                .map(normalized)
                .ok_or_else(|| plan_error(format!("{column} is not a column")))?;
            let index = target
                .schema
                .index_of(&column)
                .map_err(|_| plan_error(format!("{} has no column {column}", target.name)))?;
            if assigned.iter().any(|(i, _)| *i == index) {
                return Err(plan_error(format!("column {column} is assigned twice")));
            }
            assigned.push((index, qualify(target, assignment.value.clone()).to_string()));
        }
    }
    let values: Vec<String> = assigned
        .iter()
        .enumerate()
        .map(|(i, (_, value))| format!(", {value} AS \"__semcast_value_{i}\""))
        .collect();
    let mut matching = format!(
        "SELECT {alias}.{row} AS {row}{} FROM {rows} AS {alias}{from}",
        values.concat()
    );
    if let Some(selection) = selection {
        matching.push_str(" WHERE ");
        matching.push_str(selection);
    }
    let matched = first_per_row(collect(ctx, &matching).await?, repeats)?;
    let count = matched.iter().map(|b| b.num_rows() as u64).sum::<u64>();
    if count + inserted_count == 0 {
        return Ok(0);
    }
    // Nothing matched (a MERGE that only inserts): every row stays.
    let Some(matched_schema) = matched.first().map(|batch| batch.schema()) else {
        let kept: Vec<String> = target
            .schema
            .fields()
            .iter()
            .map(|field| format!("n.{}", quote(field.name())))
            .collect();
        let kept = collect(
            ctx,
            &format!(
                "SELECT {} FROM {rows} AS n ORDER BY n.{row}",
                kept.join(", ")
            ),
        )
        .await?;
        let mut rebuilt = kept;
        append_inserted(&mut rebuilt, inserted)?;
        write_back(ctx, target, read, rebuilt).await?;
        return Ok(inserted_count);
    };
    let matches = scratch.register("matches", matched_schema, matched)?;

    let columns: Vec<String> = target
        .schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            let column = quote(field.name());
            match assigned.iter().position(|(i, _)| *i == index) {
                Some(value) => format!(
                    "CASE WHEN m.{row} IS NULL THEN n.{column} \
                     ELSE arrow_cast(m.\"__semcast_value_{value}\", '{}') END AS {column}",
                    field.data_type().to_string().replace('\'', "''")
                ),
                None => format!("n.{column}"),
            }
        })
        .collect();
    let mut rebuilt = format!(
        "SELECT {} FROM {rows} AS n LEFT JOIN {matches} AS m ON n.{row} = m.{row}",
        columns.join(", ")
    );
    if let Action::Delete = action {
        rebuilt.push_str(&format!(" WHERE m.{row} IS NULL"));
    }
    rebuilt.push_str(&format!(" ORDER BY n.{row}"));
    let mut rebuilt = collect(ctx, &rebuilt).await?;
    append_inserted(&mut rebuilt, inserted)?;
    write_back(ctx, target, read, rebuilt).await?;
    Ok(count + inserted_count)
}

/// The inserts land with the rest, in the same write, under its schema.
fn append_inserted(rebuilt: &mut Vec<RecordBatch>, inserted: Vec<RecordBatch>) -> Result<()> {
    for batch in inserted {
        let schema = match rebuilt.first() {
            Some(first) => first.schema(),
            None => batch.schema(),
        };
        rebuilt.push(
            RecordBatch::try_new(schema, batch.columns().to_vec())
                .map_err(DataFusionError::from)?,
        );
    }
    Ok(())
}

/// The rows a MERGE inserts: `select` with [`SNAPSHOT`] naming the
/// target's rows as read, giving `columns`.
struct Inserting {
    select: String,
    columns: Vec<String>,
}

/// Where [`Inserting::select`] reads the target's rows as read.
const SNAPSHOT: &str = "__semcast_snapshot__";

/// The full rows `inserting` adds to `target`, every column filled as an
/// INSERT fills it (its DEFAULT, or NULL), checked before anything is
/// written.
async fn insert_rows(
    ctx: &SessionContext,
    target: &Target,
    scratch: &mut Scratch<'_>,
    inserting: &Inserting,
    snapshot: &str,
) -> Result<Vec<RecordBatch>> {
    let batches = collect(ctx, &inserting.select.replace(SNAPSHOT, snapshot)).await?;
    if batches.iter().all(|b| b.num_rows() == 0) {
        return Ok(Vec::new());
    }
    check_inserts(target, &batches)?;
    let given = scratch.register("inserts", batches[0].schema(), batches)?;
    let filled = MemTable::try_new(Arc::clone(&target.schema), vec![vec![]])?
        .with_column_defaults(target.defaults.clone());
    let filled = scratch.register_table("filled", filled)?;
    ctx.sql(&format!(
        "INSERT INTO {filled} ({}) SELECT * FROM {given}",
        inserting.columns.join(", ")
    ))
    .await?
    .collect()
    .await?;
    Ok(ctx
        .sql(&format!("SELECT * FROM {filled}"))
        .await?
        .collect()
        .await?)
}

/// Keep each row number's first match only, or refuse a repeat.
fn first_per_row(batches: Vec<RecordBatch>, repeats: Repeats) -> Result<Vec<RecordBatch>> {
    let mut seen = HashSet::new();
    let mut kept = Vec::with_capacity(batches.len());
    for batch in batches {
        let rows = batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| plan_error("row numbers are not UInt64"))?;
        let keep: BooleanArray = rows
            .iter()
            .map(|row| Some(row.is_some_and(|r| seen.insert(r))))
            .collect();
        if repeats == Repeats::Refuse && keep.false_count() > 0 {
            return Err(plan_error(
                "MERGE matched a target row more than once: its ON condition must match \
                 each target row to at most one source row",
            ));
        }
        kept.push(filter_record_batch(&batch, &keep).map_err(DataFusionError::from)?);
    }
    Ok(kept)
}

/// Replace the target's rows, `read` before the statement ran, with
/// `rows`, through its own provider.
///
/// Refused if the table no longer holds `read`: another statement wrote it
/// meanwhile. (Compat statements on one table take turns, see
/// [`target_lock`]; a plain write landing in the instant between this check
/// and the write-back is not seen.) The delete and insert run in a task of
/// their own, so a cancelled statement can't stop between them, and if the
/// new rows fail to insert the old ones are put back.
async fn write_back(
    ctx: &SessionContext,
    target: &Target,
    read: Vec<RecordBatch>,
    rows: Vec<RecordBatch>,
) -> Result<()> {
    let name = target.name.to_string();
    for (index, field) in target.schema.fields().iter().enumerate() {
        if !field.is_nullable() && rows.iter().any(|b| b.column(index).null_count() > 0) {
            return Err(plan_error(format!(
                "column {} of {name} can't be NULL",
                field.name()
            )));
        }
    }
    let provider = ctx.table_provider(target.reference.clone()).await?;
    if let Some(memory) = memory_table(&provider) {
        return replace_rows(memory, &name, &read, rows).await;
    }
    let now = ctx.table(target.reference.clone()).await?.collect().await?;
    if !same_rows(&read, &now)? {
        return Err(plan_error(format!(
            "{name} changed while the statement ran; nothing was written, run it again"
        )));
    }
    let ctx = ctx.clone();
    let target_schema = Arc::clone(&target.schema);
    let task = tokio::spawn(async move {
        let mut scratch = Scratch::new(&ctx);
        let rows_schema = rows
            .first()
            .map(|batch| batch.schema())
            .unwrap_or_else(|| Arc::clone(&target_schema));
        let rebuilt = scratch.register("rebuilt", rows_schema, rows)?;
        let read_schema = read
            .first()
            .map(|batch| batch.schema())
            .unwrap_or_else(|| Arc::clone(&target_schema));
        let before = scratch.register("before", read_schema, read)?;
        let run = |sql: String| {
            let ctx = ctx.clone();
            async move { ctx.sql(&sql).await?.collect().await }
        };
        run(format!("DELETE FROM {name}")).await?;
        if let Err(error) = run(format!("INSERT INTO {name} SELECT * FROM {rebuilt}")).await {
            if let Err(again) = run(format!("INSERT INTO {name} SELECT * FROM {before}")).await {
                return Err(plan_error(format!(
                    "{name} is left empty: its new rows failed to insert ({error}), and so \
                     did its old ones ({again})"
                )));
            }
            return Err(error.into());
        }
        Ok(())
    });
    task.await.map_err(|error| {
        plan_error(format!(
            "the write-back of {} stopped: {error}",
            target.name
        ))
    })?
}

/// The in-memory table `provider` is, or wraps (semantic columns).
fn memory_table(
    provider: &Arc<dyn datafusion::catalog::TableProvider>,
) -> Option<&datafusion::datasource::MemTable> {
    provider
        .downcast_ref::<datafusion::datasource::MemTable>()
        .or_else(|| {
            provider
                .downcast_ref::<crate::semantic_column::SemanticColumnsTable>()
                .and_then(|table| {
                    table
                        .inner()
                        .downcast_ref::<datafusion::datasource::MemTable>()
                })
        })
}

/// Put `rows` in place of `memory`'s rows in one step, under every
/// partition's lock: no reader sees it empty, no other write lands in
/// between, and it is refused if the rows aren't still `read`.
async fn replace_rows(
    memory: &datafusion::datasource::MemTable,
    name: &str,
    read: &[RecordBatch],
    rows: Vec<RecordBatch>,
) -> Result<()> {
    let schema = datafusion::catalog::TableProvider::schema(memory);
    let options = datafusion::arrow::compute::CastOptions {
        safe: false,
        ..Default::default()
    };
    let mut fitted = Vec::with_capacity(rows.len());
    for batch in rows {
        if batch.num_columns() != schema.fields().len() {
            return Err(plan_error(format!(
                "{name} has {} columns; the statement made rows of {}",
                schema.fields().len(),
                batch.num_columns()
            )));
        }
        let columns = batch
            .columns()
            .iter()
            .zip(schema.fields())
            .map(|(column, field)| {
                datafusion::arrow::compute::cast_with_options(column, field.data_type(), &options)
            })
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(DataFusionError::from)?;
        fitted.push(
            RecordBatch::try_new(Arc::clone(&schema), columns).map_err(DataFusionError::from)?,
        );
    }
    // No partition to hold the rows: writing would lose them.
    if memory.batches.is_empty() {
        return Err(plan_error(format!(
            "{name} has no partitions to write into; nothing was written"
        )));
    }
    let mut partitions = Vec::with_capacity(memory.batches.len());
    for partition in &memory.batches {
        partitions.push(partition.write().await);
    }
    let now: Vec<RecordBatch> = partitions.iter().flat_map(|p| p.iter().cloned()).collect();
    if !same_rows(read, &now)? {
        return Err(plan_error(format!(
            "{name} changed while the statement ran; nothing was written, run it again"
        )));
    }
    for (index, partition) in partitions.iter_mut().enumerate() {
        **partition = if index == 0 {
            std::mem::take(&mut fitted)
        } else {
            Vec::new()
        };
    }
    memory.sort_order.lock().clear();
    Ok(())
}

/// Whether two reads of a table hold the same rows, in any order: a table
/// in several partitions reads back in whichever order they finish.
fn same_rows(a: &[RecordBatch], b: &[RecordBatch]) -> Result<bool> {
    use datafusion::arrow::row::{RowConverter, SortField};
    let schema = match a.first().or(b.first()) {
        Some(batch) => batch.schema(),
        None => return Ok(true),
    };
    let fields = schema
        .fields()
        .iter()
        .map(|field| SortField::new(field.data_type().clone()))
        .collect();
    // A type the row format can't hold (MAP) is compared as text.
    let Ok(converter) = RowConverter::new(fields) else {
        return Ok(rows_as_text(a)? == rows_as_text(b)?);
    };
    let rows_of = |batches: &[RecordBatch]| -> Result<Vec<Vec<u8>>> {
        let mut all = Vec::new();
        for batch in batches {
            let rows = converter
                .convert_columns(batch.columns())
                .map_err(DataFusionError::from)?;
            all.extend(rows.iter().map(|row| row.as_ref().to_vec()));
        }
        all.sort();
        Ok(all)
    };
    Ok(rows_of(a)? == rows_of(b)?)
}

/// Every row of `batches` as text, sorted.
fn rows_as_text(batches: &[RecordBatch]) -> Result<Vec<String>> {
    use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};
    let options = FormatOptions::default().with_null("\u{0}NULL");
    let mut all = Vec::new();
    for batch in batches {
        let formatters = batch
            .columns()
            .iter()
            .map(|column| ArrayFormatter::try_new(column.as_ref(), &options))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(DataFusionError::from)?;
        for row in 0..batch.num_rows() {
            let cells: Vec<String> = formatters
                .iter()
                .map(|f| f.value(row).to_string())
                .collect();
            // Length-prefixed, so no value can pass for two.
            all.push(
                cells
                    .iter()
                    .map(|cell| format!("{}:{cell}", cell.len()))
                    .collect::<String>(),
            );
        }
    }
    all.sort();
    Ok(all)
}

/// Held by a compat statement for the whole of its run, per target table:
/// two `MERGE`s into one table take turns, so neither writes back over the
/// other.
async fn target_lock(target: &Target) -> tokio::sync::OwnedMutexGuard<()> {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static LOCKS: Mutex<Option<HashMap<String, Arc<tokio::sync::Mutex<()>>>>> = Mutex::new(None);
    let lock = {
        let mut locks = LOCKS.lock().expect("target locks poisoned");
        Arc::clone(
            locks
                .get_or_insert_with(HashMap::new)
                .entry(target.resolved.clone())
                .or_default(),
        )
    };
    lock.lock_owned().await
}

/// `, <table>[, <table>...]`: the FROM list, read after the target.
fn from_list(target: &Target, tables: &[TableWithJoins]) -> String {
    tables
        .iter()
        .map(|table| format!(", {}", qualify(target, table.clone())))
        .collect()
}

// ------------------------------------------------------------ UPDATE ... FROM

async fn update_from(ctx: &SessionContext, update: ast::Update) -> Result<u64> {
    if !update.table.joins.is_empty() {
        return Err(plan_error(
            "UPDATE ... FROM takes one target table, without joins",
        ));
    }
    if update.returning.is_some() || update.limit.is_some() || !update.order_by.is_empty() {
        return Err(plan_error(
            "UPDATE ... FROM with RETURNING, ORDER BY or LIMIT is not supported",
        ));
    }
    let target = Target::resolve(ctx, &update.table.relation).await?;
    let _turn = target_lock(&target).await;
    let tables = match update.from.expect("taken for its FROM") {
        UpdateTableFromKind::BeforeSet(tables) | UpdateTableFromKind::AfterSet(tables) => tables,
    };
    let from = from_list(&target, &tables);
    let selection = update
        .selection
        .map(|selection| qualify(&target, selection).to_string());
    rewrite_rows(
        ctx,
        &target,
        &from,
        selection.as_deref(),
        Action::Update(&update.assignments),
        Repeats::FirstMatch,
        None,
    )
    .await
}

// ----------------------------------------------------------- DELETE ... USING

async fn delete_using(ctx: &SessionContext, delete: ast::Delete) -> Result<u64> {
    let tables = match &delete.from {
        ast::FromTable::WithFromKeyword(tables) | ast::FromTable::WithoutKeyword(tables) => tables,
    };
    let ([table], true) = (tables.as_slice(), delete.tables.is_empty()) else {
        return Err(plan_error("DELETE ... USING takes one target table"));
    };
    if !table.joins.is_empty()
        || delete.returning.is_some()
        || delete.limit.is_some()
        || !delete.order_by.is_empty()
    {
        return Err(plan_error(
            "DELETE ... USING with joins, RETURNING, ORDER BY or LIMIT is not supported",
        ));
    }
    let target = Target::resolve(ctx, &table.relation).await?;
    let _turn = target_lock(&target).await;
    let from = from_list(&target, delete.using.as_deref().unwrap_or_default());
    let selection = delete
        .selection
        .map(|selection| qualify(&target, selection).to_string());
    rewrite_rows(
        ctx,
        &target,
        &from,
        selection.as_deref(),
        Action::Delete,
        Repeats::FirstMatch,
        None,
    )
    .await
}

/// Whether `batches`, the rows a MERGE inserts, fit the target: a value
/// for every NOT NULL column, each castable to its column's type.
fn check_inserts(target: &Target, batches: &[RecordBatch]) -> Result<()> {
    let Some(first) = batches.first() else {
        return Ok(());
    };
    let given = first.schema();
    for field in target.schema.fields() {
        let Ok(index) = given.index_of(field.name()) else {
            if !field.is_nullable() && !target.defaults.contains_key(field.name()) {
                return Err(plan_error(format!(
                    "MERGE inserts no value for column {}, which can't be NULL",
                    field.name()
                )));
            }
            continue;
        };
        for batch in batches {
            let column = batch.column(index);
            if !field.is_nullable() && column.null_count() > 0 {
                return Err(plan_error(format!(
                    "MERGE inserts NULL into column {}, which can't be NULL",
                    field.name()
                )));
            }
            // Strict, as the INSERT will be: a value that doesn't convert
            // is refused, not read as NULL.
            let options = datafusion::arrow::compute::CastOptions {
                safe: false,
                ..Default::default()
            };
            datafusion::arrow::compute::cast_with_options(column, field.data_type(), &options)
                .map_err(|error| {
                    plan_error(format!(
                        "MERGE inserts a value column {} can't hold: {error}",
                        field.name()
                    ))
                })?;
        }
    }
    Ok(())
}

// ------------------------------------------------------------------- MERGE

async fn merge_into(ctx: &SessionContext, merge: ast::Merge) -> Result<u64> {
    const SUBSET: &str = "MERGE supports one WHEN MATCHED (UPDATE or DELETE) and one WHEN NOT \
                          MATCHED (INSERT ... VALUES) clause, each with an optional AND condition";
    if merge.output.is_some() {
        return Err(plan_error("MERGE ... OUTPUT is not supported"));
    }
    let target = Target::resolve(ctx, &merge.table).await?;
    let _turn = target_lock(&target).await;
    let mut matched = None;
    let mut not_matched = None;
    for clause in &merge.clauses {
        let slot = match clause.clause_kind {
            MergeClauseKind::Matched => &mut matched,
            MergeClauseKind::NotMatched | MergeClauseKind::NotMatchedByTarget => &mut not_matched,
            MergeClauseKind::NotMatchedBySource => return Err(plan_error(SUBSET)),
        };
        if slot.replace(clause).is_some() {
            return Err(plan_error(SUBSET));
        }
    }
    let on = qualify(&target, (*merge.on).clone()).to_string();
    let source = qualify(&target, merge.source.clone()).to_string();
    let and = |predicate: &Option<ast::Expr>| {
        predicate
            .as_ref()
            .map(|p| format!(" AND ({})", qualify(&target, p.clone())))
            .unwrap_or_default()
    };

    // Which source rows insert, decided before any row changes: an update
    // may change what the ON condition reads.
    let mut inserts = None;
    if let Some(clause) = not_matched {
        let MergeAction::Insert(insert) = &clause.action else {
            return Err(plan_error(SUBSET));
        };
        let MergeInsertKind::Values(values) = &insert.kind else {
            return Err(plan_error(SUBSET));
        };
        let [row] = values.rows.as_slice() else {
            return Err(plan_error(SUBSET));
        };
        let row: Vec<String> = row
            .iter()
            .map(|value| qualify(&target, value.clone()).to_string())
            .collect();
        let columns: Vec<String> = if insert.columns.is_empty() {
            target
                .schema
                .fields()
                .iter()
                .map(|f| quote(f.name()))
                .collect()
        } else {
            // Checked before anything is written, as the inserts are.
            let mut seen = std::collections::HashSet::new();
            for column in &insert.columns {
                let Some(ident) = column.0.last().and_then(|part| part.as_ident()) else {
                    return Err(plan_error(format!(
                        "MERGE INSERT column {column} is not a name"
                    )));
                };
                let name = normalized(ident);
                if target.schema.field_with_name(&name).is_err() {
                    return Err(plan_error(format!(
                        "MERGE INSERT names column {column}, which {} doesn't have",
                        target.name
                    )));
                }
                if !seen.insert(name) {
                    return Err(plan_error(format!(
                        "MERGE INSERT names column {column} twice"
                    )));
                }
            }
            insert.columns.iter().map(|c| c.to_string()).collect()
        };
        if columns.len() != row.len() {
            return Err(plan_error(
                "MERGE INSERT names a different number of columns and values",
            ));
        }
        let selected: Vec<String> = row
            .iter()
            .zip(&columns)
            .map(|(value, column)| format!("{value} AS {column}"))
            .collect();
        let alias = &target.alias;
        // Against the rows the write-back checks, and written with them:
        // a row inserted meanwhile refuses the MERGE, not doubles a key.
        inserts = Some(Inserting {
            select: format!(
                "SELECT {} FROM {source} WHERE NOT EXISTS \
                 (SELECT 1 FROM {SNAPSHOT} AS {alias} WHERE {on}){}",
                selected.join(", "),
                and(&clause.predicate),
            ),
            columns,
        });
    }

    // One read, one write: the matched rows' change and the inserts.
    let from = format!(", {source}");
    let Some(clause) = matched else {
        return rewrite_rows(
            ctx,
            &target,
            &from,
            Some("false"),
            Action::Update(&[]),
            Repeats::Refuse,
            inserts.as_ref(),
        )
        .await;
    };
    let selection = format!("({on}){}", and(&clause.predicate));
    let action = match &clause.action {
        MergeAction::Update(update) => {
            if update.update_predicate.is_some() || update.delete_predicate.is_some() {
                return Err(plan_error(SUBSET));
            }
            Action::Update(&update.assignments)
        }
        MergeAction::Delete { .. } => Action::Delete,
        MergeAction::Insert(_) => return Err(plan_error(SUBSET)),
    };
    rewrite_rows(
        ctx,
        &target,
        &from,
        Some(&selection),
        action,
        Repeats::Refuse,
        inserts.as_ref(),
    )
    .await
}
