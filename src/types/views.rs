//! Views over a replaced semantic type.
//!
//! A view keeps the plan it was created with, and that plan's schema holds
//! the type's fields as they were; the extraction markers inside it look the
//! type up again by name. So `CREATE OR REPLACE SEMANTIC TYPE` re-plans
//! every view that reads the type, directly or through another view, from
//! its SQL text, until a pass changes nothing (a view over a view copies
//! its plan in): the views then read the new definition now, as they would
//! after a restart. A view that no longer plans (its field is gone) refuses
//! the replace, and every view is put back. A view whose text didn't plan
//! before the replace either (its table dropped) keeps its plan, if that
//! plan still fits the new type.

use std::collections::HashSet;
use std::sync::Arc;

use datafusion::catalog::TableProvider;
use datafusion::common::TableReference;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::config::ConfigOptions;
use datafusion::datasource::{MemTable, ViewTable};
use datafusion::error::DataFusionError;
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::{DdlStatement, Expr, LogicalPlan};
use datafusion::optimizer::Analyzer;
use datafusion::optimizer::analyzer::type_coercion::TypeCoercion;
use datafusion::scalar::ScalarValue;

use super::SemanticType;
use crate::semantic_column::SemanticColumnsTable;
use crate::sql::extract_udf::{SEM_EXTRACT_FIELD_UDF_NAME, SEM_EXTRACT_UDF_NAME};

/// The views a replace re-planned, innermost first: each name with the
/// provider it had and the one it has now.
#[derive(Default)]
pub(crate) struct ReplannedViews {
    swapped: Vec<Swap>,
}

struct Swap {
    name: TableReference,
    old: Arc<dyn TableProvider>,
    new: Arc<dyn TableProvider>,
}

impl ReplannedViews {
    /// `name` now holds `new` in place of `old`. Re-planned again, it keeps
    /// the provider it had first, to restore.
    fn record(
        &mut self,
        name: TableReference,
        old: Arc<dyn TableProvider>,
        new: Arc<dyn TableProvider>,
    ) {
        match self.swapped.iter_mut().find(|swap| swap.name == name) {
            Some(swap) => swap.new = new,
            None => self.swapped.push(Swap { name, old, new }),
        }
    }

    /// Put every view back as it was, unless something else has replaced
    /// it since.
    pub(crate) async fn restore(self, ctx: &SessionContext) {
        for swap in self.swapped.into_iter().rev() {
            swap_if_current(ctx, &swap.name, &swap.new, swap.old).await;
        }
    }
}

/// Register `new` under `name` if `name` is still `current`; whether it was.
async fn swap_if_current(
    ctx: &SessionContext,
    name: &TableReference,
    current: &Arc<dyn TableProvider>,
    new: Arc<dyn TableProvider>,
) -> bool {
    match ctx.table_provider(name.clone()).await {
        Ok(registered) if Arc::ptr_eq(&registered, current) => {}
        _ => return false,
    }
    // Another statement may have dropped or replaced it since the check:
    // then it stays as that statement left it.
    match ctx.deregister_table(name.clone()) {
        Ok(Some(removed)) if Arc::ptr_eq(&removed, current) => {}
        Ok(Some(removed)) => {
            let _ = ctx.register_table(name.clone(), removed);
            return false;
        }
        Ok(None) | Err(_) => return false,
    }
    if ctx.register_table(name.clone(), Arc::clone(&new)).is_err() {
        let _ = ctx.register_table(name.clone(), Arc::clone(current));
        return false;
    }
    true
}

/// Re-plan every view reading semantic type `type_name` from its text. On
/// error, the views are as they were.
///
/// Holds the semantic-column lock throughout: an `ALTER TABLE v ADD
/// SEMANTIC COLUMN` between reading a view's columns and swapping it would
/// be lost. A view another statement replaced or dropped meanwhile is left
/// to that statement.
/// The views reading `type_name` whose text plans now, before the type
/// changes. One that doesn't (its table was dropped or replaced since; it
/// still reads the provider it was planned over) is no business of the
/// replace: [`replan_views_using`] leaves it as it is.
pub(crate) async fn plannable_views_using(
    ctx: &SessionContext,
    type_name: &str,
) -> crate::Result<Vec<TableReference>> {
    let mut plannable = Vec::new();
    for (_, name, provider) in dependents(ctx, type_name).await? {
        let view = view_of(&provider).expect("collected as a view");
        // It must also read what it reads now: a table dropped and made
        // again under its name is another table, which the view, as
        // created, doesn't read.
        if let Ok(new) = replan(ctx, view).await
            && same_sources(view.logical_plan(), new.logical_plan())?
        {
            plannable.push(name);
        }
    }
    Ok(plannable)
}

/// Whether two plans read the same tables, in the same order: a view is
/// read through (one may be inlined in one plan and a scan in the other),
/// and semantic columns added since wrap the same table.
fn same_sources(a: &LogicalPlan, b: &LogicalPlan) -> crate::Result<bool> {
    fn sources(plan: &LogicalPlan, out: &mut Vec<Arc<dyn TableProvider>>) -> crate::Result<()> {
        let mut views = Vec::new();
        plan.apply_with_subqueries(|node| {
            if let LogicalPlan::TableScan(scan) = node {
                let mut provider = datafusion::datasource::source_as_provider(&scan.source)?;
                while let Some(inner) = provider
                    .downcast_ref::<SemanticColumnsTable>()
                    .map(|table| Arc::clone(table.inner()))
                {
                    provider = inner;
                }
                match provider.downcast_ref::<ViewTable>() {
                    Some(view) => views.push((out.len(), view.logical_plan().clone())),
                    None => out.push(provider),
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        // Each view's tables where the view stood.
        for (at, plan) in views.into_iter().rev() {
            let mut inner = Vec::new();
            sources(&plan, &mut inner)?;
            out.splice(at..at, inner);
        }
        Ok(())
    }
    let (mut left, mut right) = (Vec::new(), Vec::new());
    sources(a, &mut left)?;
    sources(b, &mut right)?;
    // A path read directly (`FROM 'data.parquet'`) is a fresh table each
    // time it is looked up: the same path is the same table.
    // A table a statement made (in memory) is the same only as itself: one
    // made again under its name is another. Anything else built afresh on
    // each lookup (a table function, information_schema) is the same if it
    // looks the same.
    let made = |p: &Arc<dyn TableProvider>| p.downcast_ref::<MemTable>().is_some();
    let same = |a: &Arc<dyn TableProvider>, b: &Arc<dyn TableProvider>| {
        Arc::ptr_eq(a, b)
            || (!made(a)
                && !made(b)
                && a.downcast_ref::<datafusion::datasource::listing::ListingTable>()
                    .is_none()
                && a.table_type() == b.table_type()
                && a.schema() == b.schema())
            || match (
                a.downcast_ref::<datafusion::datasource::listing::ListingTable>(),
                b.downcast_ref::<datafusion::datasource::listing::ListingTable>(),
            ) {
                (Some(a), Some(b)) => {
                    let paths = |t: &datafusion::datasource::listing::ListingTable| {
                        t.table_paths()
                            .iter()
                            .map(|p| p.as_str().to_owned())
                            .collect::<Vec<_>>()
                    };
                    paths(a) == paths(b)
                }
                _ => false,
            }
    };
    Ok(left.len() == right.len() && left.iter().zip(&right).all(|(a, b)| same(a, b)))
}

/// Every view reading `type_name`, innermost first, with its depth.
async fn dependents(
    ctx: &SessionContext,
    type_name: &str,
) -> crate::Result<Vec<(usize, TableReference, Arc<dyn TableProvider>)>> {
    let mut dependents = Vec::new();
    for catalog_name in ctx.catalog_names() {
        let Some(catalog) = ctx.catalog(&catalog_name) else {
            continue;
        };
        for schema_name in catalog.schema_names() {
            let Some(schema) = catalog.schema(&schema_name) else {
                continue;
            };
            for table in schema.table_names() {
                let Ok(Some(provider)) = schema.table(&table).await else {
                    continue;
                };
                let Some(view) = view_of(&provider) else {
                    continue;
                };
                if let Some(depth) = depth(view.logical_plan(), type_name)? {
                    let name =
                        TableReference::full(catalog_name.as_str(), schema_name.as_str(), table);
                    dependents.push((depth, name, Arc::clone(&provider)));
                }
            }
        }
    }
    // Innermost first, so a view over a view plans against the new one.
    dependents.sort_by_key(|(depth, _, _)| *depth);
    Ok(dependents)
}

/// Plan every view reading `type_name` again from its text, against the
/// type as it is now; `plannable` names the views whose text planned
/// before the change (from [`plannable_views_using`]); the others are left
/// alone.
pub(crate) async fn replan_views_using(
    ctx: &SessionContext,
    old_type: &SemanticType,
    new_type: &SemanticType,
    plannable: &[TableReference],
) -> crate::Result<ReplannedViews> {
    let _alters = crate::semantic_column::ALTERS.lock().await;
    let mut replanned = ReplannedViews::default();
    match replan_to_fixpoint(ctx, old_type, new_type, plannable, &mut replanned).await {
        Ok(()) => Ok(replanned),
        Err(error) => {
            replanned.restore(ctx).await;
            Err(error)
        }
    }
}

/// Re-plan the views until a pass changes none of them. A view over a plain
/// view copies that view's plan in when it is planned, so it must be planned
/// after it; passes until nothing changes find that order whatever it is.
async fn replan_to_fixpoint(
    ctx: &SessionContext,
    old_type: &SemanticType,
    new_type: &SemanticType,
    plannable: &[TableReference],
    replanned: &mut ReplannedViews,
) -> crate::Result<()> {
    let type_name = new_type.name.to_lowercase();
    let type_name = type_name.as_str();
    let mut last: Vec<(TableReference, String)> = Vec::new();
    let views = dependents(ctx, type_name).await?.len();
    for _ in 0..=views {
        let mut this: Vec<(TableReference, String)> = Vec::new();
        for (_, name, old) in dependents(ctx, type_name).await? {
            let view = view_of(&old).expect("collected as a view");
            if !plannable.contains(&name) {
                // Its text didn't plan before the replace either: it keeps
                // its plan, which must still fit the type.
                if let Err(error) = still_fits(view, old_type, new_type) {
                    return Err(DataFusionError::Plan(format!(
                        "view {name} reads semantic type {type_name}, and the replace would \
                         break it: {error}"
                    ))
                    .into());
                }
                continue;
            }
            let new = match replan(ctx, view).await {
                Ok(new) => new,
                Err(error) => {
                    return Err(DataFusionError::Plan(format!(
                        "view {name} reads semantic type {type_name}, and its text no longer \
                         plans after the replace: {error}"
                    ))
                    .into());
                }
            };
            this.push((
                name.clone(),
                new.logical_plan().display_indent_schema().to_string(),
            ));
            // A plan that came out as the view has it needs no swap: a
            // pass that only confirms the fixpoint swaps nothing.
            let unchanged = this.last().map(|(_, plan)| plan.as_str())
                == Some(
                    view.logical_plan()
                        .display_indent_schema()
                        .to_string()
                        .as_str(),
                );
            if unchanged {
                continue;
            }
            let new = rewrap(&old, new)?;
            if swap_if_current(ctx, &name, &old, Arc::clone(&new)).await {
                replanned.record(name, old, new);
            }
        }
        if this == last {
            return Ok(());
        }
        last = this;
    }
    Ok(())
}

/// Whether `view`'s own plan still fits the type after it changed from
/// `old` to `new`: every field it extracts, wherever it reads it (`WHERE`
/// and `ORDER BY` too), is still there with the same type.
fn still_fits(view: &ViewTable, old: &SemanticType, new: &SemanticType) -> crate::Result<()> {
    let type_name = new.name.to_lowercase();
    let find = |ty: &SemanticType, field: &str| {
        ty.fields
            .iter()
            .find(|f| f.name == field)
            .map(|f| f.ty.clone())
    };
    let mut broken: Option<String> = None;
    view.logical_plan().apply_with_subqueries(|node| {
        // A view it scans keeps its plan inside this one: it must fit too.
        if let LogicalPlan::TableScan(scan) = node
            && let Ok(provider) = datafusion::datasource::source_as_provider(&scan.source)
            && let Some(inner) = view_of(&provider)
            && let Err(error) = still_fits(inner, old, new)
        {
            broken = Some(format!("through view {}: {error}", scan.table_name));
            return Ok(TreeNodeRecursion::Stop);
        }
        for expr in node.expressions() {
            expr.apply(|e| {
                if !reads_type(e, &type_name) {
                    return Ok(TreeNodeRecursion::Continue);
                }
                let Expr::ScalarFunction(call) = e else {
                    return Ok(TreeNodeRecursion::Continue);
                };
                let field = match call.args.get(2) {
                    Some(Expr::Literal(
                        ScalarValue::Utf8(Some(field))
                        | ScalarValue::LargeUtf8(Some(field))
                        | ScalarValue::Utf8View(Some(field)),
                        _,
                    )) => Some(field.clone()),
                    _ => None,
                };
                broken = match field {
                    Some(field) => match (find(old, &field), find(new, &field)) {
                        (_, None) => Some(format!("it reads field {field}, which is gone")),
                        (Some(was), Some(now)) if was != now => Some(format!(
                            "its field {field} would change from {was} to {now}"
                        )),
                        _ => None,
                    },
                    // The whole type, as a struct: any change of a field's
                    // name or type changes it.
                    None => {
                        let shape = |ty: &SemanticType| {
                            ty.fields
                                .iter()
                                .map(|f| (f.name.clone(), f.ty.clone()))
                                .collect::<Vec<_>>()
                        };
                        (shape(old) != shape(new))
                            .then(|| "it reads the whole type, whose fields change".to_owned())
                    }
                };
                Ok(if broken.is_some() {
                    TreeNodeRecursion::Stop
                } else {
                    TreeNodeRecursion::Continue
                })
            })?;
            if broken.is_some() {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    match broken {
        Some(why) => Err(DataFusionError::Plan(why).into()),
        None => Ok(()),
    }
}

/// The view's plan, planned again from its SQL text and checked as
/// DataFusion checks a view it creates (`SessionContext::create_view`).
async fn replan(ctx: &SessionContext, view: &ViewTable) -> crate::Result<ViewTable> {
    let Some(definition) = view.definition() else {
        return Err(DataFusionError::Plan("it has no SQL text to plan again".to_owned()).into());
    };
    let plan = match crate::plan(ctx, definition).await? {
        crate::Planned::Plan(plan, _) => *plan,
        _ => return Err(DataFusionError::Plan("its text is not a view".to_owned()).into()),
    };
    let input = match plan {
        LogicalPlan::Ddl(DdlStatement::CreateView(create)) => Arc::unwrap_or_clone(create.input),
        LogicalPlan::Ddl(_) => {
            return Err(DataFusionError::Plan("its text is not a view".to_owned()).into());
        }
        query => query,
    };
    let input = Analyzer::with_rules(vec![Arc::new(TypeCoercion::new())]).execute_and_check(
        input,
        &ConfigOptions::default(),
        |_, _| {},
    )?;
    let mut seen = HashSet::new();
    for field in input.schema().fields() {
        if !seen.insert(field.name()) {
            return Err(DataFusionError::Plan(format!(
                "it has two columns named {}",
                field.name()
            ))
            .into());
        }
    }
    Ok(ViewTable::new(input, Some(definition.clone())))
}

/// How deep in `plan` type `type_name` is read: 0 if directly, else one
/// more than the deepest view it reads that reads it; `None` if not at all.
fn depth(plan: &LogicalPlan, type_name: &str) -> crate::Result<Option<usize>> {
    let mut direct = false;
    let mut nested = Vec::new();
    plan.apply_with_subqueries(|node| {
        for expr in node.expressions() {
            if expr.exists(|e| Ok(reads_type(e, type_name)))? {
                direct = true;
            }
        }
        if let LogicalPlan::TableScan(scan) = node
            && let Ok(provider) = datafusion::datasource::source_as_provider(&scan.source)
            && let Some(view) = view_of(&provider)
        {
            nested.push(view.logical_plan().clone());
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let mut deepest = direct.then_some(0);
    for inner in nested {
        if let Some(d) = depth(&inner, type_name)? {
            deepest = Some(deepest.map_or(d + 1, |best: usize| best.max(d + 1)));
        }
    }
    Ok(deepest)
}

/// The view `provider` is, through the semantic columns it may carry.
fn view_of(provider: &Arc<dyn TableProvider>) -> Option<&ViewTable> {
    if let Some(table) = provider.downcast_ref::<SemanticColumnsTable>() {
        return table.inner().downcast_ref::<ViewTable>();
    }
    provider.downcast_ref::<ViewTable>()
}

/// `view` in the place of the one `old` is, with `old`'s semantic columns.
fn rewrap(old: &Arc<dyn TableProvider>, view: ViewTable) -> crate::Result<Arc<dyn TableProvider>> {
    let view: Arc<dyn TableProvider> = Arc::new(view);
    match old.downcast_ref::<SemanticColumnsTable>() {
        Some(table) => Ok(Arc::new(SemanticColumnsTable::new(view, table.columns())?)),
        None => Ok(view),
    }
}

/// Whether `expr` is an extraction marker naming `type_name` (lowercased,
/// as the registry keys it).
fn reads_type(expr: &Expr, type_name: &str) -> bool {
    let Expr::ScalarFunction(call) = expr else {
        return false;
    };
    if !matches!(
        call.func.name(),
        SEM_EXTRACT_UDF_NAME | SEM_EXTRACT_FIELD_UDF_NAME
    ) {
        return false;
    }
    matches!(
        call.args.get(1),
        Some(Expr::Literal(
            ScalarValue::Utf8(Some(name))
                | ScalarValue::LargeUtf8(Some(name))
                | ScalarValue::Utf8View(Some(name)),
            _,
        )) if name.to_lowercase() == type_name
    )
}
