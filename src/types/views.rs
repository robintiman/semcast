//! Views over a replaced semantic type.
//!
//! A view keeps the plan it was created with, and that plan's schema holds
//! the type's fields as they were; the extraction markers inside it look the
//! type up again by name. So `CREATE OR REPLACE SEMANTIC TYPE` re-plans
//! every view that reads the type, directly or through another view, from
//! its SQL text, innermost first: the views then read the new definition
//! now, as they would after a restart. A view that no longer plans (its
//! field is gone) refuses the replace, and every view is put back.

use std::sync::Arc;

use datafusion::catalog::TableProvider;
use datafusion::common::TableReference;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::datasource::ViewTable;
use datafusion::error::DataFusionError;
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::{DdlStatement, Expr, LogicalPlan};
use datafusion::scalar::ScalarValue;

use crate::semantic_column::SemanticColumnsTable;
use crate::sql::extract_udf::{SEM_EXTRACT_FIELD_UDF_NAME, SEM_EXTRACT_UDF_NAME};

/// The views a replace re-planned, with what they were, innermost first.
#[derive(Default)]
pub(crate) struct ReplannedViews {
    old: Vec<(TableReference, Arc<dyn TableProvider>)>,
}

impl ReplannedViews {
    /// The catalog names (`catalog.schema.view`) re-planned, innermost first.
    pub(crate) fn names(&self) -> impl Iterator<Item = String> + '_ {
        self.old.iter().map(|(name, _)| name.to_string())
    }

    /// Put every view back as it was.
    pub(crate) fn restore(self, ctx: &SessionContext) {
        for (name, provider) in self.old.into_iter().rev() {
            let _ = ctx.deregister_table(name.clone());
            let _ = ctx.register_table(name, provider);
        }
    }
}

/// Re-plan every view reading semantic type `type_name` from its text. On
/// error, the views are as they were.
pub(crate) async fn replan_views_using(
    ctx: &SessionContext,
    type_name: &str,
) -> crate::Result<ReplannedViews> {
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

    let mut replanned = ReplannedViews::default();
    for (_, name, provider) in dependents {
        let view = view_of(&provider).expect("collected as a view");
        let swapped = match replan(ctx, view).await {
            Ok(new) => rewrap(&provider, new).and_then(|new| {
                ctx.deregister_table(name.clone())
                    .and_then(|_| ctx.register_table(name.clone(), new))
                    .map_err(crate::SemcastError::from)
            }),
            Err(error) => Err(error),
        };
        if let Err(error) = swapped {
            replanned.restore(ctx);
            return Err(DataFusionError::Plan(format!(
                "view {name} reads semantic type {type_name} and does not plan under the \
                 new definition ({error}); drop or change the view first"
            ))
            .into());
        }
        replanned.old.push((name, provider));
    }
    Ok(replanned)
}

/// The view's plan, planned again from its SQL text.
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
