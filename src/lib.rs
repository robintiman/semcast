//! Planner-integrated semantic operators for [Apache DataFusion].
//!
//! semcast puts LLM calls inside the query planner as first-class operators —
//! `text MEANS 'condition'` becomes a very expensive predicate that DataFusion
//! can prune, reorder, and cache like any other. See `README.md` for the full
//! design; the roadmap ("Status" section) drives what is implemented here.
//!
//! Module map (mirrors the README architecture table):
//!
//! | Module      | DataFusion hook                                        |
//! |-------------|--------------------------------------------------------|
//! | [`sql`]     | `means()` UDF entry point, `CREATE SEMANTIC ...` DDL   |
//! | [`logical`] | `UserDefinedLogicalNodeCore` extension nodes           |
//! | [`optimizer`] | `OptimizerRule`s: rewrite, funnel, calibration       |
//! | [`physical`] | `QueryPlanner` / `ExtensionPlanner` / `ExecutionPlan` |
//! | [`index`]   | semantic index (chunk, embed, incremental maintenance) |
//! | [`model`]   | async batched model providers                          |
//! | [`cache`]   | field-level cache with provenance keys                 |
//! | [`types`]   | semantic type registry (`CREATE SEMANTIC TYPE`)        |
//!
//! [Apache DataFusion]: https://datafusion.apache.org/

pub mod cache;
pub mod catalog;
pub mod error;
pub mod index;
pub mod logical;
pub mod model;
pub mod optimizer;
pub mod physical;
pub mod semantic_column;
pub mod semantic_view;
pub mod semir;
pub mod server;
pub mod sql;
pub mod storage;
pub mod telemetry;
pub mod types;

pub use error::{Result, SemcastError};

use std::sync::Arc;

use datafusion::dataframe::DataFrame;
use datafusion::error::DataFusionError;
use datafusion::execution::context::{SessionConfig, SessionContext};
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::logical_expr::LogicalPlanBuilder;

use crate::cache::{InMemoryCache, SemanticCache};
use crate::index::registry::SemcastRuntime;
use crate::model::ModelProvider;
use crate::optimizer::cluster::ClusterRewriteRule;
use crate::optimizer::distinct::DistinctRewriteRule;
use crate::optimizer::rank::RelevanceRewriteRule;
use crate::optimizer::rewrite::MeansRewriteRule;
use crate::physical::planner::SemcastQueryPlanner;

pub use crate::catalog::restore as restore_catalog;
pub use crate::index::{
    IndexOptions, RefreshSummary, create_semantic_index, reattach_semantic_index,
    refresh_semantic_index,
};

/// Build a [`SessionContext`] with all semcast machinery registered:
/// the `means()` UDF, the `MEANS`-rewrite optimizer rule, and a query
/// planner that knows how to execute semcast's logical extension nodes.
///
/// Verdicts are cached in memory for the lifetime of the context, so
/// re-running a query — or asking a new question that shares a `means()`
/// predicate — costs zero new model calls for the rows already seen. Bring
/// a persistent [`SemanticCache`] with [`semcast_context_with_cache`] to
/// compound across sessions.
///
/// ```
/// use std::sync::Arc;
/// use semcast::{model::MockModel, semcast_context};
///
/// let ctx = semcast_context(Arc::new(MockModel::default()));
/// ```
pub fn semcast_context(model: Arc<dyn ModelProvider>) -> SessionContext {
    semcast_context_with_cache(model, Arc::new(InMemoryCache::default()))
}

/// Run a query written in semcast SQL — standard SQL plus the infix `MEANS`
/// operator and a trailing `WITH RECALL <target>` — against a context from
/// [`semcast_context`].
///
/// This is `ctx.sql()` with [`sql::SemcastDialect`] in front. `ctx.sql()`
/// only accepts sqlparser's built-in dialects, so the custom syntax needs its
/// own entry point; queries that call `means()` directly work through either.
pub async fn sql(ctx: &SessionContext, query: &str) -> Result<DataFrame> {
    run_sql(ctx, query, true, model::QueryCaps::default()).await
}

/// [`sql`], capped by `defaults` (`MAX_CALLS`, `MAX_COST`) wherever the
/// statement gives no `WITH MAX_CALLS` / `WITH MAX_COST` of its own — a
/// connection's `SET semcast.max_calls`, say.
///
/// A capped statement plans and runs on its own copy of the session state,
/// carrying a fresh [`model::CallBudget`]: the planner wraps every model its
/// operators hold in it, and a request past the cap fails the statement
/// ([`SemcastError::BudgetExceeded`]). Running the returned `DataFrame`
/// twice spends from the same budget.
pub async fn sql_with_caps(
    ctx: &SessionContext,
    query: &str,
    defaults: model::QueryCaps,
) -> Result<DataFrame> {
    run_sql(ctx, query, true, defaults).await
}

/// [`sql`], saving what a DDL statement defines to the session's durable
/// catalog when `record` is set. Restoring the catalog replays with it
/// unset: the definitions are already saved.
pub(crate) async fn run_sql(
    ctx: &SessionContext,
    text: &str,
    record: bool,
    defaults: model::QueryCaps,
) -> Result<DataFrame> {
    // A view keeps the plan its CASTs resolved against the semantic types,
    // so it is created holding the type lock, and planned again if a type
    // changed between planning it and taking the lock (a replace re-plans
    // only the views it finds registered).
    let runtime = index::runtime(ctx).ok();
    let mut types_held = None;
    let planned = loop {
        let generation = runtime.as_ref().map(|r| r.type_registry().generation());
        let planned = plan(ctx, text).await?;
        let creates_view = matches!(
            &planned,
            Planned::Plan(plan, _) if matches!(
                plan.as_ref(),
                datafusion::logical_expr::LogicalPlan::Ddl(
                    datafusion::logical_expr::DdlStatement::CreateView(_)
                )
            )
        );
        let Some(registry) = runtime
            .as_ref()
            .map(|r| r.type_registry())
            .filter(|_| creates_view)
        else {
            break planned;
        };
        let held = registry.lock_ddl().await;
        if Some(registry.generation()) == generation {
            types_held = Some(held);
            break planned;
        }
    };
    let _types_held = types_held;
    match planned {
        // Boxed, as everything run_sql awaits that plans or runs a query:
        // nested in its future, the type makes rustc's checks crawl.
        Planned::CompatDml(dml) => {
            // Under the server's default caps: it takes no WITH clauses.
            let capped = capped_context(ctx, defaults);
            Box::pin(sql::dml::execute(capped.as_ref().unwrap_or(ctx), dml)).await
        }
        Planned::Rename(rename) => {
            catalog::rename_relation(ctx, &rename).await?;
            let no_rows = LogicalPlanBuilder::empty(false).build()?;
            Ok(DataFrame::new(ctx.state(), no_rows))
        }
        Planned::SemanticDdl(ddl, clauses) => {
            let capped = capped_context(ctx, clauses.caps.or(defaults));
            let paying = capped.as_ref().unwrap_or(ctx);
            execute_semantic_ddl(ctx, paying, ddl, text, record).await
        }
        Planned::Plan(plan, clauses) => {
            let mut plan = *plan;
            // A capped statement runs on its own state, where the planner
            // finds its budget. The catalogs are shared, so DDL (a CTAS)
            // lands in the session; what lives in the state itself (a
            // setting, a prepared statement) is changed on the session's,
            // and asks nothing.
            let capped = if changes_session_state(&plan) {
                None
            } else {
                capped_context(ctx, clauses.caps.or(defaults))
            };
            let ctx = capped.as_ref().unwrap_or(ctx);
            if matches!(plan, datafusion::logical_expr::LogicalPlan::Ddl(_)) {
                if clauses.max_error_ratio.is_some() {
                    return Err(DataFusionError::Plan(
                        "WITH MAX_ERROR_RATIO applies to queries and DML; DDL (CREATE TABLE \
                         AS, views) runs under the server's --max-error-ratio"
                            .to_owned(),
                    )
                    .into());
                }
                // Built here, after every rewrite, so the connection that
                // asked for it owns exactly the table it made; with no
                // connection to own it, a plain table.
                if let datafusion::logical_expr::LogicalPlan::Ddl(
                    datafusion::logical_expr::DdlStatement::CreateMemoryTable(create),
                ) = &mut plan
                    && create.temporary
                {
                    if let Some(created) = sql::compat::create_temporary_table(ctx, create).await {
                        return created;
                    }
                    create.temporary = false;
                }
                return catalog::execute_ddl(ctx, plan, text, record).await;
            }
            // Refused before anything is asked, then: an uncorrelated
            // subquery has one answer, so ask it first, under the
            // statement's error ratio, and the table gets the predicate as
            // literals it can apply.
            if let Some(explained) = explain_write(ctx, &plan)? {
                return Ok(explained);
            }
            reject_semantic_dml(&plan)?;
            let verb = match &plan {
                datafusion::logical_expr::LogicalPlan::Dml(dml)
                    if dml.op == datafusion::logical_expr::WriteOp::Delete =>
                {
                    "DELETE"
                }
                _ => "UPDATE",
            };
            if matches!(plan, datafusion::logical_expr::LogicalPlan::Dml(_)) {
                // A subquery's answer decides which rows change: a match an
                // index or scorer pruned would be touched or spared wrongly.
                if clauses.recall.is_some() {
                    return Err(DataFusionError::Plan(format!(
                        "a {verb} is decided by its subqueries' whole answers: WITH \
                         RECALL would let a pruned match change the wrong rows"
                    ))
                    .into());
                }
                // What needs no model is settled first: a volatile or false
                // condition is decided before any subquery asks.
                let Some(settled) =
                    Box::pin(sql::dml::settle_constant_conditions(ctx, plan)).await?
                else {
                    return sql::dml::count_frame(ctx, 0, verb);
                };
                plan = settled;
            }
            let resolving = match clauses.max_error_ratio {
                Some(ratio) => {
                    let mut state = ctx.state();
                    state
                        .config_mut()
                        .set_extension(Arc::new(physical::errors::MaxErrorRatio(ratio)));
                    std::borrow::Cow::Owned(SessionContext::new_with_state(state))
                }
                None => std::borrow::Cow::Borrowed(ctx),
            };
            let plan = Box::pin(sql::dml::resolve_subqueries(&resolving, plan)).await?;
            let Some(plan) = Box::pin(sql::dml::settle_constant_conditions(ctx, plan)).await?
            else {
                return sql::dml::count_frame(ctx, 0, verb);
            };
            let frame = ctx.execute_logical_plan(plan).await?;
            // The statement's own cap rides its own copy of the session
            // state: the context is shared across connections, so it must
            // never be set there.
            Ok(match clauses.max_error_ratio {
                Some(ratio) => {
                    let (mut state, plan) = frame.into_parts();
                    state
                        .config_mut()
                        .set_extension(Arc::new(physical::errors::MaxErrorRatio(ratio)));
                    DataFrame::new(state, plan)
                }
                None => frame,
            })
        }
    }
}

/// A statement taken as far as it goes without running anything, with the
/// trailing clauses it carried.
pub(crate) enum Planned {
    /// `CREATE SEMANTIC ...` and friends: semcast syntax that is executed,
    /// never planned.
    SemanticDdl(sql::ddl::SemanticDdl, sql::recall::TrailingClauses),
    /// `UPDATE ... FROM` and `MERGE`, which DataFusion can't plan: run by
    /// [`sql::dml`] in steps.
    CompatDml(sql::dml::CompatDml),
    /// `ALTER TABLE .. RENAME TO ..`, which DataFusion has no plan for:
    /// semcast rebinds the provider ([`catalog::rename_relation`]).
    Rename(sql::rename::RenameTable),
    /// Everything else, with every statement-level clause applied except
    /// the caps (`MAX_CALLS`, `MAX_COST`, `MAX_ERROR_RATIO`), which ride the
    /// state it runs on. DataFusion DDL in here has not run yet.
    Plan(
        Box<datafusion::logical_expr::LogicalPlan>,
        sql::recall::TrailingClauses,
    ),
}

/// Parse and plan `text` exactly as [`sql`] would, executing nothing: the
/// server describes a prepared statement's parameters and result columns
/// from this before it runs.
pub(crate) async fn plan(ctx: &SessionContext, text: &str) -> Result<Planned> {
    // `SEMANTIC` qualifies a select modifier, where sqlparser has no dialect
    // hook — remove the word, then mark what it qualified in the AST. Safe to
    // run ahead of the DDL branch: it only fires on `SEMANTIC DISTINCT`, and
    // `CREATE SEMANTIC INDEX`/`TYPE` never is.
    let (query, semantic_distinct) = sql::distinct::strip_semantic_distinct(text);
    if let Some(rename) = sql::rename::parse_rename(&query) {
        return Ok(Planned::Rename(rename));
    }
    // `CREATE SEMANTIC ...` is semcast syntax, not SQL. The statement parser
    // dispatches it on its own token stream.
    let (mut statement, clauses) = match sql::parse_semcast_statement(&query)? {
        sql::SemcastStatement::Ddl(ddl, clauses) => {
            if clauses.recall.is_some()
                || clauses.confidence.is_some()
                || clauses.similarity.is_some()
                || clauses.max_error_ratio.is_some()
            {
                return Err(DataFusionError::Plan(
                    "WITH RECALL, CONFIDENCE, SIMILARITY and MAX_ERROR_RATIO qualify a query; \
                     semantic DDL takes only WITH MAX_CALLS and WITH MAX_COST"
                        .to_owned(),
                )
                .into());
            }
            return Ok(Planned::SemanticDdl(ddl, clauses));
        }
        sql::SemcastStatement::Sql(statement, clauses) => (statement, clauses),
    };
    if let Some(dml) = sql::dml::take(&statement) {
        if clauses != sql::recall::TrailingClauses::default() {
            return Err(DataFusionError::Plan(
                "UPDATE ... FROM and MERGE take no WITH clauses".to_owned(),
            )
            .into());
        }
        // Its SQL is written again from the parsed statement, which has
        // lost the SEMANTIC that marked DISTINCT ON.
        if semantic_distinct {
            return Err(DataFusionError::Plan(
                "SEMANTIC DISTINCT ON is not supported inside UPDATE ... FROM, MERGE or \
                 DELETE ... USING; deduplicate into a table first"
                    .to_owned(),
            )
            .into());
        }
        return Ok(Planned::CompatDml(dml));
    }
    // DataFusion refuses `TEMPORARY`: plan without it, and put it back on
    // the plan for `run_sql` to build the table (`sql::compat`).
    let temporary = sql::compat::demote_temporary_tables(&mut statement)?;
    if semantic_distinct && !sql::distinct::mark_semantic_distinct(&mut statement) {
        return Err(DataFusionError::Plan(
            "SEMANTIC only qualifies DISTINCT ON (<column>); a plain SEMANTIC \
             DISTINCT has no column to compare"
                .to_owned(),
        )
        .into());
    }
    // Desugar `CAST(col AS SemanticType)[.field]` into the marker UDFs before
    // planning — DataFusion can't plan the field access itself.
    if let Some(runtime) = ctx.state().config().get_extension::<SemcastRuntime>() {
        sql::typed::rewrite_semantic_casts(&mut statement, runtime.type_registry())?;
    }
    // A relevance score is best-first; SQL's default is ascending. Fix the
    // direction while it is still `None` — the logical plan has no such thing.
    sql::rank::default_relevance_desc(&mut statement);
    // `GROUP BY MEANING OF t AS topic` names a column the optimizer has not
    // created yet; bind it before the planner tries to resolve it.
    sql::cluster::reject_bad_aspects(&statement)?;
    sql::cluster::bind_meaning_labels(&mut statement);
    let mut plan = match ctx.state().statement_to_plan(statement).await {
        Ok(plan) => plan,
        Err(error) => return Err(storage::explain_missing_url(ctx, error).await.into()),
    };
    if temporary
        && let datafusion::logical_expr::LogicalPlan::Ddl(
            datafusion::logical_expr::DdlStatement::CreateMemoryTable(create),
        ) = &mut plan
    {
        create.temporary = true;
    }
    // A view keeps its statement as written, so planning it again (a
    // replaced semantic type, `types::views`) sees what a restart replays,
    // trailing clauses included: DataFusion's own text is the AST after
    // they were taken off.
    if let datafusion::logical_expr::LogicalPlan::Ddl(
        datafusion::logical_expr::DdlStatement::CreateView(create),
    ) = &mut plan
    {
        create.definition = Some(text.to_owned());
    }
    reject_handwritten_recall(&plan)?;
    match (clauses.recall, clauses.confidence) {
        // A view's plan runs inside whatever statement reads it, and the
        // recall promise is that statement's to make (optimizer::budget): a
        // target stored in the view would leak into statements that never
        // asked for one.
        (Some(_), _)
            if matches!(
                plan,
                datafusion::logical_expr::LogicalPlan::Ddl(
                    datafusion::logical_expr::DdlStatement::CreateView(_)
                )
            ) =>
        {
            return Err(datafusion::error::DataFusionError::Plan(
                "WITH RECALL is a promise about one statement's results, so a view \
                 cannot carry it: put WITH RECALL on the query that reads the view"
                    .to_owned(),
            )
            .into());
        }
        (Some(recall), confidence) => {
            plan = optimizer::rewrite::apply_recall(plan, recall, confidence)?;
        }
        // A confidence qualifies a recall target; alone it qualifies nothing.
        (None, Some(_)) => {
            return Err(datafusion::error::DataFusionError::Plan(
                "WITH CONFIDENCE certifies a WITH RECALL target; give a recall \
                 target for it to certify"
                    .to_owned(),
            )
            .into());
        }
        (None, None) => {}
    }
    if let Some(similarity) = clauses.similarity {
        plan = optimizer::distinct::apply_similarity(plan, similarity)?;
    }
    Ok(Planned::Plan(Box::new(plan), clauses))
}

/// Run one `CREATE SEMANTIC ...`-family statement; `text` is what the
/// durable catalog saves. The statements that ask the model (an index
/// build, a refresh) run on `paying`, the statement's capped copy of the
/// state when it has caps; the rest ask nothing, so a cap holds trivially.
async fn execute_semantic_ddl(
    ctx: &SessionContext,
    paying: &SessionContext,
    ddl: sql::ddl::SemanticDdl,
    text: &str,
    record: bool,
) -> Result<DataFrame> {
    match ddl {
        sql::ddl::SemanticDdl::CreateIndex { table, column } => {
            create_semantic_index(paying, &table, &column, IndexOptions::default()).await?;
            let no_rows = LogicalPlanBuilder::empty(false).build()?;
            Ok(DataFrame::new(ctx.state(), no_rows))
        }
        sql::ddl::SemanticDdl::CreateType { ty, on_exists } => {
            // Its own task: a cancelled caller (a job cancelled, a timeout)
            // can't stop it between defining the type, re-planning its views
            // and saving, which would leave the session half-replaced.
            let ctx = ctx.clone();
            let text = text.to_owned();
            let task = tokio::spawn(async move {
                let ctx = &ctx;
                let text = text.as_str();
                let runtime = index::runtime(ctx)?;
                let _types = runtime.type_registry().lock_ddl().await;
                let catalog = runtime.catalog().filter(|_| record);
                let _guard = match catalog {
                    Some(catalog) => Some(catalog.lock().await),
                    None => None,
                };
                let name = ty.name.to_lowercase();
                let registry = runtime.type_registry();
                let previous = registry.get(&name);
                // Stored answers are keyed by the name as spelled: a respelled
                // replace would ask every row again.
                if on_exists == types::registry::OnExists::Replace
                    && let Some(previous) = &previous
                    && previous.name != ty.name
                {
                    return Err(DataFusionError::Plan(format!(
                        "semantic type {} is spelled {}; replace it under that spelling, \
                         which its stored answers are keyed by",
                        ty.name, previous.name
                    ))
                    .into());
                }
                // Save what the statement did: `IF NOT EXISTS` over a defined
                // name changes nothing.
                // Which views over the type plan from their text now: one
                // that doesn't is stale for another reason, and the replace
                // leaves it be.
                let plannable = match (&previous, on_exists) {
                    (Some(_), types::registry::OnExists::Replace) => {
                        types::views::plannable_views_using(ctx, &name).await?
                    }
                    _ => Vec::new(),
                };
                // Read before anything changes: a failed read changes nothing.
                // Only views re-planned are re-saved, and only plannable ones
                // are; the read waits on the file, so off the async workers.
                let saved = match catalog.filter(|_| !plannable.is_empty()) {
                    Some(catalog) => {
                        let catalog = catalog.clone();
                        tokio::task::spawn_blocking(move || catalog.entries())
                            .await
                            .map_err(|error| DataFusionError::External(Box::new(error)))??
                    }
                    None => Vec::new(),
                };
                let defined = registry.define(ty, on_exists)?;
                let mut replanned = types::views::ReplannedViews::default();
                if defined && let Some(previous) = &previous {
                    let new = registry.get(&name).expect("just defined");
                    match types::views::replan_views_using(ctx, previous, &new, &plannable).await {
                        Ok(views) => replanned = views,
                        Err(error) => {
                            registry
                                .define((**previous).clone(), types::registry::OnExists::Replace)?;
                            return Err(error);
                        }
                    }
                }
                if let Some(catalog) = catalog.filter(|_| defined) {
                    let entry = catalog::Entry {
                        kind: catalog::EntryKind::SemanticType,
                        name: name.clone(),
                        definition: text.to_owned(),
                    };
                    let mut changes = vec![catalog::Change::Put(entry)];
                    // Saving the type moves it to the end of the replay order:
                    // the saved views that read it move after it, in order.
                    // A view's semantic columns follow it, as they did before.
                    // Every view that plans over the type moves, swapped or not:
                    // one whose plan came out the same still reads the type.
                    let names: Vec<String> = plannable.iter().map(ToString::to_string).collect();
                    for view in &names {
                        let columns = format!("{view}(");
                        for entry in saved.iter().filter(|e| {
                            (e.kind == catalog::EntryKind::Relation && &e.name == view)
                                || (e.kind == catalog::EntryKind::SemanticColumn
                                    && e.name.starts_with(&columns))
                        }) {
                            changes.push(catalog::Change::Put(entry.clone()));
                        }
                    }
                    // Unsaved, it is undone: the session matches the store.
                    let failure =
                        format!("semantic type {name} could not be saved; nothing changed");
                    if let Err(error) = catalog::save(catalog, changes, &failure).await {
                        match previous {
                            Some(previous) => {
                                registry.define(
                                    (*previous).clone(),
                                    types::registry::OnExists::Replace,
                                )?;
                            }
                            None => {
                                registry.unregister(&name);
                            }
                        }
                        replanned.restore(ctx).await;
                        // Views restored after the type: plan again.
                        registry.touch();
                        return Err(error);
                    }
                }
                // The views were swapped after the type changed: a CREATE VIEW planned
                // in between plans again.
                registry.touch();
                let no_rows = LogicalPlanBuilder::empty(false).build()?;
                Ok(DataFrame::new(ctx.state(), no_rows))
            });
            task.await
                .map_err(|error| DataFusionError::External(Box::new(error)))?
        }
        sql::ddl::SemanticDdl::DropType { name, if_exists } => {
            let runtime = index::runtime(ctx)?;
            let _types = runtime.type_registry().lock_ddl().await;
            let catalog = runtime.catalog().filter(|_| record);
            let _guard = match catalog {
                Some(catalog) => Some(catalog.lock().await),
                None => None,
            };
            let name = name.to_lowercase();
            if !runtime.type_registry().unregister(&name) && !if_exists {
                return Err(
                    DataFusionError::Plan(format!("semantic type {name} does not exist")).into(),
                );
            }
            if let Some(catalog) = catalog {
                let forget = catalog::Change::Forget {
                    kind: catalog::EntryKind::SemanticType,
                    name: name.clone(),
                };
                let failure = format!(
                    "semantic type {name} is dropped for this session but will come \
                     back after a restart"
                );
                catalog::save(catalog, vec![forget], &failure).await?;
            }
            let no_rows = LogicalPlanBuilder::empty(false).build()?;
            Ok(DataFrame::new(ctx.state(), no_rows))
        }
        sql::ddl::SemanticDdl::AddColumn {
            table,
            table_if_exists,
            name,
            text: column,
            condition,
        } => {
            if table_if_exists && !ctx.table_exist(table.as_str())? {
                let no_rows = LogicalPlanBuilder::empty(false).build()?;
                return Ok(DataFrame::new(ctx.state(), no_rows));
            }
            let column = semantic_column::SemanticColumn {
                name,
                text: column,
                condition: semir::normalize_instruction(&condition),
            };
            semantic_column::add_column(ctx, &table, column, text, record).await?;
            let no_rows = LogicalPlanBuilder::empty(false).build()?;
            Ok(DataFrame::new(ctx.state(), no_rows))
        }
        sql::ddl::SemanticDdl::DropColumn {
            table,
            table_if_exists,
            name,
            if_exists,
        } => {
            if table_if_exists && !ctx.table_exist(table.as_str())? {
                let no_rows = LogicalPlanBuilder::empty(false).build()?;
                return Ok(DataFrame::new(ctx.state(), no_rows));
            }
            semantic_column::drop_column(ctx, &table, &name, if_exists, record).await?;
            let no_rows = LogicalPlanBuilder::empty(false).build()?;
            Ok(DataFrame::new(ctx.state(), no_rows))
        }
        sql::ddl::SemanticDdl::RefreshColumn {
            table,
            name,
            explain: true,
        } => semantic_column::explain_refresh(ctx, &table, &name).await,
        sql::ddl::SemanticDdl::RefreshColumn { table, name, .. } => {
            semantic_column::refresh_column(paying, &table, &name).await?;
            let no_rows = LogicalPlanBuilder::empty(false).build()?;
            Ok(DataFrame::new(ctx.state(), no_rows))
        }
        sql::ddl::SemanticDdl::InvalidateVerdicts { predicate } => {
            invalidate_verdicts(ctx, predicate.as_deref()).await
        }
        sql::ddl::SemanticDdl::RefreshIndex { table, column } => {
            let summary = refresh_semantic_index(paying, &table, &column).await?;
            Ok(ctx.read_batch(refresh_summary_batch(summary))?)
        }
        sql::ddl::SemanticDdl::RefreshView {
            name,
            explain: true,
        } => semantic_view::explain_refresh(ctx, &name).await,
        sql::ddl::SemanticDdl::RefreshView { name, .. } => {
            semantic_view::refresh_view(paying, &name).await?;
            let no_rows = LogicalPlanBuilder::empty(false).build()?;
            Ok(DataFrame::new(ctx.state(), no_rows))
        }
        other => Err(
            DataFusionError::Plan(format!("semantic DDL not implemented yet: {other:?}")).into(),
        ),
    }
}

/// A copy of `ctx` whose state carries a fresh [`model::CallBudget`] for
/// `caps`, or `None` when nothing is capped. The physical planner (and an
/// index build) charge every model call to it.
fn capped_context(ctx: &SessionContext, caps: model::QueryCaps) -> Option<SessionContext> {
    caps.is_set().then(|| {
        let mut state = ctx.state();
        state
            .config_mut()
            .set_extension(Arc::new(model::CallBudget::new(caps)));
        SessionContext::new_with_state(state)
    })
}

/// Whether `plan` changes what the session state holds itself (a setting,
/// a prepared statement, a function) rather than a catalog every copy of the
/// state shares.
fn changes_session_state(plan: &datafusion::logical_expr::LogicalPlan) -> bool {
    use datafusion::logical_expr::{DdlStatement, LogicalPlan, Statement};
    matches!(
        plan,
        LogicalPlan::Statement(
            Statement::SetVariable(_)
                | Statement::ResetVariable(_)
                | Statement::Prepare(_)
                | Statement::Deallocate(_)
        ) | LogicalPlan::Ddl(DdlStatement::CreateFunction(_) | DdlStatement::DropFunction(_))
    )
}

/// A plain `EXPLAIN` of a DELETE or UPDATE, answered with its logical plan
/// only: DataFusion carries out a table's delete or update while planning
/// it physically, so `EXPLAIN` would change the table.
fn explain_write(
    ctx: &SessionContext,
    plan: &datafusion::logical_expr::LogicalPlan,
) -> datafusion::error::Result<Option<DataFrame>> {
    use datafusion::arrow::array::StringArray;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::logical_expr::{LogicalPlan, WriteOp};
    let LogicalPlan::Explain(explain) = plan else {
        return Ok(None);
    };
    let LogicalPlan::Dml(dml) = explain.plan.as_ref() else {
        return Ok(None);
    };
    if !matches!(dml.op, WriteOp::Delete | WriteOp::Update) {
        return Ok(None);
    }
    let schema = Arc::new(Schema::new(vec![
        Field::new("plan_type", DataType::Utf8, false),
        Field::new("plan", DataType::Utf8, false),
    ]));
    let batch = datafusion::arrow::array::RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec!["logical_plan", "physical_plan"])),
            Arc::new(StringArray::from(vec![
                explain.plan.display_indent().to_string(),
                "not shown: planning a DELETE or UPDATE carries it out".to_owned(),
            ])),
        ],
    )?;
    Ok(Some(ctx.read_batch(batch)?))
}

/// `UPDATE`/`DELETE` hand the table only the predicates DataFusion can push
/// down. A semantic one becomes an extension node it can't push, and a
/// subquery predicate is dropped outright: either way the statement would
/// touch every row. Refuse both, wherever the statement sits in the plan
/// (`EXPLAIN ANALYZE` runs it too).
fn reject_semantic_dml(plan: &datafusion::logical_expr::LogicalPlan) -> Result<()> {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::logical_expr::{Expr, LogicalPlan, WriteOp};

    let mut refusal: Option<String> = None;
    // Subqueries and constant conditions are settled only for a statement
    // that is the DML itself, not one under `EXPLAIN ANALYZE`.
    let settled = matches!(plan, LogicalPlan::Dml(_));
    plan.apply_with_subqueries(|node| {
        let LogicalPlan::Dml(dml) = node else {
            return Ok(TreeNodeRecursion::Continue);
        };
        if !matches!(dml.op, WriteOp::Delete | WriteOp::Update) {
            return Ok(TreeNodeRecursion::Continue);
        }
        let op = dml.op.to_string();
        // A filter on a semantic column is a MEANS too, under another name;
        // the planner hasn't expanded it yet, so look for its name.
        let semantic: Vec<String> = datafusion::datasource::source_as_provider(&dml.target)
            .ok()
            .and_then(|provider| {
                provider
                    .downcast_ref::<semantic_column::SemanticColumnsTable>()
                    .map(|table| table.columns().iter().map(|c| c.name.clone()).collect())
            })
            .unwrap_or_default();
        // An UPDATE assigns every column; a semantic one may only keep its
        // own value, and nothing may be computed from one — before planning,
        // that would be a MEANS hidden in an assignment.
        if dml.op == WriteOp::Update
            && !semantic.is_empty()
            && let LogicalPlan::Projection(assignments) = dml.input.as_ref()
        {
            for (field, value) in assignments.schema.fields().iter().zip(&assignments.expr) {
                let value = match value {
                    Expr::Alias(alias) => alias.expr.as_ref(),
                    other => other,
                };
                if semantic.contains(field.name()) {
                    let unchanged =
                        matches!(value, Expr::Column(column) if &column.name == field.name());
                    if !unchanged {
                        refusal = Some(format!(
                            "{} is a semantic column: it is computed, not stored, so \
                             UPDATE cannot set it",
                            field.name()
                        ));
                        return Ok(TreeNodeRecursion::Stop);
                    }
                    continue;
                }
                if value.exists(|e| {
                    Ok(matches!(e, Expr::Column(column) if semantic.contains(&column.name)))
                })? {
                    refusal = Some(format!(
                        "UPDATE cannot compute {} from a semantic column: it would ask \
                         the model for every row. Read the column into a table first",
                        field.name()
                    ));
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
        }
        // The statement's own plan: an uncorrelated subquery is a query of
        // its own, run first (`sql::dml::resolve_subqueries`), where MEANS
        // asks as anywhere; a correlated one is refused below.
        dml.input.apply(|node| {
            if let LogicalPlan::Filter(filter) = node
                && filter.predicate.exists(|e| {
                    Ok(matches!(e, Expr::Column(column) if semantic.contains(&column.name)))
                })?
            {
                refusal = Some(format!(
                    "{op} cannot filter on a semantic column: it would affect every row \
                     without asking the model. Keep the other rows instead: CREATE TABLE \
                     <new> AS SELECT * FROM <table> WHERE NOT <column>"
                ));
                return Ok(TreeNodeRecursion::Stop);
            }
            if !settled
                && let LogicalPlan::Filter(filter) = node
                && datafusion::logical_expr::utils::split_conjunction(&filter.predicate)
                    .iter()
                    .any(|condition| condition.column_refs().is_empty())
            {
                refusal = Some(format!(
                    "EXPLAIN ANALYZE cannot run a {op} with a condition naming no column: \
                     it would affect every row. Run the {op} itself"
                ));
                return Ok(TreeNodeRecursion::Stop);
            }
            for expr in node.expressions() {
                if optimizer::rewrite::contains_means(&expr)? {
                    refusal = Some(format!(
                        "{op} cannot filter on MEANS or CONFIDENCE(): it would \
                         affect every row without asking the model. Keep the other \
                         rows instead: CREATE TABLE <new> AS SELECT * FROM <table> \
                         WHERE <key> NOT IN (SELECT <key> FROM <table> WHERE ... MEANS ...)"
                    ));
                    return Ok(TreeNodeRecursion::Stop);
                }
                let extracts = expr.exists(|e| {
                    Ok(matches!(e, Expr::ScalarFunction(f) if matches!(
                        f.func.name(),
                        sql::extract_udf::SEM_EXTRACT_UDF_NAME
                            | sql::extract_udf::SEM_EXTRACT_FIELD_UDF_NAME
                            | sql::extract_udf::SEM_EXTRACT_INLINE_UDF_NAME
                    )))
                })?;
                if extracts {
                    refusal = Some(format!(
                        "{op} cannot filter on an extracted field: the table would get \
                         a condition on a column it doesn't have. Keep the other rows \
                         instead: CREATE TABLE <new> AS SELECT * FROM <table> WHERE <key> \
                         NOT IN (SELECT <key> FROM <table> WHERE <condition on the field>)"
                    ));
                    return Ok(TreeNodeRecursion::Stop);
                }
                // `= ANY (SELECT ...)` / `> ALL (...)` becomes a join whose
                // condition the table never gets: the statement would touch
                // every row. Refused, MEANS inside or not.
                if expr.exists(|e| Ok(matches!(e, Expr::SetComparison(_))))? {
                    refusal = Some(format!(
                        "{op} cannot compare with ANY or ALL of a subquery: it would \
                         affect every row. Write <column> IN (SELECT ...) instead"
                    ));
                    return Ok(TreeNodeRecursion::Stop);
                }
                let subquery = expr.exists(|e| {
                    Ok(match e {
                        Expr::InSubquery(datafusion::logical_expr::expr::InSubquery {
                            subquery,
                            ..
                        })
                        | Expr::Exists(datafusion::logical_expr::expr::Exists {
                            subquery, ..
                        })
                        | Expr::ScalarSubquery(subquery) => {
                            !settled || !subquery.outer_ref_columns.is_empty()
                        }
                        _ => false,
                    })
                })?;
                if subquery {
                    if !settled {
                        refusal = Some(format!(
                            "EXPLAIN ANALYZE cannot run a {op} with a subquery: it would \
                             affect every row. Run the {op} itself"
                        ));
                        return Ok(TreeNodeRecursion::Stop);
                    }
                    refusal = Some(format!(
                        "{op} cannot use a correlated subquery: DataFusion drops \
                         subquery predicates from {op}, so it would affect every row. Keep \
                         the other rows instead: CREATE TABLE <new> AS SELECT * FROM \
                         <table> WHERE <key> NOT IN (SELECT ...)"
                    ));
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(if refusal.is_some() {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    match refusal {
        Some(message) => Err(datafusion::error::DataFusionError::Plan(message).into()),
        None => Ok(()),
    }
}

/// `INVALIDATE VERDICTS`: select the keys the predicate picks from
/// `semcast_verdicts`, delete them and every answer given in the same call
/// ([`cache::table::with_companions`]) from the store, and answer with one
/// row, `invalidated`. Statistics and pruning curves stay: they price plans and
/// never decide a row.
async fn invalidate_verdicts(ctx: &SessionContext, predicate: Option<&str>) -> Result<DataFrame> {
    let runtime = index::runtime(ctx)?;
    let select = format!(
        "SELECT key FROM {} WHERE {}",
        cache::table::TABLE_NAME,
        predicate.unwrap_or("true")
    );
    let batches = ctx.sql(&select).await?.collect().await?;
    let mut keys = Vec::new();
    for batch in &batches {
        let column = batch
            .column(0)
            .as_any()
            .downcast_ref::<datafusion::arrow::array::StringArray>()
            .expect("key is Utf8");
        keys.extend(column.iter().flatten().filter_map(cache::table::parse_hex));
    }
    let cache = Arc::clone(runtime.cache());
    let deleted = tokio::task::spawn_blocking(move || {
        let selected: std::collections::HashSet<[u8; 16]> = keys.into_iter().collect();
        if selected.is_empty() {
            return 0;
        }
        let doomed = cache::table::with_companions(&cache.entries(), &selected);
        cache.delete_many(&doomed)
    })
    .await
    .map_err(|e| DataFusionError::External(Box::new(e)))?;
    let schema = Arc::new(datafusion::arrow::datatypes::Schema::new(vec![
        datafusion::arrow::datatypes::Field::new(
            "invalidated",
            datafusion::arrow::datatypes::DataType::Int64,
            false,
        ),
    ]));
    let batch = datafusion::arrow::array::RecordBatch::try_new(
        schema,
        vec![Arc::new(datafusion::arrow::array::Int64Array::from(vec![
            deleted as i64,
        ]))],
    )
    .expect("the count matches its schema");
    Ok(ctx.read_batch(batch)?)
}

/// `REFRESH SEMANTIC INDEX`'s answer: one row of `added`, `removed`.
fn refresh_summary_batch(summary: RefreshSummary) -> datafusion::arrow::array::RecordBatch {
    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    let schema = Arc::new(Schema::new(vec![
        Field::new("added", DataType::Int64, false),
        Field::new("removed", DataType::Int64, false),
    ]));
    datafusion::arrow::array::RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![summary.added as i64])),
            Arc::new(Int64Array::from(vec![summary.removed as i64])),
        ],
    )
    .expect("the summary matches its schema")
}

/// [`semcast_context`] with a caller-provided verdict cache.
pub fn semcast_context_with_cache(
    model: Arc<dyn ModelProvider>,
    cache: Arc<dyn SemanticCache>,
) -> SessionContext {
    SemcastContextBuilder::new(model).with_cache(cache).build()
}

/// [`semcast_context`] with every knob exposed — the server binary needs an
/// index root outside the temp dir and `information_schema` for `SHOW`.
///
/// Contexts can query files by path (`SELECT * FROM 'data.parquet'`), so any
/// SQL client can read any local file the process can, and any bucket its
/// environment reaches ([`storage`]; URLs only under
/// [`Self::with_storage_policy`]).
pub struct SemcastContextBuilder {
    model: Arc<dyn ModelProvider>,
    fallbacks: Vec<Arc<dyn ModelProvider>>,
    embedder: Option<Arc<dyn ModelProvider>>,
    scorer: Option<Arc<dyn ModelProvider>>,
    decider: Option<Arc<dyn ModelProvider>>,
    cache: Arc<dyn SemanticCache>,
    chunk_store: Option<Arc<dyn crate::index::stored::ChunkStore>>,
    information_schema: bool,
    memory_limit: Option<usize>,
    catalog: Option<catalog::Catalog>,
    max_in_flight: usize,
    max_error_ratio: f64,
    max_join_pairs: usize,
    agg_char_budget: Option<usize>,
    object_stores: Option<Arc<dyn datafusion::execution::object_store::ObjectStoreRegistry>>,
    storage_policy: storage::StoragePolicy,
}

impl SemcastContextBuilder {
    pub fn new(model: Arc<dyn ModelProvider>) -> Self {
        Self {
            model,
            fallbacks: Vec::new(),
            embedder: None,
            scorer: None,
            decider: None,
            cache: Arc::new(InMemoryCache::default()),
            chunk_store: None,
            information_schema: false,
            memory_limit: None,
            catalog: None,
            max_in_flight: crate::model::DEFAULT_MAX_IN_FLIGHT,
            max_error_ratio: crate::physical::errors::DEFAULT_MAX_ERROR_RATIO,
            max_join_pairs: crate::physical::join::DEFAULT_MAX_JOIN_PAIRS,
            agg_char_budget: None,
            object_stores: None,
            storage_policy: storage::StoragePolicy::default(),
        }
    }

    /// Cover for the session model: a request it fails on is retried against
    /// each of `fallbacks` in turn, so a provider outage costs latency instead
    /// of rows.
    ///
    /// The chain's id names every model in it, so adding a fallback
    /// invalidates cached verdicts rather than attributing one model's answer
    /// to another. An embedder left unset inherits the chain; one set
    /// explicitly through [`with_embedder`] does not.
    ///
    /// [`with_embedder`]: Self::with_embedder
    pub fn with_fallback_models(mut self, fallbacks: Vec<Arc<dyn ModelProvider>>) -> Self {
        self.fallbacks = fallbacks;
        self
    }

    /// Embed semantic indexes (and their queries) through `embedder` instead
    /// of the session model — for a dedicated embedding provider (Voyage), or
    /// when the session model can't embed (Anthropic).
    pub fn with_embedder(mut self, embedder: Arc<dyn ModelProvider>) -> Self {
        self.embedder = Some(embedder);
        self
    }

    /// A cheap chat model that pre-filters a `MEANS` no index covers, when
    /// the statement asks `WITH RECALL`: it scores every row by its P("yes")
    /// (it must report logprobs, as Ollama does), and the session model
    /// verifies only rows above a floor calibrated to the target on a
    /// labeled sample. Without `WITH RECALL` it is never asked. It gets its
    /// own cap on requests in flight.
    pub fn with_scorer(mut self, scorer: Arc<dyn ModelProvider>) -> Self {
        self.scorer = Some(scorer);
        self
    }

    /// The model closed questions go to: `MEANS` verdicts (filters,
    /// labels, `CONFIDENCE`, calibration labels), semantic join pairs and
    /// `RELEVANCE TO` scores. A decision model
    /// ([`crate::model::SystemOneProvider`]) or any chat model; the session
    /// model keeps the open questions (`CAST`, `MEANING OF` names,
    /// `sem_agg`). Stored answers are keyed by the model that gave them, so
    /// a decider change asks afresh. It gets its own cap on requests in
    /// flight, and the session's fallbacks
    /// ([`with_fallback_models`](Self::with_fallback_models)) cover it too:
    /// a chat model answers a closed question from its prompt.
    pub fn with_decider(mut self, decider: Arc<dyn ModelProvider>) -> Self {
        self.decider = Some(decider);
        self
    }

    pub fn with_cache(mut self, cache: Arc<dyn SemanticCache>) -> Self {
        self.cache = cache;
        self
    }

    /// Keep semantic-index chunks and vectors in `store` (the store file,
    /// via [`index::stored::SqliteChunkStore`]) so indexes survive a
    /// restart without re-embedding. In memory by default.
    pub fn with_chunk_store(mut self, store: Arc<dyn crate::index::stored::ChunkStore>) -> Self {
        self.chunk_store = Some(store);
        self
    }

    pub fn with_information_schema(mut self, on: bool) -> Self {
        self.information_schema = on;
        self
    }

    /// Cap the memory operators may reserve, in bytes. Operators that buffer
    /// (a sort, a `WITH RECALL` scan sampling its whole input) fail a query
    /// that would exceed it with a resources-exhausted error, rather than
    /// exhausting the process. Unbounded by default.
    pub fn with_memory_limit(mut self, bytes: usize) -> Self {
        self.memory_limit = Some(bytes);
        self
    }

    /// Save schemas, tables, views, semantic types and semantic indexes to
    /// `catalog` as they are defined; [`restore_catalog`] brings them back
    /// in the next process.
    pub fn with_catalog(mut self, catalog: catalog::Catalog) -> Self {
        self.catalog = Some(catalog);
        self
    }

    /// Cap the model requests in flight at once, across every query the
    /// session runs (default [`DEFAULT_MAX_IN_FLIGHT`]). The session model
    /// and its fallbacks share the cap; a separate embedder gets its own.
    ///
    /// [`DEFAULT_MAX_IN_FLIGHT`]: crate::model::DEFAULT_MAX_IN_FLIGHT
    pub fn with_max_in_flight(mut self, requests: usize) -> Self {
        self.max_in_flight = requests;
        self
    }

    /// Fail a statement once more than `ratio` of the rows one operator
    /// asked the model about fail (judged after 10 rows; default
    /// [`DEFAULT_MAX_ERROR_RATIO`], `1` never fails). A statement may set
    /// its own with `WITH MAX_ERROR_RATIO`.
    ///
    /// [`DEFAULT_MAX_ERROR_RATIO`]: crate::physical::errors::DEFAULT_MAX_ERROR_RATIO
    pub fn with_max_error_ratio(mut self, ratio: f64) -> Self {
        self.max_error_ratio = ratio;
        self
    }

    /// The semantic join guard (default [`DEFAULT_MAX_JOIN_PAIRS`]): a join
    /// asks every pair of distinct texts up to this many pairs; beyond it,
    /// each left text only its nearest right texts by embedding, and with no
    /// embedder the join is refused.
    ///
    /// [`DEFAULT_MAX_JOIN_PAIRS`]: crate::physical::join::DEFAULT_MAX_JOIN_PAIRS
    pub fn with_max_join_pairs(mut self, pairs: usize) -> Self {
        self.max_join_pairs = pairs;
        self
    }

    /// Read at most `chars` of member text per `sem_agg` call; a bigger
    /// group is map-reduced (default
    /// [`DEFAULT_AGG_CHAR_BUDGET`](physical::aggregate::DEFAULT_AGG_CHAR_BUDGET);
    /// [`agg_char_budget_for_context`](physical::aggregate::agg_char_budget_for_context)
    /// derives one from a model's context length).
    pub fn with_agg_char_budget(mut self, chars: usize) -> Self {
        self.agg_char_budget = Some(chars);
        self
    }

    /// Resolve `s3://`, `gs://`, `http://`... locations through `registry`
    /// instead of [`storage::EnvObjectStores`], which builds each bucket's
    /// store from the environment.
    pub fn with_object_store_registry(
        mut self,
        registry: Arc<dyn datafusion::execution::object_store::ObjectStoreRegistry>,
    ) -> Self {
        self.object_stores = Some(registry);
        self
    }

    /// What SQL may reach through the default registry: `http(s)://`
    /// locations and instance-metadata credentials are off unless `policy`
    /// turns them on ([`storage::StoragePolicy`]). Ignored with
    /// [`Self::with_object_store_registry`].
    pub fn with_storage_policy(mut self, policy: storage::StoragePolicy) -> Self {
        self.storage_policy = policy;
        self
    }

    pub fn build(self) -> SessionContext {
        // One type registry, shared between the runtime (DDL dispatch) and the
        // marker UDFs (which resolve type fields at plan time).
        let types = Arc::new(crate::types::registry::TypeRegistry::default());
        // Wrap once, here, so the runtime and the physical planner hold the
        // same chain — they take separate handles to the session model.
        // The same fallbacks cover the decider, if there is one.
        let with_fallbacks = |primary: Arc<dyn ModelProvider>| -> Arc<dyn ModelProvider> {
            if self.fallbacks.is_empty() {
                primary
            } else {
                Arc::new(crate::model::FallbackProvider::new(
                    primary,
                    self.fallbacks.clone(),
                ))
            }
        };
        let model = with_fallbacks(self.model);
        let decider = self.decider.map(&with_fallbacks);
        // One queue per provider, in front of everything that calls it.
        let model: Arc<dyn ModelProvider> =
            Arc::new(crate::model::Scheduler::new(model, self.max_in_flight));
        let mut runtime = SemcastRuntime::new(Arc::clone(&model))
            .with_type_registry(Arc::clone(&types))
            .with_cache(Arc::clone(&self.cache));
        if let Some(embedder) = self.embedder {
            runtime = runtime.with_embedder(Arc::new(crate::model::Scheduler::new(
                embedder,
                self.max_in_flight,
            )));
        }
        let decider: Option<Arc<dyn ModelProvider>> = decider.map(|decider| {
            Arc::new(crate::model::Scheduler::new(decider, self.max_in_flight)) as _
        });
        if let Some(decider) = &decider {
            runtime = runtime.with_decider(Arc::clone(decider));
        }
        let scorer: Option<Arc<dyn ModelProvider>> = self
            .scorer
            .map(|scorer| Arc::new(crate::model::Scheduler::new(scorer, self.max_in_flight)) as _);
        // The physical planner uses a scorer only when it is not the model
        // that verifies, which would save nothing; the budget rule must agree.
        let distinct_scorer = scorer
            .as_ref()
            .is_some_and(|scorer| scorer.id() != runtime.decider().id());
        runtime = runtime.with_scorer(distinct_scorer);
        if let Some(store) = self.chunk_store {
            runtime = runtime.with_chunk_store(store);
        }
        if let Some(catalog) = self.catalog {
            runtime = runtime.with_catalog(catalog);
        }
        runtime.set_max_join_pairs(self.max_join_pairs);
        if let Some(chars) = self.agg_char_budget {
            runtime = runtime.with_agg_char_budget(chars);
        }
        // One runtime, two holders: the session config (where the physical
        // planner and the public API find it) and the means rewrite rule,
        // which needs the index map at plan time and has no route to a
        // `SessionConfig` extension of its own.
        let runtime = Arc::new(runtime);
        let config = SessionConfig::new()
            .with_extension(Arc::clone(&runtime))
            .with_information_schema(self.information_schema);
        // Remote locations resolve lazily, per bucket: in place before the
        // catalog replays, which may name them.
        let policy = self.storage_policy;
        let object_stores = self
            .object_stores
            .unwrap_or_else(|| Arc::new(storage::EnvObjectStores::new(policy)));
        // DataFusion caches a table's file listing forever by default: a
        // served table would never see a file added, and would read a
        // rewritten one at its old size ("corrupt footer"). Listing is cheap
        // next to a query; the footer and statistics caches stay, checked
        // against each file's current size and modified time.
        let caches = datafusion::execution::cache::cache_manager::CacheManagerConfig::default()
            .with_list_files_cache_limit(0);
        let mut runtime_env = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_object_store_registry(object_stores)
            .with_cache_manager(caches);
        if let Some(bytes) = self.memory_limit {
            runtime_env = runtime_env.with_memory_limit(bytes, 1.0);
        }
        let runtime_env = runtime_env
            .build_arc()
            .expect("a runtime env with no disk manager config always builds");
        let state = SessionStateBuilder::new()
            .with_default_features()
            .with_config(config)
            .with_runtime_env(runtime_env)
            .with_analyzer_rule(Arc::new(semantic_column::SemanticColumnsRule))
            .with_optimizer_rule(Arc::new(MeansRewriteRule::new(Arc::clone(&runtime))))
            .with_optimizer_rule(Arc::new(
                crate::optimizer::extract::ExtractRewriteRule::new(Arc::clone(&types)),
            ))
            .with_optimizer_rule(Arc::new(RelevanceRewriteRule))
            .with_optimizer_rule(Arc::new(
                crate::optimizer::aggregate::SemAggregateRewriteRule,
            ))
            .with_optimizer_rule(Arc::new(ClusterRewriteRule))
            .with_optimizer_rule(Arc::new(DistinctRewriteRule))
            // Last: it reads where every MEANS filter ended up.
            .with_optimizer_rule(Arc::new(crate::optimizer::budget::RecallBudgetRule::new(
                Arc::clone(&runtime),
            )))
            .with_query_planner(Arc::new(
                SemcastQueryPlanner::new(model, self.cache)
                    .with_decider(decider)
                    .with_scorer(scorer)
                    .with_max_error_ratio(self.max_error_ratio),
            ))
            .build();
        let ctx = SessionContext::new_with_state(state);
        ctx.register_udf(sql::means_udf::means_udf());
        ctx.register_udf(sql::match_udf::means_match_udf());
        ctx.register_udf(sql::confidence_udf::confidence_udf());
        ctx.register_udf(sql::rank_udf::relevance_udf());
        ctx.register_udf(sql::cluster_udf::meaning_of_udf());
        ctx.register_udf(sql::distinct_udf::semantic_key_udf());
        ctx.register_udaf(sql::agg_udf::sem_agg_udaf());
        // Marker UDFs for typed extraction, sharing the runtime's registry so
        // they resolve type fields at plan time.
        for udf in sql::extract_udf::extract_udfs(types) {
            ctx.register_udf(udf);
        }
        // Registered on the catalog, which the rebuild below keeps.
        ctx.register_table(
            cache::table::TABLE_NAME,
            Arc::new(cache::table::VerdictsTable::new(Arc::clone(
                runtime.cache(),
            ))),
        )
        .expect("semcast_verdicts registers on a fresh context");
        // Must stay last: it consumes and rebuilds the context (everything
        // registered above carries over via `new_from_existing`).
        enable_url_table(ctx)
    }
}

/// [`SessionContext::enable_url_table`], but a name is read as a file only
/// when it looks like a path or a URL: `'data/t.csv'`, `'s3://b/k/'`.
/// DataFusion's own reads any name, so a directory in the server's working
/// folder (`target`, `examples`) is a table that "already exists" to
/// `CREATE TABLE target`.
fn enable_url_table(ctx: SessionContext) -> SessionContext {
    use datafusion::catalog::{DynamicFileCatalog, UrlTableFactory};
    use datafusion::datasource::dynamic_file::DynamicListTableFactory;

    let factory = Arc::new(PathTables(DynamicListTableFactory::default()));
    let catalog_list = Arc::new(DynamicFileCatalog::new(
        Arc::clone(ctx.state().catalog_list()),
        Arc::clone(&factory) as Arc<dyn UrlTableFactory>,
    ));
    let session_id = ctx.session_id();
    let ctx: SessionContext = ctx
        .into_state_builder()
        .with_session_id(session_id)
        .with_catalog_list(catalog_list)
        .build()
        .into();
    factory.0.session_store().with_state(ctx.state_weak_ref());
    ctx
}

/// The URL-table factory, for names that look like paths or URLs only.
#[derive(Debug)]
struct PathTables(datafusion::datasource::dynamic_file::DynamicListTableFactory);

#[async_trait::async_trait]
impl datafusion::catalog::UrlTableFactory for PathTables {
    async fn try_new(
        &self,
        url: &str,
    ) -> datafusion::error::Result<Option<Arc<dyn datafusion::catalog::TableProvider>>> {
        if !looks_like_a_path(url) {
            return Ok(None);
        }
        self.0.try_new(url).await
    }
}

/// A separator, an extension or a scheme: what no bare table name has.
fn looks_like_a_path(name: &str) -> bool {
    name.contains(['/', '\\', '.', ':'])
}

/// A recall target is the statement's (`WITH RECALL`, split across its lossy
/// filters by `optimizer::budget`), so a `means()` written with a third or
/// fourth argument is refused here: in a view it would leak into statements
/// that read it, and beside other filters it would claim to be the
/// statement's target. `apply_recall` adds those arguments after this check.
fn reject_handwritten_recall(plan: &datafusion::logical_expr::LogicalPlan) -> Result<()> {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    let mut found = false;
    plan.apply_with_subqueries(|node| {
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                if let datafusion::logical_expr::Expr::ScalarFunction(call) = e
                    && call.func.name() == sql::means_udf::MEANS_UDF_NAME
                    && call.args.len() > 2
                {
                    found = true;
                    return Ok(TreeNodeRecursion::Stop);
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })?;
    if found {
        return Err(datafusion::error::DataFusionError::Plan(
            "a means() with a recall argument (written by hand, or stored in a \
             view this statement reads) is refused: a recall target belongs to \
             the whole statement, so end the statement WITH RECALL r instead"
                .to_owned(),
        )
        .into());
    }
    Ok(())
}
