//! Maps semcast logical extension nodes to physical operators.
//!
//! DataFusion hook: a `QueryPlanner` that wraps the default planner with a
//! semcast `ExtensionPlanner`, installed by [`semcast_context`].
//!
//! [`semcast_context`]: crate::semcast_context

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::common::DFSchema;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::context::QueryPlanner;
use datafusion::execution::session_state::SessionState;
use datafusion::logical_expr::{LogicalPlan, UserDefinedLogicalNode};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_planner::{DefaultPhysicalPlanner, ExtensionPlanner, PhysicalPlanner};

use crate::cache::SemanticCache;
use crate::index::SemanticIndex;
use crate::index::registry::{SemcastRuntime, column_behind_casts, qualified_name};
use crate::logical::{
    SemAggregateNode, SemClassifyNode, SemClusterNode, SemDistinctNode, SemExtractNode,
    SemFilterNode, SemJoinNode, SemRankNode,
};
use crate::model::{CallBudget, ModelProvider};
use crate::optimizer::calibrate::DEFAULT_CALIBRATION_SAMPLE;
use crate::physical::errors::{DEFAULT_MAX_ERROR_RATIO, MaxErrorRatio};
use crate::physical::index_scan::{CalibrationConfig, ChunkEvidence, IndexScanExec};
use crate::physical::score_scan::ScorerHealth;
use crate::physical::store_lookup::{StoreEvidence, StoreLookupExec};
use crate::physical::{
    DocVectors, ScoreScanExec, SemAggregateExec, SemClassifyExec, SemClusterExec, SemDistinctExec,
    SemExtractExec, SemJoinExec, SemRankExec, VerifyExec,
};

/// The default DataFusion planner plus semcast extension planning.
#[derive(Debug)]
pub struct SemcastQueryPlanner {
    model: Arc<dyn ModelProvider>,
    /// Answers closed questions; see [`Self::with_decider`].
    decider: Option<Arc<dyn ModelProvider>>,
    cache: Arc<dyn SemanticCache>,
    scorer: Option<(Arc<dyn ModelProvider>, Arc<ScorerHealth>)>,
    max_error_ratio: f64,
}

impl SemcastQueryPlanner {
    pub fn new(model: Arc<dyn ModelProvider>, cache: Arc<dyn SemanticCache>) -> Self {
        Self {
            model,
            decider: None,
            cache,
            scorer: None,
            max_error_ratio: DEFAULT_MAX_ERROR_RATIO,
        }
    }

    /// The session's max error ratio (see [`crate::physical::errors`]); a
    /// statement's own `WITH MAX_ERROR_RATIO` overrides it.
    pub fn with_max_error_ratio(mut self, ratio: f64) -> Self {
        self.max_error_ratio = ratio;
        self
    }

    /// The model closed questions go to (`MEANS`, `CONFIDENCE`, join
    /// pairs, relevance scores); `None` leaves them with the session model.
    pub fn with_decider(mut self, decider: Option<Arc<dyn ModelProvider>>) -> Self {
        self.decider = decider;
        self
    }

    /// A cheap model whose P("yes") pre-filters an unindexed `MEANS` under
    /// `WITH RECALL`; see [`ScoreScanExec`].
    pub fn with_scorer(mut self, scorer: Option<Arc<dyn ModelProvider>>) -> Self {
        self.scorer = scorer.map(|scorer| (scorer, Arc::new(ScorerHealth::default())));
        self
    }
}

#[async_trait]
impl QueryPlanner for SemcastQueryPlanner {
    async fn create_physical_plan(
        &self,
        logical_plan: &LogicalPlan,
        session_state: &SessionState,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let planner = DefaultPhysicalPlanner::with_extension_planners(vec![Arc::new(
            SemcastExtensionPlanner {
                model: Arc::clone(&self.model),
                decider: Arc::clone(self.decider.as_ref().unwrap_or(&self.model)),
                cache: Arc::clone(&self.cache),
                scorer: self.scorer.clone(),
                max_error_ratio: session_state
                    .config()
                    .get_extension::<MaxErrorRatio>()
                    .map_or(self.max_error_ratio, |ratio| ratio.0),
            },
        )]);
        let plan = planner
            .create_physical_plan(logical_plan, session_state)
            .await?;
        tracing::info!(
            target: "semcast::plan",
            "optimised plan:\n{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
        );
        Ok(plan)
    }
}

/// Plans `SemFilter` (and eventually `SemExtract`) extension nodes. Today
/// every `SemFilter` becomes a verify-only [`VerifyExec`] — correct first,
/// cheap later; funnel stages slot in with roadmap step 2.
struct SemcastExtensionPlanner {
    /// Open questions: extraction, group names, `sem_agg`.
    model: Arc<dyn ModelProvider>,
    /// Closed questions: verdicts and scores. The session model unless the
    /// session has a decider.
    decider: Arc<dyn ModelProvider>,
    cache: Arc<dyn SemanticCache>,
    scorer: Option<(Arc<dyn ModelProvider>, Arc<ScorerHealth>)>,
    /// This statement's max error ratio, for every operator that asks.
    max_error_ratio: f64,
}

#[async_trait]
impl ExtensionPlanner for SemcastExtensionPlanner {
    async fn plan_extension(
        &self,
        planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        session_state: &SessionState,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        // A capped statement (`WITH MAX_CALLS` / `WITH MAX_COST`) carries a
        // budget on its state: every model an operator holds charges it.
        let budget = session_state.config().get_extension::<CallBudget>();
        let charge = |model: &Arc<dyn ModelProvider>| -> Result<Arc<dyn ModelProvider>> {
            match &budget {
                Some(budget) => Ok(budget.wrap(Arc::clone(model), true, false)?),
                None => Ok(Arc::clone(model)),
            }
        };
        let charge_index = |index: Arc<dyn SemanticIndex>| -> Result<Arc<dyn SemanticIndex>> {
            match &budget {
                Some(budget) => {
                    Ok(index.rewrap_embedder(&|embedder| budget.wrap(embedder, false, true))?)
                }
                None => Ok(index),
            }
        };
        if let Some(filter) = node.as_any().downcast_ref::<SemFilterNode>() {
            let model = charge(&self.decider)?;
            let text = planner.create_physical_expr(
                &filter.text,
                logical_inputs[0].schema(),
                session_state,
            )?;
            // The store answers first: every row whose question it has
            // already answered is settled before any pre-filter or call, and
            // the later stages honour its "yes" (see `StoreLookupExec`).
            let store = Arc::new(StoreEvidence::default());
            // Where this condition's answers on this column are counted, by
            // the stages that see an unbiased view of it.
            let stats_key = crate::physical::verify::stats_key(
                &filter.condition,
                &self.decider.id(),
                &filter.text.to_string(),
            );
            // What the store has seen of this filter, for the estimate below.
            let input_rows = match physical_inputs[0]
                .partition_statistics(None)
                .map(|s| s.num_rows)
            {
                Ok(datafusion::common::stats::Precision::Exact(rows))
                | Ok(datafusion::common::stats::Precision::Inexact(rows)) => Some(rows),
                _ => None,
            };
            let prompt_chars =
                crate::physical::verify::synthesize_means_prompt(&filter.condition).len();
            let estimate = |index: bool, scorer: bool, chunks_per_row: Option<usize>| {
                let estimate = crate::optimizer::funnel::derive_funnel(
                    &crate::optimizer::funnel::FunnelFacts {
                        input_rows,
                        index,
                        scorer,
                        chunks_per_row,
                        prompt_chars,
                        recall: filter.recall,
                        certified: filter.confidence.is_some(),
                        sample: DEFAULT_CALIBRATION_SAMPLE,
                        label_budget: crate::optimizer::calibrate::CALIBRATION_LABEL_BUDGET,
                        stats: self.cache.stats(stats_key),
                        curve: self.cache.curve(crate::physical::verify::curve_key(
                            stats_key,
                            index && scorer && filter.recall.is_some(),
                        )),
                        model: self.decider.id(),
                    },
                );
                match &budget {
                    Some(budget) => estimate.check_caps(budget.caps()),
                    None => estimate,
                }
            };
            let looked_up: Arc<dyn ExecutionPlan> = Arc::new(StoreLookupExec::new(
                Arc::clone(&physical_inputs[0]),
                Arc::clone(&text),
                filter.condition.clone(),
                self.decider.id(),
                Arc::clone(&self.cache),
                Arc::clone(&store),
            ));
            // Funnel when an index covers the filtered column: index scan
            // prunes, verify reads the survivors (their top chunks only
            // under a recall target). No index
            // (or an unresolvable text expr) → verify-only, correct but full
            // price.
            let index = resolve_index(filter, logical_inputs[0].schema(), session_state)
                .map(charge_index)
                .transpose()?;
            if let Some(index) = index {
                let params = index.search_params();
                // WITH RECALL: the scan calibrates its own floor at execution
                // time by labeling a sample — same model and cache as verify.
                let calibration = filter.recall.map(|target_recall| CalibrationConfig {
                    target_recall,
                    confidence: filter.confidence,
                    sample_size: DEFAULT_CALIBRATION_SAMPLE,
                    model: Arc::clone(&model),
                    cache: Arc::clone(&self.cache),
                    stats_key: Some(stats_key),
                });
                let evidence = Arc::new(ChunkEvidence::default());
                let has_calibration = calibration.is_some();
                let mut scan = IndexScanExec::new(
                    looked_up,
                    Arc::clone(&text),
                    filter.condition.clone(),
                    index,
                    params,
                    calibration,
                    Arc::clone(&evidence),
                )
                .with_store_evidence(Arc::clone(&store));
                let mut joint = false;
                // An index and a scorer under a recall target: one funnel,
                // both floors chosen together (`optimizer::joint`).
                if let Some((scorer, health)) = self
                    .scorer
                    .as_ref()
                    .filter(|(scorer, _)| scorer.id() != self.decider.id())
                    .filter(|_| has_calibration)
                {
                    scan = scan.with_scorer(charge(scorer)?, Arc::clone(health));
                    joint = true;
                }
                let scan = Arc::new(scan);
                // Verify reads chunks only where calibration measures what
                // they lose (and falls back to full text when it is too
                // much). Uncalibrated, nothing would: chunks miss matches
                // whose evidence sits elsewhere, so verify reads full text.
                let verify = if has_calibration {
                    VerifyExec::new_with_evidence(
                        scan,
                        text,
                        filter.condition.clone(),
                        Arc::clone(&model),
                        Arc::clone(&self.cache),
                        evidence,
                        params.chunks_per_doc,
                    )
                } else {
                    VerifyExec::new(
                        scan,
                        text,
                        filter.condition.clone(),
                        Arc::clone(&model),
                        Arc::clone(&self.cache),
                    )
                };
                return Ok(Some(Arc::new(
                    verify
                        .with_store_evidence(store)
                        .with_estimate(estimate(
                            true,
                            joint,
                            has_calibration.then_some(params.chunks_per_doc),
                        ))
                        .with_max_error_ratio(self.max_error_ratio),
                )));
            }
            // No index, but a scorer and a recall target: the scorer reads
            // every row, verify reads those above a calibrated floor. Without
            // a target there is nothing to calibrate against, and the scorer
            // stays out of the way.
            let mut input = looked_up;
            let mut prefiltered = false;
            // A scorer that is the session model would save nothing, and
            // under one id its answers are the session model's verdicts.
            let scorer = self
                .scorer
                .as_ref()
                .filter(|(scorer, _)| scorer.id() != self.decider.id());
            if let (Some((scorer, health)), Some(target_recall)) = (scorer, filter.recall) {
                input = Arc::new(
                    ScoreScanExec::new(
                        input,
                        Arc::clone(&text),
                        filter.condition.clone(),
                        charge(scorer)?,
                        Arc::clone(health),
                        CalibrationConfig {
                            target_recall,
                            confidence: filter.confidence,
                            sample_size: DEFAULT_CALIBRATION_SAMPLE,
                            model: Arc::clone(&model),
                            cache: Arc::clone(&self.cache),
                            stats_key: Some(stats_key),
                        },
                    )
                    .with_store_evidence(Arc::clone(&store))
                    .with_max_error_ratio(self.max_error_ratio),
                );
                prefiltered = true;
            }
            let mut verify = VerifyExec::new(
                input,
                text,
                filter.condition.clone(),
                Arc::clone(&model),
                Arc::clone(&self.cache),
            )
            .with_store_evidence(store)
            .with_estimate(estimate(false, prefiltered, None))
            .with_max_error_ratio(self.max_error_ratio);
            // Behind a scorer, verify sees mostly matches: its rate would
            // mislead the optimizer, and calibration's labels count instead.
            if !prefiltered {
                verify = verify.with_stats_key(stats_key);
            }
            return Ok(Some(Arc::new(verify)));
        }
        if let Some(join) = node.as_any().downcast_ref::<SemJoinNode>() {
            let (left, right) = (logical_inputs[0].schema(), logical_inputs[1].schema());
            let left_text = planner.create_physical_expr(&join.left_text, left, session_state)?;
            let right_text =
                planner.create_physical_expr(&join.right_text, right, session_state)?;
            let residual = join
                .residual
                .as_ref()
                .map(|residual| planner.create_physical_expr(residual, &join.schema, session_state))
                .transpose()?;
            let on = join
                .on
                .iter()
                .map(|(l, r)| {
                    Ok((
                        planner.create_physical_expr(l, left, session_state)?,
                        planner.create_physical_expr(r, right, session_state)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let runtime = session_state
                .config()
                .get_extension::<SemcastRuntime>()
                .ok_or_else(|| DataFusionError::Plan("not a semcast session".to_owned()))?;
            // Blocking compares both sides in one embedding space: an index
            // over either column (whose embedder vectors the other side too),
            // else the session embedder, else none.
            let index = [(&join.left_text, left), (&join.right_text, right)]
                .into_iter()
                .find_map(|(text, schema)| {
                    column_behind_casts(text)
                        .and_then(|column| qualified_name(column, schema).ok())
                        .and_then(|(table, field)| index_for(&table, &field, session_state))
                })
                .map(charge_index)
                .transpose()?;
            let vectors = match index {
                Some(index) => Some(DocVectors::Index(index)),
                None if runtime.embedder().embeds() => Some(DocVectors::Embed {
                    embedder: match &budget {
                        Some(budget) => budget.wrap(Arc::clone(runtime.embedder()), false, true)?,
                        None => Arc::clone(runtime.embedder()),
                    },
                    store: Arc::clone(runtime.chunk_store()),
                    dims: Arc::clone(runtime.embed_dims()),
                }),
                None => None,
            };
            return Ok(Some(Arc::new(
                SemJoinExec::new(
                    Arc::clone(&physical_inputs[0]),
                    Arc::clone(&physical_inputs[1]),
                    left_text,
                    right_text,
                    on,
                    join.nulls_equal,
                    residual,
                    join.instruction.clone(),
                    join.at_most,
                    runtime.max_join_pairs(),
                    vectors,
                    charge(&self.decider)?,
                    Arc::clone(&self.cache),
                )
                .with_max_error_ratio(self.max_error_ratio),
            )));
        }
        if let Some(distinct) = node.as_any().downcast_ref::<SemDistinctNode>() {
            let schema = logical_inputs[0].schema();
            let text = planner.create_physical_expr(&distinct.text, schema, session_state)?;
            let vectors = doc_vectors_for(&distinct.text, schema, session_state, budget.as_ref())?;
            return Ok(Some(Arc::new(SemDistinctExec::new(
                Arc::clone(&physical_inputs[0]),
                text,
                distinct.similarity,
                crate::logical::sem_distinct::key_column_name(distinct.id),
                vectors,
            )?)));
        }
        if let Some(cluster) = node.as_any().downcast_ref::<SemClusterNode>() {
            let schema = logical_inputs[0].schema();
            let text = planner.create_physical_expr(&cluster.text, schema, session_state)?;
            let vectors = doc_vectors_for(&cluster.text, schema, session_state, budget.as_ref())?;
            let model = charge(&self.model)?;
            return Ok(Some(Arc::new(
                SemClusterExec::new(
                    Arc::clone(&physical_inputs[0]),
                    text,
                    cluster.k,
                    crate::logical::sem_cluster::label_column_name(cluster.id),
                    vectors,
                    Arc::clone(&model),
                    Arc::clone(&self.cache),
                )?
                .with_max_error_ratio(self.max_error_ratio),
            )));
        }
        if let Some(aggregate) = node.as_any().downcast_ref::<SemAggregateNode>() {
            let schema = logical_inputs[0].schema();
            let calls = aggregate
                .calls
                .iter()
                .map(|call| {
                    Ok(crate::physical::aggregate::AggCall {
                        column: schema.index_of_column(&call.column)?,
                        instruction: call.instruction.clone(),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let char_budget = session_state
                .config()
                .get_extension::<SemcastRuntime>()
                .map_or(
                    crate::physical::aggregate::DEFAULT_AGG_CHAR_BUDGET,
                    |runtime| runtime.agg_char_budget(),
                );
            return Ok(Some(Arc::new(
                SemAggregateExec::new(
                    Arc::clone(&physical_inputs[0]),
                    calls,
                    char_budget,
                    charge(&self.model)?,
                    Arc::clone(&self.cache),
                )?
                .with_max_error_ratio(self.max_error_ratio),
            )));
        }
        if let Some(classify) = node.as_any().downcast_ref::<SemClassifyNode>() {
            let model = charge(&self.decider)?;
            let schema = logical_inputs[0].schema();
            let text = planner.create_physical_expr(&classify.text, schema, session_state)?;
            let guard = classify
                .guard
                .as_ref()
                .map(|guard| planner.create_physical_expr(guard, schema, session_state))
                .transpose()?;
            let unguarded = guard.is_none();
            let mut exec = SemClassifyExec::new(
                Arc::clone(&physical_inputs[0]),
                text,
                classify.conditions.clone(),
                guard,
                classify.output,
                classify.column_names(),
                Arc::clone(&model),
                Arc::clone(&self.cache),
            )?
            .with_max_error_ratio(self.max_error_ratio);
            // Every row reaches an unguarded label, so its answers are the
            // condition's own rate on this column.
            if unguarded {
                let text = classify.text.to_string();
                exec = exec.with_stats_keys(
                    classify
                        .conditions
                        .iter()
                        .map(|c| crate::physical::verify::stats_key(c, &self.decider.id(), &text))
                        .collect(),
                );
            }
            return Ok(Some(Arc::new(exec)));
        }
        if let Some(rank) = node.as_any().downcast_ref::<SemRankNode>() {
            let model = charge(&self.decider)?;
            let text = planner.create_physical_expr(
                &rank.text,
                logical_inputs[0].schema(),
                session_state,
            )?;
            // An index only picks candidates: a computed expression, or a
            // column no index covers, is scored row by row on its full text.
            // A column that names no table (a subquery's computed column)
            // has no index either.
            let index = column_behind_casts(&rank.text)
                .and_then(|column| qualified_name(column, logical_inputs[0].schema()).ok())
                .and_then(|(table, field)| index_for(&table, &field, session_state))
                .map(charge_index)
                .transpose()?;
            let chunks_per_doc = index
                .as_ref()
                .map_or(0, |index| index.search_params().chunks_per_doc);
            return Ok(Some(Arc::new(
                SemRankExec::new(
                    Arc::clone(&physical_inputs[0]),
                    text,
                    rank.query.clone(),
                    rank.candidates(),
                    crate::logical::sem_rank::score_column_name(rank.id),
                    index,
                    chunks_per_doc,
                    Arc::clone(&model),
                    Arc::clone(&self.cache),
                )?
                .with_max_error_ratio(self.max_error_ratio),
            )));
        }
        if let Some(extract) = node.as_any().downcast_ref::<SemExtractNode>() {
            let model = charge(&self.model)?;
            let source = planner.create_physical_expr(
                &extract.source,
                logical_inputs[0].schema(),
                session_state,
            )?;
            return Ok(Some(Arc::new(
                SemExtractExec::new(
                    Arc::clone(&physical_inputs[0]),
                    source,
                    extract.target.clone(),
                    extract.id,
                    Arc::clone(&model),
                    Arc::clone(&self.cache),
                )?
                .with_max_error_ratio(self.max_error_ratio)
                .flagging_failed(extract.flag_failed)?
                .judging(extract.judged.clone()),
            )));
        }
        Ok(None)
    }
}

/// The registered index for the filtered column, if the text expression
/// resolves to a plain qualified column. Resolution is deliberately exact:
/// computed expressions or alias-erased qualifiers plan verify-only rather
/// than borrow a possibly-wrong index.
fn resolve_index(
    filter: &SemFilterNode,
    schema: &DFSchema,
    session_state: &SessionState,
) -> Option<Arc<dyn SemanticIndex>> {
    session_state
        .config()
        .get_extension::<SemcastRuntime>()?
        .index_for_text(&filter.text, schema)
}

/// The document vectors a set-level operator over `text` reads: an index
/// over the column, or the column vectored with the session's embedder (a
/// computed or subquery column has no index).
fn doc_vectors_for(
    text: &datafusion::logical_expr::Expr,
    schema: &DFSchema,
    session_state: &SessionState,
    budget: Option<&Arc<CallBudget>>,
) -> Result<DocVectors> {
    let index = column_behind_casts(text)
        .and_then(|column| qualified_name(column, schema).ok())
        .and_then(|(table, field)| index_for(&table, &field, session_state));
    if let Some(index) = index {
        return Ok(DocVectors::Index(match budget {
            Some(budget) => {
                index.rewrap_embedder(&|embedder| budget.wrap(embedder, false, true))?
            }
            None => index,
        }));
    }
    let runtime = session_state
        .config()
        .get_extension::<SemcastRuntime>()
        .ok_or_else(|| DataFusionError::Plan("not a semcast session".to_owned()))?;
    let embedder = match budget {
        Some(budget) => budget.wrap(Arc::clone(runtime.embedder()), false, true)?,
        None => Arc::clone(runtime.embedder()),
    };
    Ok(DocVectors::Embed {
        embedder,
        store: Arc::clone(runtime.chunk_store()),
        dims: Arc::clone(runtime.embed_dims()),
    })
}

fn index_for(
    table: &str,
    column: &str,
    session_state: &SessionState,
) -> Option<Arc<dyn SemanticIndex>> {
    session_state
        .config()
        .get_extension::<SemcastRuntime>()?
        .index_for(table, column)
}
