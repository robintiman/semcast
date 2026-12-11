//! Funnel progress for NOTICE streaming: walk a physical plan for semcast
//! operators and turn their live metric counters into human lines. Reads
//! only `ExecutionPlan::metrics()` — no hooks inside the operators.

use std::sync::Arc;

use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::metrics::MetricsSet;
use serde::{Deserialize, Serialize};

/// What the engine emits while a statement runs. The counts travel
/// unrendered so a batch job can store them as columns; the pgwire handler
/// renders them back to the NOTICE text a connected client expects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProgressEvent {
    /// One line of the up-front plan summary.
    Plan(String),
    /// Counters moved since the last tick.
    Funnel(FunnelCounts),
    /// Final totals, once the stream is drained.
    Done(FunnelCounts),
}

impl ProgressEvent {
    /// The NOTICE line this event renders to.
    pub fn line(&self) -> String {
        match self {
            ProgressEvent::Plan(line) => line.clone(),
            ProgressEvent::Funnel(counts) => render(counts),
            ProgressEvent::Done(counts) => format!("funnel done — {}", render(counts)),
        }
    }
}

/// Live counter totals across all partitions of both semcast operators.
/// `has_*` distinguishes "operator absent" from "nothing counted yet".
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FunnelCounts {
    pub has_store_lookup: bool,
    pub store_rows: usize,
    pub store_matches: usize,
    pub store_non_matches: usize,
    pub has_index_scan: bool,
    pub index_store_decided: usize,
    pub index_store_pruned: usize,
    pub has_scorer: bool,
    pub scorer_calls: usize,
    pub scorer_cache_hits: usize,
    pub scorer_rows_pruned: usize,
    pub scorer_passthrough_rows: usize,
    pub index_hits: usize,
    pub rows_pruned: usize,
    pub calibration_sampled_rows: usize,
    pub calibration_model_calls: usize,
    /// Sampled documents the model failed to label. The certificate assumes
    /// each is a lost match if the floor would prune it.
    pub calibration_label_errors: usize,
    /// Sampled documents asked the chunked question verify would ask.
    pub calibration_chunk_checks: usize,
    /// Of those, the ones chunked verify rejected or failed on.
    pub calibration_verify_misses: usize,
    /// Calibrations that switched verify to the full text.
    pub calibration_full_text: usize,
    /// The index scan's joint scorer stage.
    pub index_scorer_calls: usize,
    pub index_scorer_pruned: usize,
    pub has_verify: bool,
    pub model_calls: usize,
    pub cache_hits: usize,
    pub rows_dropped: usize,
    pub has_extract: bool,
    pub extract_model_calls: usize,
    pub extract_cache_hits: usize,
    pub extract_rows_failed: usize,
    pub extract_fields_failed: usize,
    pub has_distinct: bool,
    pub distinct_groups: usize,
    pub distinct_duplicate_rows: usize,
    /// Rows the index has never seen. Dedupe embeds them for the query, so a
    /// non-zero count is embedding cost an index rebuild saves.
    pub distinct_unindexed_rows: usize,
    /// Documents vectored for the query with no index over the column.
    pub distinct_docs_vectored: usize,
    /// Documents a stale index lacked whose embedding failed: exact-match
    /// dedupe only.
    pub distinct_docs_unembedded: usize,
    pub has_cluster: bool,
    pub cluster_groups: usize,
    pub cluster_model_calls: usize,
    pub cluster_cache_hits: usize,
    /// Rows the index has never seen. Clustering embeds them for the query,
    /// so a non-zero count is embedding cost an index rebuild saves.
    pub cluster_unindexed_rows: usize,
    /// Documents vectored for the query with no index over the column.
    pub cluster_docs_vectored: usize,
    /// Documents a stale index lacked whose embedding failed: no group.
    pub cluster_docs_unembedded: usize,
    pub cluster_labels_failed: usize,
    pub has_classify: bool,
    pub classify_model_calls: usize,
    pub classify_cache_hits: usize,
    pub classify_rows_gated: usize,
    pub classify_rows_failed: usize,
    pub classify_branches_failed: usize,
    pub classify_rows_unscored: usize,
    pub has_rank: bool,
    pub rank_candidate_rows: usize,
    pub rank_rows_pruned: usize,
    /// Rows the index has never seen. A rank scores them on their full text,
    /// one call each, so a non-zero count is cost an index refresh saves.
    pub rank_unindexed_rows: usize,
    pub rank_model_calls: usize,
    pub rank_cache_hits: usize,
    pub rank_rows_failed: usize,
    pub has_agg: bool,
    pub agg_groups: usize,
    pub agg_model_calls: usize,
    pub agg_partials: usize,
    pub agg_cache_hits: usize,
    pub agg_groups_failed: usize,
    pub has_join: bool,
    /// Distinct text pairs decided, by the store or a call.
    pub join_pairs_considered: usize,
    /// Distinct text pairs never asked: outside the top-k, or dropped by
    /// the join's other conditions.
    pub join_pairs_blocked: usize,
    pub join_model_calls: usize,
    pub join_cache_hits: usize,
    /// Pairs the model failed on, joined as no match.
    pub join_pairs_failed: usize,
    /// The statement's `MAX_CALLS` / `MAX_COST` ([`crate::model::cap`]),
    /// and what it has spent of them. Cost in millionths of a dollar.
    pub has_budget: bool,
    pub budget_max_calls: Option<u64>,
    pub budget_max_cost_micros: Option<u64>,
    pub budget_calls: u64,
    pub budget_cost_micros: u64,
}

impl FunnelCounts {
    /// Fill in what `budget` has spent of its caps.
    pub fn with_budget(mut self, budget: Option<&crate::model::CallBudget>) -> Self {
        if let Some(budget) = budget {
            let caps = budget.caps();
            let usage = budget.usage();
            self.has_budget = true;
            self.budget_max_calls = caps.max_calls;
            self.budget_max_cost_micros = caps.max_cost_usd.map(micros);
            self.budget_calls = usage.calls;
            self.budget_cost_micros = micros(usage.cost_usd);
        }
        self
    }
}

fn micros(usd: f64) -> u64 {
    (usd * 1e6).round() as u64
}

impl FunnelCounts {
    pub fn is_semantic(&self) -> bool {
        self.has_store_lookup
            || self.has_index_scan
            || self.has_scorer
            || self.has_verify
            || self.has_extract
            || self.has_rank
            || self.has_classify
            || self.has_cluster
            || self.has_distinct
            || self.has_join
            || self.has_agg
    }
}

/// One `funnel:` line per semcast operator, top-down — the plan's own
/// `DisplayAs` text, which already states the model-call ceiling.
pub fn funnel_summary(plan: &Arc<dyn ExecutionPlan>) -> Vec<String> {
    semcast_nodes(plan)
        .iter()
        .map(|node| {
            let one_line = datafusion::physical_plan::displayable(node.as_ref())
                .one_line()
                .to_string();
            format!("funnel: {}", one_line.trim())
        })
        .collect()
}

pub fn snapshot(plan: &Arc<dyn ExecutionPlan>) -> FunnelCounts {
    let mut counts = FunnelCounts::default();
    for node in semcast_nodes(plan) {
        let metrics = node.metrics();
        match node.name() {
            "StoreLookupExec" => {
                counts.has_store_lookup = true;
                if let Some(metrics) = metrics {
                    counts.store_rows += counter_total(&metrics, "rows_looked_up");
                    counts.store_matches += counter_total(&metrics, "store_matches");
                    counts.store_non_matches += counter_total(&metrics, "store_non_matches");
                }
            }
            "IndexScanExec" => {
                counts.has_index_scan = true;
                if let Some(metrics) = metrics {
                    counts.index_hits += counter_total(&metrics, "index_hits");
                    counts.index_store_decided += counter_total(&metrics, "store_known");
                    counts.index_store_pruned += counter_total(&metrics, "store_pruned");
                    counts.index_scorer_calls += sent_calls(&metrics, "scorer_calls");
                    counts.index_scorer_pruned += counter_total(&metrics, "scorer_rows_pruned");
                    counts.calibration_chunk_checks +=
                        counter_total(&metrics, "calibration_chunk_checks");
                    counts.calibration_verify_misses +=
                        counter_total(&metrics, "calibration_verify_misses");
                    counts.calibration_full_text +=
                        counter_total(&metrics, "calibration_full_text");
                    counts.rows_pruned += counter_total(&metrics, "rows_pruned");
                    counts.calibration_sampled_rows +=
                        counter_total(&metrics, "calibration_sampled_rows");
                    counts.calibration_model_calls +=
                        sent_calls(&metrics, "calibration_model_calls");
                    counts.calibration_label_errors +=
                        counter_total(&metrics, "calibration_label_errors");
                }
            }
            "ScoreScanExec" => {
                counts.has_scorer = true;
                if let Some(metrics) = metrics {
                    counts.scorer_calls += sent_calls(&metrics, "scorer_calls");
                    counts.scorer_cache_hits += counter_total(&metrics, "scorer_cache_hits");
                    counts.scorer_rows_pruned += counter_total(&metrics, "rows_pruned");
                    counts.scorer_passthrough_rows += counter_total(&metrics, "passthrough_rows");
                    counts.calibration_sampled_rows +=
                        counter_total(&metrics, "calibration_sampled_rows");
                    counts.calibration_model_calls +=
                        sent_calls(&metrics, "calibration_model_calls");
                    counts.calibration_label_errors +=
                        counter_total(&metrics, "calibration_label_errors");
                }
            }
            "VerifyExec" => {
                counts.has_verify = true;
                if let Some(metrics) = metrics {
                    counts.model_calls += sent_calls(&metrics, "model_calls");
                    counts.cache_hits += counter_total(&metrics, "cache_hits");
                    counts.rows_dropped += counter_total(&metrics, "rows_dropped");
                }
            }
            "SemExtractExec" => {
                counts.has_extract = true;
                if let Some(metrics) = metrics {
                    counts.extract_model_calls += sent_calls(&metrics, "model_calls");
                    counts.extract_cache_hits += counter_total(&metrics, "cache_hits");
                    counts.extract_rows_failed += counter_total(&metrics, "rows_failed");
                    counts.extract_fields_failed += counter_total(&metrics, "fields_failed");
                }
            }
            "SemDistinctExec" => {
                counts.has_distinct = true;
                if let Some(metrics) = metrics {
                    counts.distinct_groups += counter_total(&metrics, "groups");
                    counts.distinct_duplicate_rows += counter_total(&metrics, "duplicate_rows");
                    counts.distinct_unindexed_rows += counter_total(&metrics, "unindexed_rows");
                    counts.distinct_docs_vectored += counter_total(&metrics, "docs_vectored");
                    counts.distinct_docs_unembedded += counter_total(&metrics, "docs_unembedded");
                }
            }
            "SemClusterExec" => {
                counts.has_cluster = true;
                if let Some(metrics) = metrics {
                    counts.cluster_groups += counter_total(&metrics, "groups");
                    counts.cluster_model_calls += sent_calls(&metrics, "model_calls");
                    counts.cluster_cache_hits += counter_total(&metrics, "cache_hits");
                    counts.cluster_unindexed_rows += counter_total(&metrics, "unindexed_rows");
                    counts.cluster_docs_vectored += counter_total(&metrics, "docs_vectored");
                    counts.cluster_docs_unembedded += counter_total(&metrics, "docs_unembedded");
                    counts.cluster_labels_failed += counter_total(&metrics, "labels_failed");
                }
            }
            "SemClassifyExec" => {
                counts.has_classify = true;
                if let Some(metrics) = metrics {
                    counts.classify_model_calls += sent_calls(&metrics, "model_calls");
                    counts.classify_cache_hits += counter_total(&metrics, "cache_hits");
                    counts.classify_rows_gated += counter_total(&metrics, "rows_gated");
                    counts.classify_rows_failed += counter_total(&metrics, "rows_failed");
                    counts.classify_branches_failed += counter_total(&metrics, "branches_failed");
                    counts.classify_rows_unscored += counter_total(&metrics, "rows_unscored");
                }
            }
            "SemRankExec" => {
                counts.has_rank = true;
                if let Some(metrics) = metrics {
                    counts.rank_candidate_rows += counter_total(&metrics, "candidate_rows");
                    counts.rank_rows_pruned += counter_total(&metrics, "rows_pruned");
                    counts.rank_unindexed_rows += counter_total(&metrics, "unindexed_rows");
                    counts.rank_model_calls += sent_calls(&metrics, "model_calls");
                    counts.rank_cache_hits += counter_total(&metrics, "cache_hits");
                    counts.rank_rows_failed += counter_total(&metrics, "rows_failed");
                }
            }
            "SemJoinExec" => {
                counts.has_join = true;
                if let Some(metrics) = metrics {
                    counts.join_pairs_considered += counter_total(&metrics, "pairs_considered");
                    counts.join_pairs_blocked += counter_total(&metrics, "pairs_blocked");
                    counts.join_model_calls += sent_calls(&metrics, "model_calls");
                    counts.join_cache_hits += counter_total(&metrics, "cache_hits");
                    counts.join_pairs_failed += counter_total(&metrics, "pairs_failed");
                }
            }
            "SemAggregateExec" => {
                counts.has_agg = true;
                if let Some(metrics) = metrics {
                    counts.agg_groups += counter_total(&metrics, "groups");
                    counts.agg_model_calls += sent_calls(&metrics, "model_calls");
                    counts.agg_partials += counter_total(&metrics, "partials");
                    counts.agg_cache_hits += counter_total(&metrics, "cache_hits");
                    counts.agg_groups_failed += counter_total(&metrics, "groups_failed");
                }
            }
            _ => unreachable!("semcast_nodes returns only semcast operators"),
        }
    }
    counts
}

/// A progress event if the counters moved since `last`, else `None`.
/// `budget` is the statement's, when it is capped.
pub fn snapshot_if_changed(
    plan: &Arc<dyn ExecutionPlan>,
    last: &mut FunnelCounts,
    budget: Option<&crate::model::CallBudget>,
) -> Option<ProgressEvent> {
    let now = snapshot(plan).with_budget(budget);
    if now == *last || !now.is_semantic() {
        return None;
    }
    *last = now.clone();
    Some(ProgressEvent::Funnel(now))
}

pub fn final_totals(
    plan: &Arc<dyn ExecutionPlan>,
    budget: Option<&crate::model::CallBudget>,
) -> Option<ProgressEvent> {
    let counts = snapshot(plan).with_budget(budget);
    counts.is_semantic().then_some(ProgressEvent::Done(counts))
}

pub fn render(counts: &FunnelCounts) -> String {
    let mut parts = Vec::new();
    if counts.has_store_lookup {
        parts.push(format!(
            "store: {} of {} rows already answered ({} match, {} don't)",
            counts.store_matches + counts.store_non_matches,
            counts.store_rows,
            counts.store_matches,
            counts.store_non_matches,
        ));
    }
    if counts.has_index_scan {
        let mut scan = format!(
            "index scan: {} hits, {} pruned",
            counts.index_hits,
            counts.rows_pruned + counts.index_store_pruned,
        );
        if counts.index_scorer_calls > 0 || counts.index_scorer_pruned > 0 {
            scan.push_str(&format!(
                ", then scorer: {} calls, {} pruned",
                counts.index_scorer_calls, counts.index_scorer_pruned,
            ));
        }
        if counts.index_store_decided > 0 {
            scan.push_str(&format!(
                ", {} decided by the store ({} of them pruned)",
                counts.index_store_decided, counts.index_store_pruned,
            ));
        }
        parts.push(scan);
    }
    if counts.has_scorer {
        let mut scorer = format!(
            "scorer: {} calls, {} cache hits, {} pruned",
            counts.scorer_calls, counts.scorer_cache_hits, counts.scorer_rows_pruned,
        );
        if counts.scorer_passthrough_rows > 0 {
            scorer.push_str(&format!(
                ", {} unscored rows sent to verify",
                counts.scorer_passthrough_rows
            ));
        }
        parts.push(scorer);
    }
    {
        if counts.calibration_sampled_rows > 0 {
            let mut calibration = format!(
                "calibration: {} rows labeled, {} model calls",
                counts.calibration_sampled_rows, counts.calibration_model_calls,
            );
            if counts.calibration_label_errors > 0 {
                calibration.push_str(&format!(
                    ", {} label errors (assumed lost where pruned)",
                    counts.calibration_label_errors,
                ));
            }
            if counts.calibration_chunk_checks > 0 {
                calibration.push_str(&format!(
                    ", {} checked on chunks ({} rejected or failed)",
                    counts.calibration_chunk_checks, counts.calibration_verify_misses,
                ));
            }
            if counts.calibration_full_text > 0 {
                calibration.push_str(", verify reads full text");
            }
            parts.push(calibration);
        }
    }
    if counts.has_verify {
        parts.push(format!(
            "verify: {} model calls, {} cache hits, {} dropped",
            counts.model_calls, counts.cache_hits, counts.rows_dropped,
        ));
    }
    if counts.has_extract {
        parts.push(format!(
            "extract: {} model calls, {} cache hits, {} rows failed, {} fields failed",
            counts.extract_model_calls,
            counts.extract_cache_hits,
            counts.extract_rows_failed,
            counts.extract_fields_failed,
        ));
    }
    if counts.has_distinct {
        parts.push(format!(
            "dedupe: {} distinct, {} duplicates collapsed",
            counts.distinct_groups, counts.distinct_duplicate_rows,
        ));
        if counts.distinct_docs_vectored > 0 {
            parts.push(format!(
                "dedupe: no semantic index, so {} documents were vectored for this \
                 query (stored chunk vectors are read back, the rest embedded)",
                counts.distinct_docs_vectored,
            ));
        }
        if counts.distinct_docs_unembedded > 0 {
            parts.push(format!(
                "dedupe: embedding {} documents the semantic index lacks failed; only \
                 their exact copies were collapsed — check the embedder, then re-run \
                 CREATE SEMANTIC INDEX",
                counts.distinct_docs_unembedded,
            ));
        }
        if counts.distinct_unindexed_rows > 0 {
            parts.push(format!(
                "dedupe: {} rows are not in the semantic index and were embedded \
                 for this query — re-run CREATE SEMANTIC INDEX to read them from it",
                counts.distinct_unindexed_rows,
            ));
        }
    }
    if counts.has_cluster {
        parts.push(format!(
            "cluster: {} groups, {} model calls, {} cache hits, {} labels failed",
            counts.cluster_groups,
            counts.cluster_model_calls,
            counts.cluster_cache_hits,
            counts.cluster_labels_failed,
        ));
        if counts.cluster_docs_vectored > 0 {
            parts.push(format!(
                "cluster: no semantic index, so {} documents were vectored for this \
                 query (stored chunk vectors are read back, the rest embedded)",
                counts.cluster_docs_vectored,
            ));
        }
        // Rows an index should have covered cost embedding, or a group when
        // that failed: their own lines, with the fix.
        if counts.cluster_docs_unembedded > 0 {
            parts.push(format!(
                "cluster: embedding {} documents the semantic index lacks failed; \
                 their rows have no group — check the embedder, then re-run CREATE \
                 SEMANTIC INDEX",
                counts.cluster_docs_unembedded,
            ));
        }
        if counts.cluster_unindexed_rows > 0 {
            parts.push(format!(
                "cluster: {} rows are not in the semantic index and were embedded \
                 for this query — re-run CREATE SEMANTIC INDEX to read them from it",
                counts.cluster_unindexed_rows,
            ));
        }
    }
    if counts.has_classify {
        parts.push(format!(
            "classify: {} model calls, {} cache hits, {} rows gated, \
             {} rows failed, {} branches failed",
            counts.classify_model_calls,
            counts.classify_cache_hits,
            counts.classify_rows_gated,
            counts.classify_rows_failed,
            counts.classify_branches_failed,
        ));
        // A NULL CONFIDENCE() looks like any other NULL in the result, so
        // say why there is one.
        if counts.classify_rows_unscored > 0 {
            parts.push(format!(
                "classify: {} rows have no CONFIDENCE() — the model reported no \
                 probability, or the cache holds a different verdict",
                counts.classify_rows_unscored,
            ));
        }
    }
    if counts.has_rank {
        parts.push(format!(
            "rank: {} candidates, {} pruned, {} model calls, {} cache hits, {} rows failed",
            counts.rank_candidate_rows,
            counts.rank_rows_pruned,
            counts.rank_model_calls,
            counts.rank_cache_hits,
            counts.rank_rows_failed,
        ));
        // Rows an index should have covered cost a call each: their own
        // line, with the fix, rather than a number buried in the funnel.
        if counts.rank_unindexed_rows > 0 {
            parts.push(format!(
                "rank: {} rows are not in the semantic index and were scored on \
                 their full text — re-run CREATE SEMANTIC INDEX to rank them from the index",
                counts.rank_unindexed_rows,
            ));
        }
    }
    if counts.has_join {
        parts.push(format!(
            "join: {} pairs considered, {} blocked, {} model calls, {} cache hits, {} failed",
            counts.join_pairs_considered,
            counts.join_pairs_blocked,
            counts.join_model_calls,
            counts.join_cache_hits,
            counts.join_pairs_failed,
        ));
    }
    if counts.has_budget {
        let mut spent = Vec::new();
        if let Some(max) = counts.budget_max_calls {
            spent.push(format!("{} of {max} calls", counts.budget_calls));
        }
        if let Some(max) = counts.budget_max_cost_micros {
            spent.push(format!(
                "${:.4} of ${}",
                counts.budget_cost_micros as f64 / 1e6,
                crate::model::cap::dollars(max as f64 / 1e6)
            ));
        }
        parts.push(format!("budget: {}", spent.join(", ")));
    }
    if counts.has_agg {
        parts.push(format!(
            "agg: {} groups, {} model calls ({} partials), {} cache hits, {} groups failed",
            counts.agg_groups,
            counts.agg_model_calls,
            counts.agg_partials,
            counts.agg_cache_hits,
            counts.agg_groups_failed,
        ));
    }
    parts.join("; ")
}

fn semcast_nodes(plan: &Arc<dyn ExecutionPlan>) -> Vec<Arc<dyn ExecutionPlan>> {
    let mut nodes = Vec::new();
    collect(plan, &mut nodes);
    nodes
}

fn collect(plan: &Arc<dyn ExecutionPlan>, out: &mut Vec<Arc<dyn ExecutionPlan>>) {
    if matches!(
        plan.name(),
        "IndexScanExec"
            | "StoreLookupExec"
            | "ScoreScanExec"
            | "VerifyExec"
            | "SemExtractExec"
            | "SemRankExec"
            | "SemClassifyExec"
            | "SemClusterExec"
            | "SemDistinctExec"
            | "SemJoinExec"
            | "SemAggregateExec"
    ) {
        out.push(Arc::clone(plan));
    }
    for child in plan.children() {
        collect(child, out);
    }
}

/// The calls an operator's `name` counter records, less those the scheduler
/// merged onto an identical call (`<name>_merged`), which cost nothing.
fn sent_calls(metrics: &MetricsSet, name: &str) -> usize {
    counter_total(metrics, name).saturating_sub(counter_total(metrics, &format!("{name}_merged")))
}

fn counter_total(metrics: &MetricsSet, name: &str) -> usize {
    metrics
        .iter()
        .filter(|m| m.value().name() == name)
        .map(|m| m.value().as_usize())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_reports_a_join() {
        let counts = FunnelCounts {
            has_join: true,
            join_pairs_considered: 6,
            join_pairs_blocked: 3,
            join_model_calls: 4,
            join_cache_hits: 2,
            ..Default::default()
        };
        assert_eq!(
            render(&counts),
            "join: 6 pairs considered, 3 blocked, 4 model calls, 2 cache hits, 0 failed"
        );
    }

    #[test]
    fn render_reports_failed_labels_only_when_there_are_some() {
        let mut counts = FunnelCounts {
            has_index_scan: true,
            calibration_sampled_rows: 64,
            calibration_model_calls: 64,
            ..Default::default()
        };
        assert!(!render(&counts).contains("label errors"));

        counts.calibration_label_errors = 3;
        assert!(
            render(&counts).contains(
                "64 rows labeled, 64 model calls, 3 label errors (assumed lost where pruned)"
            ),
            "{}",
            render(&counts),
        );
    }
}
