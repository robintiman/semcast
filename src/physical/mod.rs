//! Physical execution — `QueryPlanner`, `ExtensionPlanner`, and the custom
//! `ExecutionPlan`s that actually spend model calls.

pub mod aggregate;
pub mod classify;
pub mod cluster;
pub mod distinct;
pub mod doc_vectors;
pub mod errors;
pub mod extract;
pub mod index_scan;
pub mod join;
pub mod planner;
pub mod rank;
pub(crate) mod sample;
pub mod score_scan;
pub mod store_lookup;
pub mod trace;
pub mod verify;

pub use aggregate::SemAggregateExec;
pub use classify::SemClassifyExec;
pub use cluster::SemClusterExec;
pub use distinct::SemDistinctExec;
pub use doc_vectors::DocVectors;
pub use extract::SemExtractExec;
pub use index_scan::IndexScanExec;
pub use join::SemJoinExec;
pub use rank::SemRankExec;
pub use score_scan::ScoreScanExec;
pub use store_lookup::StoreLookupExec;
pub use verify::VerifyExec;
