//! Crate-wide error type.

use datafusion::error::DataFusionError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SemcastError {
    #[error("datafusion error: {0}")]
    DataFusion(#[from] DataFusionError),

    #[error("model error: {0}")]
    Model(String),

    /// A model error handed to a caller whose request was merged onto an
    /// identical one in flight: the same failure, but no call of its own.
    #[error("model error: {0}")]
    MergedModel(String),

    /// A statement's `MAX_CALLS` / `MAX_COST` cap refused a request
    /// ([`crate::model::cap`]). Operators re-raise it rather than fail the
    /// row: a budget stop fails the statement.
    #[error("budget exceeded: {0}")]
    BudgetExceeded(String),

    #[error("calibration error: {0}")]
    Calibration(String),

    #[error("index error: {0}")]
    Index(String),

    #[error("store error: {0}")]
    Store(String),
}

impl SemcastError {
    /// A budget refusal, which must fail the statement, not just its row.
    pub fn is_budget_exceeded(&self) -> bool {
        matches!(self, Self::BudgetExceeded(_))
    }
}

pub type Result<T, E = SemcastError> = std::result::Result<T, E>;

impl From<SemcastError> for DataFusionError {
    fn from(err: SemcastError) -> Self {
        match err {
            SemcastError::DataFusion(inner) => inner,
            other => DataFusionError::External(Box::new(other)),
        }
    }
}
