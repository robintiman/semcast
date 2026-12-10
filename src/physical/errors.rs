//! Fail loudly: a cap on the share of rows an operator's model calls fail.
//!
//! "Rows fail, queries don't" is right for a row the model can't answer (an
//! input over the context window, a refusal). It is wrong for an outage:
//! every row fails, a filter drops them all, and the statement returns zero
//! rows as if nothing matched. So each operator that asks the model keeps an
//! [`ErrorTally`] shared by its partitions, and once it has asked at least
//! [`MIN_ROWS_JUDGED`] rows, a failed share above the statement's maximum
//! fails the statement, naming the operator, the counts and the first error.
//!
//! The maximum is [`DEFAULT_MAX_ERROR_RATIO`] unless the server sets another
//! (`--max-error-ratio`, [`crate::SemcastContextBuilder::with_max_error_ratio`])
//! or the statement does (`WITH MAX_ERROR_RATIO r`, carried to the planner as
//! a [`MaxErrorRatio`] on that statement's own session state, never the
//! shared context). `1` never fails. Below the minimum nothing is judged: a
//! one-row query whose row fails still returns, its row dropped as before.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use datafusion::error::{DataFusionError, Result};

/// Fail an operator once more than this share of the rows it asked failed.
pub const DEFAULT_MAX_ERROR_RATIO: f64 = 0.5;

/// Rows an operator must have asked before its failures are judged, so one
/// bad row in a small query isn't an outage.
pub const MIN_ROWS_JUDGED: u64 = 10;

/// A statement's own maximum (`WITH MAX_ERROR_RATIO r`), set as a
/// `SessionConfig` extension on the statement's copy of the session state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaxErrorRatio(pub f64);

/// Failed and asked rows of one operator, across its partitions.
#[derive(Debug)]
pub struct ErrorTally {
    operator: &'static str,
    max_ratio: f64,
    asked: AtomicU64,
    failed: AtomicU64,
    first_error: Mutex<Option<String>>,
}

impl ErrorTally {
    pub fn new(operator: &'static str, max_ratio: f64) -> Self {
        Self {
            operator,
            max_ratio,
            asked: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            first_error: Mutex::new(None),
        }
    }

    pub fn max_ratio(&self) -> f64 {
        self.max_ratio
    }

    /// Record `asked` rows sent to the model, of which those in `failures`
    /// (each its error) failed, and fail if the share is now over the cap.
    pub fn record<I, S>(&self, asked: usize, failures: I) -> Result<()>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.tally(asked, failures);
        self.judge()
    }

    /// [`record`](Self::record) without judging, for a caller that can't
    /// fail; [`judge`](Self::judge) later.
    pub fn tally<I, S>(&self, asked: usize, failures: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut failed_now = 0_u64;
        for error in failures {
            failed_now += 1;
            let mut first = self.first_error.lock().expect("error tally poisoned");
            if first.is_none() {
                *first = Some(clipped(error.into()));
            }
        }
        self.asked.fetch_add(asked as u64, Ordering::Relaxed);
        self.failed.fetch_add(failed_now, Ordering::Relaxed);
    }

    /// Fail if more than the cap of the rows asked so far failed.
    pub fn judge(&self) -> Result<()> {
        self.check(
            self.asked.load(Ordering::Relaxed),
            self.failed.load(Ordering::Relaxed),
        )
    }

    fn check(&self, asked: u64, failed: u64) -> Result<()> {
        if asked < MIN_ROWS_JUDGED || (failed as f64) <= self.max_ratio * asked as f64 {
            return Ok(());
        }
        let first = self
            .first_error
            .lock()
            .expect("error tally poisoned")
            .clone()
            .unwrap_or_default();
        Err(DataFusionError::Execution(format!(
            "{}: the model failed on {failed} of {asked} rows asked, more than the max error \
             ratio {} allows; first error: {first}. End the statement WITH MAX_ERROR_RATIO r \
             to allow more (1 never fails)",
            self.operator, self.max_ratio
        )))
    }
}

/// Most characters of the first error a failure message quotes: an
/// unparseable answer may echo the document, and the message goes to the
/// client.
const MAX_QUOTED_ERROR: usize = 200;

fn clipped(error: String) -> String {
    match error.char_indices().nth(MAX_QUOTED_ERROR) {
        Some((end, _)) => format!("{}…", &error[..end]),
        None => error,
    }
}

/// The text of a failed model result, for [`ErrorTally::record`].
pub fn describe<T>(result: &crate::Result<T>, unparseable: impl FnOnce(&T) -> String) -> String {
    match result {
        Ok(value) => unparseable(value),
        Err(error) => error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn judges_only_after_the_minimum_and_above_the_ratio() {
        let tally = ErrorTally::new("VerifyExec", 0.5);
        tally.record(5, ["down"; 5]).unwrap();
        tally.record(4, ["down"; 4]).unwrap();
        let error = tally.record(1, ["down"]).unwrap_err().to_string();
        assert!(error.contains("VerifyExec"), "{error}");
        assert!(error.contains("10 of 10"), "{error}");
        assert!(error.contains("first error: down"), "{error}");

        let tally = ErrorTally::new("VerifyExec", 0.5);
        tally.record(20, ["x"; 10]).unwrap();
        assert!(tally.record(0, ["x"]).is_err(), "11 of 20 is over half");
    }

    #[test]
    fn the_quoted_error_is_clipped() {
        let tally = ErrorTally::new("VerifyExec", 0.0);
        let error = tally
            .record(10, ["é".repeat(1000)])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(&format!("{}…", "é".repeat(MAX_QUOTED_ERROR))),
            "{error}"
        );
        assert!(
            !error.contains(&"é".repeat(MAX_QUOTED_ERROR + 1)),
            "{error}"
        );
    }

    #[test]
    fn a_ratio_of_one_never_fails() {
        let tally = ErrorTally::new("VerifyExec", 1.0);
        tally.record(100, ["x"; 100]).unwrap();
    }
}
