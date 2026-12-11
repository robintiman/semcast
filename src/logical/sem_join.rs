//! The semantic join as a logical operator: `JOIN b ON a.x MEANS b.y [FOR
//! 'p'] [AT MOST n]`, an inner join whose condition a model decides, one
//! yes/no call per candidate pair.
//!
//! Two inputs, unlike every other semcast node. `left` is the input the
//! `MEANS` left-hand side reads, `right` the other, whichever order the `FROM`
//! clause named them in (the rewrite restores that order above the node).
//! Which pairs are asked is a physical decision (`SemJoinExec`): every pair
//! when the cross product fits `max_join_pairs`, otherwise each left row's
//! nearest right rows by embedding. Equality keys (`on`) partition both
//! inputs first, so candidates are only ever chosen within a key group; the
//! other `ON` conditions (`residual`) drop candidate pairs before any call.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use datafusion::common::{DFSchemaRef, Result, internal_err};
use datafusion::logical_expr::logical_plan::builder::build_join_schema;
use datafusion::logical_expr::{Expr, JoinType, LogicalPlan, UserDefinedLogicalNodeCore};

/// What a join asks when the query gives no `FOR`: entity matching.
pub const DEFAULT_MATCH_INSTRUCTION: &str = "A and B refer to the same entity";

/// Logical node for `left_text MEANS right_text [FOR 'instruction'] [AT MOST
/// k]` as an inner join condition. Output: the left input's columns, then the
/// right's, for each pair the model affirms.
#[derive(Debug, Clone)]
pub struct SemJoinNode {
    pub left: LogicalPlan,
    pub right: LogicalPlan,
    /// The `MEANS` left-hand side, over `left`.
    pub left_text: Expr,
    /// The right-hand side, over `right`.
    pub right_text: Expr,
    /// The relation asked of each pair, normalized; the default is
    /// [`DEFAULT_MATCH_INSTRUCTION`].
    pub instruction: String,
    /// `AT MOST k`: compare each left row with its `k` nearest right rows.
    /// `None`: every pair when it fits the guard, else a default `k`.
    pub at_most: Option<usize>,
    /// Equality keys, `(over left, over right)`: candidates are chosen
    /// within each key group, never across.
    pub on: Vec<(Expr, Expr)>,
    /// Whether a NULL key equals a NULL key (`IS NOT DISTINCT FROM`).
    pub nulls_equal: bool,
    /// The join's other conditions, over the output schema; they drop
    /// candidate pairs before any call.
    pub residual: Option<Expr>,
    pub schema: DFSchemaRef,
}

impl SemJoinNode {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        left: LogicalPlan,
        right: LogicalPlan,
        left_text: Expr,
        right_text: Expr,
        instruction: Option<&str>,
        at_most: Option<usize>,
        on: Vec<(Expr, Expr)>,
        nulls_equal: bool,
        residual: Option<Expr>,
    ) -> Result<Self> {
        let schema = Arc::new(build_join_schema(
            left.schema(),
            right.schema(),
            &JoinType::Inner,
        )?);
        Ok(Self {
            left,
            right,
            left_text,
            right_text,
            instruction: crate::semir::normalize_instruction(
                instruction.unwrap_or(DEFAULT_MATCH_INSTRUCTION),
            ),
            at_most,
            on,
            nulls_equal,
            residual,
            schema,
        })
    }

    #[allow(clippy::type_complexity)]
    fn key(
        &self,
    ) -> (
        &LogicalPlan,
        &LogicalPlan,
        &Expr,
        &Expr,
        &String,
        Option<usize>,
        &Vec<(Expr, Expr)>,
        bool,
        &Option<Expr>,
    ) {
        (
            &self.left,
            &self.right,
            &self.left_text,
            &self.right_text,
            &self.instruction,
            self.at_most,
            &self.on,
            self.nulls_equal,
            &self.residual,
        )
    }
}

impl PartialEq for SemJoinNode {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for SemJoinNode {}

impl PartialOrd for SemJoinNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.key().partial_cmp(&other.key())
    }
}

impl Hash for SemJoinNode {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key().hash(state);
    }
}

impl UserDefinedLogicalNodeCore for SemJoinNode {
    fn name(&self) -> &str {
        "SemJoin"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.left, &self.right]
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    fn expressions(&self) -> Vec<Expr> {
        let mut exprs = vec![self.left_text.clone(), self.right_text.clone()];
        exprs.extend(self.on.iter().map(|(l, _)| l.clone()));
        exprs.extend(self.on.iter().map(|(_, r)| r.clone()));
        exprs.extend(self.residual.clone());
        exprs
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "SemJoin: {} MEANS {} FOR '{}'",
            self.left_text, self.right_text, self.instruction
        )?;
        if let Some(k) = self.at_most {
            write!(f, " AT MOST {k}")?;
        }
        if !self.on.is_empty() {
            let keys: Vec<String> = self.on.iter().map(|(l, r)| format!("({l}, {r})")).collect();
            write!(f, ", on=[{}]", keys.join(", "))?;
        }
        if let Some(residual) = &self.residual {
            write!(f, ", filter={residual}")?;
        }
        Ok(())
    }

    fn with_exprs_and_inputs(&self, exprs: Vec<Expr>, inputs: Vec<LogicalPlan>) -> Result<Self> {
        let want = 2 + 2 * self.on.len() + usize::from(self.residual.is_some());
        if exprs.len() != want || inputs.len() != 2 {
            return internal_err!(
                "SemJoin expects {want} expressions and 2 inputs, got {} and {}",
                exprs.len(),
                inputs.len()
            );
        }
        let mut exprs = exprs.into_iter();
        let mut inputs = inputs.into_iter();
        let (left, right) = (inputs.next().unwrap(), inputs.next().unwrap());
        let schema = Arc::new(build_join_schema(
            left.schema(),
            right.schema(),
            &JoinType::Inner,
        )?);
        let left_text = exprs.next().unwrap();
        let right_text = exprs.next().unwrap();
        let left_keys: Vec<Expr> = exprs.by_ref().take(self.on.len()).collect();
        let right_keys: Vec<Expr> = exprs.by_ref().take(self.on.len()).collect();
        Ok(Self {
            left,
            right,
            left_text,
            right_text,
            instruction: self.instruction.clone(),
            at_most: self.at_most,
            on: left_keys.into_iter().zip(right_keys).collect(),
            nulls_equal: self.nulls_equal,
            residual: exprs.next(),
            schema,
        })
    }
}
