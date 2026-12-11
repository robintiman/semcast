//! `sem_agg(text, 'instruction')` — the parse-level placeholder for the
//! semantic aggregate.
//!
//! An ordinary aggregate call, so `GROUP BY`, `HAVING` and mixing with
//! `COUNT`/`SUM` are DataFusion's. It must never run:
//! [`SemAggregateRewriteRule`] turns it into an `ARRAY_AGG` of the texts
//! with a `SemAggregate` node above that asks one question per group.
//!
//! [`SemAggregateRewriteRule`]: crate::optimizer::aggregate::SemAggregateRewriteRule

use datafusion::arrow::datatypes::{DataType, FieldRef};
use datafusion::common::not_impl_err;
use datafusion::error::Result;
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::{
    Accumulator, AggregateUDF, AggregateUDFImpl, Signature, TypeSignature, Volatility,
};

pub const SEM_AGG_UDF_NAME: &str = "sem_agg";

#[derive(Debug, PartialEq, Eq, Hash)]
struct SemAgg {
    signature: Signature,
}

impl AggregateUDFImpl for SemAgg {
    fn name(&self) -> &str {
        SEM_AGG_UDF_NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Utf8)
    }

    fn accumulator(&self, _args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        not_impl_err!(
            "`sem_agg` is a marker for the semantic aggregate and cannot be evaluated \
             directly; use it as an aggregate (with or without GROUP BY), not as a \
             window function"
        )
    }

    fn state_fields(&self, _args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        not_impl_err!("`sem_agg` is a marker and has no accumulator state")
    }
}

pub fn sem_agg_udaf() -> AggregateUDF {
    AggregateUDF::from(SemAgg {
        signature: Signature::one_of(
            vec![TypeSignature::Exact(vec![DataType::Utf8, DataType::Utf8])],
            Volatility::Immutable,
        ),
    })
}
