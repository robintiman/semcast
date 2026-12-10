//! `means_match(left, right, 'instruction', k)` — the parse-level placeholder
//! for a semantic join condition written with `FOR` or `AT MOST`:
//! `a.text MEANS b.text [FOR 'instruction'] [AT MOST n]`.
//!
//! Without either clause the dialect emits a plain `means(a.text, b.text)`;
//! the rewrite recognizes both shapes as a pair condition (a `means()` whose
//! second argument is not a string literal). `''` stands for no `FOR` and `0`
//! for no `AT MOST`: the dialect rejects an empty instruction and `AT MOST 0`
//! itself. Like `means()`, it must never run: [`MeansRewriteRule`] turns an
//! inner join on it into a `SemJoin` node.
//!
//! [`MeansRewriteRule`]: crate::optimizer::rewrite::MeansRewriteRule

use datafusion::arrow::datatypes::DataType;
use datafusion::common::not_impl_err;
use datafusion::error::Result;
use datafusion::logical_expr::{
    ColumnarValue, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, TypeSignature,
    Volatility,
};

pub const MEANS_MATCH_UDF_NAME: &str = "means_match";

#[derive(Debug, PartialEq, Eq, Hash)]
struct MeansMatch {
    signature: Signature,
}

impl ScalarUDFImpl for MeansMatch {
    fn name(&self) -> &str {
        MEANS_MATCH_UDF_NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        not_impl_err!(
            "`means_match` is a marker for a semantic join condition and cannot be \
             evaluated directly; use it as an inner JOIN ON condition"
        )
    }
}

pub fn means_match_udf() -> ScalarUDF {
    ScalarUDF::from(MeansMatch {
        signature: Signature::one_of(
            vec![TypeSignature::Exact(vec![
                DataType::Utf8,
                DataType::Utf8,
                DataType::Utf8,
                DataType::Int64,
            ])],
            Volatility::Volatile,
        ),
    })
}
