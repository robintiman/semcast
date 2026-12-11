//! Arrow results → Postgres wire format. Text by default; the extended
//! protocol may ask for binary per column, which the common types honor
//! (bool, int2/4/8, float4/8, numeric, text, date, time, timestamp[tz]).
//! Anything else is declared `text`, whose binary form is its text, so a
//! binary request never fails on an exotic column.

use std::str::FromStr;
use std::sync::Arc;

use chrono::{DateTime, NaiveDate, NaiveDateTime, NaiveTime, Utc};
use datafusion::arrow::array::{Array, ArrayRef, AsArray, RecordBatch};
use datafusion::arrow::datatypes::{
    DataType, Float16Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type,
    Schema, UInt8Type, UInt16Type, UInt32Type,
};
use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};
use futures::stream;
use pgwire::api::Type;
use pgwire::api::portal::Format;
use pgwire::api::results::{DataRowEncoder, FieldFormat, FieldInfo, QueryResponse, Response};
use pgwire::error::{PgWireError, PgWireResult};
use rust_decimal::Decimal;

/// Postgres shapes: space-separated timestamps (arrow's default `T`
/// separator confuses strict clients).
const TIMESTAMP_FORMAT: &str = "%Y-%m-%d %H:%M:%S%.6f";
const TIMESTAMP_TZ_FORMAT: &str = "%Y-%m-%d %H:%M:%S%.6f%:z";
const DATE_FORMAT: &str = "%Y-%m-%d";

pub fn pg_type(datatype: &DataType) -> Type {
    match datatype {
        DataType::Boolean => Type::BOOL,
        DataType::Int8 | DataType::Int16 => Type::INT2,
        DataType::Int32 | DataType::UInt8 | DataType::UInt16 => Type::INT4,
        DataType::Int64 | DataType::UInt32 => Type::INT8,
        DataType::UInt64 | DataType::Decimal128(..) | DataType::Decimal256(..) => Type::NUMERIC,
        DataType::Float16 | DataType::Float32 => Type::FLOAT4,
        DataType::Float64 => Type::FLOAT8,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Type::TEXT,
        DataType::Timestamp(_, None) => Type::TIMESTAMP,
        DataType::Timestamp(_, Some(_)) => Type::TIMESTAMPTZ,
        DataType::Date32 | DataType::Date64 => Type::DATE,
        DataType::Time32(_) | DataType::Time64(_) => Type::TIME,
        // Anything exotic degrades to its arrow text rendering.
        _ => Type::TEXT,
    }
}

/// Column `index`'s format under `format`. A client may send fewer codes
/// than columns; the rest are text.
pub fn format_of(format: &Format, index: usize) -> FieldFormat {
    match format {
        Format::Individual(codes) if index >= codes.len() => FieldFormat::Text,
        format => format.format_for(index),
    }
}

/// Text-format field descriptions, as the simple protocol sends them.
pub fn field_infos(schema: &Schema) -> Arc<Vec<FieldInfo>> {
    field_infos_as(schema, &Format::UnifiedText)
}

pub fn field_infos_as(schema: &Schema, format: &Format) -> Arc<Vec<FieldInfo>> {
    Arc::new(
        schema
            .fields()
            .iter()
            .enumerate()
            .map(|(index, f)| {
                FieldInfo::new(
                    f.name().clone(),
                    None,
                    None,
                    pg_type(f.data_type()),
                    format_of(format, index),
                )
            })
            .collect(),
    )
}

/// Buffered batches → a complete simple-protocol query response.
pub fn rows_response(schema: &Schema, batches: &[RecordBatch]) -> PgWireResult<Response> {
    rows_response_as(schema, batches, &Format::UnifiedText)
}

/// [`rows_response`] with per-column formats from an extended-protocol
/// `Bind`.
pub fn rows_response_as(
    schema: &Schema,
    batches: &[RecordBatch],
    format: &Format,
) -> PgWireResult<Response> {
    let fields = field_infos_as(schema, format);
    let mut rows = Vec::new();
    for batch in batches {
        encode_batch(batch, &fields, &mut rows)?;
    }
    Ok(Response::Query(QueryResponse::new(
        fields,
        stream::iter(rows.into_iter().map(Ok)),
    )))
}

/// One-row, one-text-column response for canned `SHOW` answers.
pub fn canned_response(column: &str, value: &str) -> PgWireResult<Response> {
    canned_response_as(column, value, FieldFormat::Text)
}

/// [`canned_response`] in a requested format; binary text is the text.
pub fn canned_response_as(
    column: &str,
    value: &str,
    format: FieldFormat,
) -> PgWireResult<Response> {
    let fields = Arc::new(vec![FieldInfo::new(
        column.to_owned(),
        None,
        None,
        Type::TEXT,
        format,
    )]);
    let mut encoder = DataRowEncoder::new(Arc::clone(&fields));
    encoder.encode_field(&value)?;
    let row = encoder.take_row();
    Ok(Response::Query(QueryResponse::new(
        fields,
        stream::iter([Ok(row)]),
    )))
}

fn encode_batch(
    batch: &RecordBatch,
    fields: &Arc<Vec<FieldInfo>>,
    rows: &mut Vec<pgwire::messages::data::DataRow>,
) -> PgWireResult<()> {
    let options = FormatOptions::new()
        .with_timestamp_format(Some(TIMESTAMP_FORMAT))
        .with_timestamp_tz_format(Some(TIMESTAMP_TZ_FORMAT))
        .with_date_format(Some(DATE_FORMAT))
        // Arrow renders `Date64` with the datetime format; it is declared
        // `date`, so it prints (and parses back for binary) as one.
        .with_datetime_format(Some(DATE_FORMAT));
    let formatters = batch
        .columns()
        .iter()
        .map(|col| ArrayFormatter::try_new(col.as_ref(), &options))
        .collect::<Result<Vec<_>, _>>()
        .map_err(api_error)?;

    for row in 0..batch.num_rows() {
        let mut encoder = DataRowEncoder::new(Arc::clone(fields));
        for ((col, formatter), field) in batch.columns().iter().zip(&formatters).zip(fields.iter())
        {
            if col.is_null(row) {
                encoder.encode_field(&None::<&str>)?;
            } else if field.format() == FieldFormat::Binary {
                encode_binary(&mut encoder, col, row, &formatter.value(row).to_string())?;
            } else {
                let text = match col.data_type() {
                    // Postgres booleans are `t`/`f`, not arrow's true/false.
                    DataType::Boolean => {
                        if col.as_boolean().value(row) {
                            "t".to_owned()
                        } else {
                            "f".to_owned()
                        }
                    }
                    _ => formatter.value(row).to_string(),
                };
                encoder.encode_field(&text.as_str())?;
            }
        }
        rows.push(encoder.take_row());
    }
    Ok(())
}

/// One non-null value in Postgres binary form, typed as [`pg_type`] declares
/// the column. `text` is its text rendering, which the temporal and decimal
/// types are parsed back from (the formats above are fixed, so this is
/// exact to the microsecond Postgres keeps).
fn encode_binary(
    encoder: &mut DataRowEncoder,
    col: &ArrayRef,
    row: usize,
    text: &str,
) -> PgWireResult<()> {
    let unparsable = |kind: &str| {
        api_error(std::io::Error::other(format!(
            "cannot send {text:?} as binary {kind}"
        )))
    };
    match col.data_type() {
        DataType::Boolean => encoder.encode_field(&col.as_boolean().value(row)),
        DataType::Int8 => {
            encoder.encode_field(&i16::from(col.as_primitive::<Int8Type>().value(row)))
        }
        DataType::Int16 => encoder.encode_field(&col.as_primitive::<Int16Type>().value(row)),
        DataType::Int32 => encoder.encode_field(&col.as_primitive::<Int32Type>().value(row)),
        DataType::UInt8 => {
            encoder.encode_field(&i32::from(col.as_primitive::<UInt8Type>().value(row)))
        }
        DataType::UInt16 => {
            encoder.encode_field(&i32::from(col.as_primitive::<UInt16Type>().value(row)))
        }
        DataType::Int64 => encoder.encode_field(&col.as_primitive::<Int64Type>().value(row)),
        DataType::UInt32 => {
            encoder.encode_field(&i64::from(col.as_primitive::<UInt32Type>().value(row)))
        }
        DataType::Float16 => {
            encoder.encode_field(&col.as_primitive::<Float16Type>().value(row).to_f32())
        }
        DataType::Float32 => encoder.encode_field(&col.as_primitive::<Float32Type>().value(row)),
        DataType::Float64 => encoder.encode_field(&col.as_primitive::<Float64Type>().value(row)),
        DataType::UInt64 | DataType::Decimal128(..) | DataType::Decimal256(..) => {
            let value = Decimal::from_str(text).map_err(|_| unparsable("numeric"))?;
            encoder.encode_field(&value)
        }
        DataType::Timestamp(_, None) => {
            let value = NaiveDateTime::parse_from_str(text, TIMESTAMP_FORMAT)
                .map_err(|_| unparsable("timestamp"))?;
            encoder.encode_field(&value)
        }
        DataType::Timestamp(_, Some(_)) => {
            let value = DateTime::parse_from_str(text, TIMESTAMP_TZ_FORMAT)
                .map_err(|_| unparsable("timestamptz"))?
                .with_timezone(&Utc);
            encoder.encode_field(&value)
        }
        DataType::Date32 | DataType::Date64 => {
            let value =
                NaiveDate::parse_from_str(text, DATE_FORMAT).map_err(|_| unparsable("date"))?;
            encoder.encode_field(&value)
        }
        DataType::Time32(_) | DataType::Time64(_) => {
            let value =
                NaiveTime::parse_from_str(text, "%H:%M:%S%.f").map_err(|_| unparsable("time"))?;
            encoder.encode_field(&value)
        }
        // Declared `text`: the binary form is the UTF-8 text.
        _ => encoder.encode_field(&text),
    }
}

fn api_error(error: impl std::error::Error + Send + Sync + 'static) -> PgWireError {
    PgWireError::ApiError(Box::new(error))
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{
        BooleanArray, Date32Array, Float64Array, Int64Array, StringArray, TimestampMicrosecondArray,
    };
    use datafusion::arrow::datatypes::{Field, TimeUnit};
    use futures::StreamExt;

    fn cells(response: Response) -> Vec<Vec<Option<Vec<u8>>>> {
        let Response::Query(mut query) = response else {
            panic!("expected a query response");
        };
        let mut rows = Vec::new();
        while let Some(row) = futures::executor::block_on(query.data_rows.next()) {
            let row = row.unwrap();
            let data: &[u8] = row.data.as_ref();
            let mut off = 0;
            let mut cells = Vec::new();
            for _ in 0..row.field_count {
                let len = i32::from_be_bytes(data[off..off + 4].try_into().unwrap());
                off += 4;
                if len < 0 {
                    cells.push(None);
                } else {
                    cells.push(Some(data[off..off + len as usize].to_vec()));
                    off += len as usize;
                }
            }
            rows.push(cells);
        }
        rows
    }

    /// Binary values byte for byte as Postgres sends them: timestamps in
    /// microseconds since 2000-01-01 (UTC for `timestamptz`, whatever the
    /// column's zone), dates in days since then, numerics as base-10000
    /// digits with weight, sign and scale, and integers at the width their
    /// declared OID says.
    #[test]
    fn binary_values_match_postgres() {
        use datafusion::arrow::array::{
            Date64Array, Decimal128Array, Float32Array, Int8Array, UInt32Array,
        };
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
            Field::new(
                "tz",
                DataType::Timestamp(TimeUnit::Microsecond, Some("+02:00".into())),
                true,
            ),
            Field::new("d", DataType::Date32, true),
            Field::new("d64", DataType::Date64, true),
            Field::new("n", DataType::Decimal128(10, 3), true),
            Field::new("f", DataType::Float32, true),
            Field::new("i", DataType::Int8, true),
            Field::new("u", DataType::UInt32, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                // 2000-01-01 00:00:01.5 and 1999-12-31 23:59:59.
                Arc::new(TimestampMicrosecondArray::from(vec![
                    Some(946_684_801_500_000),
                    Some(946_684_799_000_000),
                ])),
                Arc::new(
                    TimestampMicrosecondArray::from(vec![Some(946_684_800_000_000), None])
                        .with_timezone("+02:00"),
                ),
                // 2000-01-02 and 1999-12-31.
                Arc::new(Date32Array::from(vec![Some(10_958), Some(10_956)])),
                Arc::new(Date64Array::from(vec![
                    Some(946_771_200_000),
                    Some(946_598_400_000),
                ])),
                Arc::new(
                    Decimal128Array::from(vec![Some(-12_345_678), Some(5)])
                        .with_precision_and_scale(10, 3)
                        .unwrap(),
                ),
                Arc::new(Float32Array::from(vec![Some(f32::NAN), Some(-0.5)])),
                Arc::new(Int8Array::from(vec![Some(-3), None])),
                Arc::new(UInt32Array::from(vec![Some(u32::MAX), Some(0)])),
            ],
        )
        .unwrap();
        let rows = cells(rows_response_as(&schema, &[batch], &Format::UnifiedBinary).unwrap());
        let be8 = |v: i64| Some(v.to_be_bytes().to_vec());
        let be4 = |v: i32| Some(v.to_be_bytes().to_vec());
        // numeric: ndigits, weight, sign, dscale, then base-10000 digits.
        let numeric = |words: &[i16]| Some(words.iter().flat_map(|w| w.to_be_bytes()).collect());
        assert_eq!(
            rows[0],
            vec![
                be8(1_500_000),
                be8(0),
                be4(1),
                be4(1),
                // -12345.678 = -(1 2345 . 6780)
                numeric(&[3, 1, 0x4000, 3, 1, 2345, 6780]),
                Some(f32::NAN.to_be_bytes().to_vec()),
                Some((-3i16).to_be_bytes().to_vec()),
                be8(i64::from(u32::MAX)),
            ]
        );
        assert_eq!(
            rows[1],
            vec![
                be8(-1_000_000),
                None,
                be4(-1),
                be4(-1),
                // 0.005
                numeric(&[1, -1, 0, 3, 50]),
                Some((-0.5f32).to_be_bytes().to_vec()),
                None,
                be8(0),
            ]
        );
    }

    fn text_cells(response: Response) -> Vec<Vec<Option<String>>> {
        let Response::Query(mut query) = response else {
            panic!("expected a query response");
        };
        let mut rows = Vec::new();
        while let Some(row) = futures::executor::block_on(query.data_rows.next()) {
            let row = row.unwrap();
            let mut cells = Vec::new();
            // DataRow buffer: per field, big-endian i32 length (-1 = NULL)
            // then that many value bytes.
            let data: &[u8] = row.data.as_ref();
            let mut off = 0;
            for _ in 0..row.field_count {
                let len = i32::from_be_bytes(data[off..off + 4].try_into().unwrap());
                off += 4;
                if len < 0 {
                    cells.push(None);
                } else {
                    let end = off + len as usize;
                    cells.push(Some(String::from_utf8(data[off..end].to_vec()).unwrap()));
                    off = end;
                }
            }
            rows.push(cells);
        }
        rows
    }

    #[test]
    fn oid_map_covers_the_common_types() {
        assert_eq!(pg_type(&DataType::Utf8), Type::TEXT);
        assert_eq!(pg_type(&DataType::Boolean), Type::BOOL);
        assert_eq!(pg_type(&DataType::Int32), Type::INT4);
        assert_eq!(pg_type(&DataType::Int64), Type::INT8);
        assert_eq!(pg_type(&DataType::Float64), Type::FLOAT8);
        assert_eq!(
            pg_type(&DataType::Timestamp(TimeUnit::Microsecond, None)),
            Type::TIMESTAMP,
        );
        assert_eq!(
            pg_type(&DataType::Timestamp(
                TimeUnit::Microsecond,
                Some("UTC".into())
            )),
            Type::TIMESTAMPTZ,
        );
        assert_eq!(pg_type(&DataType::Date32), Type::DATE);
        assert_eq!(
            pg_type(&DataType::List(Arc::new(Field::new(
                "x",
                DataType::Int64,
                true
            )))),
            Type::TEXT
        );
    }

    #[test]
    fn rows_encode_as_postgres_text() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("s", DataType::Utf8, true),
            Field::new("n", DataType::Int64, true),
            Field::new("f", DataType::Float64, true),
            Field::new("b", DataType::Boolean, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec![Some("hello"), None])),
                Arc::new(Int64Array::from(vec![Some(42), None])),
                Arc::new(Float64Array::from(vec![Some(1.5), None])),
                Arc::new(BooleanArray::from(vec![Some(true), Some(false)])),
            ],
        )
        .unwrap();

        let rows = text_cells(rows_response(&schema, &[batch]).unwrap());
        assert_eq!(
            rows,
            vec![
                vec![
                    Some("hello".into()),
                    Some("42".into()),
                    Some("1.5".into()),
                    Some("t".into()),
                ],
                vec![None, None, None, Some("f".into())],
            ],
        );
    }

    #[test]
    fn timestamps_and_dates_use_postgres_shapes() {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("d", DataType::Date32, false),
        ]));
        // 2021-01-02 03:04:05.000006 UTC; 2021-01-02 in days.
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![1609556645000006])),
                Arc::new(Date32Array::from(vec![18629])),
            ],
        )
        .unwrap();

        let rows = text_cells(rows_response(&schema, &[batch]).unwrap());
        assert_eq!(
            rows,
            vec![vec![
                Some("2021-01-02 03:04:05.000006".into()),
                Some("2021-01-02".into()),
            ]],
        );
    }

    #[test]
    fn canned_show_answer_is_one_text_row() {
        let rows = text_cells(canned_response("server_version", "15.0").unwrap());
        assert_eq!(rows, vec![vec![Some("15.0".into())]]);
    }
}
