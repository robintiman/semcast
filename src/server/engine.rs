//! Statement execution decoupled from the wire protocol: takes SQL text,
//! sends the results to a [`ResultTarget`], streams progress over a channel.
//! Both protocols run statements through here; the extended protocol also
//! [`QueryEngine::describe`]s them before they run.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use datafusion::arrow::array::AsArray;
use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::datatypes::{DataType, SchemaRef, UInt64Type};
use datafusion::dataframe::DataFrame;
use datafusion::error::DataFusionError;
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::{LogicalPlan, WriteOp};
use datafusion::parquet::arrow::AsyncArrowWriter;
use datafusion::physical_plan::execute_stream;
use futures::StreamExt;
use tokio::sync::mpsc;

use crate::model::QueryCaps;
use crate::{Planned, Result};

use super::jobs::JobRegistry;
use super::pg_catalog;
use super::progress::{self, ProgressEvent};

/// How often live funnel counters are checked for a progress NOTICE.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(500);

pub struct QueryEngine {
    ctx: Arc<SessionContext>,
    jobs: Option<Arc<JobRegistry>>,
}

/// Where a statement's rows should go.
pub enum ResultTarget {
    /// Buffer in memory — the interactive path, which has to hand the rows
    /// straight back to the connection.
    Memory,
    /// Stream to a Parquet file. Batch jobs use this so a result set never
    /// has to fit in RAM and outlives the connection that asked for it.
    Parquet(PathBuf),
}

pub enum StatementOutcome {
    Rows {
        schema: SchemaRef,
        batches: Vec<RecordBatch>,
    },
    Command {
        tag: String,
    },
    Written {
        path: PathBuf,
        rows: u64,
    },
}

/// What a statement will take and return, known before it runs.
pub struct Shape {
    /// `$n` placeholder → the type the plan expects there, where it knows.
    pub parameters: HashMap<String, Option<DataType>>,
    /// Result columns; `None` for a statement that returns no rows.
    pub columns: Option<SchemaRef>,
}

impl QueryEngine {
    /// Serve `ctx`, with `pg_catalog` installed on it for client
    /// introspection.
    pub fn new(ctx: Arc<SessionContext>) -> Self {
        if let Err(error) = pg_catalog::install(&ctx) {
            tracing::warn!("semcast: pg_catalog unavailable: {error}");
        }
        Self { ctx, jobs: None }
    }

    /// Enable `SUBMIT` / `CANCEL JOB` against `jobs`.
    pub fn with_jobs(mut self, jobs: Arc<JobRegistry>) -> Self {
        self.jobs = Some(jobs);
        self
    }

    /// The session every connection shares.
    pub fn context(&self) -> &Arc<SessionContext> {
        &self.ctx
    }

    pub fn jobs(&self) -> Option<&Arc<JobRegistry>> {
        self.jobs.as_ref()
    }

    /// Execute one already-split statement, buffering its rows. Progress
    /// events land on `events` while the query runs; send failures are
    /// ignored so a disinterested receiver never blocks execution.
    pub async fn execute_statement(
        &self,
        sql: &str,
        events: mpsc::Sender<ProgressEvent>,
    ) -> Result<StatementOutcome> {
        self.execute_into(sql, events, ResultTarget::Memory, QueryCaps::default())
            .await
    }

    /// [`Self::execute_statement`] under a connection's default caps
    /// (`SET semcast.max_calls`), which the statement's own `WITH MAX_CALLS`
    /// / `WITH MAX_COST` override.
    pub async fn execute_statement_with_caps(
        &self,
        sql: &str,
        events: mpsc::Sender<ProgressEvent>,
        caps: QueryCaps,
    ) -> Result<StatementOutcome> {
        self.execute_into(sql, events, ResultTarget::Memory, caps)
            .await
    }

    /// [`Self::execute_statement`] with the destination as a parameter.
    pub async fn execute_into(
        &self,
        sql: &str,
        events: mpsc::Sender<ProgressEvent>,
        target: ResultTarget,
        caps: QueryCaps,
    ) -> Result<StatementOutcome> {
        // DDL and CTAS execute eagerly in here; their DataFrame is empty.
        let df = self.dataframe(sql, caps).await?;
        // A capped statement's budget rides its own state.
        let budget = df
            .task_ctx()
            .session_config()
            .get_extension::<crate::model::CallBudget>();
        // Postgres reports a write's row count in its command tag, not as a
        // result row; a batch job keeps DataFusion's `count` result.
        let done = df
            .task_ctx()
            .session_config()
            .get_extension::<crate::sql::dml::CompletedWrite>();
        let write = match (df.logical_plan(), &target) {
            (_, ResultTarget::Memory) if done.is_some() => done.map(|done| Write::Done(done.0)),
            (LogicalPlan::Dml(dml), ResultTarget::Memory) => Some(Write::Op(dml.op.clone())),
            _ => None,
        };
        let plan = df.create_physical_plan().await?;

        for line in progress::funnel_summary(&plan) {
            let _ = events.send(ProgressEvent::Plan(line)).await;
        }
        let semantic = progress::snapshot(&plan).is_semantic();

        // A statement with no result shape is a command; it still has to be
        // driven to completion, but it must not produce a result file.
        let schema = plan.schema();
        let mut sink = if schema.fields().is_empty() {
            Sink::Discard
        } else {
            Sink::new(&schema, target).await?
        };

        let mut stream = execute_stream(Arc::clone(&plan), self.ctx.task_ctx())?;
        let mut tick = tokio::time::interval(PROGRESS_INTERVAL);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        tick.tick().await; // the first tick is immediate — skip it
        let mut last = progress::FunnelCounts::default();
        loop {
            tokio::select! {
                batch = stream.next() => match batch {
                    Some(batch) => sink.push(batch?).await?,
                    None => break,
                },
                _ = tick.tick(), if semantic => {
                    if let Some(event) = progress::snapshot_if_changed(&plan, &mut last, budget.as_deref()) {
                        let _ = events.send(event).await;
                    }
                }
            }
        }
        if let Some(event) = progress::final_totals(&plan, budget.as_deref()) {
            let _ = events.send(event).await;
        }

        let outcome = sink.finish(schema, sql).await?;
        match (write, outcome) {
            (Some(op), StatementOutcome::Rows { batches, .. }) => Ok(StatementOutcome::Command {
                tag: write_tag(&op, &batches),
            }),
            (_, outcome) => Ok(outcome),
        }
    }

    /// Plan `sql` without running it: what its `$n` placeholders expect and
    /// what columns it returns. Semantic DDL is not planned, so it describes
    /// as taking nothing and returning nothing, except `EXPLAIN REFRESH`,
    /// which asks no model and is run for its columns.
    pub async fn describe(&self, sql: &str) -> Result<Shape> {
        let plan = match pg_catalog::plan(&self.ctx, sql).await {
            Some(Ok(plan)) => plan,
            Some(Err(catalog_error)) => match crate::plan(&self.ctx, sql).await {
                Ok(Planned::Plan(plan, _)) => *plan,
                _ => return Err(catalog_error),
            },
            None => match crate::plan(&self.ctx, sql).await? {
                Planned::Plan(plan, _) => *plan,
                Planned::Rename(_) => {
                    return Ok(Shape {
                        parameters: HashMap::new(),
                        columns: None,
                    });
                }
                Planned::CompatDml(dml) => {
                    return Ok(Shape {
                        parameters: crate::sql::dml::parameter_types(&self.ctx, &dml).await?,
                        columns: None,
                    });
                }
                Planned::SemanticDdl(ddl, _) => {
                    use crate::sql::ddl::SemanticDdl;
                    let columns = match ddl {
                        SemanticDdl::RefreshColumn { explain: true, .. }
                        | SemanticDdl::RefreshView { explain: true, .. } => {
                            let df = crate::sql(&self.ctx, sql).await?;
                            Some(Arc::new(df.schema().as_arrow().clone()))
                        }
                        _ => None,
                    };
                    return Ok(Shape {
                        parameters: HashMap::new(),
                        columns,
                    });
                }
            },
        };
        let parameters = plan.get_parameter_types()?;
        let columns = match &plan {
            LogicalPlan::Ddl(_) | LogicalPlan::Statement(_) | LogicalPlan::Dml(_) => None,
            plan if plan.schema().fields().is_empty() => None,
            plan => Some(Arc::new(plan.schema().as_arrow().clone())),
        };
        Ok(Shape {
            parameters,
            columns,
        })
    }

    /// `sql` as a DataFrame: catalog introspection through the Postgres
    /// compatibility parser when it applies, [`crate::sql`] otherwise.
    async fn dataframe(&self, sql: &str, caps: QueryCaps) -> Result<DataFrame> {
        match pg_catalog::plan(&self.ctx, sql).await {
            Some(Ok(plan)) => Ok(self.ctx.execute_logical_plan(plan).await?),
            // Planning failed on the compatibility path: semcast gets a
            // try, and the catalog error stands if it fails too.
            Some(Err(catalog_error)) => crate::sql_with_caps(&self.ctx, sql, caps)
                .await
                .map_err(|_| catalog_error),
            None => crate::sql_with_caps(&self.ctx, sql, caps).await,
        }
    }
}

/// A write a statement makes: planned, or already made ([`crate::sql::dml`]).
enum Write {
    Op(WriteOp),
    Done(&'static str),
}

/// `INSERT 0 3`, `UPDATE 2`, `DELETE 1`: Postgres's tags for a write.
fn write_tag(write: &Write, batches: &[RecordBatch]) -> String {
    let rows: u64 = batches
        .iter()
        .filter(|batch| batch.num_columns() == 1)
        .filter_map(|batch| batch.column(0).as_primitive_opt::<UInt64Type>())
        .flat_map(|counts| counts.iter().flatten())
        .sum();
    let op = match write {
        Write::Done(verb) => return format!("{verb} {rows}"),
        Write::Op(op) => op,
    };
    match op {
        WriteOp::Insert(_) => format!("INSERT 0 {rows}"),
        WriteOp::Update => format!("UPDATE {rows}"),
        WriteOp::Delete => format!("DELETE {rows}"),
        WriteOp::Ctas => format!("SELECT {rows}"),
        WriteOp::Truncate => "TRUNCATE TABLE".to_owned(),
    }
}

/// The open destination for one statement's rows.
enum Sink {
    /// No result shape — drive the stream, keep nothing.
    Discard,
    Memory(Vec<RecordBatch>),
    Parquet {
        writer: Box<AsyncArrowWriter<tokio::fs::File>>,
        path: PathBuf,
        rows: u64,
    },
}

impl Sink {
    async fn new(schema: &SchemaRef, target: ResultTarget) -> Result<Self> {
        match target {
            ResultTarget::Memory => Ok(Sink::Memory(Vec::new())),
            ResultTarget::Parquet(path) => {
                let file = tokio::fs::File::create(&path).await.map_err(io_error)?;
                let writer = AsyncArrowWriter::try_new(file, Arc::clone(schema), None)
                    .map_err(parquet_error)?;
                Ok(Sink::Parquet {
                    writer: Box::new(writer),
                    path,
                    rows: 0,
                })
            }
        }
    }

    async fn push(&mut self, batch: RecordBatch) -> Result<()> {
        match self {
            Sink::Discard => {}
            Sink::Memory(batches) => batches.push(batch),
            Sink::Parquet { writer, rows, .. } => {
                *rows += batch.num_rows() as u64;
                writer.write(&batch).await.map_err(parquet_error)?;
            }
        }
        Ok(())
    }

    async fn finish(self, schema: SchemaRef, sql: &str) -> Result<StatementOutcome> {
        match self {
            Sink::Discard => Ok(StatementOutcome::Command {
                tag: command_tag(sql),
            }),
            Sink::Memory(batches) => Ok(StatementOutcome::Rows { schema, batches }),
            Sink::Parquet {
                writer, path, rows, ..
            } => {
                // Closing writes the footer — without it the file is not a
                // readable Parquet file at all.
                writer.close().await.map_err(parquet_error)?;
                Ok(StatementOutcome::Written { path, rows })
            }
        }
    }
}

fn io_error(error: std::io::Error) -> crate::SemcastError {
    DataFusionError::External(Box::new(error)).into()
}

fn parquet_error(error: datafusion::parquet::errors::ParquetError) -> crate::SemcastError {
    DataFusionError::External(Box::new(error)).into()
}

/// Command tag for statements without a result shape, from the leading
/// keywords: `CREATE TABLE`, `CREATE SEMANTIC INDEX`, `DROP TABLE`, ...
///
/// The one place still derived from text rather than from a parse tree —
/// deliberately, because it is a cosmetic wire label and mapping the whole
/// `sqlparser::Statement` enum onto Postgres command tags is far more surface
/// than that earns. Reading the words through the tokenizer is what keeps a
/// leading comment from being reported as the command (issue #17).
fn command_tag(sql: &str) -> String {
    let mut words = crate::sql::head::leading_words(sql, 3).into_iter();
    match (words.next().as_deref(), words.next().as_deref()) {
        (Some(first @ ("CREATE" | "DROP" | "ALTER")), Some("SEMANTIC")) => match words.next() {
            Some(third) => format!("{first} SEMANTIC {third}"),
            None => format!("{first} SEMANTIC"),
        },
        // psql knows `CREATE TABLE`; `CREATE EXTERNAL` would read as noise.
        (Some("CREATE"), Some("EXTERNAL")) => "CREATE TABLE".to_owned(),
        (Some(first @ ("CREATE" | "DROP" | "ALTER")), Some(second)) => format!("{first} {second}"),
        (Some(first), _) => first.to_owned(),
        (None, _) => "OK".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MockModel;

    const MATCHING: &str = "we agreed to ship offline sync in Q3";
    const OTHER: &str = "nothing notable happened";

    async fn engine() -> QueryEngine {
        let ctx = crate::semcast_context(Arc::new(MockModel::answering_yes_to(["offline sync"])));
        ctx.sql(&format!(
            "CREATE TABLE meetings AS
             SELECT * FROM (VALUES (1, '{MATCHING}'), (2, '{OTHER}')) AS t(meeting_id, transcript)",
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
        QueryEngine::new(Arc::new(ctx))
    }

    #[tokio::test]
    async fn means_query_returns_rows_and_reports_model_calls() {
        let engine = engine().await;
        let (tx, mut rx) = mpsc::channel(16);
        let outcome = engine
            .execute_statement(
                "SELECT meeting_id FROM meetings WHERE transcript MEANS 'offline sync'",
                tx,
            )
            .await
            .unwrap();

        let StatementOutcome::Rows { batches, .. } = outcome else {
            panic!("MEANS query yields rows");
        };
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);

        let mut events = Vec::new();
        while let Ok(event) = rx.try_recv() {
            events.push(event.line());
        }
        assert!(
            events.iter().any(|l| l.starts_with("funnel: VerifyExec")),
            "plan summary announced, got: {events:?}",
        );
        assert!(
            events
                .iter()
                .any(|l| l.starts_with("funnel done") && l.contains("2 model calls")),
            "final totals report the verify calls, got: {events:?}",
        );
    }

    #[tokio::test]
    async fn ddl_yields_a_command_tag_and_no_funnel_noise() {
        let engine = engine().await;
        let (tx, mut rx) = mpsc::channel(16);
        let outcome = engine
            .execute_statement("CREATE SEMANTIC INDEX ON meetings(transcript)", tx)
            .await
            .unwrap();

        let StatementOutcome::Command { tag } = outcome else {
            panic!("DDL yields a command tag");
        };
        assert_eq!(tag, "CREATE SEMANTIC INDEX");
        assert!(rx.try_recv().is_err(), "no progress events for DDL");
    }

    #[test]
    fn create_external_table_tags_as_create_table() {
        let tag = command_tag("CREATE EXTERNAL TABLE t STORED AS CSV LOCATION 'x.csv'");
        assert_eq!(tag, "CREATE TABLE");
    }

    /// Issue #17: the tag used to be reported as `--`.
    #[test]
    fn a_leading_comment_is_not_the_command() {
        assert_eq!(
            command_tag("-- build the index\nCREATE SEMANTIC INDEX ON t(c)"),
            "CREATE SEMANTIC INDEX",
        );
        assert_eq!(command_tag("/* tidy up */ DROP TABLE t"), "DROP TABLE");
    }

    #[tokio::test]
    async fn plain_sql_stays_silent() {
        let engine = engine().await;
        let (tx, mut rx) = mpsc::channel(16);
        let outcome = engine
            .execute_statement("SELECT meeting_id FROM meetings ORDER BY meeting_id", tx)
            .await
            .unwrap();

        let StatementOutcome::Rows { batches, .. } = outcome else {
            panic!("SELECT yields rows");
        };
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
        assert!(rx.try_recv().is_err(), "no funnel events for plain SQL");
    }
}
