//! pgwire glue: the simple-protocol handler that splits, routes, and runs
//! statements, pumping engine progress into NOTICE messages while model
//! calls are in flight. The extended protocol (`extended.rs`) runs its
//! statements through the same [`SemcastHandler::run_statement`].

use std::fmt::Debug;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::SchemaRef;
use futures::sink::{Sink, SinkExt};
use pgwire::api::auth::noop::NoopStartupHandler;
use pgwire::api::portal::Format;
use pgwire::api::query::{ExtendedQueryHandler, SimpleQueryHandler};
use pgwire::api::results::{Response, Tag};
use pgwire::api::store::PortalStore;
use pgwire::api::{ClientInfo, ClientPortalStore, PgWireServerHandlers};
use pgwire::error::{ErrorInfo, PgWireError, PgWireResult};
use pgwire::messages::PgWireBackendMessage;
use pgwire::messages::response::NoticeResponse;
use tokio::sync::mpsc;

use super::encode;
use super::engine::{QueryEngine, StatementOutcome};
use super::progress::ProgressEvent;
use super::router::{self, Route};
use crate::sql::compat::{self, TemporaryTables};

pub struct SemcastHandler {
    engine: Arc<QueryEngine>,
    /// Tables this connection made with `CREATE TEMPORARY TABLE`, dropped
    /// on `DISCARD TEMP`/`ALL` and when it closes.
    temporary: TemporaryTables,
}

/// What `SHOW server_version` answers.
pub(super) const SERVER_VERSION: &str = concat!("16.6 (semcast ", env!("CARGO_PKG_VERSION"), ")");

impl SemcastHandler {
    pub fn new(engine: Arc<QueryEngine>) -> Self {
        Self {
            engine,
            temporary: TemporaryTables::default(),
        }
    }

    pub(super) fn engine(&self) -> &Arc<QueryEngine> {
        &self.engine
    }

    pub(super) async fn drop_temporary_tables(&self) {
        compat::drop_temporary_tables(self.engine.context(), &self.temporary).await;
    }
}

/// Trust auth: connections are accepted as-is. The server binds localhost
/// by default; auth is a follow-up alongside TLS.
impl NoopStartupHandler for SemcastHandler {}

/// Per-connection handler factory handed to `process_socket`.
#[derive(Clone)]
pub struct SemcastServer {
    handler: Arc<SemcastHandler>,
}

impl SemcastServer {
    pub fn new(engine: Arc<QueryEngine>) -> Self {
        Self {
            handler: Arc::new(SemcastHandler::new(engine)),
        }
    }

    /// The connection has closed: drop what it held for itself.
    pub async fn close(&self) {
        self.handler.drop_temporary_tables().await;
    }
}

impl PgWireServerHandlers for SemcastServer {
    fn simple_query_handler(&self) -> Arc<impl SimpleQueryHandler> {
        Arc::clone(&self.handler)
    }

    fn extended_query_handler(&self) -> Arc<impl ExtendedQueryHandler> {
        Arc::clone(&self.handler)
    }

    fn startup_handler(&self) -> Arc<impl pgwire::api::auth::StartupHandler> {
        Arc::clone(&self.handler)
    }
}

#[async_trait]
impl SimpleQueryHandler for SemcastHandler {
    async fn do_query<C>(&self, client: &mut C, query: &str) -> PgWireResult<Vec<Response>>
    where
        C: ClientInfo + ClientPortalStore + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::PortalStore: PortalStore,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        let mut responses = Vec::new();
        for statement in router::split_statements(query) {
            match router::classify(statement) {
                Route::NoOp(tag) => responses.push(noop_response(tag)),
                // This connection's default caps live in its own metadata,
                // never in the shared context.
                Route::SetCap(setting) => {
                    router::apply_cap_setting(client.metadata_mut(), &setting);
                    let tag = if crate::sql::head::leading_words(statement, 1) == ["RESET"] {
                        "RESET"
                    } else {
                        "SET"
                    };
                    responses.push(Response::Execution(Tag::new(tag)));
                }
                Route::DiscardAll => {
                    router::apply_cap_setting(client.metadata_mut(), &router::CapSetting::ResetAll);
                    self.drop_temporary_tables().await;
                    responses.push(Response::Execution(Tag::new("DISCARD ALL")));
                }
                Route::DiscardTemp => {
                    self.drop_temporary_tables().await;
                    responses.push(Response::Execution(Tag::new("DISCARD TEMP")));
                }
                Route::ShowCap(setting) => {
                    let value = client
                        .metadata()
                        .get(setting)
                        .cloned()
                        .unwrap_or_else(|| "unlimited".to_owned());
                    responses.push(encode::canned_response(setting, &value)?);
                }
                Route::SettingError(message) => {
                    responses.push(Response::Error(error_info(message)));
                    break;
                }
                Route::CannedTransactionIsolation => {
                    responses.push(encode::canned_response(
                        "transaction_isolation",
                        "read uncommitted",
                    )?);
                }
                Route::CannedServerVersion => {
                    responses.push(encode::canned_response("server_version", SERVER_VERSION)?);
                }
                Route::Submit(job_sql) => {
                    match self.submit(job_sql, router::caps_from_settings(client.metadata())) {
                        Ok(response) => responses.push(response),
                        Err(error) => {
                            responses.push(Response::Error(error));
                            break;
                        }
                    }
                }
                Route::CancelJob(id) => match self.cancel_job(&id) {
                    Ok(response) => responses.push(response),
                    Err(error) => {
                        responses.push(Response::Error(error));
                        break;
                    }
                },
                Route::JobError(message) => {
                    responses.push(Response::Error(error_info(message)));
                    break;
                }
                Route::Engine => match self
                    .run_statement(client, statement, &Format::UnifiedText, None)
                    .await?
                {
                    Ok(response) => responses.push(response),
                    // Postgres aborts the rest of a multi-statement string
                    // on the first error.
                    Err(error) => {
                        responses.push(Response::Error(Box::new(error)));
                        break;
                    }
                },
            }
        }
        if responses.is_empty() {
            responses.push(Response::EmptyQuery);
        }
        Ok(responses)
    }
}

impl SemcastHandler {
    /// Run one engine statement, forwarding progress as NOTICE messages
    /// while it executes. Statement failures come back as `Ok(Err(..))` so
    /// the caller can keep earlier statements' responses.
    ///
    /// Rows are encoded in `format`. `described` is the schema a client was
    /// promised by Describe: rows are cast to it, since bound literals can
    /// type a column differently from the placeholder that was described.
    pub(super) async fn run_statement<C>(
        &self,
        client: &mut C,
        statement: &str,
        format: &Format,
        described: Option<&SchemaRef>,
    ) -> PgWireResult<Result<Response, ErrorInfo>>
    where
        C: ClientInfo + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        let (events, mut progress) = mpsc::channel::<ProgressEvent>(16);
        let caps = router::caps_from_settings(client.metadata());
        // A temporary table the statement creates is this connection's.
        let mut execution = std::pin::pin!(compat::with_temporary_tables(
            Arc::clone(&self.temporary),
            self.engine
                .execute_statement_with_caps(statement, events, caps),
        ));
        let outcome = loop {
            tokio::select! {
                biased;
                outcome = &mut execution => break outcome,
                event = progress.recv() => {
                    if let Some(event) = event {
                        // `send`, not `feed`: flush immediately so progress
                        // shows while the model runs.
                        client
                            .send(PgWireBackendMessage::NoticeResponse(notice(&event.line())))
                            .await?;
                    }
                }
            }
        };
        while let Ok(event) = progress.try_recv() {
            client
                .send(PgWireBackendMessage::NoticeResponse(notice(&event.line())))
                .await?;
        }
        match outcome {
            Ok(StatementOutcome::Rows { schema, batches }) => {
                let (schema, batches) = match described {
                    Some(described) => match conform(&schema, batches, described) {
                        Ok(conformed) => conformed,
                        Err(error) => return Ok(Err(*error_info(error.to_string()))),
                    },
                    None => (schema, batches),
                };
                Ok(Ok(encode::rows_response_as(&schema, &batches, format)?))
            }
            Ok(StatementOutcome::Command { tag }) => Ok(Ok(Response::Execution(Tag::new(&tag)))),
            // The interactive path always targets memory.
            Ok(StatementOutcome::Written { .. }) => {
                unreachable!("interactive statements buffer in memory")
            }
            Err(error) => Ok(Err(user_error(&error))),
        }
    }

    /// `SUBMIT <statement>` — register the job, spawn it, hand back its id
    /// without waiting for any of the work.
    fn submit(
        &self,
        statement: &str,
        caps: crate::model::QueryCaps,
    ) -> Result<Response, Box<ErrorInfo>> {
        match self.engine.submit_with_caps(statement, caps) {
            Ok(id) => encode::canned_response("job_id", &id).map_err(|e| error_info(e.to_string())),
            Err(error) => Err(Box::new(user_error(&error))),
        }
    }

    pub(super) fn cancel_job(&self, id: &str) -> Result<Response, Box<ErrorInfo>> {
        let jobs = self
            .engine
            .jobs()
            .ok_or_else(|| error_info("batch jobs are not enabled on this server"))?;
        match jobs.cancel(id) {
            Ok(()) => Ok(Response::Execution(Tag::new("CANCEL JOB"))),
            Err(message) => Err(error_info(message)),
        }
    }
}

/// A no-op's reply. `BEGIN`/`COMMIT` still do nothing, but the transaction
/// status they report is what clients check (asyncpg refuses a cursor
/// outside one), so they move it as Postgres would.
pub(super) fn noop_response(tag: &str) -> Response {
    match tag {
        "BEGIN" => Response::TransactionStart(Tag::new(tag)),
        "COMMIT" | "ROLLBACK" => Response::TransactionEnd(Tag::new(tag)),
        _ => Response::Execution(Tag::new(tag)),
    }
}

pub(super) fn error_info(message: impl Into<String>) -> Box<ErrorInfo> {
    Box::new(ErrorInfo::new(
        "ERROR".to_owned(),
        "XX000".to_owned(),
        message.into(),
    ))
}

fn notice(line: &str) -> NoticeResponse {
    ErrorInfo::new("NOTICE".to_owned(), "00000".to_owned(), line.to_owned()).into()
}

pub(super) fn user_error(error: &crate::SemcastError) -> ErrorInfo {
    ErrorInfo::new("ERROR".to_owned(), "XX000".to_owned(), error.to_string())
}

/// `batches` cast to the Postgres types Describe promised. A result whose
/// column count differs (the table changed since Describe) is left as it
/// is. A column described as untyped (`SELECT $1`: DataFusion's `Null`) was
/// promised as `text`, so it is sent as text.
fn conform(
    schema: &SchemaRef,
    batches: Vec<RecordBatch>,
    described: &SchemaRef,
) -> datafusion::error::Result<(SchemaRef, Vec<RecordBatch>)> {
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    if schema.fields().len() != described.fields().len() {
        return Ok((SchemaRef::clone(schema), batches));
    }
    let target = |field: &Field| match field.data_type() {
        DataType::Null => DataType::Utf8,
        other => other.clone(),
    };
    let same = schema
        .fields()
        .iter()
        .zip(described.fields())
        .all(|(have, want)| encode::pg_type(have.data_type()) == encode::pg_type(&target(want)));
    if same {
        return Ok((SchemaRef::clone(schema), batches));
    }
    let conformed: SchemaRef = Arc::new(Schema::new(
        described
            .fields()
            .iter()
            .map(|want| Field::new(want.name(), target(want), true))
            .collect::<Vec<_>>(),
    ));
    let batches = batches
        .into_iter()
        .map(|batch| {
            let columns = batch
                .columns()
                .iter()
                .zip(conformed.fields())
                .map(|(column, field)| cast(column, field.data_type()))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(RecordBatch::try_new(SchemaRef::clone(&conformed), columns)?)
        })
        .collect::<datafusion::error::Result<Vec<_>>>()?;
    Ok((conformed, batches))
}
