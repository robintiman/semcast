//! pgwire glue: the simple-protocol handler that splits, routes, and runs
//! statements, pumping engine progress into NOTICE messages while model
//! calls are in flight. All protocol types stay in this file and `mod.rs`.

use std::fmt::Debug;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::catalog::TableProvider;
use datafusion::sql::TableReference;
use futures::sink::{Sink, SinkExt};
use pgwire::api::auth::noop::NoopStartupHandler;
use pgwire::api::query::SimpleQueryHandler;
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

pub struct SemcastHandler {
    engine: Arc<QueryEngine>,
    /// Tables this connection made with `CREATE TEMPORARY TABLE`, which the
    /// shared context holds as plain tables (`sql::compat`), and the provider
    /// each was bound to: dropped when the connection closes, unless the
    /// name has been rebound since.
    temporary: std::sync::Mutex<Vec<(TableReference, Arc<dyn TableProvider>)>>,
}

impl SemcastHandler {
    pub fn new(engine: Arc<QueryEngine>) -> Self {
        Self {
            engine,
            temporary: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// The temporary table `statement` would create, if the name is free:
    /// `IF NOT EXISTS` over a table someone else made must not make this
    /// connection its owner.
    fn new_temporary_table(&self, statement: &str) -> Option<TableReference> {
        let name = crate::sql::compat::temporary_table(statement)?;
        let taken = self.engine.context().table_exist(name.clone());
        matches!(taken, Ok(false)).then_some(name)
    }

    async fn remember_temporary_table(&self, name: TableReference) {
        if let Ok(provider) = self.engine.context().table_provider(name.clone()).await {
            self.temporary
                .lock()
                .expect("temporary tables poisoned")
                .push((name, provider));
        }
    }

    /// Drop the temporary tables this connection left behind, as `DROP
    /// TABLE` would: an index on one goes with it.
    async fn drop_temporary_tables(&self) {
        let tables =
            std::mem::take(&mut *self.temporary.lock().expect("temporary tables poisoned"));
        let ctx = self.engine.context();
        for (name, provider) in tables {
            let current = ctx.table_provider(name.clone()).await;
            if !current.is_ok_and(|current| Arc::ptr_eq(&current, &provider)) {
                continue;
            }
            let drop = format!("DROP TABLE IF EXISTS {}", name.to_quoted_string());
            let dropped = match crate::sql(ctx, &drop).await {
                Ok(df) => df.collect().await.map(|_| ()).map_err(Into::into),
                Err(error) => Err(error),
            };
            if let Err(error) = dropped {
                tracing::warn!(%name, %error, "could not drop a temporary table");
            }
        }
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
                Route::NoOp(tag) => responses.push(Response::Execution(Tag::new(tag))),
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
                    responses.push(Response::Execution(Tag::new("DISCARD ALL")));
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
                    responses.push(encode::canned_response(
                        "server_version",
                        concat!("16.6 (semcast ", env!("CARGO_PKG_VERSION"), ")"),
                    )?);
                }
                Route::CannedRelationDependencies => {
                    responses.push(encode::empty_response(
                        &super::pg_catalog::RELATION_DEPENDENCY_COLUMNS,
                    )?);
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
                Route::Engine => {
                    let temporary = self.new_temporary_table(statement);
                    match self.run_statement(client, statement).await? {
                        Ok(response) => {
                            if let Some(name) = temporary {
                                self.remember_temporary_table(name).await;
                            }
                            responses.push(response);
                        }
                        // Postgres aborts the rest of a multi-statement string
                        // on the first error.
                        Err(error) => {
                            responses.push(Response::Error(Box::new(error)));
                            break;
                        }
                    }
                }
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
    async fn run_statement<C>(
        &self,
        client: &mut C,
        statement: &str,
    ) -> PgWireResult<Result<Response, ErrorInfo>>
    where
        C: ClientInfo + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        let (events, mut progress) = mpsc::channel::<ProgressEvent>(16);
        let caps = router::caps_from_settings(client.metadata());
        let mut execution = std::pin::pin!(
            self.engine
                .execute_statement_with_caps(statement, events, caps)
        );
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
                Ok(Ok(encode::rows_response(&schema, &batches)?))
            }
            Ok(StatementOutcome::Command { tag }) => Ok(Ok(Response::Execution(Tag::new(&tag)))),
            // The interactive path always targets memory.
            Ok(StatementOutcome::Written { .. }) => {
                unreachable!("interactive statements buffer in memory")
            }
            Err(error) => Ok(Err(user_error(statement, &error))),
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
            Err(error) => Err(Box::new(user_error(statement, &error))),
        }
    }

    fn cancel_job(&self, id: &str) -> Result<Response, Box<ErrorInfo>> {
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

fn error_info(message: impl Into<String>) -> Box<ErrorInfo> {
    Box::new(ErrorInfo::new(
        "ERROR".to_owned(),
        "XX000".to_owned(),
        message.into(),
    ))
}

fn notice(line: &str) -> NoticeResponse {
    ErrorInfo::new("NOTICE".to_owned(), "00000".to_owned(), line.to_owned()).into()
}

fn user_error(statement: &str, error: &crate::SemcastError) -> ErrorInfo {
    let lower = statement.to_ascii_lowercase();
    let message = if lower.contains("pg_catalog") || lower.contains("from pg_") {
        "pg_catalog introspection is only shimmed as far as dbt needs it — unqualified \
         pg_namespace, pg_tables, pg_views, pg_matviews and pg_proc. The rest (psql \\d, \
         dbt docs generate) is not supported yet"
            .to_owned()
    } else {
        error.to_string()
    };
    ErrorInfo::new("ERROR".to_owned(), "XX000".to_owned(), message)
}
