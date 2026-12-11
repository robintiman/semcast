//! The extended query protocol: Parse / Bind / Describe / Execute, which
//! pgJDBC, psycopg3, asyncpg and pgx speak for any statement with
//! parameters (and pgJDBC for every statement).
//!
//! A statement keeps its text from Parse to Execute and is planned only
//! then, with its bound values written in as literals ([`super::params`]),
//! so it takes the simple protocol's path: [`router::classify`] first, then
//! the engine (`crate::sql`), funnel NOTICEs included. Describe plans the
//! text without running it ([`super::engine::QueryEngine::describe`]) and
//! remembers the answer, which also types parameters the client left
//! untyped. Portal suspension (`Execute` with a row limit) is pgwire's.

use std::fmt::Debug;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use futures::sink::{Sink, SinkExt};
use pgwire::api::portal::{Format, Portal};
use pgwire::api::query::ExtendedQueryHandler;
use pgwire::api::results::{
    DescribePortalResponse, DescribeStatementResponse, FieldInfo, Response,
};
use pgwire::api::stmt::{QueryParser, StoredStatement};
use pgwire::api::store::PortalStore;
use pgwire::api::{ClientInfo, ClientPortalStore, DEFAULT_NAME, Type};
use pgwire::error::{ErrorInfo, PgWireError, PgWireResult};
use pgwire::messages::PgWireBackendMessage;
use pgwire::messages::data::{NoData, ParameterDescription, RowDescription};
use pgwire::messages::extendedquery::{
    Describe, TARGET_TYPE_BYTE_PORTAL, TARGET_TYPE_BYTE_STATEMENT,
};
use tokio::sync::Mutex;

use super::encode;
use super::handler::{SemcastHandler, error_info};
use super::params::{self, Placeholder, Slot};
use super::router::{self, Route};

/// A parsed statement: its text, where its placeholders are, and — once
/// described — what it takes and returns.
#[derive(Debug, Clone)]
pub struct Prepared {
    sql: String,
    placeholders: Vec<Placeholder>,
    described: Arc<Mutex<Option<Arc<Described>>>>,
}

/// A statement's parameter types and result columns (`None`: no rows).
#[derive(Debug)]
pub struct Described {
    parameters: Vec<Type>,
    columns: Option<SchemaRef>,
}

#[derive(Debug, Default)]
pub struct SemcastQueryParser;

#[async_trait]
impl QueryParser for SemcastQueryParser {
    type Statement = Prepared;

    async fn parse_sql<C>(
        &self,
        _client: &C,
        sql: &str,
        _types: &[Option<Type>],
    ) -> PgWireResult<Prepared>
    where
        C: ClientInfo + Unpin + Send + Sync,
    {
        let statements = router::split_statements(sql);
        if statements.len() > 1 {
            return Err(PgWireError::UserError(Box::new(ErrorInfo::new(
                "ERROR".to_owned(),
                "42601".to_owned(),
                "cannot insert multiple commands into a prepared statement".to_owned(),
            ))));
        }
        let sql = statements.first().copied().unwrap_or_default().to_owned();
        let placeholders = params::scan(&sql);
        if !params::postgres_agrees(&sql, &placeholders) {
            return Err(PgWireError::UserError(Box::new(ErrorInfo::new(
                "ERROR".to_owned(),
                "42601".to_owned(),
                "this statement's quoting reads differently in Postgres SQL, so its \
                 parameters can't be bound safely; use plain '...' strings around them"
                    .to_owned(),
            ))));
        }
        Ok(Prepared {
            placeholders,
            sql,
            described: Arc::default(),
        })
    }

    // Describe is answered by `SemcastHandler::on_describe`, which plans
    // asynchronously; pgwire's synchronous hooks are never reached.
    fn get_parameter_types(&self, _stmt: &Prepared) -> PgWireResult<Vec<Type>> {
        Ok(Vec::new())
    }

    fn get_result_schema(
        &self,
        _stmt: &Prepared,
        _column_format: Option<&Format>,
    ) -> PgWireResult<Vec<FieldInfo>> {
        Ok(Vec::new())
    }
}

#[async_trait]
impl ExtendedQueryHandler for SemcastHandler {
    type Statement = Prepared;
    type QueryParser = SemcastQueryParser;

    fn query_parser(&self) -> Arc<SemcastQueryParser> {
        Arc::new(SemcastQueryParser)
    }

    /// pgwire's default answers a statement that returns nothing but takes
    /// parameters with an empty RowDescription; Postgres (and pgJDBC's
    /// `executeUpdate`) expect NoData.
    async fn on_describe<C>(&self, client: &mut C, message: Describe) -> PgWireResult<()>
    where
        C: ClientInfo + ClientPortalStore + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::PortalStore: PortalStore<Statement = Self::Statement>,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        let name = message.name.as_deref().unwrap_or(DEFAULT_NAME);
        let (parameters, fields) = match message.target_type {
            TARGET_TYPE_BYTE_STATEMENT => {
                let statement = client
                    .portal_store()
                    .get_statement(name)
                    .ok_or_else(|| PgWireError::StatementNotFound(name.to_owned()))?;
                let response = self.do_describe_statement(client, &statement).await?;
                (Some(response.parameters), response.fields)
            }
            TARGET_TYPE_BYTE_PORTAL => {
                let portal = client
                    .portal_store()
                    .get_portal(name)
                    .ok_or_else(|| PgWireError::PortalNotFound(name.to_owned()))?;
                (None, self.do_describe_portal(client, &portal).await?.fields)
            }
            other => return Err(PgWireError::InvalidTargetType(other)),
        };
        if let Some(parameters) = parameters {
            let oids = parameters.iter().map(Type::oid).collect();
            client
                .send(PgWireBackendMessage::ParameterDescription(
                    ParameterDescription::new(oids),
                ))
                .await?;
        }
        let message = if fields.is_empty() {
            PgWireBackendMessage::NoData(NoData::new())
        } else {
            PgWireBackendMessage::RowDescription(RowDescription::new(
                fields.iter().map(Into::into).collect(),
            ))
        };
        client.send(message).await?;
        Ok(())
    }

    async fn do_describe_statement<C>(
        &self,
        _client: &mut C,
        target: &StoredStatement<Prepared>,
    ) -> PgWireResult<DescribeStatementResponse>
    where
        C: ClientInfo + ClientPortalStore + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::PortalStore: PortalStore<Statement = Self::Statement>,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        let described = self.described(&target.statement).await?;
        // The client's own types win over the plan's.
        let parameters = (0..described.parameters.len().max(target.parameter_types.len()))
            .map(|i| {
                target
                    .parameter_types
                    .get(i)
                    .cloned()
                    .flatten()
                    .or_else(|| described.parameters.get(i).cloned())
                    .unwrap_or(Type::UNKNOWN)
            })
            .collect();
        // Formats aren't chosen until Bind, so a statement describes as text.
        let fields = described
            .columns
            .as_ref()
            .map(|schema| encode::field_infos(schema).as_ref().clone())
            .unwrap_or_default();
        Ok(DescribeStatementResponse::new(parameters, fields))
    }

    async fn do_describe_portal<C>(
        &self,
        _client: &mut C,
        target: &Portal<Prepared>,
    ) -> PgWireResult<DescribePortalResponse>
    where
        C: ClientInfo + ClientPortalStore + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::PortalStore: PortalStore<Statement = Self::Statement>,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        let described = self.described(&target.statement.statement).await?;
        let fields = described
            .columns
            .as_ref()
            .map(|schema| {
                encode::field_infos_as(schema, &target.result_column_format)
                    .as_ref()
                    .clone()
            })
            .unwrap_or_default();
        Ok(DescribePortalResponse::new(fields))
    }

    async fn do_query<C>(
        &self,
        client: &mut C,
        portal: &Portal<Prepared>,
        _max_rows: usize,
    ) -> PgWireResult<Response>
    where
        C: ClientInfo + ClientPortalStore + Sink<PgWireBackendMessage> + Unpin + Send + Sync,
        C::PortalStore: PortalStore<Statement = Self::Statement>,
        C::Error: Debug,
        PgWireError: From<<C as Sink<PgWireBackendMessage>>::Error>,
    {
        let prepared = &portal.statement.statement;
        if prepared.sql.is_empty() {
            return Ok(Response::EmptyQuery);
        }
        let sql = self.bind(portal).await?;
        let format = &portal.result_column_format;
        // Errors are returned, not sent as a `Response::Error`: only an
        // `Err` makes pgwire skip the rest of the batch up to Sync.
        let response = match router::classify(&sql) {
            Route::NoOp(tag) => super::handler::noop_response(tag),
            Route::CannedTransactionIsolation => encode::canned_response_as(
                "transaction_isolation",
                "read uncommitted",
                encode::format_of(format, 0),
            )?,
            Route::CannedServerVersion => encode::canned_response_as(
                "server_version",
                super::handler::SERVER_VERSION,
                encode::format_of(format, 0),
            )?,
            // This connection's default caps live in its own metadata,
            // never in the shared context.
            Route::SetCap(setting) => {
                router::apply_cap_setting(client.metadata_mut(), &setting);
                let tag = if crate::sql::head::leading_words(&sql, 1) == ["RESET"] {
                    "RESET"
                } else {
                    "SET"
                };
                super::handler::noop_response(tag)
            }
            Route::DiscardAll => {
                router::apply_cap_setting(client.metadata_mut(), &router::CapSetting::ResetAll);
                self.drop_temporary_tables().await;
                super::handler::noop_response("DISCARD ALL")
            }
            Route::DiscardTemp => {
                self.drop_temporary_tables().await;
                super::handler::noop_response("DISCARD TEMP")
            }
            Route::ShowCap(setting) => {
                let value = client
                    .metadata()
                    .get(setting)
                    .cloned()
                    .unwrap_or_else(|| "unlimited".to_owned());
                encode::canned_response_as(setting, &value, encode::format_of(format, 0))?
            }
            Route::SettingError(message) => {
                return Err(PgWireError::UserError(error_info(message)));
            }
            Route::Submit(job_sql) => match self
                .engine()
                .submit_with_caps(job_sql, router::caps_from_settings(client.metadata()))
            {
                Ok(id) => encode::canned_response_as("job_id", &id, encode::format_of(format, 0))?,
                Err(error) => {
                    return Err(PgWireError::UserError(Box::new(
                        super::handler::user_error(&error),
                    )));
                }
            },
            Route::CancelJob(id) => self.cancel_job(&id).map_err(PgWireError::UserError)?,
            Route::JobError(message) => return Err(PgWireError::UserError(error_info(message))),
            Route::Engine => {
                let columns = prepared
                    .described
                    .lock()
                    .await
                    .as_ref()
                    .and_then(|described| described.columns.clone());
                self.run_statement(client, &sql, format, columns.as_ref())
                    .await?
                    .map_err(|error| PgWireError::UserError(Box::new(error)))?
            }
        };
        Ok(response)
    }
}

impl SemcastHandler {
    /// The statement's description, planned once and remembered.
    async fn described(&self, prepared: &Prepared) -> PgWireResult<Arc<Described>> {
        let mut slot = prepared.described.lock().await;
        if let Some(described) = slot.as_ref() {
            return Ok(Arc::clone(described));
        }
        let described = Arc::new(self.describe(prepared).await?);
        *slot = Some(Arc::clone(&described));
        Ok(described)
    }

    async fn describe(&self, prepared: &Prepared) -> PgWireResult<Described> {
        let count = params::count(&prepared.placeholders);
        let text_column = |name: &str| {
            Some(Arc::new(Schema::new(vec![Field::new(
                name,
                DataType::Utf8,
                false,
            )])))
        };
        let columns = match router::classify(&prepared.sql) {
            _ if prepared.sql.is_empty() => None,
            Route::NoOp(_)
            | Route::CancelJob(_)
            | Route::JobError(_)
            | Route::SetCap(_)
            | Route::DiscardAll
            | Route::DiscardTemp
            | Route::SettingError(_) => None,
            Route::ShowCap(setting) => text_column(setting),
            Route::CannedTransactionIsolation => text_column("transaction_isolation"),
            Route::CannedServerVersion => text_column("server_version"),
            Route::Submit(_) => text_column("job_id"),
            Route::Engine => {
                let sql = params::for_describe(&prepared.sql, &prepared.placeholders);
                let shape = self.engine().describe(&sql).await.map_err(|error| {
                    PgWireError::UserError(Box::new(super::handler::user_error(&error)))
                })?;
                let parameters = (1..=count)
                    .map(|n| {
                        let slot = prepared
                            .placeholders
                            .iter()
                            .find(|p| p.index == n)
                            .map_or(Slot::Ordinary, |p| p.slot);
                        match slot {
                            Slot::Text => Type::TEXT,
                            Slot::Number => Type::FLOAT8,
                            Slot::Ordinary => params::pg_type(
                                shape
                                    .parameters
                                    .get(&format!("${n}"))
                                    .and_then(Option::as_ref),
                            ),
                        }
                    })
                    .collect();
                return Ok(Described {
                    parameters,
                    columns: shape.columns,
                });
            }
        };
        Ok(Described {
            parameters: vec![Type::TEXT; count],
            columns,
        })
    }

    /// The portal's statement with its bound values written in.
    async fn bind(&self, portal: &Portal<Prepared>) -> PgWireResult<String> {
        let prepared = &portal.statement.statement;
        if prepared.placeholders.is_empty() {
            return Ok(prepared.sql.clone());
        }
        let count = params::count(&prepared.placeholders);
        if portal.parameter_len() < count {
            return Err(params::user_error(format!(
                "the statement takes {count} parameters but {} were bound",
                portal.parameter_len()
            )));
        }
        let declared = &portal.statement.parameter_types;
        let undeclared = (0..count).any(|i| declared.get(i).cloned().flatten().is_none());
        // A type the client didn't declare is the plan's; if the statement
        // can't be described, an untyped value goes in as a string.
        let described = if undeclared {
            self.described(prepared).await.ok()
        } else {
            None
        };
        let types: Vec<Type> = (0..count)
            .map(|i| {
                declared
                    .get(i)
                    .cloned()
                    .flatten()
                    .or_else(|| described.as_ref()?.parameters.get(i).cloned())
                    .unwrap_or(Type::UNKNOWN)
            })
            .collect();
        let mut literals = Vec::with_capacity(prepared.placeholders.len());
        for placeholder in &prepared.placeholders {
            let i = placeholder.index - 1;
            let value = params::value_text(portal, i, &types[i])?;
            literals.push(params::literal(
                value.as_deref(),
                &types[i],
                placeholder.slot,
                placeholder.index,
            )?);
        }
        let mut literals = literals.into_iter();
        Ok(params::substitute(
            &prepared.sql,
            &prepared.placeholders,
            |_| literals.next(),
        ))
    }
}
