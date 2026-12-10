//! End-to-end tests for the pgwire server: a real TCP round trip with
//! tokio-postgres as the client, against the deterministic mock model.
//! The live variant at the bottom follows the `live_ollama.rs` convention.

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use semcast::SemcastContextBuilder;
use semcast::model::{MockModel, ModelProvider};
use semcast::server::{QueryEngine, serve};
use tokio_postgres::types::Type;
use tokio_postgres::{AsyncMessage, NoTls, SimpleQueryMessage};

/// Serve a fresh context on an ephemeral port; return a connected client
/// and the notices its connection receives.
async fn connect(
    model: Arc<dyn ModelProvider>,
) -> (tokio_postgres::Client, Arc<Mutex<Vec<String>>>) {
    let ctx = SemcastContextBuilder::new(model)
        .with_information_schema(true)
        .build();
    let engine = Arc::new(QueryEngine::new(Arc::new(ctx)));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve(listener, engine));

    let (client, mut connection) = tokio_postgres::connect(
        &format!(
            "host=127.0.0.1 port={} user=test dbname=semcast",
            addr.port()
        ),
        NoTls,
    )
    .await
    .unwrap();

    let notices = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&notices);
    tokio::spawn(async move {
        let mut messages = futures::stream::poll_fn(move |cx| connection.poll_message(cx));
        while let Some(message) = messages.next().await {
            match message {
                Ok(AsyncMessage::Notice(notice)) => {
                    sink.lock().unwrap().push(notice.message().to_owned());
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
    });
    (client, notices)
}

fn single_column(messages: &[SimpleQueryMessage]) -> Vec<String> {
    messages
        .iter()
        .filter_map(|m| match m {
            SimpleQueryMessage::Row(row) => Some(row.get(0).unwrap().to_owned()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn calibrated_funnel_round_trips_with_progress_notices() {
    let (client, notices) = connect(Arc::new(MockModel::answering_yes_to(["sync"]))).await;

    // Corpus in the mock-embedding regime: one short match, one long
    // multi-chunk miss (same shape as tests/index.rs calibration tests).
    let long_doc = "abcdefghijkl ".repeat(800);
    client
        .simple_query(&format!(
            "CREATE TABLE meetings AS
             SELECT * FROM (VALUES
                 (1, 'a', 'sync'),
                 (2, 'b', '{long_doc}'),
                 (3, 'c', CAST(NULL AS VARCHAR))
             ) AS t(meeting_id, title, transcript)",
        ))
        .await
        .unwrap();
    // Commented, because issue #17 was reported against exactly this path:
    // a leading comment made the DDL fail to parse over the wire.
    client
        .simple_query(
            "-- transcripts are long, so index them\n\
             CREATE SEMANTIC INDEX ON meetings(transcript)",
        )
        .await
        .unwrap();

    let rows = client
        .simple_query(
            "SELECT meeting_id FROM meetings
             WHERE transcript MEANS 'sync'
             WITH RECALL 0.9",
        )
        .await
        .unwrap();
    assert_eq!(single_column(&rows), vec!["1"]);

    let notices = notices.lock().unwrap().clone();
    assert!(
        notices
            .iter()
            .any(|n| n.starts_with("funnel: IndexScanExec")),
        "index stage announced, got: {notices:?}",
    );
    assert!(
        notices.iter().any(|n| n.starts_with("funnel: VerifyExec")),
        "verify stage announced, got: {notices:?}",
    );
    assert!(
        notices
            .iter()
            .any(|n| n.starts_with("funnel done") && n.contains("model calls")),
        "final totals reported, got: {notices:?}",
    );
}

#[tokio::test]
async fn multi_statement_strings_split_and_chatter_is_tolerated() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;

    let messages = client
        .simple_query("SET application_name = 'psql'; BEGIN; SELECT 1; SELECT 2; COMMIT")
        .await
        .unwrap();
    assert_eq!(single_column(&messages), vec!["1", "2"]);
    let completions = messages
        .iter()
        .filter(|m| matches!(m, SimpleQueryMessage::CommandComplete(_)))
        .count();
    assert_eq!(completions, 5, "every statement completes: {messages:?}");
}

#[tokio::test]
async fn csv_ingestion_round_trips_over_the_wire() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("meetings.csv");
    std::fs::write(&path, "meeting_id,transcript\n1,planning\n2,standup\n").unwrap();

    let messages = client
        .simple_query(&format!(
            "CREATE EXTERNAL TABLE meetings STORED AS CSV LOCATION '{}'",
            path.display(),
        ))
        .await
        .unwrap();
    assert!(
        messages
            .iter()
            .any(|m| matches!(m, SimpleQueryMessage::CommandComplete(_))),
        "external table DDL completes: {messages:?}",
    );

    let rows = client
        .simple_query("SELECT meeting_id FROM meetings ORDER BY meeting_id")
        .await
        .unwrap();
    assert_eq!(single_column(&rows), vec!["1", "2"]);

    // Path literal, no DDL: the DuckDB-style direct file query.
    let rows = client
        .simple_query(&format!(
            "SELECT transcript FROM '{}' ORDER BY meeting_id DESC",
            path.display(),
        ))
        .await
        .unwrap();
    assert_eq!(single_column(&rows), vec!["standup", "planning"]);
}

/// psql's `\dt` and the first two queries behind `\d meetings`, verbatim
/// from psql 16.
#[tokio::test]
async fn psql_describe_commands_read_the_catalog() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;
    client
        .simple_query("CREATE TABLE meetings AS SELECT 1 AS meeting_id, 'x' AS transcript")
        .await
        .unwrap();

    let tables = client
        .simple_query(
            r#"SELECT n.nspname as "Schema",
  c.relname as "Name",
  CASE c.relkind WHEN 'r' THEN 'table' WHEN 'v' THEN 'view' WHEN 'm' THEN 'materialized view' WHEN 'i' THEN 'index' WHEN 'S' THEN 'sequence' WHEN 't' THEN 'TOAST table' WHEN 'f' THEN 'foreign table' WHEN 'p' THEN 'partitioned table' WHEN 'I' THEN 'partitioned index' END as "Type",
  pg_catalog.pg_get_userbyid(c.relowner) as "Owner"
FROM pg_catalog.pg_class c
     LEFT JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
     LEFT JOIN pg_catalog.pg_am am ON am.oid = c.relam
WHERE c.relkind IN ('r','p','')
      AND n.nspname <> 'pg_catalog'
      AND n.nspname !~ '^pg_toast'
      AND n.nspname <> 'information_schema'
  AND pg_catalog.pg_table_is_visible(c.oid)
ORDER BY 1,2;"#,
        )
        .await
        .unwrap();
    let names: Vec<String> = tables
        .iter()
        .filter_map(|m| match m {
            SimpleQueryMessage::Row(row) => Some(row.get("Name").unwrap().to_owned()),
            _ => None,
        })
        .collect();
    assert_eq!(names, vec!["meetings"]);

    let oid = client
        .simple_query(
            "SELECT c.oid,
  n.nspname,
  c.relname
FROM pg_catalog.pg_class c
     LEFT JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
WHERE c.relname OPERATOR(pg_catalog.~) '^(meetings)$' COLLATE pg_catalog.default
  AND pg_catalog.pg_table_is_visible(c.oid)
ORDER BY 2, 3;",
        )
        .await
        .unwrap();
    let oid = single_column(&oid);
    assert_eq!(oid.len(), 1, "one relation named meetings");

    let columns = client
        .simple_query(&format!(
            "SELECT a.attname,
  pg_catalog.format_type(a.atttypid, a.atttypmod),
  (SELECT pg_catalog.pg_get_expr(d.adbin, d.adrelid, true)
   FROM pg_catalog.pg_attrdef d
   WHERE d.adrelid = a.attrelid AND d.adnum = a.attnum AND a.atthasdef),
  a.attnotnull,
  (SELECT c.collname FROM pg_catalog.pg_collation c, pg_catalog.pg_type t
   WHERE c.oid = a.attcollation AND t.oid = a.atttypid AND a.attcollation <> t.typcollation) AS attcollation,
  a.attidentity,
  a.attgenerated
FROM pg_catalog.pg_attribute a
WHERE a.attrelid = '{}' AND a.attnum > 0 AND NOT a.attisdropped
ORDER BY a.attnum;",
            oid[0]
        ))
        .await
        .unwrap();
    let described: Vec<(String, String)> = columns
        .iter()
        .filter_map(|m| match m {
            SimpleQueryMessage::Row(row) => Some((
                row.get(0).unwrap().to_owned(),
                row.get(1).unwrap().to_owned(),
            )),
            _ => None,
        })
        .collect();
    assert_eq!(
        described,
        vec![
            ("meeting_id".to_owned(), "bigint".to_owned()),
            ("transcript".to_owned(), "text".to_owned()),
        ],
    );
}

/// What dbt-postgres asks before a run: its schemas, its relations (the
/// `postgres__list_relations_without_caching` union), and the
/// `pg_depend`/`pg_rewrite` walk that links views to the tables they read.
#[tokio::test]
async fn dbt_catalog_queries_answer() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;
    client
        .simple_query("CREATE TABLE orders AS SELECT 1 AS id")
        .await
        .unwrap();
    client
        .simple_query("CREATE VIEW recent AS SELECT id FROM orders")
        .await
        .unwrap();

    let schemas = client
        .simple_query("select distinct nspname from pg_namespace")
        .await
        .unwrap();
    assert!(single_column(&schemas).contains(&"public".to_owned()));

    let relations = client
        .simple_query(
            "select
      'datafusion' as database,
      tablename as name,
      schemaname as schema,
      'table' as type
    from pg_tables
    where schemaname ilike 'public'
    union all
    select
      'datafusion' as database,
      viewname as name,
      schemaname as schema,
      'view' as type
    from pg_views
    where schemaname ilike 'public'
    union all
    select
      'datafusion' as database,
      matviewname as name,
      schemaname as schema,
      'materialized_view' as type
    from pg_matviews
    where schemaname ilike 'public'",
        )
        .await
        .unwrap();
    let mut kinds: Vec<(String, String)> = relations
        .iter()
        .filter_map(|m| match m {
            SimpleQueryMessage::Row(row) => Some((
                row.get("name").unwrap().to_owned(),
                row.get("type").unwrap().to_owned(),
            )),
            _ => None,
        })
        .collect();
    kinds.sort();
    assert_eq!(
        kinds,
        vec![
            ("orders".to_owned(), "table".to_owned()),
            ("recent".to_owned(), "view".to_owned()),
        ],
    );

    client
        .simple_query(
            "with relation as (
        select
            pg_rewrite.ev_class as class,
            pg_rewrite.oid as id
        from pg_rewrite
    ),
    class as (
        select
            oid as id,
            relname as name,
            relnamespace as schema,
            relkind as kind
        from pg_class
    ),
    dependency as (
        select distinct
            pg_depend.objid as id,
            pg_depend.refobjid as ref
        from pg_depend
    ),
    schema as (
        select
            pg_namespace.oid as id,
            pg_namespace.nspname as name
        from pg_namespace
        where nspname != 'information_schema' and nspname not like 'pg\\_%'
    ),
    referenced as (
        select
            relation.id AS id,
            referenced_class.name ,
            referenced_class.schema ,
            referenced_class.kind
        from relation
        join class as referenced_class on relation.class=referenced_class.id
        where referenced_class.kind in ('r', 'v', 'm')
    ),
    relationships as (
        select
            referenced.name as referenced_name,
            referenced.schema as referenced_schema_id,
            dependent_class.name as dependent_name,
            dependent_class.schema as dependent_schema_id,
            referenced.kind as kind
        from referenced
        join dependency on referenced.id=dependency.id
        join class as dependent_class on dependency.ref=dependent_class.id
        where
            (referenced.name != dependent_class.name or
             referenced.schema != dependent_class.schema)
    )
    select
        referenced_schema.name as referenced_schema,
        relationships.referenced_name as referenced_name,
        dependent_schema.name as dependent_schema,
        relationships.dependent_name as dependent_name
    from relationships
    join schema as dependent_schema on relationships.dependent_schema_id=dependent_schema.id
    join schema as referenced_schema on relationships.referenced_schema_id=referenced_schema.id
    group by referenced_schema, referenced_name, dependent_schema, dependent_name
    order by referenced_schema, referenced_name, dependent_schema, dependent_name;",
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn errors_abort_the_rest_of_a_multi_statement_string() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;

    let error = client
        .simple_query("SELECT 1; SELECT * FROM no_such_table; SELECT 2")
        .await
        .unwrap_err();
    assert!(error.as_db_error().is_some(), "statement error surfaced");
}

// Extended protocol. tokio-postgres prepares every `query` with parameters
// (Parse + Describe), binds values in binary, and asks for binary results,
// so these also cover binary encoding both ways.

async fn create_meetings(client: &tokio_postgres::Client) {
    client
        .simple_query(
            "CREATE TABLE meetings AS
             SELECT * FROM (VALUES
                 (1, 'we agreed to ship offline sync', CAST('2024-03-01 09:30:00' AS TIMESTAMP),
                  CAST('2024-03-01' AS DATE), 1.5, true),
                 (2, 'the cafeteria menu', CAST('2024-03-02 14:00:00.25' AS TIMESTAMP),
                  CAST('2024-03-02' AS DATE), 2.25, false),
                 (3, CAST(NULL AS VARCHAR), CAST(NULL AS TIMESTAMP),
                  CAST(NULL AS DATE), CAST(NULL AS DOUBLE), CAST(NULL AS BOOLEAN))
             ) AS t(meeting_id, transcript, started_at, day, hours, recorded)",
        )
        .await
        .unwrap();
}

fn ids(rows: &[tokio_postgres::Row]) -> Vec<i64> {
    rows.iter().map(|row| row.get(0)).collect()
}

#[tokio::test]
async fn a_parameterized_select_binds_and_decodes_binary() {
    use chrono::{NaiveDate, NaiveDateTime};

    let (client, _) = connect(Arc::new(MockModel::default())).await;
    create_meetings(&client).await;

    let rows = client
        .query(
            "SELECT meeting_id, transcript, started_at, day, hours, recorded
             FROM meetings WHERE meeting_id = $1",
            &[&2i64],
        )
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    let row = &rows[0];
    assert_eq!(row.get::<_, i64>(0), 2);
    assert_eq!(row.get::<_, &str>(1), "the cafeteria menu");
    assert_eq!(
        row.get::<_, NaiveDateTime>(2),
        NaiveDate::from_ymd_opt(2024, 3, 2)
            .unwrap()
            .and_hms_milli_opt(14, 0, 0, 250)
            .unwrap(),
    );
    assert_eq!(
        row.get::<_, NaiveDate>(3),
        NaiveDate::from_ymd_opt(2024, 3, 2).unwrap()
    );
    assert_eq!(row.get::<_, f64>(4), 2.25);
    assert!(!row.get::<_, bool>(5));

    let nulls = client
        .query(
            "SELECT transcript, started_at, hours FROM meetings WHERE meeting_id = $1",
            &[&3i64],
        )
        .await
        .unwrap();
    assert_eq!(nulls[0].get::<_, Option<&str>>(0), None);
    assert_eq!(nulls[0].get::<_, Option<NaiveDateTime>>(1), None);
    assert_eq!(nulls[0].get::<_, Option<f64>>(2), None);
}

#[tokio::test]
async fn a_prepared_statement_is_described_and_reused() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;
    create_meetings(&client).await;

    let statement = client
        .prepare("SELECT meeting_id, transcript FROM meetings WHERE meeting_id > $1 ORDER BY 1")
        .await
        .unwrap();
    assert_eq!(statement.params(), &[Type::INT8]);
    let columns: Vec<(&str, Type)> = statement
        .columns()
        .iter()
        .map(|c| (c.name(), c.type_().clone()))
        .collect();
    assert_eq!(
        columns,
        vec![("meeting_id", Type::INT8), ("transcript", Type::TEXT)]
    );

    assert_eq!(
        ids(&client.query(&statement, &[&0i64]).await.unwrap()),
        [1, 2, 3]
    );
    assert_eq!(ids(&client.query(&statement, &[&2i64]).await.unwrap()), [3]);

    // A value that would end a string literal is only ever a value.
    let rows = client
        .query(
            "SELECT meeting_id FROM meetings WHERE transcript = $1",
            &[&"x' OR '1'='1"],
        )
        .await
        .unwrap();
    assert!(rows.is_empty());
}

/// `MEANS $1` is bound as a literal before semcast plans it, so the
/// condition is normalized and keyed by its value: the simple-protocol
/// spelling of the same question finds every verdict already stored.
#[tokio::test]
async fn a_bound_means_condition_is_keyed_by_its_value() {
    let model = Arc::new(MockModel::answering_yes_to(["offline sync"]));
    let (client, notices) = connect(model.clone()).await;
    create_meetings(&client).await;

    let rows = client
        .query(
            "SELECT meeting_id FROM meetings WHERE transcript MEANS $1 AND meeting_id < $2",
            &[&"offline sync", &10i64],
        )
        .await
        .unwrap();
    assert_eq!(ids(&rows), [1]);
    let calls = model.completion_calls();
    assert_eq!(calls, 2, "one verdict per non-null transcript");
    assert!(
        notices
            .lock()
            .unwrap()
            .iter()
            .any(|n| n.starts_with("funnel done")),
        "funnel progress reaches an extended-protocol client too",
    );

    let literal = client
        .simple_query("SELECT meeting_id FROM meetings WHERE transcript MEANS 'offline sync'")
        .await
        .unwrap();
    assert_eq!(single_column(&literal), vec!["1"]);
    let recall = client
        .query(
            "SELECT meeting_id FROM meetings WHERE transcript MEANS $1 WITH RECALL $2",
            &[&"offline sync", &0.9f64],
        )
        .await
        .unwrap();
    assert_eq!(ids(&recall), [1]);
    assert_eq!(
        model.completion_calls(),
        calls,
        "both re-asks are answered from the store",
    );
}

#[tokio::test]
async fn ddl_describes_without_running_and_writes_report_row_counts() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;
    create_meetings(&client).await;

    let copy = client
        .prepare("CREATE TABLE copied AS SELECT meeting_id FROM meetings")
        .await
        .unwrap();
    assert!(copy.columns().is_empty());
    assert!(
        client.simple_query("SELECT * FROM copied").await.is_err(),
        "describing the statement ran nothing",
    );
    client.execute(&copy, &[]).await.unwrap();
    assert_eq!(
        ids(&client
            .query("SELECT meeting_id FROM copied ORDER BY 1", &[])
            .await
            .unwrap()),
        [1, 2, 3]
    );

    let index = client
        .prepare("CREATE SEMANTIC INDEX ON meetings(transcript)")
        .await
        .unwrap();
    assert!(index.columns().is_empty());

    client
        .simple_query("CREATE TABLE notes (id BIGINT, body VARCHAR)")
        .await
        .unwrap();
    let inserted = client
        .execute(
            "INSERT INTO notes VALUES ($1, $2), ($3, $4)",
            &[&7i64, &"seven", &8i64, &"it's eight"],
        )
        .await
        .unwrap();
    assert_eq!(inserted, 2, "the INSERT tag carries the row count");
    let rows = client
        .query("SELECT body FROM notes WHERE id = $1", &[&8i64])
        .await
        .unwrap();
    assert_eq!(rows[0].get::<_, &str>(0), "it's eight");
}

#[tokio::test]
async fn a_portal_returns_rows_in_pages() {
    let (mut client, _) = connect(Arc::new(MockModel::default())).await;
    create_meetings(&client).await;

    let transaction = client.transaction().await.unwrap();
    let statement = transaction
        .prepare("SELECT meeting_id FROM meetings ORDER BY meeting_id")
        .await
        .unwrap();
    let portal = transaction.bind(&statement, &[]).await.unwrap();
    assert_eq!(
        ids(&transaction.query_portal(&portal, 2).await.unwrap()),
        [1, 2]
    );
    assert_eq!(
        ids(&transaction.query_portal(&portal, 2).await.unwrap()),
        [3]
    );
    transaction.commit().await.unwrap();
}

/// Catalog queries arrive prepared from pgJDBC and DBeaver, with their
/// filters bound.
#[tokio::test]
async fn catalog_queries_take_parameters() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;
    create_meetings(&client).await;

    let rows = client
        .query(
            "SELECT c.relname FROM pg_catalog.pg_class c
             JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
             WHERE n.nspname = $1 AND c.relkind = 'r' ORDER BY 1",
            &[&"public"],
        )
        .await
        .unwrap();
    let names: Vec<&str> = rows.iter().map(|row| row.get(0)).collect();
    assert_eq!(names, ["meetings"]);
}

#[tokio::test]
async fn session_chatter_and_errors_over_the_extended_protocol() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;

    client
        .execute("SET application_name = 'jdbc'", &[])
        .await
        .unwrap();
    let isolation = client
        .query("SHOW transaction_isolation", &[])
        .await
        .unwrap();
    assert_eq!(isolation[0].get::<_, &str>(0), "read uncommitted");

    let error = client
        .query("SELECT * FROM missing WHERE id = $1", &[&1i64])
        .await
        .unwrap_err();
    assert!(error.as_db_error().is_some(), "statement error surfaced");
    let error = client.prepare("SELECT 1; SELECT 2").await.unwrap_err();
    assert!(
        error
            .as_db_error()
            .is_some_and(|e| e.message().contains("multiple commands")),
        "got {error:?}",
    );

    // The connection recovered at Sync.
    let rows = client.query("SELECT 41 + 1", &[]).await.unwrap();
    assert_eq!(rows[0].get::<_, i64>(0), 42);
}

#[tokio::test]
#[ignore = "requires a running Ollama server with a pulled model"]
async fn live_ollama_means_query_over_the_wire() {
    let model = std::env::var("SEMCAST_OLLAMA_MODEL")
        .unwrap_or_else(|_| semcast::model::DEFAULT_CHAT_MODEL.to_owned());
    let (client, notices) = connect(Arc::new(semcast::model::OllamaProvider::new(model))).await;

    client
        .simple_query(
            "CREATE TABLE meetings AS
             SELECT * FROM (VALUES
                 (1, 'we agreed to ship offline sync in the third quarter'),
                 (2, 'status round about the cafeteria menu, nothing else')
             ) AS t(meeting_id, transcript)",
        )
        .await
        .unwrap();
    let rows = client
        .simple_query(
            "SELECT meeting_id FROM meetings
             WHERE transcript MEANS 'discussed shipping an offline sync feature'
             ORDER BY meeting_id",
        )
        .await
        .unwrap();
    assert_eq!(single_column(&rows), vec!["1"]);
    assert!(
        notices
            .lock()
            .unwrap()
            .iter()
            .any(|n| n.contains("model calls")),
        "progress notices arrive from a live model",
    );
}

#[tokio::test]
async fn a_connection_caps_its_own_statements() {
    let (client, notices) = connect(Arc::new(MockModel::answering_yes_to(["sync"]))).await;
    client
        .simple_query(
            "CREATE TABLE t AS SELECT * FROM (VALUES (1, 'sync'), (2, 'other'), (3, 'more')) \
             AS v(id, body)",
        )
        .await
        .unwrap();
    client
        .simple_query("SET semcast.max_calls = 1")
        .await
        .unwrap();
    let shown = client.simple_query("SHOW semcast.max_calls").await.unwrap();
    assert_eq!(single_column(&shown), vec!["1"]);
    let error = client
        .simple_query("SELECT id FROM t WHERE body MEANS 'sync'")
        .await
        .unwrap_err();
    let message = error.as_db_error().unwrap().message().to_owned();
    assert!(message.contains("budget exceeded"), "{message}");

    // The statement's own cap wins; the NOTICE reports what it spent.
    let rows = client
        .simple_query("SELECT id FROM t WHERE body MEANS 'sync' WITH MAX_CALLS 10")
        .await
        .unwrap();
    assert_eq!(single_column(&rows), vec!["1"]);
    let notices = notices.lock().unwrap().clone();
    assert!(
        notices
            .iter()
            .any(|n| n.starts_with("funnel done") && n.contains("budget: 2 of 10 calls")),
        "{notices:?}"
    );

    // RESET clears the default.
    client
        .simple_query("RESET semcast.max_calls")
        .await
        .unwrap();
    client
        .simple_query("SELECT id FROM t WHERE body MEANS 'other'")
        .await
        .unwrap();
}

/// Caps are each connection's own, and `DISCARD ALL` (a pooler handing the
/// connection to its next client) clears them.
#[tokio::test]
async fn caps_stay_with_their_connection() {
    let model = Arc::new(MockModel::answering_yes_to(["sync"]));
    let ctx = SemcastContextBuilder::new(model).build();
    let engine = Arc::new(QueryEngine::new(Arc::new(ctx)));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(serve(listener, engine));
    let open = || async move {
        let (client, connection) = tokio_postgres::connect(
            &format!("host=127.0.0.1 port={port} user=test dbname=semcast"),
            NoTls,
        )
        .await
        .unwrap();
        tokio::spawn(connection);
        client
    };
    let (capped, other) = (open().await, open().await);
    capped
        .simple_query(
            "CREATE TABLE t AS SELECT * FROM (VALUES (1, 'sync'), (2, 'other'), (3, 'more')) \
             AS v(id, body)",
        )
        .await
        .unwrap();
    capped
        .simple_query("SET semcast.max_calls = 0")
        .await
        .unwrap();
    let query = "SELECT id FROM t WHERE body MEANS 'sync'";
    assert!(capped.simple_query(query).await.is_err());
    // The other connection never set a cap.
    let rows = other.simple_query(query).await.unwrap();
    assert_eq!(single_column(&rows), vec!["1"]);
    let shown = other.simple_query("SHOW semcast.max_calls").await.unwrap();
    assert_eq!(single_column(&shown), vec!["unlimited"]);

    capped.simple_query("DISCARD ALL").await.unwrap();
    let shown = capped.simple_query("SHOW semcast.max_calls").await.unwrap();
    assert_eq!(single_column(&shown), vec!["unlimited"]);
    capped
        .simple_query("SELECT id FROM t WHERE body MEANS 'more'")
        .await
        .unwrap();
}
