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

/// `dbt docs generate`'s column catalog (`postgres__get_catalog_relations`),
/// which filters out other sessions' temporary schemas.
#[tokio::test]
async fn dbt_docs_catalog_lists_columns() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;
    client
        .simple_query("CREATE TABLE orders AS SELECT 1 AS id, 'a' AS name")
        .await
        .unwrap();
    let columns = client
        .simple_query(
            "select col.attname as column_name
    from pg_catalog.pg_namespace sch
    join pg_catalog.pg_class tbl on tbl.relnamespace = sch.oid
    join pg_catalog.pg_attribute col on col.attrelid = tbl.oid
    where upper(sch.nspname) = upper('public') and upper(tbl.relname) = upper('orders')
      and not pg_is_other_temp_schema(sch.oid)
      and tbl.relpersistence in ('p', 'u')
      and col.attnum > 0
      and not col.attisdropped
    order by col.attnum",
        )
        .await
        .unwrap();
    assert_eq!(single_column(&columns), ["id", "name"]);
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
    // `semcast_verdicts` is semcast's own system view; dbt ignores
    // relations it doesn't manage.
    assert_eq!(
        kinds,
        vec![
            ("orders".to_owned(), "table".to_owned()),
            ("recent".to_owned(), "view".to_owned()),
            ("semcast_verdicts".to_owned(), "view".to_owned()),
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

/// A parameter sent in text format whatever its declared type, so a test
/// can bind `1; DROP TABLE t` to an `int8` the way a hand-rolled client
/// could.
#[derive(Debug)]
struct RawText<'a>(&'a str);

impl tokio_postgres::types::ToSql for RawText<'_> {
    fn to_sql(
        &self,
        _: &Type,
        out: &mut tokio_postgres::types::private::BytesMut,
    ) -> Result<tokio_postgres::types::IsNull, Box<dyn std::error::Error + Sync + Send>> {
        out.extend_from_slice(self.0.as_bytes());
        Ok(tokio_postgres::types::IsNull::No)
    }

    fn accepts(_: &Type) -> bool {
        true
    }

    fn encode_format(&self, _: &Type) -> tokio_postgres::types::Format {
        tokio_postgres::types::Format::Text
    }

    tokio_postgres::types::to_sql_checked!();
}

async fn victims_left(client: &tokio_postgres::Client) -> i64 {
    client
        .query("SELECT count(*) FROM victims", &[])
        .await
        .unwrap()[0]
        .get(0)
}

/// Bound values are written into the statement as literals; none of these
/// may end its literal, start a comment, or run a second statement, and
/// every one must come back byte for byte.
#[tokio::test]
async fn hostile_parameters_round_trip_and_run_nothing() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;
    client
        .simple_query(
            "CREATE TABLE victims AS SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS t(id, body)",
        )
        .await
        .unwrap();

    let hostile = [
        "x'; DROP TABLE victims; --",
        "x' OR '1'='1",
        r"\",
        r"\'; DROP TABLE victims; --",
        "'",
        "''",
        "$$; DROP TABLE victims; $$",
        "$q$; DROP TABLE victims; $q$",
        "$1",
        "$2",
        "/*",
        "*/; DROP TABLE victims; /*",
        "-- comment",
        ";",
        "U&'\\0041'",
        "E'\\''",
        "]'; DROP TABLE victims; --",
        "åäö \u{1F600}",
        "line\nbreak\r\n",
        "",
    ];
    for value in hostile {
        // Text slot, ordinary slot, binary and text format, and twice in
        // one statement with a placeholder whose number prefixes another.
        let rows = client
            .query(
                "SELECT $1 AS a, $10 AS b FROM (SELECT 1) t WHERE $2 = $2 AND $3 = $3 AND $4 = $4 \
                 AND $5 = $5 AND $6 = $6 AND $7 = $7 AND $8 = $8 AND $9 = $9",
                &[
                    &value, &"2", &"3", &"4", &"5", &"6", &"7", &"8", &"9", &value,
                ],
            )
            .await
            .unwrap_or_else(|e| panic!("{value:?}: {e:?}"));
        assert_eq!(rows[0].get::<_, &str>(0), value);
        assert_eq!(rows[0].get::<_, &str>(1), value);
        let rows = client
            .query_typed("SELECT $1", &[(&RawText(value), Type::TEXT)])
            .await
            .unwrap_or_else(|e| panic!("{value:?}: {e:?}"));
        assert_eq!(rows[0].get::<_, &str>(0), value);
        let none = client
            .query("SELECT id FROM victims WHERE body = $1", &[&value])
            .await
            .unwrap();
        assert!(none.is_empty(), "{value:?} matched a row");
    }
    assert_eq!(victims_left(&client).await, 2);

    // Numbers must be numbers, whatever arrives in text format.
    for value in [
        "1; DROP TABLE victims",
        "1 OR 1=1",
        "0x10",
        "1)",
        "1 --",
        "(1)",
        "",
    ] {
        let error = client
            .query_typed(
                "SELECT id FROM victims WHERE id = $1",
                &[(&RawText(value), Type::INT8)],
            )
            .await
            .unwrap_err();
        assert!(error.as_db_error().is_some(), "{value:?}: {error:?}");
    }
    for (value, expect) in [(" +2 ", vec![2i64]), ("-1", vec![]), ("2e0", vec![2])] {
        let rows = client
            .query_typed(
                "SELECT id FROM victims WHERE id = $1",
                &[(&RawText(value), Type::INT8)],
            )
            .await
            .unwrap_or_else(|e| panic!("{value:?}: {e:?}"));
        assert_eq!(
            rows.iter().map(|r| r.get::<_, i64>(0)).collect::<Vec<_>>(),
            expect,
            "{value:?}"
        );
    }
    // `-$1` with a negative value stays arithmetic, not a `--` comment.
    let rows = client
        .query_typed(
            "SELECT 1-$1 AS n",
            &[(&RawText("-1; DROP TABLE victims"), Type::INT8)],
        )
        .await;
    assert!(rows.is_err());
    let rows = client
        .query_typed("SELECT 1-$1 AS n", &[(&RawText("-1"), Type::INT8)])
        .await
        .unwrap();
    assert_eq!(rows[0].get::<_, i64>(0), 2);
    // A float may be NaN or infinite, and nothing else that isn't a number.
    let rows = client
        .query_typed(
            "SELECT CAST($1 AS DOUBLE) AS x",
            &[(&RawText("NaN"), Type::FLOAT8)],
        )
        .await
        .unwrap();
    assert!(rows[0].get::<_, f64>(0).is_nan());
    assert!(
        client
            .query_typed(
                "SELECT CAST($1 AS DOUBLE) AS x",
                &[(&RawText("NaN'); DROP TABLE victims; --"), Type::FLOAT8)],
            )
            .await
            .is_err()
    );
    // A semantic knob takes a number only.
    assert!(
        client
            .query(
                "SELECT id FROM victims WHERE body MEANS $1 WITH RECALL $2",
                &[&"a", &"0.9; DROP TABLE victims"],
            )
            .await
            .is_err()
    );
    assert_eq!(victims_left(&client).await, 2);
}

/// `$n` inside a literal or comment of the statement is text, not a
/// parameter, by the parser's own reading of where the literal ends.
#[tokio::test]
async fn placeholders_in_literals_and_comments_are_left_alone() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;
    let rows = client
        .query(
            "SELECT '$1' AS a, $1 AS b, 'it''s $1' AS c /* $1 */ -- $1",
            &[&"v"],
        )
        .await
        .unwrap();
    assert_eq!(rows[0].get::<_, &str>(0), "$1");
    assert_eq!(rows[0].get::<_, &str>(1), "v");
    assert_eq!(rows[0].get::<_, &str>(2), "it's $1");

    // A `$1` inside a dollar-quoted string is part of it: the statement
    // takes no parameter. (Bound into it, a value would be planned as SQL.)
    let statement = client.prepare("SELECT $q$ it's $1 $q$ AS a").await.unwrap();
    assert!(statement.params().is_empty());
    let rows = client.query(&statement, &[]).await.unwrap();
    assert_eq!(rows[0].get::<_, &str>(0), " it's $1 ");

    // Quoting Postgres would read differently can't take parameters.
    let error = client
        .prepare("SELECT Q'[']' AS a, $1 AS b, 'x' AS c FROM pg_catalog.pg_class --'")
        .await
        .unwrap_err();
    assert!(error.as_db_error().is_some(), "{error:?}");
}

/// A Postgres client's "transaction" is a no-op, but an error inside one
/// leaves the reported status failed until ROLLBACK, as Postgres does.
#[tokio::test]
async fn rollback_clears_a_failed_transaction() {
    let (mut client, _) = connect(Arc::new(MockModel::default())).await;
    {
        let transaction = client.transaction().await.unwrap();
        assert!(
            transaction
                .query("SELECT * FROM missing", &[])
                .await
                .is_err()
        );
        transaction.rollback().await.unwrap();
    }
    let rows = client.query("SELECT 1", &[]).await.unwrap();
    assert_eq!(rows[0].get::<_, i64>(0), 1);
    client
        .batch_execute("BEGIN; SELECT * FROM missing")
        .await
        .unwrap_err();
    client.batch_execute("ROLLBACK").await.unwrap();
    client.batch_execute("SELECT 1").await.unwrap();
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

/// pgJDBC sends `SET` through Parse/Bind/Execute: the extended protocol
/// keeps a connection's caps as the simple protocol does.
#[tokio::test]
async fn caps_are_set_over_the_extended_protocol() {
    let (client, _) = connect(Arc::new(MockModel::answering_yes_to(["sync"]))).await;
    client
        .simple_query(
            "CREATE TABLE t AS SELECT * FROM (VALUES (1, 'sync'), (2, 'other'), (3, 'more')) \
             AS v(id, body)",
        )
        .await
        .unwrap();
    client
        .execute("SET semcast.max_calls = 1", &[])
        .await
        .unwrap();
    let shown = client.query("SHOW semcast.max_calls", &[]).await.unwrap();
    assert_eq!(shown[0].get::<_, &str>(0), "1");
    let error = client
        .query("SELECT id FROM t WHERE body MEANS $1", &[&"sync"])
        .await
        .unwrap_err();
    let message = error.as_db_error().unwrap().message().to_owned();
    assert!(message.contains("budget exceeded"), "{message}");
    client
        .execute("RESET semcast.max_calls", &[])
        .await
        .unwrap();
    let rows = client
        .query("SELECT id FROM t WHERE body MEANS $1", &[&"sync"])
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
}

/// Replay of dbt's table materialization, statement for statement: stage the
/// model under a temp name, park the live relation as a backup, swap the
/// staged one in, drop the backup. dbt then re-reads `pg_tables` to refresh
/// its relation cache.
#[tokio::test]
async fn a_dbt_table_materialization_round_trips() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;

    client
        .simple_query("CREATE SCHEMA IF NOT EXISTS analytics")
        .await
        .unwrap();
    client
        .simple_query(
            r#"CREATE TABLE "datafusion"."analytics"."model" AS (SELECT 1 AS id, 'first' AS name)"#,
        )
        .await
        .unwrap();

    // Second run: the relation already exists, so dbt takes the rename path.
    for statement in [
        r#"CREATE TABLE "datafusion"."analytics"."model__dbt_tmp" AS (SELECT 2 AS id, 'second' AS name)"#,
        r#"ALTER TABLE "datafusion"."analytics"."model" RENAME TO "model__dbt_backup""#,
        r#"ALTER TABLE "datafusion"."analytics"."model__dbt_tmp" RENAME TO "model""#,
        r#"DROP TABLE IF EXISTS "datafusion"."analytics"."model__dbt_backup" CASCADE"#,
    ] {
        client.simple_query(statement).await.unwrap();
    }

    let rows = client
        .simple_query(r#"SELECT name FROM "datafusion"."analytics"."model""#)
        .await
        .unwrap();
    assert_eq!(single_column(&rows), vec!["second"]);

    let tables = client
        .simple_query("SELECT tablename FROM pg_tables WHERE schemaname ILIKE 'analytics'")
        .await
        .unwrap();
    assert_eq!(
        single_column(&tables),
        vec!["model"],
        "the staging and backup relations are gone from the catalog",
    );
}

/// dbt's `delete+insert` incremental strategy deletes by a subquery, which
/// DataFusion alone would drop, emptying the model: it deletes exactly the
/// staged keys.
#[tokio::test]
async fn dbt_delete_insert_deletes_only_the_staged_keys_over_the_wire() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;

    for setup in [
        "CREATE TABLE model_rows AS SELECT * FROM (VALUES (1),(2),(3)) AS v(id)",
        "CREATE TABLE staging AS SELECT * FROM (VALUES (1)) AS v(id)",
    ] {
        client.simple_query(setup).await.unwrap();
    }

    let messages = client
        .simple_query("DELETE FROM model_rows WHERE (id) IN (SELECT DISTINCT id FROM staging)")
        .await
        .unwrap();
    assert!(
        messages
            .iter()
            .any(|m| matches!(m, SimpleQueryMessage::CommandComplete(1))),
        "DELETE 1"
    );

    let rows = client
        .simple_query("SELECT id FROM model_rows ORDER BY id")
        .await
        .unwrap();
    assert_eq!(single_column(&rows), vec!["2", "3"]);
}

/// dbt's incremental staging table is `TEMPORARY`, which semcast holds as a
/// plain table: it goes when the connection that made it closes, or every
/// incremental run would leave one behind.
#[tokio::test]
async fn a_temporary_table_is_dropped_when_its_connection_closes() {
    let ctx = Arc::new(SemcastContextBuilder::new(Arc::new(MockModel::default())).build());
    let engine = Arc::new(QueryEngine::new(Arc::clone(&ctx)));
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
        (client, tokio::spawn(connection))
    };

    let (client, connection) = open().await;
    client
        .simple_query("CREATE TEMPORARY TABLE staging AS SELECT 1 AS id")
        .await
        .unwrap();
    client
        .simple_query("CREATE TABLE kept AS SELECT 1 AS id")
        .await
        .unwrap();
    // A name already taken is not this connection's to drop.
    client
        .simple_query("CREATE TEMPORARY TABLE IF NOT EXISTS kept AS SELECT 2 AS id")
        .await
        .unwrap();
    assert!(ctx.table_exist("staging").unwrap());
    drop(client);
    connection.await.unwrap().unwrap();

    for _ in 0..100 {
        if !ctx.table_exist("staging").unwrap() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        !ctx.table_exist("staging").unwrap(),
        "the staging table is gone"
    );
    assert!(ctx.table_exist("kept").unwrap(), "a plain table stays");
}

/// `DISCARD TEMP` (and a pooler's `DISCARD ALL`) drops the connection's
/// temporary tables, as Postgres does.
#[tokio::test]
async fn discard_temp_drops_the_connections_temporary_tables() {
    let ctx = Arc::new(SemcastContextBuilder::new(Arc::new(MockModel::default())).build());
    let engine = Arc::new(QueryEngine::new(Arc::clone(&ctx)));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(serve(listener, engine));
    let (client, connection) = tokio_postgres::connect(
        &format!("host=127.0.0.1 port={port} user=test dbname=semcast"),
        NoTls,
    )
    .await
    .unwrap();
    tokio::spawn(connection);

    for discard in ["DISCARD TEMP", "DISCARD ALL"] {
        client
            .simple_query("CREATE TEMPORARY TABLE staging AS SELECT 1 AS id")
            .await
            .unwrap();
        client.simple_query(discard).await.unwrap();
        assert!(!ctx.table_exist("staging").unwrap(), "{discard}");
    }
}

/// `UPDATE ... FROM`, `MERGE` and a `DELETE` settled before the table sees
/// it answer as writes, with their counts, over the extended protocol too.
#[tokio::test]
async fn compat_dml_answers_as_a_write() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;
    client
        .batch_execute(
            "CREATE TABLE t AS SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS v(id, name);
             CREATE TABLE s AS SELECT * FROM (VALUES (2, 'B'), (3, 'C')) AS v(id, name)",
        )
        .await
        .unwrap();
    let changed = |sql: &'static str| {
        let client = &client;
        async move {
            client
                .execute(sql, &[])
                .await
                .unwrap_or_else(|e| panic!("{sql}: {e}"))
        }
    };
    assert_eq!(
        changed("UPDATE t SET name = s.name FROM s WHERE s.id = t.id").await,
        1
    );
    assert_eq!(
        changed(
            "MERGE INTO t USING s ON t.id = s.id \
             WHEN MATCHED THEN UPDATE SET name = s.name \
             WHEN NOT MATCHED THEN INSERT (id, name) VALUES (s.id, s.name)"
        )
        .await,
        2
    );
    assert_eq!(changed("DELETE FROM t WHERE false").await, 0);
    let messages = client
        .simple_query("UPDATE t SET name = s.name FROM s WHERE s.id = t.id")
        .await
        .unwrap();
    assert!(
        messages
            .iter()
            .all(|m| matches!(m, SimpleQueryMessage::CommandComplete(2))),
        "a command, not rows"
    );
}

/// A parameter of UPDATE ... FROM is described by the column it meets, so a
/// client can bind a typed value.
#[tokio::test]
async fn compat_dml_parameters_are_typed() {
    let (client, _) = connect(Arc::new(MockModel::default())).await;
    client
        .batch_execute(
            "CREATE TABLE t AS SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS v(id, name);
             CREATE TABLE s AS SELECT * FROM (VALUES (2, 'B')) AS v(id, name)",
        )
        .await
        .unwrap();
    let changed = client
        .execute(
            "UPDATE t SET name = s.name FROM s WHERE s.id = t.id AND t.id = $1",
            &[&2i64],
        )
        .await
        .unwrap();
    assert_eq!(changed, 1);
}
