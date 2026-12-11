//! Remote locations (`s3://` and friends) through the session's object
//! store registry, offline: each "bucket" is an in-memory store built on
//! first use, as the real registry builds one from the environment.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::execution::context::SessionContext;
use object_store::ObjectStore;
use object_store::memory::InMemory;
use semcast::catalog::{Catalog, EntryKind};
use semcast::model::MockModel;
use semcast::storage::EnvObjectStores;
use semcast::{SemcastContextBuilder, SemcastError};

/// Buckets that outlive a session, as the real ones do, and how many times
/// each was opened.
#[derive(Clone, Default)]
struct Buckets {
    stores: Arc<Mutex<HashMap<String, Arc<InMemory>>>>,
    opened: Arc<Mutex<HashMap<String, usize>>>,
}

impl Buckets {
    fn registry(&self) -> Arc<EnvObjectStores> {
        let buckets = self.clone();
        Arc::new(EnvObjectStores::with_builder(move |url| {
            let key = url.as_str().trim_end_matches('/').to_owned();
            if url.host_str() == Some("no-credentials") {
                return Err(object_store::Error::Generic {
                    store: "S3",
                    source: "no credentials in the environment".into(),
                });
            }
            *buckets
                .opened
                .lock()
                .unwrap()
                .entry(key.clone())
                .or_default() += 1;
            let store = Arc::clone(buckets.stores.lock().unwrap().entry(key).or_default());
            Ok(store as Arc<dyn ObjectStore>)
        }))
    }

    fn opened(&self, bucket: &str) -> usize {
        self.opened
            .lock()
            .unwrap()
            .get(bucket)
            .copied()
            .unwrap_or(0)
    }

    fn session(&self, store: Option<&std::path::Path>) -> SessionContext {
        let mut builder =
            SemcastContextBuilder::new(Arc::new(MockModel::answering_yes_to(["furious"])))
                .with_object_store_registry(self.registry());
        if let Some(store) = store {
            builder = builder.with_catalog(Catalog::open(store).unwrap());
        }
        builder.build()
    }
}

async fn run(ctx: &SessionContext, sql: &str) -> semcast::Result<String> {
    let batches = semcast::sql(ctx, sql).await?.collect().await?;
    Ok(pretty_format_batches(&batches).unwrap().to_string())
}

const ROWS: &str = "COPY (SELECT * FROM (VALUES (1, 'furious'), (2, 'fine')) AS t(id, body)) \
                    TO 's3://tickets/t.csv' STORED AS CSV";

#[tokio::test]
async fn a_bucket_is_opened_on_first_use_and_kept() {
    let buckets = Buckets::default();
    let ctx = buckets.session(None);
    assert_eq!(buckets.opened("s3://tickets"), 0, "nothing opened up front");

    run(&ctx, ROWS).await.unwrap();
    let out = run(
        &ctx,
        "SELECT id, body FROM 's3://tickets/t.csv' ORDER BY id",
    )
    .await
    .unwrap();
    assert!(out.contains("furious") && out.contains("fine"), "{out}");
    run(
        &ctx,
        "CREATE EXTERNAL TABLE t STORED AS CSV LOCATION 's3://tickets/t.csv'",
    )
    .await
    .unwrap();
    let out = run(&ctx, "SELECT count(*) AS n FROM t").await.unwrap();
    assert!(out.contains("| 2 "), "{out}");
    assert_eq!(buckets.opened("s3://tickets"), 1, "one store per bucket");

    // Another bucket is another store.
    run(
        &ctx,
        "COPY (SELECT 1 AS x) TO 's3://other/x.parquet' STORED AS PARQUET",
    )
    .await
    .unwrap();
    assert_eq!(buckets.opened("s3://other"), 1);
    assert_eq!(buckets.opened("s3://tickets"), 1);
}

#[tokio::test]
async fn a_remote_table_comes_back_after_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store.db");
    let buckets = Buckets::default();
    {
        let ctx = buckets.session(Some(&store));
        run(&ctx, ROWS).await.unwrap();
        run(
            &ctx,
            "CREATE EXTERNAL TABLE t STORED AS CSV LOCATION 's3://tickets/t.csv'",
        )
        .await
        .unwrap();
    }
    let entries = Catalog::open(&store).unwrap().entries().unwrap();
    assert!(
        entries
            .iter()
            .any(|e| e.kind == EntryKind::Relation && e.definition.contains("'s3://tickets/t.csv'")),
        "{entries:?}"
    );

    // A new process: a fresh registry, nothing registered, same buckets.
    let ctx = buckets.session(Some(&store));
    let restored = semcast::restore_catalog(&ctx).await.unwrap();
    assert!(restored.failed.is_empty(), "{:?}", restored.failed);
    let out = run(&ctx, "SELECT body FROM t WHERE body MEANS 'furious'")
        .await
        .unwrap();
    assert!(out.contains("furious") && !out.contains("fine"), "{out}");
    assert_eq!(buckets.opened("s3://tickets"), 2, "once per process");
}

#[tokio::test]
async fn credentials_in_sql_are_refused_and_never_saved() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store.db");
    let buckets = Buckets::default();
    let ctx = buckets.session(Some(&store));
    run(&ctx, ROWS).await.unwrap();

    for (sql, says) in [
        (
            "CREATE EXTERNAL TABLE t STORED AS CSV LOCATION 's3://tickets/t.csv' \
             OPTIONS ('aws.secret_access_key' 'hunter2')",
            "looks like a credential",
        ),
        (
            "CREATE EXTERNAL TABLE t STORED AS CSV LOCATION 's3://tickets/t.csv' \
             OPTIONS ('aws.access_key_id' 'AKIA')",
            "looks like a credential",
        ),
        (
            "CREATE EXTERNAL TABLE t STORED AS CSV LOCATION 's3://tickets/t.csv' \
             OPTIONS ('azure.storage_account_key' 'k')",
            "looks like a credential",
        ),
        (
            "CREATE EXTERNAL TABLE t STORED AS CSV LOCATION 's3://tickets/t.csv' \
             OPTIONS ('aws.region' 'eu-north-1')",
            "AWS_REGION",
        ),
        (
            "CREATE EXTERNAL TABLE t STORED AS CSV \
             LOCATION 'https://user:hunter2@example.com/t.csv'",
            "carries a credential",
        ),
        (
            "CREATE EXTERNAL TABLE t STORED AS CSV \
             LOCATION 'https://acct.blob.core.windows.net/c/t.csv?sv=1&sig=hunter2'",
            "carries a credential",
        ),
        (
            "CREATE EXTERNAL TABLE t STORED AS CSV \
             LOCATION 'https://hunter2@example.com/t.csv'",
            "carries a credential",
        ),
        (
            "CREATE EXTERNAL TABLE t STORED AS CSV \
             LOCATION 'https://b.s3.amazonaws.com/t.csv?x-amz-security-token=hunter2'",
            "carries a credential",
        ),
        (
            "CREATE EXTERNAL TABLE t STORED AS CSV LOCATION 's3://tickets/t.csv' \
             OPTIONS ('AWS.Secret_Access_Key' 'hunter2')",
            "looks like a credential",
        ),
    ] {
        let error = run(&ctx, sql).await.unwrap_err().to_string();
        assert!(error.contains(says), "{sql}: {error}");
        assert!(!error.contains("hunter2"), "the secret is echoed: {error}");
    }
    assert!(Catalog::open(&store).unwrap().entries().unwrap().is_empty());

    // Format options are not store options.
    run(
        &ctx,
        "CREATE EXTERNAL TABLE t STORED AS CSV LOCATION 's3://tickets/t.csv' \
         OPTIONS ('format.has_header' 'true')",
    )
    .await
    .unwrap();
    assert_eq!(Catalog::open(&store).unwrap().entries().unwrap().len(), 1);
}

#[tokio::test]
async fn a_store_error_is_reported_not_swallowed() {
    let buckets = Buckets::default();
    let ctx = buckets.session(None);

    // A store that can't be built: its reason, not "table not found".
    let error = run(&ctx, "SELECT * FROM 's3://no-credentials/t.csv'")
        .await
        .unwrap_err();
    let message = error.to_string();
    assert!(matches!(error, SemcastError::DataFusion(_)), "{message}");
    assert!(
        message.contains("no credentials in the environment"),
        "{message}"
    );

    // A missing object: the store says so.
    run(&ctx, ROWS).await.unwrap();
    let message = run(&ctx, "SELECT * FROM 's3://tickets/missing.csv'")
        .await
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("cannot read s3://tickets/missing.csv"),
        "{message}"
    );

    // An unknown local table keeps DataFusion's error.
    let message = run(&ctx, "SELECT * FROM nope")
        .await
        .unwrap_err()
        .to_string();
    assert!(message.contains("not found"), "{message}");
}

/// `COPY` is never saved, and DataFusion has no namespace for store
/// options: a credential in its `OPTIONS` fails before any store sees it.
#[tokio::test]
async fn copy_options_cannot_carry_store_credentials() {
    let buckets = Buckets::default();
    let ctx = buckets.session(None);
    let error = run(
        &ctx,
        "COPY (SELECT 1 AS x) TO 's3://tickets/x.csv' STORED AS CSV \
         OPTIONS ('aws.secret_access_key' 'hunter2')",
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(!error.contains("hunter2"), "{error}");
    assert_eq!(buckets.opened("s3://tickets"), 0, "{error}");
}
