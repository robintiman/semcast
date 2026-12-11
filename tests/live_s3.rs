//! Live round trip through a real S3-compatible bucket, configured the way
//! the server is: from the environment. Ignored by default. Against MinIO:
//!
//! ```sh
//! docker run -d -p 9000:9000 minio/minio server /data
//! docker run --rm --network host --entrypoint sh minio/mc -c \
//!   'mc alias set m http://localhost:9000 minioadmin minioadmin && mc mb m/semcast-test'
//! AWS_ACCESS_KEY_ID=minioadmin AWS_SECRET_ACCESS_KEY=minioadmin \
//! AWS_ENDPOINT=http://localhost:9000 AWS_ALLOW_HTTP=true AWS_REGION=us-east-1 \
//! SEMCAST_S3_TEST_URL=s3://semcast-test/live \
//!   cargo test --test live_s3 -- --ignored --nocapture
//! ```
//!
//! Against AWS, drop the MinIO variables and export your own credentials,
//! `AWS_REGION` and a bucket you can write to.

use std::sync::Arc;

use datafusion::arrow::util::pretty::pretty_format_batches;
use semcast::SemcastContextBuilder;
use semcast::model::MockModel;

#[tokio::test]
#[ignore = "requires an S3-compatible bucket; set SEMCAST_S3_TEST_URL and AWS_*"]
async fn copy_select_and_external_table_against_live_s3() {
    let base =
        std::env::var("SEMCAST_S3_TEST_URL").expect("SEMCAST_S3_TEST_URL=s3://bucket/prefix");
    let base = base.trim_end_matches('/');
    let ctx =
        SemcastContextBuilder::new(Arc::new(MockModel::answering_yes_to(["furious"]))).build();
    let run = |sql: String| {
        let ctx = ctx.clone();
        async move {
            let batches = semcast::sql(&ctx, &sql)
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            pretty_format_batches(&batches).unwrap().to_string()
        }
    };

    run(format!(
        "COPY (SELECT * FROM (VALUES (1, 'furious'), (2, 'fine')) AS t(id, body)) \
         TO '{base}/tickets.parquet' STORED AS PARQUET"
    ))
    .await;
    let out = run(format!(
        "SELECT id FROM '{base}/tickets.parquet' WHERE body MEANS 'angry'"
    ))
    .await;
    assert!(out.contains("| 1 ") && !out.contains("| 2 "), "{out}");

    run(format!(
        "CREATE EXTERNAL TABLE tickets STORED AS PARQUET LOCATION '{base}/tickets.parquet'"
    ))
    .await;
    let out = run("SELECT count(*) AS n FROM tickets".to_owned()).await;
    assert!(out.contains("| 2 "), "{out}");
}
