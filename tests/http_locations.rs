//! `http(s)://` locations against a local server: off by default, served
//! with `--allow-http-locations`, and never steered to an instance
//! metadata address, by literal or by redirect.
#![cfg(feature = "cloud")]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::execution::context::SessionContext;
use semcast::SemcastContextBuilder;
use semcast::model::MockModel;
use semcast::storage::StoragePolicy;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const CSV: &str = "id,body\n1,furious\n2,fine\n";

/// Serves `/t.csv` (ranges honored) and `/meta.csv`, a redirect to the
/// instance metadata address; counts requests.
async fn serve() -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let requests = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&requests);
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let counted = Arc::clone(&counted);
            tokio::spawn(async move {
                loop {
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    while !head.ends_with(b"\r\n\r\n") {
                        match socket.read(&mut byte).await {
                            Ok(1) => head.push(byte[0]),
                            _ => return,
                        }
                    }
                    counted.fetch_add(1, Ordering::SeqCst);
                    let head = String::from_utf8_lossy(&head).to_string();
                    let mut words = head.split_whitespace();
                    let method = words.next().unwrap_or_default().to_owned();
                    let path = words.next().unwrap_or_default().to_owned();
                    let range = head.lines().find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("range").then(|| {
                            let (start, end) =
                                value.trim().trim_start_matches("bytes=").split_once('-')?;
                            let start: usize = start.parse().ok()?;
                            let end = end.parse().unwrap_or(CSV.len() - 1).min(CSV.len() - 1);
                            Some((start, end))
                        })?
                    });
                    let response = match path.as_str() {
                        "/t.csv" => {
                            let (status, body, extra) = match range {
                                Some((start, end)) => (
                                    "206 Partial Content",
                                    &CSV[start..=end],
                                    format!("Content-Range: bytes {start}-{end}/{}\r\n", CSV.len()),
                                ),
                                None => ("200 OK", CSV, String::new()),
                            };
                            let body = if method == "HEAD" { "" } else { body };
                            format!(
                                "HTTP/1.1 {status}\r\nContent-Length: {}\r\n{extra}\
                                 Last-Modified: Wed, 01 Jan 2025 00:00:00 GMT\r\n\
                                 ETag: \"v1\"\r\n\r\n{body}",
                                if method == "HEAD" {
                                    CSV.len()
                                } else {
                                    body.len()
                                }
                            )
                        }
                        "/meta.csv" => "HTTP/1.1 302 Found\r\n\
                                        Location: http://169.254.169.254/latest/meta-data/\r\n\
                                        Content-Length: 0\r\n\r\n"
                            .to_owned(),
                        _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_owned(),
                    };
                    if socket.write_all(response.as_bytes()).await.is_err() {
                        return;
                    }
                }
            });
        }
    });
    (base, requests)
}

fn session(policy: StoragePolicy) -> SessionContext {
    SemcastContextBuilder::new(Arc::new(MockModel::answering_yes_to(["furious"])))
        .with_storage_policy(policy)
        .build()
}

const ALLOWED: StoragePolicy = StoragePolicy {
    http_locations: true,
    instance_metadata: false,
};

async fn run(ctx: &SessionContext, sql: &str) -> semcast::Result<String> {
    let batches = semcast::sql(ctx, sql).await?.collect().await?;
    Ok(pretty_format_batches(&batches).unwrap().to_string())
}

#[tokio::test]
async fn http_locations_are_off_by_default_and_nothing_is_fetched() {
    let (base, requests) = serve().await;
    let ctx = session(StoragePolicy::default());
    for sql in [
        format!("SELECT * FROM '{base}/t.csv'"),
        format!("CREATE EXTERNAL TABLE t STORED AS CSV LOCATION '{base}/t.csv'"),
    ] {
        let error = run(&ctx, &sql).await.unwrap_err().to_string();
        assert!(error.contains("--allow-http-locations"), "{sql}: {error}");
    }
    assert_eq!(requests.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn an_allowed_http_location_is_read() {
    let (base, requests) = serve().await;
    let ctx = session(ALLOWED);
    let out = run(
        &ctx,
        &format!("SELECT id FROM '{base}/t.csv' WHERE body MEANS 'angry'"),
    )
    .await
    .unwrap();
    assert!(out.contains("| 1 ") && !out.contains("| 2 "), "{out}");
    assert!(requests.load(Ordering::SeqCst) > 0);
}

#[tokio::test]
async fn instance_metadata_is_refused_by_literal_and_by_redirect() {
    let (base, _) = serve().await;
    let ctx = session(ALLOWED);
    for location in [
        "http://169.254.169.254/latest/meta-data/iam.csv".to_owned(),
        "http://[::ffff:169.254.169.254]/latest/meta-data/iam.csv".to_owned(),
        "http://metadata.google.internal/computeMetadata/v1/x.csv".to_owned(),
        format!("{base}/meta.csv"),
    ] {
        for sql in [
            format!("SELECT * FROM '{location}'"),
            format!("CREATE EXTERNAL TABLE t STORED AS CSV LOCATION '{location}'"),
        ] {
            let started = Instant::now();
            let error = run(&ctx, &sql).await.unwrap_err().to_string();
            assert!(error.contains("instance-metadata"), "{sql}: {error}");
            assert!(
                started.elapsed() < Duration::from_secs(3),
                "{sql}: refused only after {:?}, so it was retried",
                started.elapsed()
            );
        }
    }
}
