//! Remote locations: `s3://`, `gs://`, Azure (`az://`, `abfss://`, ...) and
//! `http(s)://`, wherever DataFusion takes a path — a path-literal `FROM`,
//! `CREATE EXTERNAL TABLE ... LOCATION`, `COPY ... TO`.
//!
//! [`EnvObjectStores`] is the session's object store registry. DataFusion's
//! default one answers only for stores registered up front; this one builds
//! a store the first time a bucket (scheme plus authority) is named, from
//! the server's environment, and keeps it for the process. So a restored
//! catalog's remote tables resolve with nothing registered beforehand. A
//! store that fails to build is not kept: the next statement tries again.
//!
//! Credentials come only from the environment (`AWS_*`, `GOOGLE_*` /
//! `SERVICE_ACCOUNT`, `AZURE_*`, and the web-identity and container chains
//! object_store follows). SQL can't carry them: [`refuse_credentials`]
//! refuses a `CREATE EXTERNAL TABLE` whose `OPTIONS` or `LOCATION` would
//! put a secret in the catalog, which saves statement text verbatim. No
//! other cloud option is read from SQL either; DataFusion has no namespace
//! for them, so `COPY ... TO ... OPTIONS ('aws.…' …)` fails in DataFusion
//! before any store sees it (and `COPY` is never saved in the catalog).
//!
//! The cloud's instance metadata service is asked for credentials only
//! under [`StoragePolicy::instance_metadata`] (`--instance-metadata-credentials`).
//! Off, a store with no credentials in the environment fails at once,
//! rather than after object_store's retries against an address that, off
//! the cloud, never answers.
//!
//! A store builds without contacting anything, so missing credentials fail
//! the statement that first reads the bucket, never server startup. A
//! path-literal `FROM` swallows that error as "table not found";
//! [`explain_missing_url`] puts the store's own error back.
//!
//! `http(s)://` is a plain HTTP store (GET/HEAD; listing needs WebDAV),
//! off unless [`StoragePolicy::http_locations`] (`--allow-http-locations`):
//! it lets any SQL client make the server fetch any URL it can reach. Even
//! then it never connects to a link-local or instance-metadata address
//! (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`, `metadata.google.internal`
//! ...), which would hand out the host's cloud credentials. Names are
//! checked after resolving, on the very addresses the connection uses (a
//! name rebound between check and connect can't slip past), redirects hop
//! by hop, and proxies from the environment are ignored, since a proxy
//! would resolve the name itself. Loopback and private addresses stay
//! reachable: that is what the flag opts into.
//!
//! Without the `cloud` cargo feature only local paths work.

use std::collections::HashMap;
use std::sync::{Arc, PoisonError, RwLock};

use datafusion::error::{DataFusionError, Result as DfResult};
use datafusion::execution::object_store::ObjectStoreRegistry;
use datafusion::logical_expr::{DdlStatement, LogicalPlan};
use object_store::ObjectStore;
use object_store::local::LocalFileSystem;
use url::Url;

#[cfg(feature = "cloud")]
mod guard;

/// What a SQL client may reach through the server. The default refuses
/// both; each is a server flag an operator opts into.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoragePolicy {
    /// Serve `http://` and `https://` locations (never link-local or
    /// instance-metadata addresses).
    pub http_locations: bool,
    /// Ask the cloud's instance metadata service for credentials when the
    /// environment has none (an EC2 instance profile, a GCE or Azure VM
    /// identity).
    pub instance_metadata: bool,
}

/// Builds the store for one bucket, given its key (`s3://bucket`).
pub type StoreBuilder =
    dyn Fn(&Url) -> object_store::Result<Arc<dyn ObjectStore>> + Send + Sync + 'static;

/// An [`ObjectStoreRegistry`] that builds a store per bucket on first use
/// and caches it. See the module docs.
pub struct EnvObjectStores {
    stores: RwLock<HashMap<String, Arc<dyn ObjectStore>>>,
    build: Arc<StoreBuilder>,
}

impl std::fmt::Debug for EnvObjectStores {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let keys: Vec<String> = self
            .stores
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .keys()
            .cloned()
            .collect();
        f.debug_struct("EnvObjectStores")
            .field("stores", &keys)
            .finish()
    }
}

impl Default for EnvObjectStores {
    /// Stores configured from the environment, under the default (closed)
    /// [`StoragePolicy`].
    fn default() -> Self {
        Self::new(StoragePolicy::default())
    }
}

impl EnvObjectStores {
    /// Stores configured from the environment, under `policy`.
    pub fn new(policy: StoragePolicy) -> Self {
        Self::with_builder(move |url| from_env(url, policy))
    }

    /// Build each bucket's store with `build` instead of from the
    /// environment (tests, or a deployment wiring stores its own way).
    pub fn with_builder(
        build: impl Fn(&Url) -> object_store::Result<Arc<dyn ObjectStore>> + Send + Sync + 'static,
    ) -> Self {
        let mut stores: HashMap<String, Arc<dyn ObjectStore>> = HashMap::new();
        stores.insert("file://".to_owned(), Arc::new(LocalFileSystem::new()));
        Self {
            stores: RwLock::new(stores),
            build: Arc::new(build),
        }
    }
}

/// `scheme://[container@]host[:port]`: the authority names the bucket. The
/// user part stays because Azure's `abfss://container@account...` puts the
/// container there; a password never reaches the key.
fn store_key(url: &Url) -> String {
    let user = match url.username() {
        "" => String::new(),
        user => format!("{user}@"),
    };
    let host = url.host_str().unwrap_or_default();
    let port = url
        .port()
        .map(|port| format!(":{port}"))
        .unwrap_or_default();
    format!("{}://{user}{host}{port}", url.scheme())
}

impl ObjectStoreRegistry for EnvObjectStores {
    fn register_store(
        &self,
        url: &Url,
        store: Arc<dyn ObjectStore>,
    ) -> Option<Arc<dyn ObjectStore>> {
        self.stores
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(store_key(url), store)
    }

    fn deregister_store(&self, url: &Url) -> DfResult<Arc<dyn ObjectStore>> {
        let key = store_key(url);
        self.stores
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&key)
            .ok_or_else(|| DataFusionError::Execution(format!("no object store for {key}")))
    }

    fn get_store(&self, url: &Url) -> DfResult<Arc<dyn ObjectStore>> {
        let key = store_key(url);
        if let Some(store) = self
            .stores
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return Ok(Arc::clone(store));
        }
        let mut stores = self.stores.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(store) = stores.get(&key) {
            return Ok(Arc::clone(store));
        }
        let parsed = Url::parse(&key).map_err(|error| {
            DataFusionError::Execution(format!("object store location {key}: {error}"))
        })?;
        let store = (self.build)(&parsed)
            .map_err(|error| DataFusionError::Execution(format!("opening {key}: {error}")))?;
        tracing::info!("object store: opened {key}");
        stores.insert(key, Arc::clone(&store));
        Ok(store)
    }
}

/// The store for `url`'s bucket, configured from the environment.
#[cfg(feature = "cloud")]
pub fn from_env(url: &Url, policy: StoragePolicy) -> object_store::Result<Arc<dyn ObjectStore>> {
    use object_store::ObjectStoreScheme;
    use object_store::aws::AmazonS3Builder;
    use object_store::azure::MicrosoftAzureBuilder;
    use object_store::gcp::GoogleCloudStorageBuilder;
    use object_store::http::HttpBuilder;

    let key = url.as_str();
    // `https://` is always plain HTTP: a cloud https URL puts the bucket in
    // the path, which the per-bucket key doesn't see.
    if matches!(url.scheme(), "http" | "https") {
        if !policy.http_locations {
            return Err(object_store::Error::Generic {
                store: "HTTP",
                source: "http(s) locations are off, since they let any SQL client make \
                         the server fetch any URL it can reach; start the server with \
                         --allow-http-locations to serve them"
                    .into(),
            });
        }
        if let Some(refused) = guard::refused_url(url) {
            return Err(object_store::Error::Generic {
                store: "HTTP",
                source: Box::new(refused),
            });
        }
        let store = HttpBuilder::new()
            .with_url(key)
            .with_http_connector(guard::GuardedConnector {
                allow_http: url.scheme() == "http",
            })
            .build()?;
        return Ok(Arc::new(store));
    }
    let metadata = policy.instance_metadata;
    let store: Arc<dyn ObjectStore> = match ObjectStoreScheme::parse(url)?.0 {
        ObjectStoreScheme::AmazonS3 => {
            let builder = AmazonS3Builder::from_env().with_url(key);
            let builder = match metadata {
                true => builder,
                false => builder.with_http_connector(guard::NoInstanceMetadata),
            };
            Arc::new(builder.build()?)
        }
        ObjectStoreScheme::GoogleCloudStorage => {
            let builder = GoogleCloudStorageBuilder::from_env().with_url(key);
            let builder = match metadata {
                true => builder,
                false => builder.with_http_connector(guard::NoInstanceMetadata),
            };
            Arc::new(builder.build()?)
        }
        ObjectStoreScheme::MicrosoftAzure => {
            let builder = MicrosoftAzureBuilder::from_env().with_url(key);
            let builder = match metadata {
                true => builder,
                false => builder.with_http_connector(guard::NoInstanceMetadata),
            };
            Arc::new(builder.build()?)
        }
        _ => return Err(unsupported(url)),
    };
    Ok(store)
}

/// Without the `cloud` feature, only the local file system.
#[cfg(not(feature = "cloud"))]
pub fn from_env(url: &Url, _policy: StoragePolicy) -> object_store::Result<Arc<dyn ObjectStore>> {
    Err(unsupported(url))
}

fn unsupported(url: &Url) -> object_store::Error {
    object_store::Error::Generic {
        store: "semcast",
        source: format!(
            "no object store for {}:// locations{}",
            url.scheme(),
            if cfg!(feature = "cloud") {
                ""
            } else {
                " (semcast was built without the `cloud` feature)"
            }
        )
        .into(),
    }
}

/// Option keys that name a credential.
const SECRET_WORDS: &[&str] = &[
    "secret",
    "password",
    "token",
    "access_key",
    "credential",
    "sas",
    "private_key",
    "account_key",
    "session",
];

/// Option namespaces of object store config, which DataFusion doesn't read.
const STORE_NAMESPACES: &[&str] = &["aws.", "gcp.", "google.", "gs.", "azure.", "s3.", "http."];

/// Refuse a `CREATE EXTERNAL TABLE` that carries credentials, before it
/// runs: the catalog saves the statement as written, so a secret in its
/// `OPTIONS` or `LOCATION` would sit in the store file in plaintext.
/// Store options that aren't secret are refused too, with where they go
/// instead; DataFusion would refuse them anyway, less helpfully.
pub(crate) fn refuse_credentials(plan: &LogicalPlan) -> DfResult<()> {
    let LogicalPlan::Ddl(DdlStatement::CreateExternalTable(create)) = plan else {
        return Ok(());
    };
    if let Ok(url) = Url::parse(&create.location)
        && location_carries_credential(&url)
    {
        return Err(DataFusionError::Plan(format!(
            "LOCATION {} carries a credential, which would be saved with the table \
             definition in plaintext; give the server its credentials through the \
             environment (AWS_*, GOOGLE_*, AZURE_*) instead",
            redact(&url)
        )));
    }
    for key in create.options.keys() {
        let lower = key.to_ascii_lowercase();
        if SECRET_WORDS.iter().any(|word| lower.contains(word)) {
            return Err(DataFusionError::Plan(format!(
                "OPTIONS '{key}' looks like a credential, which would be saved with the \
                 table definition in plaintext; give the server its credentials through \
                 the environment (AWS_*, GOOGLE_*, AZURE_*) instead"
            )));
        }
        if STORE_NAMESPACES.iter().any(|ns| lower.starts_with(ns)) {
            return Err(DataFusionError::Plan(format!(
                "OPTIONS '{key}': object stores are configured through the server's \
                 environment (AWS_REGION, AWS_ENDPOINT, GOOGLE_*, AZURE_*), not per table"
            )));
        }
    }
    Ok(())
}

/// A password, a user name where it can only be a token (anything but
/// Azure's `container@account`), or a query key naming a secret
/// (`sig`, `X-Amz-*`, `token`, `api_key`...). The http store doesn't send
/// a query anyway, but it would still be saved.
fn location_carries_credential(url: &Url) -> bool {
    let azure_container = matches!(url.scheme(), "abfs" | "abfss" | "az" | "adl" | "azure");
    url.password().is_some()
        || (!url.username().is_empty() && !azure_container)
        || url.query_pairs().any(|(key, _)| {
            let key = key.to_ascii_lowercase();
            key == "sig"
                || key.starts_with("x-amz-")
                || key.starts_with("x-goog-")
                || ["key", "auth", "signature"]
                    .iter()
                    .chain(SECRET_WORDS)
                    .any(|word| key.contains(word))
        })
}

fn redact(url: &Url) -> String {
    let mut url = url.clone();
    let _ = url.set_password(None);
    if !matches!(url.scheme(), "abfs" | "abfss" | "az" | "adl" | "azure") {
        let _ = url.set_username("");
    }
    url.set_query(None);
    url.to_string()
}

/// A path-literal `FROM` that fails to open reports only "table not found"
/// (DataFusion's URL table swallows the store's error). For a remote URL,
/// ask the store again and report what it says — missing credentials, an
/// unknown bucket — instead.
pub(crate) async fn explain_missing_url(
    ctx: &datafusion::execution::context::SessionContext,
    error: DataFusionError,
) -> DataFusionError {
    // The message comes wrapped in a diagnostic; read it off the text.
    let message = error.to_string();
    let Some(name) = message
        .split("table '")
        .nth(1)
        .and_then(|rest| rest.split_once("' not found").map(|(name, _)| name))
    else {
        return error;
    };
    // DataFusion qualifies the bare literal (`datafusion.public.s3://...`).
    let Some(scheme_end) = name.find("://") else {
        return error;
    };
    let start = name[..scheme_end].rfind('.').map_or(0, |dot| dot + 1);
    let location = &name[start..];
    let Ok(url) = Url::parse(location) else {
        return error;
    };
    if url.scheme() == "file" {
        return error;
    }
    let store = match ctx.runtime_env().object_store_registry.get_store(&url) {
        Ok(store) => store,
        Err(store_error) => {
            return DataFusionError::Plan(format!("cannot read {location}: {store_error}"));
        }
    };
    let path = match object_store::path::Path::from_url_path(url.path()) {
        Ok(path) => path,
        Err(_) => return error,
    };
    // A file is HEADed; a prefix (or glob) is listed. Read-only, and only
    // after the statement already failed on a remote location; bounded, so
    // an unreachable store can't double a failure's wait.
    let probe = async {
        if location.ends_with('/') || location.contains('*') {
            use futures::StreamExt;
            let prefix = object_store::path::Path::from_url_path(
                url.path().split('*').next().unwrap_or_default(),
            )
            .ok();
            match store.list(prefix.as_ref()).next().await {
                Some(Err(error)) => Err(error),
                _ => Ok(()),
            }
        } else {
            object_store::ObjectStoreExt::head(store.as_ref(), &path)
                .await
                .map(|_| ())
        }
    };
    match tokio::time::timeout(PROBE_TIMEOUT, probe).await {
        Ok(Err(store_error)) => {
            let store_error = store_error.to_string();
            DataFusionError::Plan(format!(
                "cannot read {location}: {store_error}{}",
                credentials_hint(&store_error)
            ))
        }
        Ok(Ok(())) | Err(_) => error,
    }
}

/// How long [`explain_missing_url`] waits on the store before keeping
/// DataFusion's own error.
const PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// With no credentials in the environment, object_store falls back to the
/// cloud's instance metadata service and reports that failure (or, with
/// the service off, that it wasn't asked), which says nothing about which
/// credentials to set.
fn credentials_hint(store_error: &str) -> &'static str {
    if store_error.contains("169.254.169.254")
        || store_error.contains("metadata.google.internal")
        || store_error.contains("instance metadata service is not asked")
    {
        " (no credentials in the server's environment: set AWS_ACCESS_KEY_ID and \
         AWS_SECRET_ACCESS_KEY, \
         GOOGLE_APPLICATION_CREDENTIALS or AZURE_STORAGE_ACCOUNT_KEY; \
         AWS_SKIP_SIGNATURE=true reads a public bucket)"
    } else {
        ""
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_store_is_keyed_by_bucket_and_never_by_password() {
        let key = |url: &str| store_key(&Url::parse(url).unwrap());
        assert_eq!(key("s3://bucket/a/b.parquet"), "s3://bucket");
        assert_eq!(key("s3://user:pw@bucket/a"), "s3://user@bucket");
        assert_eq!(
            key("abfss://container@account.dfs.core.windows.net/x"),
            "abfss://container@account.dfs.core.windows.net"
        );
        assert_eq!(key("http://localhost:9000/x.csv"), "http://localhost:9000");
    }

    #[test]
    fn credentials_in_a_location_are_spotted_in_any_case() {
        let carries = |url: &str| location_carries_credential(&Url::parse(url).unwrap());
        for url in [
            "https://user:pw@example.com/t.csv",
            "https://ghp_token@example.com/t.csv",
            "s3://AKIA@bucket/t.csv",
            "https://a.blob.core.windows.net/c/t.csv?sv=1&SIG=x",
            "https://b.s3.amazonaws.com/t.csv?x-amz-signature=x",
            "https://b.s3.amazonaws.com/t.csv?X-Amz-Security-Token=x",
            "https://storage.googleapis.com/b/t.csv?X-Goog-Credential=x",
            "https://example.com/t.csv?access_token=x",
            "https://example.com/t.csv?apikey=x",
            "https://example.com/t.csv?Authorization=x",
        ] {
            assert!(carries(url), "{url}");
        }
        for url in [
            "s3://bucket/t.csv",
            "abfss://container@account.dfs.core.windows.net/t.csv",
            "https://example.com/t.csv?raw=true",
        ] {
            assert!(!carries(url), "{url}");
        }
        assert_eq!(
            redact(&Url::parse("https://tok:pw@example.com/t.csv?sig=x").unwrap()),
            "https://example.com/t.csv"
        );
    }

    #[cfg(feature = "cloud")]
    #[test]
    fn stores_build_from_the_environment_without_contacting_anything() {
        let open = StoragePolicy {
            http_locations: true,
            instance_metadata: true,
        };
        for policy in [StoragePolicy::default(), open] {
            for url in ["s3://bucket", "gs://bucket"] {
                from_env(&Url::parse(url).unwrap(), policy).unwrap();
            }
        }
        for url in ["http://localhost:9000", "https://example.com"] {
            from_env(&Url::parse(url).unwrap(), open).unwrap();
        }
        assert!(from_env(&Url::parse("hdfs://namenode").unwrap(), open).is_err());
    }

    #[cfg(feature = "cloud")]
    #[test]
    fn http_locations_are_off_unless_allowed_and_never_reach_metadata() {
        let error = from_env(
            &Url::parse("https://example.com").unwrap(),
            StoragePolicy::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("--allow-http-locations"), "{error}");

        let allowed = StoragePolicy {
            http_locations: true,
            ..StoragePolicy::default()
        };
        for url in [
            "http://169.254.169.254",
            "http://[fd00:ec2::254]",
            "http://metadata.google.internal",
        ] {
            let error = from_env(&Url::parse(url).unwrap(), allowed)
                .unwrap_err()
                .to_string();
            assert!(error.contains("instance-metadata"), "{url}: {error}");
        }
    }

    /// With no credentials in the environment and the metadata service off,
    /// a read fails at once and says why, rather than after retries.
    #[cfg(feature = "cloud")]
    #[tokio::test]
    async fn no_credentials_fail_fast_without_instance_metadata() {
        if [
            "AWS_ACCESS_KEY_ID",
            "AWS_SKIP_SIGNATURE",
            "AWS_WEB_IDENTITY_TOKEN_FILE",
            "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
            "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        ]
        .iter()
        .any(|var| std::env::var_os(var).is_some())
        {
            eprintln!("skipped: AWS credentials in the environment");
            return;
        }
        let store = from_env(
            &Url::parse("s3://semcast-no-such-bucket").unwrap(),
            StoragePolicy::default(),
        )
        .unwrap();
        let started = std::time::Instant::now();
        let error = object_store::ObjectStoreExt::head(store.as_ref(), &"t.csv".into())
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("--instance-metadata-credentials"), "{error}");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "took {:?}",
            started.elapsed()
        );
    }
}
