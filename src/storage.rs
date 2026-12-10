//! Remote locations: `s3://`, `gs://`, Azure (`az://`, `abfss://`, ...) and
//! `http(s)://`, wherever DataFusion takes a path — a path-literal `FROM`,
//! `CREATE EXTERNAL TABLE ... LOCATION`, `COPY ... TO`.
//!
//! [`EnvObjectStores`] is the session's object store registry. DataFusion's
//! default one answers only for stores registered up front; this one builds
//! a store the first time a bucket (scheme plus authority) is named, from
//! the server's environment, and keeps it for the process. So a restored
//! catalog's remote tables resolve with nothing registered beforehand.
//!
//! Credentials come only from the environment (`AWS_*`, `GOOGLE_*` /
//! `SERVICE_ACCOUNT`, `AZURE_*`, plus the instance-metadata and
//! web-identity chains object_store follows). SQL can't carry them:
//! [`refuse_credentials`] refuses a `CREATE EXTERNAL TABLE` whose `OPTIONS`
//! or `LOCATION` would put a secret in the catalog, which saves statement
//! text verbatim. No other cloud option is read from SQL either; DataFusion
//! has no namespace for them.
//!
//! A store builds without contacting anything, so missing credentials fail
//! the statement that first reads the bucket, never server startup. A
//! path-literal `FROM` swallows that error as "table not found";
//! [`explain_missing_url`] puts the store's own error back.
//!
//! `http(s)://` is a plain HTTP store (GET/HEAD; listing needs WebDAV): a
//! SQL client can make the server fetch any URL it can reach, as it can read
//! any local file. Without the `cloud` cargo feature only local paths work.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use datafusion::error::{DataFusionError, Result as DfResult};
use datafusion::execution::object_store::ObjectStoreRegistry;
use datafusion::logical_expr::{DdlStatement, LogicalPlan};
use object_store::ObjectStore;
use object_store::local::LocalFileSystem;
use url::Url;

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
            .map(|stores| stores.keys().cloned().collect())
            .unwrap_or_default();
        f.debug_struct("EnvObjectStores")
            .field("stores", &keys)
            .finish()
    }
}

impl Default for EnvObjectStores {
    /// Stores configured from the environment.
    fn default() -> Self {
        Self::with_builder(from_env)
    }
}

impl EnvObjectStores {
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
            .expect("object store map poisoned")
            .insert(store_key(url), store)
    }

    fn deregister_store(&self, url: &Url) -> DfResult<Arc<dyn ObjectStore>> {
        let key = store_key(url);
        self.stores
            .write()
            .expect("object store map poisoned")
            .remove(&key)
            .ok_or_else(|| DataFusionError::Execution(format!("no object store for {key}")))
    }

    fn get_store(&self, url: &Url) -> DfResult<Arc<dyn ObjectStore>> {
        let key = store_key(url);
        if let Some(store) = self
            .stores
            .read()
            .expect("object store map poisoned")
            .get(&key)
        {
            return Ok(Arc::clone(store));
        }
        let mut stores = self.stores.write().expect("object store map poisoned");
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
pub fn from_env(url: &Url) -> object_store::Result<Arc<dyn ObjectStore>> {
    use object_store::ObjectStoreScheme;
    use object_store::aws::AmazonS3Builder;
    use object_store::azure::MicrosoftAzureBuilder;
    use object_store::gcp::GoogleCloudStorageBuilder;
    use object_store::http::HttpBuilder;

    let key = url.as_str();
    // `https://` is always plain HTTP: a cloud https URL puts the bucket in
    // the path, which the per-bucket key doesn't see.
    if matches!(url.scheme(), "http" | "https") {
        let options = object_store::ClientOptions::new().with_allow_http(url.scheme() == "http");
        let store = HttpBuilder::new()
            .with_url(key)
            .with_client_options(options)
            .build()?;
        return Ok(Arc::new(store));
    }
    let store: Arc<dyn ObjectStore> = match ObjectStoreScheme::parse(url)?.0 {
        ObjectStoreScheme::AmazonS3 => Arc::new(AmazonS3Builder::from_env().with_url(key).build()?),
        ObjectStoreScheme::GoogleCloudStorage => Arc::new(
            GoogleCloudStorageBuilder::from_env()
                .with_url(key)
                .build()?,
        ),
        ObjectStoreScheme::MicrosoftAzure => {
            Arc::new(MicrosoftAzureBuilder::from_env().with_url(key).build()?)
        }
        _ => return Err(unsupported(url)),
    };
    Ok(store)
}

/// Without the `cloud` feature, only the local file system.
#[cfg(not(feature = "cloud"))]
pub fn from_env(url: &Url) -> object_store::Result<Arc<dyn ObjectStore>> {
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
        && (url.password().is_some()
            || url
                .query_pairs()
                .any(|(key, _)| matches!(&*key, "sig" | "X-Amz-Signature" | "X-Goog-Signature")))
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

fn redact(url: &Url) -> String {
    let mut url = url.clone();
    let _ = url.set_password(None);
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
    // A file is HEADed; a prefix (or glob) is listed.
    let probe = if location.ends_with('/') || location.contains('*') {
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
    };
    match probe {
        Err(store_error) => {
            let store_error = store_error.to_string();
            DataFusionError::Plan(format!(
                "cannot read {location}: {store_error}{}",
                credentials_hint(&store_error)
            ))
        }
        Ok(()) => error,
    }
}

/// With no credentials in the environment, object_store falls back to the
/// cloud's instance metadata service and reports that failure, which says
/// nothing about credentials.
fn credentials_hint(store_error: &str) -> &'static str {
    if store_error.contains("169.254.169.254") || store_error.contains("metadata.google.internal") {
        " (no credentials in the server's environment, and no instance metadata \
         service answered: set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, \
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

    #[cfg(feature = "cloud")]
    #[test]
    fn stores_build_from_the_environment_without_contacting_anything() {
        for url in [
            "s3://bucket",
            "gs://bucket",
            "http://localhost:9000",
            "https://example.com",
        ] {
            from_env(&Url::parse(url).unwrap()).unwrap();
        }
        assert!(from_env(&Url::parse("hdfs://namenode").unwrap()).is_err());
    }
}
