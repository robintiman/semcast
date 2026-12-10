//! Where a store may connect: never to a link-local or instance-metadata
//! address from an `http(s)://` location, and to the instance metadata
//! service from a cloud store only when the policy allows it. See the
//! parent module's docs.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use object_store::client::{
    ClientOptions, HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpResponse,
    HttpService, ReqwestConnector,
};
use reqwest012 as reqwest;
use url::Url;

/// A connection the guard refused. Found again in a transport error's
/// source chain, so it is reported as itself and never retried.
#[derive(Debug, Clone)]
pub(crate) struct Refused(String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

/// Names of instance metadata services, refused before resolving.
const METADATA_NAMES: &[&str] = &["metadata.google.internal", "metadata.goog", "metadata"];

/// AWS's IPv6 instance metadata address, outside the link-local range.
const AWS_IMDS_V6: Ipv6Addr = Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254);

fn refused_v4(ip: Ipv4Addr) -> bool {
    ip.is_link_local() // 169.254.0.0/16: AWS, GCP, Azure, OCI metadata
        || ip.is_unspecified()
        || ip.is_broadcast()
        || ip.octets()[0] == 0 // 0.0.0.0/8 reaches this host
        || ip == Ipv4Addr::new(100, 100, 100, 200) // Alibaba Cloud metadata
        || ip == Ipv4Addr::new(192, 0, 0, 192) // Oracle Cloud classic metadata
}

/// Whether an `http(s)://` location may never connect to `ip`.
pub(crate) fn refused_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => refused_v4(ip),
        IpAddr::V6(ip) => {
            if ip.is_loopback() {
                return false;
            }
            // IPv4-mapped, IPv4-compatible and NAT64 (64:ff9b::/96) forms.
            let segments = ip.segments();
            let embedded = ip.to_ipv4().or_else(|| {
                (segments[..6] == [0x64, 0xff9b, 0, 0, 0, 0])
                    .then(|| Ipv4Addr::from(u128::from(ip) as u32))
            });
            if let Some(v4) = embedded {
                return refused_v4(v4);
            }
            ip.is_unspecified()
                || (segments[0] & 0xffc0) == 0xfe80 // fe80::/10
                || ip == AWS_IMDS_V6
        }
    }
}

fn is_metadata_name(host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    METADATA_NAMES.contains(&host.as_str())
}

fn refused_host(host: &str) -> Option<Refused> {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    let refused = match bare.parse::<IpAddr>() {
        Ok(ip) => refused_ip(ip),
        Err(_) => is_metadata_name(bare),
    };
    refused.then(|| {
        Refused(format!(
            "{host} is a link-local or instance-metadata address, which an http(s) \
             location never reaches"
        ))
    })
}

/// Why `url` may not be fetched as written, judging by its host alone
/// (an address literal or a metadata name); names are checked again on
/// the addresses they resolve to.
pub(crate) fn refused_url(url: &Url) -> Option<Refused> {
    refused_host(url.host_str()?)
}

/// The addresses of `addrs` an `http(s)://` location may connect to;
/// refused when none is left.
pub(crate) fn allowed_addrs(
    host: &str,
    addrs: impl IntoIterator<Item = SocketAddr>,
) -> Result<Vec<SocketAddr>, Refused> {
    let allowed: Vec<SocketAddr> = addrs
        .into_iter()
        .filter(|addr| !refused_ip(addr.ip()))
        .collect();
    if allowed.is_empty() {
        return Err(Refused(format!(
            "{host} resolves only to link-local or instance-metadata addresses, which \
             an http(s) location never reaches"
        )));
    }
    Ok(allowed)
}

/// Resolves names and keeps only allowed addresses: the connection uses
/// exactly what was checked.
#[derive(Debug)]
struct GuardedResolver;

impl reqwest::dns::Resolve for GuardedResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().to_owned();
        type BoxError = Box<dyn std::error::Error + Send + Sync>;
        Box::pin(async move {
            if let Some(refused) = refused_host(&host) {
                return Err(Box::new(refused) as BoxError);
            }
            let lookup = host.clone();
            let addrs = tokio::task::spawn_blocking(move || {
                (lookup.as_str(), 0)
                    .to_socket_addrs()
                    .map(|addrs| addrs.collect::<Vec<_>>())
            })
            .await
            .map_err(|error| Box::new(error) as BoxError)?
            .map_err(|error| Box::new(error) as BoxError)?;
            let allowed =
                allowed_addrs(&host, addrs).map_err(|refused| Box::new(refused) as BoxError)?;
            Ok(Box::new(allowed.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

/// The `http(s)://` store's client: resolves through [`GuardedResolver`],
/// checks each redirect, ignores proxies.
#[derive(Debug)]
pub(crate) struct GuardedConnector {
    pub(crate) allow_http: bool,
}

impl HttpConnector for GuardedConnector {
    fn connect(&self, _options: &ClientOptions) -> object_store::Result<HttpClient> {
        let redirects = reqwest::redirect::Policy::custom(|attempt| {
            if attempt.previous().len() >= 10 {
                return attempt.error("too many redirects");
            }
            match refused_url(attempt.url()) {
                Some(refused) => attempt.error(refused),
                None => attempt.follow(),
            }
        });
        let client = reqwest::Client::builder()
            .user_agent(concat!("semcast/", env!("CARGO_PKG_VERSION")))
            // Compression would hide the object's length (as object_store
            // does for its own client).
            .no_gzip()
            .no_brotli()
            .no_zstd()
            .no_deflate()
            .no_proxy()
            .dns_resolver(Arc::new(GuardedResolver))
            .redirect(redirects)
            .connect_timeout(Duration::from_secs(10))
            .https_only(!self.allow_http)
            .build()
            .map_err(|error| object_store::Error::Generic {
                store: "HTTP",
                source: Box::new(error),
            })?;
        Ok(HttpClient::new(Guarded {
            inner: HttpClient::new(client),
            refuse: refused_host,
        }))
    }
}

/// A cloud store's client with the instance metadata service out of
/// reach: the credential chain's last resort fails at once.
#[derive(Debug)]
pub(crate) struct NoInstanceMetadata;

impl HttpConnector for NoInstanceMetadata {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(Guarded {
            inner: ReqwestConnector::default().connect(options)?,
            refuse: instance_metadata_str,
        }))
    }
}

fn instance_metadata_str(host: &str) -> Option<Refused> {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    let metadata = match bare.parse::<IpAddr>() {
        Ok(IpAddr::V4(ip)) => ip == Ipv4Addr::new(169, 254, 169, 254),
        Ok(IpAddr::V6(ip)) => ip == AWS_IMDS_V6,
        Err(_) => is_metadata_name(bare),
    };
    metadata.then(|| {
        Refused(
            "no credentials in the server's environment, and the instance metadata \
             service is not asked unless the server runs with \
             --instance-metadata-credentials"
                .to_owned(),
        )
    })
}

/// Refuses requests whose host `refuse` names, and turns a refusal deep in
/// a transport error into one object_store doesn't retry.
#[derive(Debug)]
struct Guarded {
    inner: HttpClient,
    refuse: fn(&str) -> Option<Refused>,
}

#[async_trait]
impl HttpService for Guarded {
    async fn call(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        if let Some(refused) = req.uri().host().and_then(self.refuse) {
            return Err(HttpError::new(HttpErrorKind::Unknown, refused));
        }
        self.inner
            .execute(req)
            .await
            .map_err(|error| match refusal_in(&error) {
                Some(refused) => HttpError::new(HttpErrorKind::Unknown, refused),
                None => error,
            })
    }
}

fn refusal_in(error: &(dyn std::error::Error + 'static)) -> Option<Refused> {
    let mut source = Some(error);
    while let Some(error) = source {
        if let Some(refused) = error.downcast_ref::<Refused>() {
            return Some(refused.clone());
        }
        source = error.source();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_and_link_local_addresses_are_refused_in_every_spelling() {
        for refused in [
            "169.254.169.254",
            "169.254.170.2",
            "0.0.0.0",
            "0.1.2.3",
            "100.100.100.200",
            "192.0.0.192",
            "fe80::1",
            "fd00:ec2::254",
            "::ffff:169.254.169.254",
            "::169.254.169.254",
            "64:ff9b::a9fe:a9fe",
            "::",
        ] {
            assert!(refused_ip(refused.parse().unwrap()), "{refused}");
        }
        for allowed in [
            "127.0.0.1",
            "::1",
            "10.0.0.1",
            "192.168.1.1",
            "93.184.216.34",
            "2606:2800::1",
            "fd00::1",
        ] {
            assert!(!refused_ip(allowed.parse().unwrap()), "{allowed}");
        }
    }

    #[test]
    fn urls_are_judged_by_literal_host_and_metadata_name() {
        for refused in [
            "http://169.254.169.254/latest/meta-data/",
            "http://[fd00:ec2::254]/",
            "http://[::ffff:a9fe:a9fe]/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://METADATA.google.internal./x",
            "http://metadata/x",
        ] {
            assert!(
                refused_url(&Url::parse(refused).unwrap()).is_some(),
                "{refused}"
            );
        }
        for allowed in ["http://localhost:9000/x", "https://example.com/a.csv"] {
            assert!(
                refused_url(&Url::parse(allowed).unwrap()).is_none(),
                "{allowed}"
            );
        }
    }

    #[test]
    fn a_name_resolving_to_metadata_is_refused_and_mixed_answers_are_filtered() {
        let addr = |s: &str| s.parse::<SocketAddr>().unwrap();
        assert!(allowed_addrs("rebound.example", [addr("169.254.169.254:80")]).is_err());
        assert_eq!(
            allowed_addrs(
                "mixed.example",
                [addr("169.254.169.254:80"), addr("93.184.216.34:80")]
            )
            .unwrap(),
            vec![addr("93.184.216.34:80")]
        );
    }

    #[test]
    fn a_refusal_is_found_through_wrapping_errors() {
        #[derive(Debug)]
        struct Wrap(Box<dyn std::error::Error + Send + Sync>);
        impl std::fmt::Display for Wrap {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("wrapped")
            }
        }
        impl std::error::Error for Wrap {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(self.0.as_ref())
            }
        }
        let error = Wrap(Box::new(Wrap(Box::new(Refused("no".into())))));
        assert_eq!(refusal_in(&error).unwrap().to_string(), "no");
        assert!(refusal_in(&Wrap("other".into())).is_none());
    }
}
