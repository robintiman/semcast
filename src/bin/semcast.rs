//! `semcast serve` — the pgwire server. Connect with any Postgres
//! simple-protocol client: `psql -h 127.0.0.1 -p 5433`.

use std::path::PathBuf;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand, ValueEnum};
use semcast::SemcastContextBuilder;
use semcast::model::{
    AnthropicProvider, ModelProvider, OllamaProvider, OpenAiProvider, ReplayProvider,
    SystemOneProvider, VoyageProvider,
};
use semcast::server::{JobRegistry, QueryEngine, jobs, serve};

#[derive(Parser)]
#[command(
    name = "semcast",
    version,
    about = "Semantic SQL, served over the Postgres wire protocol"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Start the server.
    Serve(ServeArgs),
}

#[derive(Args)]
struct ServeArgs {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// 5433 by default so a local Postgres on 5432 keeps working.
    #[arg(long, default_value_t = 5433)]
    port: u16,
    /// Which provider runs completions (MEANS verify, extraction).
    /// `ollama` (the default) runs locally; `anthropic` needs
    /// ANTHROPIC_API_KEY exported; `openai` talks to any OpenAI-compatible
    /// server (`--openai-base-url`, key in OPENAI_API_KEY) and needs
    /// `--model`; `replay` answers MEANS from a recorded store
    /// (`--replay-store`), for evals.
    #[arg(long, value_enum, default_value_t = CompletionProvider::Ollama)]
    provider: CompletionProvider,
    /// Chat model used to verify MEANS predicates. Defaults per provider:
    /// claude-haiku-5-5 for `anthropic`, qwen3.8:27b for `ollama`; required
    /// for `openai`. With `replay`, the recorded model's id as stored
    /// (`ollama/gemma4:e4b`).
    #[arg(long)]
    model: Option<String>,
    /// A model that answers what the session model (and the decider, if
    /// any) failed on, as
    /// `<provider>:<model>` (`anthropic:claude-haiku-5-5`,
    /// `ollama:gemma4:e4b`, `openai:gpt-5-mini` at `--openai-base-url`). Repeat to chain more, tried in order. Verdicts
    /// are stored under the whole chain's id, so adding or removing one asks
    /// again rather than crediting one model with another's answer.
    #[arg(long = "fallback-model", value_name = "PROVIDER:MODEL", value_parser = parse_fallback)]
    fallback_models: Vec<(CompletionProvider, String)>,
    /// Small chat model that pre-filters a MEANS no semantic index covers,
    /// under WITH RECALL: it scores every row by its P(yes), and the main
    /// model verifies only rows above a floor calibrated to the recall
    /// target. Off if unset. It must report logprobs.
    #[arg(long)]
    scorer_model: Option<String>,
    /// Which provider serves `--scorer-model`: `ollama` (the default) or
    /// `openai` (at `--openai-base-url`).
    #[arg(long, value_enum, default_value_t = ScorerProvider::Ollama)]
    scorer_provider: ScorerProvider,
    /// A model for closed questions: MEANS verdicts (filters, CASE labels,
    /// CONFIDENCE, calibration labels), semantic join pairs and RELEVANCE TO
    /// scores. The session model keeps extraction, MEANING OF names and
    /// sem_agg. Off if unset: the session model answers everything.
    #[arg(long)]
    decision_model: Option<String>,
    /// Which provider serves `--decision-model`: `systemone` (the default)
    /// is a decision model behind `/v1/systemone` at `--decision-url`
    /// (Ollama, llama.cpp's llama-server); `ollama`, `openai` (at
    /// `--openai-base-url`) and `anthropic` put a chat model in the role.
    #[arg(long, value_enum, default_value_t = DecisionProvider::Systemone)]
    decision_provider: DecisionProvider,
    /// Root URL of the `/v1/systemone` server. Default: `--ollama-url`.
    #[arg(long)]
    decision_url: Option<String>,
    /// Longest text a `systemone` decision model is asked about, in bytes;
    /// a longer one fails its row (it is never cut or read in parts). Fit
    /// it to the server's request limit (Ollama's is 64 KiB) and the
    /// model's context.
    #[arg(long, default_value_t = semcast::model::DEFAULT_MAX_STATE_BYTES)]
    decision_max_bytes: usize,
    /// Ollama embedding model used by semantic indexes
    /// (with `--embed-provider ollama`).
    #[arg(long, default_value = semcast::model::DEFAULT_EMBED_MODEL)]
    embed_model: String,
    #[arg(long, default_value = semcast::model::DEFAULT_OLLAMA_URL)]
    ollama_url: String,
    /// Context length Ollama is asked for, in tokens. An input that doesn't
    /// fit fails its row rather than being truncated; raise this for long
    /// documents (memory grows with it).
    #[arg(long, default_value_t = semcast::model::DEFAULT_OLLAMA_NUM_CTX)]
    ollama_num_ctx: usize,
    /// Characters of text one `sem_agg` call reads; bigger groups are
    /// map-reduced. Default: from `--ollama-num-ctx` with Ollama, else 48000.
    #[arg(long)]
    agg_char_budget: Option<usize>,
    /// Which provider embeds text for semantic indexes. `ollama` (the
    /// default) runs locally; `voyage` needs VOYAGE_API_KEY exported;
    /// `openai` embeds with `--openai-embed-model` at `--openai-base-url`.
    #[arg(long, value_enum, default_value_t = EmbedProvider::Ollama)]
    embed_provider: EmbedProvider,
    /// Voyage embedding model (with `--embed-provider voyage`).
    #[arg(long, default_value = semcast::model::DEFAULT_VOYAGE_MODEL)]
    voyage_model: String,
    /// Base URL of an OpenAI-compatible API (OpenAI, Azure
    /// `https://<resource>.openai.azure.com/openai/v1`, vLLM, llama.cpp,
    /// LiteLLM, ...), up to and including `/v1`. Its host and path are part of every
    /// cached verdict's model id.
    #[arg(long, default_value = semcast::model::DEFAULT_OPENAI_URL)]
    openai_base_url: String,
    /// Header OPENAI_API_KEY is sent in: `Authorization` sends a bearer
    /// token; any other name (Azure's `api-key`) sends the key as is.
    #[arg(long, default_value = "Authorization")]
    openai_auth_header: String,
    /// Embedding model, with `--embed-provider openai`.
    #[arg(long)]
    openai_embed_model: Option<String>,
    /// No longer used: semantic indexes live in the --store file (or in
    /// memory without one). Accepted so existing scripts keep starting.
    #[arg(long, hide = true)]
    index_dir: Option<PathBuf>,
    /// SQLite file that keeps model verdicts, semantic-index vectors and
    /// definitions (tables, views, semantic types and indexes) across
    /// restarts, created if missing. A
    /// restarted server has the same tables, and a query answered once costs
    /// no model calls. Both live in memory only if unset.
    #[arg(long)]
    store: Option<PathBuf>,
    /// Most model requests in flight at once, across all queries; a separate
    /// embedder gets the same cap of its own. Identical requests in flight
    /// are sent once.
    #[arg(long, default_value_t = semcast::model::DEFAULT_MAX_IN_FLIGHT)]
    max_in_flight: usize,
    /// Fail a statement once more than this share of the rows one operator
    /// asked the model about fail (judged after 10 rows), instead of dropping
    /// them: a provider outage errors rather than returning nothing. 1 never
    /// fails; a statement may set its own with WITH MAX_ERROR_RATIO.
    #[arg(long, default_value_t = semcast::physical::errors::DEFAULT_MAX_ERROR_RATIO,
          value_parser = parse_ratio)]
    max_error_ratio: f64,
    /// A semantic join asks every pair of distinct texts up to this many
    /// pairs; beyond it, each left text only its nearest right texts by
    /// embedding (`AT MOST n`, default 5).
    #[arg(long, default_value_t = semcast::physical::join::DEFAULT_MAX_JOIN_PAIRS)]
    max_join_pairs: usize,
    /// Where batch job state and results are stored; temp dir if unset.
    /// Jobs submitted with `SUBMIT` survive the connection that started
    /// them, and finished jobs stay queryable across restarts.
    #[arg(long)]
    jobs_dir: Option<PathBuf>,
    /// How many submitted jobs run at once; the rest wait in `queued`.
    /// They share one model backend, so set this to what the provider
    /// serves concurrently — against a single local model, more jobs is
    /// slower, not faster.
    #[arg(long, default_value_t = 4)]
    max_concurrent_jobs: usize,
    /// With `--provider replay`: the store file of an earlier run, whose
    /// verdicts answer every MEANS request. A request it holds no answer
    /// for fails its row. Opened for writing, so pass a copy.
    #[arg(long)]
    replay_store: Option<PathBuf>,
    /// With `--provider replay`: append one JSON line per request
    /// (`chunked`, `chars`, `answered`) to this file.
    #[arg(long)]
    replay_log: Option<PathBuf>,
    /// Serve `http://` and `https://` locations (`FROM 'https://...'`).
    /// Off by default: they let any SQL client make the server fetch any
    /// URL it can reach, internal services included. Link-local and cloud
    /// instance-metadata addresses stay refused either way.
    #[arg(long)]
    allow_http_locations: bool,
    /// With no cloud credentials in the environment, ask the instance
    /// metadata service for them (an EC2 instance profile, a GCE or Azure
    /// VM identity). Off by default, so a server without credentials fails
    /// a remote read at once instead of after retries.
    #[arg(long)]
    instance_metadata_credentials: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
enum CompletionProvider {
    Anthropic,
    Ollama,
    Openai,
    Replay,
}

#[derive(Clone, Copy, ValueEnum)]
enum EmbedProvider {
    Ollama,
    Openai,
    Voyage,
}

#[derive(Clone, Copy, ValueEnum)]
enum DecisionProvider {
    Systemone,
    Ollama,
    Openai,
    Anthropic,
}

#[derive(Clone, Copy, ValueEnum)]
enum ScorerProvider {
    Ollama,
    Openai,
}

#[tokio::main]
async fn main() -> std::io::Result<()> {
    semcast::telemetry::init();
    let Cli {
        command: Command::Serve(args),
    } = Cli::parse();

    let ollama = || {
        OllamaProvider::new(
            args.model
                .as_deref()
                .unwrap_or(semcast::model::DEFAULT_CHAT_MODEL),
        )
        .with_base_url(&args.ollama_url)
        .with_embed_model(&args.embed_model)
        .with_num_ctx(args.ollama_num_ctx)
    };

    let openai = |model: &str| {
        OpenAiProvider::from_env(&args.openai_base_url, model)
            .map(|provider| provider.with_auth_header(&args.openai_auth_header))
            .map_err(|e| std::io::Error::other(e.to_string()))
    };

    // A missing API key fails here, before the listener binds — not lazily
    // at the first MEANS predicate or CREATE SEMANTIC INDEX.
    let model: Arc<dyn ModelProvider> = match args.provider {
        CompletionProvider::Ollama => Arc::new(ollama()),
        CompletionProvider::Anthropic => {
            let mut anthropic =
                AnthropicProvider::from_env().map_err(|e| std::io::Error::other(e.to_string()))?;
            if let Some(model) = &args.model {
                anthropic = anthropic.with_model(model);
            }
            Arc::new(anthropic)
        }
        CompletionProvider::Openai => {
            let Some(model) = &args.model else {
                return Err(std::io::Error::other(
                    "--provider openai needs --model (the model name the server knows)",
                ));
            };
            Arc::new(openai(model)?)
        }
        CompletionProvider::Replay => {
            let (Some(store), Some(model)) = (&args.replay_store, &args.model) else {
                return Err(std::io::Error::other(
                    "--provider replay needs --replay-store and --model (the recorded model's id)",
                ));
            };
            let answers = semcast::cache::sqlite::SqliteCache::open(store).map_err(|error| {
                std::io::Error::other(format!("opening {}: {error}", store.display()))
            })?;
            let mut replay = ReplayProvider::new(Arc::new(answers), model.as_str());
            if let Some(log) = &args.replay_log {
                replay = replay.with_log(log)?;
            }
            Arc::new(replay)
        }
    };

    let mut fallbacks: Vec<Arc<dyn ModelProvider>> = Vec::new();
    for (provider, name) in &args.fallback_models {
        fallbacks.push(match provider {
            CompletionProvider::Ollama => Arc::new(
                OllamaProvider::new(name)
                    .with_base_url(&args.ollama_url)
                    .with_embed_model(&args.embed_model)
                    .with_num_ctx(args.ollama_num_ctx),
            ),
            CompletionProvider::Anthropic => Arc::new(
                AnthropicProvider::from_env()
                    .map_err(|e| std::io::Error::other(e.to_string()))?
                    .with_model(name),
            ),
            CompletionProvider::Openai => Arc::new(openai(name)?),
            CompletionProvider::Replay => unreachable!("refused by parse_fallback"),
        });
    }

    let mut builder = SemcastContextBuilder::new(model)
        .with_fallback_models(fallbacks)
        .with_information_schema(true)
        .with_max_in_flight(args.max_in_flight)
        .with_max_error_ratio(args.max_error_ratio)
        .with_max_join_pairs(args.max_join_pairs)
        .with_storage_policy(semcast::storage::StoragePolicy {
            http_locations: args.allow_http_locations,
            instance_metadata: args.instance_metadata_credentials,
        });
    let agg_char_budget = args.agg_char_budget.or_else(|| {
        matches!(args.provider, CompletionProvider::Ollama)
            .then(|| semcast::physical::aggregate::agg_char_budget_for_context(args.ollama_num_ctx))
    });
    if let Some(chars) = agg_char_budget {
        builder = builder.with_agg_char_budget(chars);
    }
    match args.embed_provider {
        EmbedProvider::Voyage => {
            let voyage = VoyageProvider::from_env()
                .map_err(|e| std::io::Error::other(e.to_string()))?
                .with_model(&args.voyage_model);
            builder = builder.with_embedder(Arc::new(voyage));
        }
        EmbedProvider::Openai => {
            let Some(embed_model) = &args.openai_embed_model else {
                return Err(std::io::Error::other(
                    "--embed-provider openai needs --openai-embed-model",
                ));
            };
            builder =
                builder.with_embedder(Arc::new(openai(embed_model)?.with_embed_model(embed_model)));
        }
        // With an Ollama completion provider the session model already
        // embeds; Anthropic, OpenAI and replay don't here, so hand the builder a
        // dedicated Ollama embedder (its chat model is never asked).
        EmbedProvider::Ollama => {
            if !matches!(args.provider, CompletionProvider::Ollama) {
                builder = builder.with_embedder(Arc::new(
                    OllamaProvider::new(semcast::model::DEFAULT_CHAT_MODEL)
                        .with_base_url(&args.ollama_url)
                        .with_embed_model(&args.embed_model),
                ));
            }
        }
    }
    if let Some(scorer) = &args.scorer_model {
        let scorer: Arc<dyn ModelProvider> = match args.scorer_provider {
            ScorerProvider::Ollama => Arc::new(
                OllamaProvider::new(scorer)
                    .with_base_url(&args.ollama_url)
                    .with_num_ctx(args.ollama_num_ctx),
            ),
            ScorerProvider::Openai => Arc::new(openai(scorer)?),
        };
        builder = builder.with_scorer(scorer);
    }
    if let Some(decider) = &args.decision_model {
        let decider: Arc<dyn ModelProvider> = match args.decision_provider {
            DecisionProvider::Systemone => Arc::new(
                SystemOneProvider::new(
                    args.decision_url.as_deref().unwrap_or(&args.ollama_url),
                    decider,
                )
                .map_err(|e| std::io::Error::other(e.to_string()))?
                .with_max_state_bytes(args.decision_max_bytes),
            ),
            DecisionProvider::Ollama => Arc::new(
                OllamaProvider::new(decider)
                    .with_base_url(&args.ollama_url)
                    .with_num_ctx(args.ollama_num_ctx),
            ),
            DecisionProvider::Openai => Arc::new(openai(decider)?),
            DecisionProvider::Anthropic => Arc::new(
                AnthropicProvider::from_env()
                    .map_err(|e| std::io::Error::other(e.to_string()))?
                    .with_model(decider),
            ),
        };
        builder = builder.with_decider(decider);
    }
    if args.index_dir.is_some() {
        eprintln!(
            "warning: --index-dir is no longer used; semantic indexes are kept in the \
             --store file, or in memory without one"
        );
    }
    // Kept beside the context so shutdown can flush it: connections hold the
    // session, so the cache is never dropped while the server runs.
    let mut store = None;
    if let Some(path) = &args.store {
        let opened = semcast::cache::sqlite::SqliteCache::open(path).map_err(|error| {
            std::io::Error::other(format!("opening {}: {error}", path.display()))
        })?;
        let opened = Arc::new(opened);
        builder = builder.with_cache(Arc::clone(&opened) as Arc<dyn semcast::cache::SemanticCache>);
        let chunks = semcast::index::stored::SqliteChunkStore::open(path).map_err(|error| {
            std::io::Error::other(format!("opening {}: {error}", path.display()))
        })?;
        builder = builder.with_chunk_store(Arc::new(chunks));
        store = Some(opened);
        let catalog = semcast::catalog::Catalog::open(path).map_err(|error| {
            std::io::Error::other(format!("opening {}: {error}", path.display()))
        })?;
        builder = builder.with_catalog(catalog);
    }
    let ctx = Arc::new(builder.build());

    // Jobs must be registered on the built context: `enable_url_table()`
    // rebuilds it, so anything registered inside the builder would be lost.
    let jobs_dir = args
        .jobs_dir
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join("semcast-jobs"));
    let jobs = Arc::new(JobRegistry::new(&jobs_dir, args.max_concurrent_jobs)?);
    let recovered = jobs.recover()?;
    jobs::register(&ctx, &jobs).map_err(|e| std::io::Error::other(e.to_string()))?;
    tracing::info!(
        "semcast: batch jobs in {} ({recovered} recovered, {} at a time)",
        jobs_dir.display(),
        args.max_concurrent_jobs,
    );

    // After everything is registered, so a saved view may read any of it.
    let restored = semcast::restore_catalog(&ctx)
        .await
        .map_err(|e| std::io::Error::other(e.to_string()))?;
    if args.store.is_some() {
        tracing::info!(
            "semcast: restored {} definitions from the store ({} could not be restored)",
            restored.restored,
            restored.failed.len(),
        );
    }

    let engine = Arc::new(QueryEngine::new(ctx).with_jobs(jobs));

    let listener = tokio::net::TcpListener::bind((args.host.as_str(), args.port)).await?;
    tracing::info!(
        "semcast: listening on {} — connect with: psql -h {} -p {}",
        listener.local_addr()?,
        args.host,
        args.port,
    );
    tokio::select! {
        result = serve(listener, engine) => result,
        () = shutdown_signal() => {
            tracing::info!("semcast: shutting down");
            if let Some(store) = store {
                // Commit verdicts still queued, so a query answered just
                // before shutdown is free after the restart too.
                tokio::task::spawn_blocking(move || store.flush())
                    .await
                    .map_err(std::io::Error::other)?;
            }
            Ok(())
        }
    }
}

/// `<provider>:<model>`, split at the first colon: an Ollama tag keeps its
/// own (`ollama:gemma4:e4b`).
fn parse_fallback(text: &str) -> Result<(CompletionProvider, String), String> {
    let (provider, model) = text
        .split_once(':')
        .filter(|(_, model)| !model.is_empty())
        .ok_or_else(|| format!("expected <provider>:<model>, got {text:?}"))?;
    let provider = match provider.to_ascii_lowercase().as_str() {
        "ollama" => CompletionProvider::Ollama,
        "anthropic" => CompletionProvider::Anthropic,
        "openai" => CompletionProvider::Openai,
        other => {
            return Err(format!(
                "fallback provider must be ollama, anthropic or openai, got {other:?}"
            ));
        }
    };
    Ok((provider, model.to_owned()))
}

/// A share in `[0, 1]`.
fn parse_ratio(text: &str) -> Result<f64, String> {
    let ratio: f64 = text.parse().map_err(|e| format!("{e}"))?;
    if (0.0..=1.0).contains(&ratio) {
        Ok(ratio)
    } else {
        Err(format!("must be in [0, 1], got {ratio}"))
    }
}

/// Ctrl-C, or SIGTERM where there is one (what a service manager sends).
async fn shutdown_signal() {
    let interrupt = async {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut terminate) => {
                terminate.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = interrupt => {}
        () = terminate => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_splits_at_the_first_colon() {
        assert_eq!(
            parse_fallback("ollama:gemma4:e4b").unwrap(),
            (CompletionProvider::Ollama, "gemma4:e4b".to_owned())
        );
        assert_eq!(
            parse_fallback("anthropic:claude-haiku-5-5").unwrap(),
            (CompletionProvider::Anthropic, "claude-haiku-5-5".to_owned())
        );
        assert!(parse_fallback("gemma4").is_err());
        assert!(parse_fallback("ollama:").is_err());
        assert!(parse_fallback("voyage:voyage-4-large").is_err());
    }

    #[test]
    fn fallback_models_repeat() {
        let Cli {
            command: Command::Serve(args),
        } = Cli::try_parse_from([
            "semcast",
            "serve",
            "--fallback-model",
            "ollama:gemma4:e4b",
            "--fallback-model",
            "anthropic:claude-haiku-5-5",
        ])
        .unwrap();
        assert_eq!(args.fallback_models.len(), 2);
    }
}
