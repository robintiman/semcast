//! Session-level state the planner needs beyond the plan itself: the model
//! provider and which semantic indexes exist. Stored as a `SessionConfig`
//! extension so both the public API (`create_semantic_index`) and the
//! physical planner reach it without new plumbing.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use datafusion::common::{Column, DFSchema, DataFusionError, Result};
use datafusion::logical_expr::Expr;

use crate::model::ModelProvider;
use crate::types::registry::TypeRegistry;

use super::SemanticIndex;

#[derive(Debug)]
pub struct SemcastRuntime {
    /// The session's model — open questions (extraction, group names,
    /// `sem_agg`), and closed ones too when there is no decider.
    pub model: Arc<dyn ModelProvider>,
    /// The model closed questions (`MEANS` verdicts, `CONFIDENCE`, join
    /// pairs, relevance scores) go to, when not the session model: see
    /// [`Self::decider`].
    decider: Option<Arc<dyn ModelProvider>>,
    /// What `create_semantic_index` embeds with when `IndexOptions.embedder`
    /// is unset. The session model itself unless the builder brought a
    /// dedicated one (Voyage, or Ollama next to an Anthropic session model).
    embedder: Arc<dyn ModelProvider>,
    /// Where semantic indexes keep their chunks and vectors: memory unless
    /// the builder brought the store file.
    chunk_store: Arc<dyn crate::index::stored::ChunkStore>,
    /// The verdict store the operators read and write, for statements that
    /// look up what is already answered without planning a query.
    cache: Arc<dyn crate::cache::SemanticCache>,
    /// Registered indexes keyed by `(table, column)`. Resolution is exact:
    /// a same-named column on a different table never borrows an index.
    indexes: Mutex<HashMap<(String, String), Arc<dyn SemanticIndex>>>,
    /// `CREATE SEMANTIC TYPE` definitions. Shared with the marker UDFs, which
    /// resolve a type's fields at plan time — hence an `Arc`, not inline.
    types: Arc<TypeRegistry>,
    /// Where definitions are saved so they survive a restart; `None` keeps
    /// them for the process only.
    catalog: Option<crate::catalog::Catalog>,
    /// Whether a scorer pre-filters an unindexed `MEANS` under `WITH
    /// RECALL`, which makes that filter lossy and gives it a share of the
    /// statement's recall budget.
    scorer: bool,
    /// The vector size each embedder (by `embed_id`) was seen to return,
    /// so embedding outside an index (`MEANING OF` with none) probes it
    /// once per process, not once per query.
    embed_dims: Arc<Mutex<HashMap<String, usize>>>,
    /// A semantic join asks every pair up to this many distinct text pairs,
    /// and blocks by embedding beyond it.
    max_join_pairs: std::sync::atomic::AtomicUsize,
    /// Characters of member text one `sem_agg` call reads; bigger groups
    /// are map-reduced.
    agg_char_budget: usize,
}

impl SemcastRuntime {
    pub fn new(model: Arc<dyn ModelProvider>) -> Self {
        Self {
            embedder: Arc::clone(&model),
            model,
            decider: None,
            chunk_store: Arc::new(crate::index::stored::MemoryChunkStore::default()),
            cache: Arc::new(crate::cache::InMemoryCache::default()),
            indexes: Mutex::new(HashMap::new()),
            types: Arc::new(TypeRegistry::default()),
            catalog: None,
            scorer: false,
            embed_dims: Arc::default(),
            max_join_pairs: std::sync::atomic::AtomicUsize::new(
                crate::physical::join::DEFAULT_MAX_JOIN_PAIRS,
            ),
            agg_char_budget: crate::physical::aggregate::DEFAULT_AGG_CHAR_BUDGET,
        }
    }

    /// Embed through `embedder` instead of the session model.
    pub fn with_embedder(mut self, embedder: Arc<dyn ModelProvider>) -> Self {
        self.embedder = embedder;
        self
    }

    /// Ask closed questions of `decider` instead of the session model.
    pub fn with_decider(mut self, decider: Arc<dyn ModelProvider>) -> Self {
        self.decider = Some(decider);
        self
    }

    /// The model that answers closed questions — every `MEANS` verdict,
    /// `CONFIDENCE`, join pair and relevance score, and so the model their
    /// stored answers are keyed by: the decider if the session has one,
    /// else the session model.
    pub fn decider(&self) -> &Arc<dyn ModelProvider> {
        self.decider.as_ref().unwrap_or(&self.model)
    }

    /// The session's default embedding provider.
    pub fn embedder(&self) -> &Arc<dyn ModelProvider> {
        &self.embedder
    }

    /// Share the type registry with a caller-provided `Arc` — the builder
    /// creates one registry and hands the same handle to the marker UDFs.
    pub fn with_type_registry(mut self, types: Arc<TypeRegistry>) -> Self {
        self.types = types;
        self
    }

    /// The session's semantic type registry.
    pub fn type_registry(&self) -> &Arc<TypeRegistry> {
        &self.types
    }

    /// Keep semantic-index chunks and vectors in `store` instead of memory.
    pub fn with_chunk_store(mut self, store: Arc<dyn crate::index::stored::ChunkStore>) -> Self {
        self.chunk_store = store;
        self
    }

    /// Where semantic indexes keep their chunks and vectors.
    pub fn chunk_store(&self) -> &Arc<dyn crate::index::stored::ChunkStore> {
        &self.chunk_store
    }

    /// The semantic join guard: see the field.
    pub fn max_join_pairs(&self) -> usize {
        self.max_join_pairs
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Change the semantic join guard for the queries planned from now on.
    pub fn set_max_join_pairs(&self, pairs: usize) {
        self.max_join_pairs
            .store(pairs, std::sync::atomic::Ordering::Relaxed);
    }

    /// The vector size seen per embedder; see the field.
    pub fn embed_dims(&self) -> &Arc<Mutex<HashMap<String, usize>>> {
        &self.embed_dims
    }

    /// Share the session's verdict store.
    /// Record that a scorer (a model other than the session's) pre-filters
    /// unindexed `MEANS` under `WITH RECALL`.
    pub fn with_scorer(mut self, scorer: bool) -> Self {
        self.scorer = scorer;
        self
    }

    /// Whether `WITH RECALL` on an unindexed `MEANS` goes through a scorer.
    pub fn has_scorer(&self) -> bool {
        self.scorer
    }

    pub fn with_cache(mut self, cache: Arc<dyn crate::cache::SemanticCache>) -> Self {
        self.cache = cache;
        self
    }

    /// The session's verdict store.
    pub fn cache(&self) -> &Arc<dyn crate::cache::SemanticCache> {
        &self.cache
    }

    /// Read at most `chars` of member text per `sem_agg` call.
    pub fn with_agg_char_budget(mut self, chars: usize) -> Self {
        self.agg_char_budget = chars;
        self
    }

    /// Characters of member text one `sem_agg` call reads.
    pub fn agg_char_budget(&self) -> usize {
        self.agg_char_budget
    }

    /// Save definitions to `catalog` as they are made.
    pub fn with_catalog(mut self, catalog: crate::catalog::Catalog) -> Self {
        self.catalog = Some(catalog);
        self
    }

    /// The durable catalog, when the session has one.
    pub fn catalog(&self) -> Option<&crate::catalog::Catalog> {
        self.catalog.as_ref()
    }

    pub fn register_index(&self, table: &str, column: &str, index: Arc<dyn SemanticIndex>) {
        self.indexes
            .lock()
            .expect("index registry poisoned")
            .insert((table.to_owned(), column.to_owned()), index);
    }

    /// Forget every index on `table` — the table was dropped, and an index
    /// must not outlive it into a same-named table created later. Its chunks
    /// go too, half-built copies included (the vectors stay, as answers other
    /// indexes over the same text may read), and that delete is finished
    /// before this returns: a delete still queued could otherwise land on an
    /// index the next statement builds under the same name.
    pub async fn unregister_indexes(&self, table: &str) {
        let mut dropped = Vec::new();
        self.indexes
            .lock()
            .expect("index registry poisoned")
            .retain(|(indexed, column), _| {
                let keep = indexed != table;
                if !keep {
                    dropped.push(crate::catalog::index_name(table, column));
                }
                keep
            });
        if dropped.is_empty() {
            return;
        }
        let store = Arc::clone(&self.chunk_store);
        let deleted = tokio::task::spawn_blocking(move || {
            for name in dropped {
                if let Err(error) = store.drop_index(&name) {
                    tracing::warn!(%name, %error, "could not delete a dropped index's chunks");
                }
            }
        })
        .await;
        if let Err(error) = deleted {
            tracing::warn!(%error, "deleting a dropped index's chunks failed");
        }
    }

    /// Whether any column of bare table name `table` has an index.
    pub fn has_indexes(&self, table: &str) -> bool {
        self.indexes
            .lock()
            .expect("index registry poisoned")
            .keys()
            .any(|(indexed, _)| indexed == table)
    }

    pub fn index_for(&self, table: &str, column: &str) -> Option<Arc<dyn SemanticIndex>> {
        self.indexes
            .lock()
            .expect("index registry poisoned")
            .get(&(table.to_owned(), column.to_owned()))
            .cloned()
    }

    /// The index covering whatever column `text` reads, or `None` when the
    /// expression is computed, unqualified, or simply unindexed.
    ///
    /// Shared by the two places that need to know whether a `MEANS` gets a
    /// funnel: the physical planner, which builds one, and the rewrite rule,
    /// which orders the cheap predicates first.
    pub fn index_for_text(&self, text: &Expr, schema: &DFSchema) -> Option<Arc<dyn SemanticIndex>> {
        let column = column_behind_casts(text)?;
        let (table, field) = qualified_name(column, schema).ok()?;
        self.index_for(&table, &field)
    }

    /// Whether a semantic index covers `text` — the plan-time signal for
    /// "this predicate prunes before it pays".
    pub fn covers(&self, text: &Expr, schema: &DFSchema) -> bool {
        self.index_for_text(text, schema).is_some()
    }
}

/// The `(table, column)` a column reference names, as the index registry
/// keys them.
pub fn qualified_name(column: &Column, schema: &DFSchema) -> Result<(String, String)> {
    let (qualifier, field) = schema.qualified_field_from_column(column)?;
    let table = qualifier
        .ok_or_else(|| {
            DataFusionError::Plan(format!(
                "cannot tell which table `{column}` belongs to; qualify it as \
                 <table>.<column>"
            ))
        })?
        .table()
        .to_owned();
    Ok((table, field.name().clone()))
}

/// The column a text expression reads, seen through casts and aliases —
/// type coercion wraps string columns in `CAST(... AS Utf8)` for the
/// `means` UDF signature, and a cast between string types doesn't change
/// which document the text is (both stages hash the evaluated text, so the
/// index keys still line up). Anything else is a computed expression: no
/// index.
pub fn column_behind_casts(expr: &Expr) -> Option<&Column> {
    match expr {
        Expr::Column(column) => Some(column),
        Expr::Cast(cast) => column_behind_casts(&cast.expr),
        Expr::TryCast(cast) => column_behind_casts(&cast.expr),
        Expr::Alias(alias) => column_behind_casts(&alias.expr),
        _ => None,
    }
}
