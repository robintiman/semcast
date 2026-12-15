# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

semcast is a semantic SQL query engine: Apache DataFusion extended with
planner-integrated LLM operators (`MEANS`, `RELEVANCE TO`, `GROUP BY MEANING OF`,
`SEMANTIC DISTINCT ON`, `CAST(... AS <SemanticType>)`), served over the Postgres
wire protocol via pgwire. Single crate, Rust 2024 edition, MSRV 1.85.

`README.md` is the user-facing SQL reference and the roadmap; module doc comments
in `src/` carry the design rationale and are the best source when changing a
subsystem. Read the target module's `//!` header before editing it.

## Commands

```sh
cargo test                                  # full suite: mock model, no network
cargo test --test means                     # one integration test file
cargo test --test means -- name_of_test     # one test
cargo test --test live_ollama -- --ignored  # live, needs a running Ollama
cargo test --test live_voyage -- --ignored  # live, needs VOYAGE_API_KEY

cargo fmt --all --check                     # CI gate
cargo clippy --all-targets -- -D warnings   # CI gate
cargo run -- serve                          # start the server on 127.0.0.1:5433
cargo run --example meetings                # README walk-through against the mock
uv run --project eval eval/sembench.py      # SemBench against a local server; see eval/README.md
```

Building needs no system tools beyond Rust (CI still installs `protoc`, which
Lance needed, until `release.yml` is regenerated with `dist`). Live tests read `SEMCAST_OLLAMA_MODEL` (default
`qwen3.8:27b`), `ANTHROPIC_API_KEY`, `VOYAGE_API_KEY`, and `live_openai` reads
`SEMCAST_OPENAI_BASE_URL`, `SEMCAST_OPENAI_MODEL`, `OPENAI_API_KEY`.

Releases go through `./scripts/release.sh <version>` (try `--dry-run` first) — it
owns both the `Cargo.toml` bump and the tag so the two cannot disagree. Never bump
the version or push a `v*` tag by hand.

## Architecture

Every semantic operator travels the same five-stage path. Adding or changing one
means touching all five layers, one file each:

```
SQL text
  → src/sql/       parse (dialect or AST pass) → a marker scalar UDF
  → src/optimizer/ OptimizerRule rewrites the marker into an extension node
  → src/logical/   UserDefinedLogicalNodeCore, appears as LogicalPlan::Extension
  → src/physical/  ExtensionPlanner maps the node to an ExecutionPlan
  → execution      the only place model calls are spent
```

| Operator | sql/ | optimizer/ | logical/ | physical/ |
|---|---|---|---|---|
| `MEANS` (filter) | `dialect.rs`, `means_udf.rs` | `rewrite.rs` | `sem_filter.rs` | `verify.rs` + `index_scan.rs` |
| `MEANS` (label / `CASE`) | same | `rewrite.rs` → `classify.rs` | `sem_classify.rs` | `classify.rs` |
| `CONFIDENCE(… MEANS …)` | `confidence_udf.rs` | same (Filter/Sort lift in `rewrite.rs`) | `sem_classify.rs` (`YesProbability`) | `classify.rs` (`score_batch`) |
| Semantic column | `ddl.rs`, `statement.rs` (`ALTER TABLE … SEMANTIC`) | `semantic_column.rs` (analyzer rule: scan → `MEANS` projection) | — | — |
| `a MEANS b` (join) | `dialect.rs`, `match_udf.rs` | `rewrite.rs` (`rewrite_semantic_join`) | `sem_join.rs` | `join.rs` |
| `RELEVANCE TO` | `dialect.rs`, `rank.rs`, `rank_udf.rs` | `rank.rs` | `sem_rank.rs` | `rank.rs` |
| `GROUP BY MEANING OF` | `cluster.rs`, `cluster_udf.rs` | `cluster.rs` | `sem_cluster.rs` | `cluster.rs` |
| `sem_agg()` | `agg_udf.rs` | `aggregate.rs` (→ `ARRAY_AGG` + node) | `sem_aggregate.rs` | `aggregate.rs` |
| `SEMANTIC DISTINCT ON` | `distinct.rs`, `distinct_udf.rs` | `distinct.rs` | `sem_distinct.rs` | `distinct.rs` |
| `CAST`/`EXTRACT` typed | `typed.rs`, `extract_udf.rs` | `extract.rs` | `sem_extract.rs` | `extract.rs` |

Wiring lives in `SemcastContextBuilder::build` (`src/lib.rs`): registers the
optimizer rules, the marker UDFs, and `SemcastQueryPlanner`, and wraps the
session model (and any separate embedder or decider) in a `model::Scheduler` — one cap on
requests in flight for the session model, fallbacks included, and one each for a
separate embedder and decider, with identical in-flight requests merged. `enable_url_table()`
must stay the last call — it consumes and rebuilds the context. Remote
locations (`s3://`, `gs://`, Azure, `http(s)://`) resolve through
`storage::EnvObjectStores`, installed on the runtime env there: one store per
bucket, built from the environment on first use (`cloud` cargo feature,
default on). Credentials never come from SQL (`storage::refuse_credentials`).
`http(s)://` and instance-metadata credentials are off unless
`StoragePolicy` turns them on; the http store never connects to a
link-local or metadata address (`storage/guard.rs`: checked on resolved
addresses and every redirect).

### Two parse surfaces, and why `semcast::sql()` exists

`SemcastDialect` (`src/sql/dialect.rs`) handles *infix* syntax (`MEANS`,
`RELEVANCE TO`) by desugaring at parse time into marker UDF calls. Everything
statement-level has no dialect hook and is handled by `semcast::sql()` in
`src/lib.rs`, in order: `CREATE SEMANTIC ...` DDL interception, the `SEMANTIC`
keyword strip for `DISTINCT ON`, trailing `WITH RECALL` / `WITH SIMILARITY`,
`CAST(col AS Type).field` desugaring, relevance sort-direction defaulting, and
`MEANING OF ... AS label` binding.

Consequence: **`ctx.sql()` cannot parse semcast syntax** — always go through
`semcast::sql(&ctx, query)`. Plain SQL still works either way. Any new
statement-level clause belongs in that function, alphabetically after parsing but
before `statement_to_plan`.

### The decider

Closed questions (`MEANS` verify and labels, `CONFIDENCE`, calibration labels,
join pairs, relevance scores) go to `SemcastRuntime::decider()`: the decider
if the session has one (`with_decider`, `--decision-model`), else the session
model. The physical planner hands those operators `decider`, and the rest
(`CAST`, `MEANING OF` names, `sem_agg`) `model`; any code keying a `MEANS`
answer outside the planner must use `decider().id()`. Every request for a
closed question carries `CompletionRequest::decision`, the question in closed
form: a chat model ignores it, a decision model (`model/systemone.rs`)
answers only it, in the text the request's contract expects. Its question
wording is versioned in the provider's id (`DECISION_PROMPT_VERSION`).

### Session state

`SemcastRuntime` (`src/index/registry.rs`) is a `SessionConfig` extension holding
the completion model, the embedder (separate — Anthropic can't embed, Voyage can't
complete), the chunk store semantic indexes keep their vectors in
(`src/index/stored.rs`: SQLite with `--store`, memory otherwise), the `(table, column) → index` map, the semantic type
registry, the session's verdict store (for statements that read it without
planning a query, like `EXPLAIN REFRESH`) and the optional durable catalog
(`src/catalog.rs`). List prices for cost estimates live in
`src/model/pricing.rs`, dated by `PRICES_AS_OF`; update both together. Both the public API
and the physical planner reach it via
`state.config().get_extension::<SemcastRuntime>()`; that's the plumbing to reuse
rather than threading new parameters through.

### Semantic columns

`src/semantic_column.rs`: `ALTER TABLE t ADD SEMANTIC COLUMN` re-registers `t`
as a `SemanticColumnsTable`, whose schema adds a boolean per column; scanning
it directly is refused. `SemanticColumnsRule`, an analyzer rule (so it runs
before every optimizer rule), replaces its scan with a projection computing
each column as its `means()` marker, and pushes a `WHERE` over that
projection below it with the column replaced by the marker, so `WHERE angry`
is an ordinary `MEANS` filter. A `MemTable` check must look through the
wrapper (`catalog::is_memory_table`).

`src/semantic_view.rs`: `[EXPLAIN] REFRESH SEMANTIC VIEW v` on any view.
`REFRESH` reads the view to the end; `EXPLAIN REFRESH` lists the view's
questions (`semantic_view::questions`, from its optimized plan) and quotes
each over its column (`quote`, shared with semantic columns), asking nothing.

### SemIR

`src/semir/` is the redesign's semantic IR, built over DataFusion's resolved
plan (DataFusion keeps the SQL front end). Every semantic question is an
`ASK(input, instruction, type)`: its `expr_id` names the question (normalized
instruction, type, model, prompt version, not the input), and its answer key
adds a digest of the input text, which is the verdict store's row key. On it:
`MEANS` (`AskType::Bool`), typed extraction (`AskType::Typed`, one
`ASK` per generation unit, each field stored under `typed_answer_key`) and
`RELEVANCE TO` (`AskType::Score`, a 0–1 score; an index only picks
candidates, and rows it doesn't cover are scored on full text).
`MEANING OF` and `SEMANTIC DISTINCT ON` read document vectors (`EMBED`,
`physical/doc_vectors.rs`): an index's own, and `SemanticIndex::vectors_of`
for the rest, built the same way; a group's name is `AskType::Label`, keyed
by its members (`answer_key_of_digest`); so is a `sem_agg` answer
(`AskType::Text`, `aggregate_answer_key`; partials apart and keyed by the
char budget, whole answers not). A semantic join's pair answer is
`AskType::Bool` keyed by the ordered pair (`pair_answer_key`, prompt version
`match-v1`). Every answer key is built in
`src/semir/`.

### The funnel

For `MEANS`, `SemcastExtensionPlanner` (`src/physical/planner.rs`) builds
`StoreLookupExec → IndexScanExec → VerifyExec` when a semantic index covers the
column, and `StoreLookupExec → VerifyExec` otherwise (correct, full price).
`StoreLookupExec` (`src/physical/store_lookup.rs`) reads the store once per
batch (`SemanticCache::get_many`) and records every stored full-text verdict in
`StoreEvidence`; each later stage decides those rows by it (no pruning of a
known match, no call for any known row). It drops nothing itself, so a
calibrating stage samples the same rows every run and finds its labels stored;
calibration labels are recorded into the same evidence as they land.

The index scan and verify also share a planning-time `ChunkEvidence` channel: the scan fills it with each surviving
document's top chunks, verify reads it per row, keyed by `doc_hash` so it survives
repartitioning. Verify reads that evidence only under `WITH RECALL`, which
calibrates the scan's threshold at execution time (`src/optimizer/calibrate.rs`)
by labeling a sample and measures what chunks lose; plain `MEANS` verifies on
full text.

With no index but a scorer (`SemcastContextBuilder::with_scorer`, a second
chat model) and `WITH RECALL`, the planner builds `ScoreScanExec → VerifyExec`
instead (`src/physical/score_scan.rs`): the scorer's P("yes") per row,
thresholded at a floor calibrated the same way. Both calibrating stages draw
and label their sample through `src/physical/sample.rs`, so they share labels
through the verdict cache.

The funnel is assembled in the physical planner. `src/optimizer/funnel.rs::derive_funnel`
prices it for `EXPLAIN` (expected verify calls, labels, list-price cost) from the
plan's row estimate and the store's history for that filter; it decides nothing.

### Invariants worth not breaking

- `index::doc_hash` (FNV-1a) and `cache::stable_digest` (BLAKE3, 128-bit) must
  never change: index and cache entries outlive the process, and golden tests
  pin both. So must SemIR's `normalize_instruction`, `question_id` (the
  `expr_id`) and `answer_key` (`src/semir/`), and the store's `row_key`: a
  `MEANS` condition is normalized where it enters (`destructure_means`) and
  every key is built from it, so stored answers keep matching.
  `DefaultHasher` is only stable within one binary and must not key anything
  durable. Stored vectors are keyed by `ModelProvider::embed_id` (the
  embedder, not the chat model); a provider wrapping another must forward it
  and `embed_queries`, or the defaults silently stand in. Voyage document
  vectors are keyed `voyage/<model>@document` (embedded with `input_type`);
  an index saved under the bare id is rebuilt on restore.
- Cache keys carry a prompt version (`MEANS_PROMPT_VERSION`,
  `EXTRACT_PROMPT_VERSION`, `SemanticType::version`). Change a synthesized prompt
  and bump its constant, so stale verdicts are invalidated honestly.
- A `MEANS` verdict is cached as `"yes"`/`"no"` under field `means`; the
  model's P("yes") for it, when the provider reports logprobs, goes in a
  separate entry (`verify::cache_verdict`, field `means.yes_probability`,
  value `"yes 0.97"`), so older builds never misread a verdict; read it back
  with `verify::cached_score`, which refuses a probability measured with a
  different verdict; an `"<verdict> unscored"` entry settles a row whose
  stored verdict differs from the answer that came with a probability, so
  `CONFIDENCE()` doesn't re-ask it. Operators count `model_calls` as requests are
  sent and `model_calls_merged` once answers show which the scheduler merged;
  `progress.rs` reports the difference.
- Rows fail, queries don't: a row the model errors on is excluded from a
  filter (counted in `rows_dropped`) or falls through to `ELSE` in a `CASE`,
  rather than failing the statement — until more than the max error ratio of
  the rows one operator asked fail (`physical/errors.rs`: an outage fails
  loudly). An operator that asks the model records into its `ErrorTally`. A
  failed calibration label stays in the sample, assumed a lost match
  wherever the floor would prune it.
  The exception is `SemcastError::BudgetExceeded` (`WITH MAX_CALLS` /
  `WITH MAX_COST`, `src/model/cap.rs`): an operator that swallows row
  errors must re-raise it (`cap::budget_error`) before recording its
  `ErrorTally`, or a capped statement returns a silently short result. A
  new model holder in the physical planner must charge the statement's
  `CallBudget` (`charge`).
- An index gap degrades, never drops: unindexed documents pass the index
  pre-filter through to full-text verify (a scorer floor calibrated under
  `WITH RECALL` may still prune them, inside its certificate); rank scores
  them on full text; `MEANING OF` and `SEMANTIC DISTINCT` embed them for the
  query (`physical/doc_vectors.rs`), and if that fails, leave them ungrouped
  or dedupe them by exact match. Never silently discard rows the index
  hasn't seen.
- `UPDATE`/`DELETE` with a `MEANS`, `CONFIDENCE()` or correlated subquery
  predicate is refused (`lib.rs::reject_semantic_dml`): DataFusion hands a
  table only conditions on its columns, so the statement would touch every
  row. An uncorrelated subquery is run first and its answer written in as
  literals, and a condition naming no column is settled before the table
  sees it (`sql/dml.rs`). `UPDATE … FROM` and `MERGE` are run there too,
  rewriting the target through its own provider.
- A new statement that defines or drops something durable must also save
  or forget it in the catalog (`catalog::execute_ddl` for planned DDL, a
  `Change` in the semantic-DDL branch of `run_sql`), or it silently vanishes
  on restart. Save what the statement did, not what it said: compare the name
  before and after it runs.
- A marker works wherever an expression does in a single-input step: a plain
  `AND` condition of a `WHERE` filters (index, scorer, `WITH RECALL`); anywhere
  else (`NOT`, `OR`, `GROUP BY`, aggregate and window arguments, `ORDER BY`)
  it is lifted into a `SemClassify` column below the step
  (`rewrite.rs::lift_below`, `rewrite_lifted_filter`), one call per row
  reaching it, shown by `EXPLAIN`. A `MEANS` comparing a column of each side
  of an inner join is the join (`SemJoin`); any other JOIN condition that must
  stay in the join, `UPDATE`/`DELETE`, and a
  marker reading another marker's output are plan-time errors. A label over
  NULL text is NULL, not `false`. `tests/binder_coverage.rs` measures the
  share of `tests/corpus/means.sql` that binds (the phase 2 gate, ≥90%).

### Server

`src/server/` is the pgwire frontend. `router.rs` splits the simple-protocol
statement string and answers client handshake chatter (`SET`, `BEGIN`,
`SHOW transaction_isolation`) with canned responses — the `SessionContext` is
shared across connections, so `SET` must never reach it. `pg_catalog.rs` is
the shim dbt-postgres introspects through (five views over
`information_schema`, never saved); dbt's other needs are `sql/rename.rs`
(`ALTER TABLE … RENAME`, applied by `catalog::rename_relation`) and
`sql/compat.rs` (`CREATE TEMPORARY TABLE`). `engine.rs` executes a
statement into memory or Parquet, decoupled from the wire. `progress.rs` walks the
running physical plan's `ExecutionPlan::metrics()` to emit funnel NOTICE lines —
it reads metrics only, no hooks inside operators, so a new operator becomes
visible by exposing counters. `extended.rs` is the extended protocol: bound
values are written into the text as checked literals (`params.rs`) and the
statement then takes the simple path, so semantic syntax and cache keys
never see a `$n`; Describe plans without executing (`crate::plan`).
`pg_catalog.rs` installs `datafusion-pg-catalog` and routes catalog queries
through its Postgres compatibility parser. `jobs/` implements `SUBMIT`, the `semcast_jobs`
table, and `job_result()`.

## Testing conventions

Integration tests in `tests/` run against `MockModel` (`src/model/mock.rs`):
deterministic, free, offline — answers "yes" when the input contains a configured
substring, embeds by byte histogram, and can serve typed extraction via a JSON
responder. It also counts calls, which is how tests assert the funnel actually
pruned rather than just returned the right rows. Assert on call counts, not only
on result sets.

Live tests are `#[ignore]`d with a reason string and follow the `live_ollama.rs`
convention (env-var model override, doc comment showing the exact command).

Logging: `semcast::telemetry::init()` is idempotent; `RUST_LOG=semcast=debug`
(the default filter) prints prompts and responses, `semcast=info` prints the
optimised plan and stage boundaries only.
