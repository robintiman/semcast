<!-- PROJECT LOGO -->
<br />
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/semcast-logo-dark.svg">
    <img alt="sem::cast" src="assets/semcast-logo.svg" width="240">
  </picture>
</div>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-query-dark.svg">
    <img alt="SELECT * FROM meetings WHERE transcript MEANS 'discussed the launch of feature X';" src="assets/hero-query.svg" width="720">
  </picture>
</div>

<div align="center">
  <p align="center">
    A semantic SQL query engine you connect to with a Postgres client.
    <br />
    <br />
    <a href="https://github.com/robintiman/semcast/issues/new?labels=bug">Report Bug</a>
    &middot;
    <a href="https://github.com/robintiman/semcast/issues/new?labels=enhancement">Request Feature</a>
  </p>
</div>

## About

Semcast is a semantic SQL query engine served over the Postgres wire
protocol. It adds meaning to SQL: filter text by what it says, extract
typed fields from it, index it by similarity.

## Getting Started

### Prerequisites

Pick a provider:

* **Ollama** (default, local, free) — `ollama pull qwen3.8:27b` plus
  `nomic-embed-text`. Completions and embeddings, no API key. The default
  model is 17 GB and wants about 24 GB of memory at the default 32k context;
  on a smaller machine pass `--model gemma4:e4b`.
* **Anthropic** — `export ANTHROPIC_API_KEY=...`; defaults to `claude-haiku-5-5`, the right
  tier for one-word verify calls. No embeddings, so pair with Ollama or Voyage
  to index. Select with `--provider anthropic`.
* **Voyage** — `export VOYAGE_API_KEY=...`; hosted embeddings for the semantic
  index. Select with `--embed-provider voyage`.
* **OpenAI-compatible** (OpenAI, Azure, vLLM, llama.cpp, LiteLLM, Bedrock,
  Vertex) — `--provider openai --model <name>`, plus `--openai-base-url` for
  anything but OpenAI. Key in `OPENAI_API_KEY` (optional for a local server).
  Embeds with `--embed-provider openai --openai-embed-model <name>`.

### Installation

Prebuilt binary (Linux x86_64, macOS Apple Silicon), no Rust toolchain needed:

```sh
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/robintiman/semcast/releases/latest/download/semcast-installer.sh | sh
```

Or download a tarball from the
[latest release](https://github.com/robintiman/semcast/releases/latest).
Then start the server and connect with a Postgres client:

```sh
semcast serve                                                 # fully local (Ollama)
semcast serve --provider anthropic --embed-provider voyage    # hosted
psql -h 127.0.0.1 -p 5433
```

Simple and extended query protocols, text and binary results, and a
`pg_catalog` for introspection (`psql \d`, JDBC metadata, dbt's relation
cache). Prepared statements bind `$n` anywhere, semantic operands included:

```sql
SELECT id FROM meetings WHERE transcript MEANS $1 WITH RECALL $2
```

A bound value is planned as the literal it stands for, so it shares cached
verdicts with the same query typed out. Tested with `psql`, psycopg 3,
asyncpg and tokio-postgres; pgJDBC, DBeaver and Grafana are not yet.

Build from source:

```sh
git clone https://github.com/robintiman/semcast && cd semcast
cargo run -- serve                                 # build and start the server
cargo test                                         # full suite, no network
cargo test --test live_ollama -- --ignored         # end-to-end against local Ollama
```

### Configuration

Flags of `semcast serve`:

| Flag | Default | |
|------|---------|---|
| `--host` | `127.0.0.1` | listen address |
| `--port` | `5433` | leaves a local Postgres on 5432 alone |
| `--provider` | `ollama` | completions: `ollama`, `anthropic`, `openai`, or `replay` (answers `MEANS` from an earlier run's store, for evals; see [`eval/README.md`](eval/README.md#replay)) |
| `--model` | per provider | `qwen3.8:27b` (Ollama), `claude-haiku-5-5` (Anthropic); required with `openai`, and with `replay`: the recorded model's id |
| `--fallback-model` | none | `<provider>:<model>` (`ollama:gemma4:e4b`, `anthropic:claude-haiku-5-5`, `openai:<model>`), repeatable: answers rows the model before it failed on, for the session model and the decider. Changes the verdict cache key |
| `--scorer-model` | off | small model that pre-filters an unindexed `MEANS` under [`WITH RECALL`](#with-recall); must report logprobs |
| `--scorer-provider` | `ollama` | serves `--scorer-model`: `ollama` or `openai` |
| `--decision-model` | off | model for closed questions; see [Decision models](#decision-models) |
| `--decision-provider` | `systemone` | serves `--decision-model`: `systemone` (a decision model behind `/v1/systemone`), or a chat model via `ollama`, `openai` or `anthropic` |
| `--decision-url` | `--ollama-url` | root URL of the `/v1/systemone` server (Ollama, llama.cpp's `llama-server`) |
| `--decision-max-bytes` | `49152` | longest text a `systemone` decision model is asked about; a longer one fails its row (see [Failed rows](#failed-rows)), never cut |
| `--embed-provider` | `ollama` | embeddings: `ollama`, `voyage`, or `openai` |
| `--embed-model` | `nomic-embed-text` | Ollama embedding model |
| `--voyage-model` | `voyage-4-large` | Voyage embedding model; documents and queries are embedded with their `input_type`. Indexes saved by v0.5 or earlier are rebuilt once on restore |
| `--openai-base-url` | `https://api.openai.com/v1` | any OpenAI-compatible API; Azure: `https://<resource>.openai.azure.com/openai/v1`. Its host and path (less a trailing `/v1`) are part of the cached model id |
| `--openai-auth-header` | `Authorization` | header for `OPENAI_API_KEY`: bearer token, or the raw key in any other header (Azure: `api-key`) |
| `--openai-embed-model` | — | required with `--embed-provider openai` |
| `--ollama-url` | `http://localhost:11434` | |
| `--ollama-num-ctx` | `32768` | context Ollama is asked for, in tokens; a longer input fails its row instead of being silently truncated. Raise it for long documents (memory grows with it) |
| `--agg-char-budget` | from `--ollama-num-ctx`, else `48000` | characters one [`sem_agg`](#sem_agg) call reads; bigger groups are map-reduced |
| `--store` | memory only | SQLite file; see [Persistence](#persistence) |
| `--jobs-dir` | temp dir | batch job state and results |
| `--max-in-flight` | `8` | model requests in flight across all queries; a separate embedder gets its own cap; identical requests are sent once |
| `--max-join-pairs` | `10000` | a [semantic join](#semantic-join) asks every pair up to this many; beyond, top-k by embedding |
| `--max-concurrent-jobs` | `4` | `SUBMIT`ted jobs running at once |
| `--max-error-ratio` | `0.5` | see [Failed rows](#failed-rows) |
| `--replay-store`, `--replay-log` | off | with `--provider replay`: the recorded store (pass a copy; `--model` is its model id, e.g. `ollama/gemma4:e4b`), and a JSON line per request |
| `--allow-http-locations` | off | allow `http(s)://` locations; see [Ingest](#examples) |
| `--instance-metadata-credentials` | off | read cloud credentials from the VM's metadata service |

### Decision models

Closed questions (`MEANS` filters and labels, `CONFIDENCE()`, calibration
labels, join pairs, `RELEVANCE TO` scores) can go to a second model, the
decider; the session model keeps `CAST`, `MEANING OF` names and `sem_agg`.
The decider may be any chat model, or a decision model (Span-02, d3, openjev)
served at `/v1/systemone`, which picks among fixed answers instead of
generating them and asks a row's `CASE` conditions in one call:

```sh
ollama pull d3
semcast serve --decision-model d3
```

Answers are stored under the model that gave them, so changing the decider
asks again. `EXPLAIN` shows it as `model=`.

### Persistence

Set `--store semcast.db` to keep state across restarts:

* **Verdicts.** One paid for once is free after the restart.
* **Definitions.** Databases, schemas, external tables, views, semantic types,
  semantic indexes and semantic columns come back.
* **Indexes** come back without re-embedding: their vectors are kept in the
  same file, keyed by the embedding model, so changing `--model` keeps them
  and changing `--embed-model` needs a new `CREATE SEMANTIC INDEX`. An index
  saved by v0.4.1 or earlier, which keyed them by the chat model, is rebuilt
  once on restore. Set `--jobs-dir` to a directory that outlives the temp dir to
  keep job results too.
* **Not kept:** in-memory tables (`CREATE TABLE ... AS`) and the views and
  indexes over them.

A view must read files by absolute path (`FROM '/data/t.csv'`) or through an
external table. A definition that fails to restore, such as a table whose file
is gone or a view whose table was dropped, is logged and kept until the name
is defined again or dropped (`DROP ... IF EXISTS`).

## Usage

### SQL reference

Everything semcast adds to SQL. All other SQL is DataFusion, unchanged: see
[DataFusion's SQL reference](https://datafusion.apache.org/user-guide/sql/index.html).

#### `MEANS`

```sql
<text_column> MEANS '<natural-language condition>'
```

True when a model reading the text would say the condition holds. As a
top-level `AND` conjunct of `WHERE` it filters, and only there can it prune
(index, scorer, `WITH RECALL`). Other predicates in the same `WHERE` run
first, so the model only sees their survivors.

```sql
SELECT meeting_id, title FROM meetings
WHERE held_at >= CAST('2026-01-01' AS TIMESTAMP)
  AND transcript MEANS 'discussed the launch of offline sync in Atlas';
```

A question asked before is answered from the store first: every row whose
verdict is stored skips the model, a stored match is never pruned by the index,
and a stored full-text answer beats the excerpt-based check an index under
`WITH RECALL` would otherwise run. `EXPLAIN` shows the lookup (`StoreLookupExec: ask=…`), and the progress
notice says how many rows the store answered.

`EXPLAIN` also prices each `MEANS` filter before it runs: on its verify line,
`expect, before stored answers, ~N verify calls (P% reach verify, from
history) + L labels, session model ~$X at list price`. The share reaching
verify comes from the filter's last calibration on that column; with no
history it is the ceiling, every row. It can't know which rows the store
already holds, so a repeat query usually costs less. An index with a scorer
shows verify-equivalent calls (scorer calls weighted in), and only the
session model is priced.

Several `MEANS` in one `WHERE` are ordered by what they cost, not by the order
you wrote them: one whose column has a semantic index prunes for free, so it
runs before one that pays for every row. Among the rest, the store remembers
how often each condition matched and how long its texts were, so the one that
drops the most rows per call runs first. With no history, written order
stands. History grows as queries run, so `EXPLAIN` shows the order a query
would use now, and a later run may choose another.

Several over the *same* column are asked in **one call per row** instead of one
call per predicate per surviving row — the same fusion a `CASE` gets. An
indexed column keeps its stack instead, since pruning rows beats a floor of one
call each. Fused verdicts are cached under their own key, so a query that fuses
does not reuse verdicts cached by a single-condition query.

Under a `LIMIT` with no `ORDER BY`, a single `MEANS` filter stops asking once
it has the rows: each partition asks twice the limit plus any offset (at least
32 rows), then twice as many each round until enough match. `ORDER BY … LIMIT`
still asks every row, since the top row can be any of them, and so does a
`MEANS` fused with another `MEANS` or under `NOT`, `OR` or `CONFIDENCE()`.

`MEANS` also works anywhere else an expression does: under `NOT` or `OR`, as a
`GROUP BY` key, inside an aggregate or window function. There it can't prune,
so every row reaching it is asked; `EXPLAIN` shows the cost. In
`a OR x MEANS '…'`, rows `a` already matches skip the model. Text that is NULL
has no verdict (NULL, as with `LIKE`), so `NOT` doesn't keep it.

```sql
SELECT id FROM tickets
WHERE priority = 'urgent' OR body MEANS 'threatens to cancel';

SELECT CASE WHEN body MEANS 'customer is angry' THEN 'angry' ELSE 'calm' END
         AS mood, count(*)
FROM tickets GROUP BY 1;
```

Refused, because the `MEANS` would have to stay inside a join — compute it as
a column in a subquery first:

* on the kept side of an outer join's `ON` (`t` in
  `t LEFT JOIN c ON … AND t.body MEANS …`);
* inside a correlated subquery (`EXISTS`, `IN`) that reads the outer query's
  columns or shares an `OR` with the correlation.

`UPDATE` and `DELETE` refuse `MEANS`, `CONFIDENCE()` and subqueries in their
`WHERE` (DataFusion would apply them to every row). Keep the other rows
instead:

```sql
CREATE TABLE open_tickets AS SELECT * FROM tickets
WHERE id NOT IN (SELECT id FROM tickets WHERE body MEANS 'resolved');
```

#### Failed rows

A row the model fails on (an error, an unreadable answer) is dropped from a
filter, falls to `ELSE`, or gets NULL. But once one operator has asked 10 rows
and more than the max error ratio of them failed, the statement fails with the
operator, the counts and the first error, so an outage isn't an empty result.

```sql
SELECT id FROM tickets WHERE body MEANS 'angry' WITH MAX_ERROR_RATIO 0.1;
```

Default `0.5` (`--max-error-ratio`); `0` fails on any failure, `1` never.
DDL (`CREATE TABLE AS`) takes only the server's. A join counts pairs, `sem_agg`
calls. A `MAX_CALLS`/`MAX_COST` stop is not a failed row: it always fails the
statement.

#### `CREATE SEMANTIC INDEX`

```sql
CREATE SEMANTIC INDEX ON <table>(<column>);
REFRESH SEMANTIC INDEX ON <table>(<column>);
```

Chunks each value, embeds the chunks, keeps the vectors in the store (or in
memory without `--store`), and gives `MEANS`
a cheap stage: one embedding call per query prunes non-candidates by vector
similarity, and the verify model reads only the survivors. Under `WITH
RECALL` it may read each survivor's top-3 chunks instead of the whole
document (see below). Optional, but highly recommended: without one,
`MEANS` asks about every row, `RELEVANCE TO` scores every row, and `GROUP BY
MEANING OF` and `SEMANTIC DISTINCT ON` embed the column at query time.

After a load, `REFRESH` embeds only new text, forgets text gone from the
column, and returns `added`, `removed`. Rows not yet indexed still reach the
model. No `DROP` yet.

#### `MEANS` in a `SELECT` list

```sql
<text_column> MEANS '<condition>'                    -- a boolean column
CASE WHEN <text_column> MEANS '<condition>' THEN ... -- a label
```

The same operator, used to label rather than to filter. Every condition over
one column is fused into **one model call per row**, so a three-branch `CASE`
costs what a one-branch one does. `CASE` semantics are unchanged:
first-match-wins, `ELSE`, and a failed row falls through instead of failing the
query.

Ordinary `WHEN` conditions before the first `MEANS` branch run first — rows
they already claimed cost nothing.

```sql
SELECT id, CASE WHEN status = 'closed'             THEN 'archived'
                WHEN body MEANS 'customer is angry' THEN 'escalate'
                WHEN body MEANS 'asks about pricing' THEN 'sales'
                ELSE 'other' END AS route
FROM tickets;

SELECT id, body MEANS 'customer is angry' AS is_angry FROM tickets;
```

Each column answers exactly what the same `MEANS` answers in a `WHERE`, so
verdicts are shared: filter first and label after, and the labelling is free.
No index is used — labelling every row prunes nothing.

#### `CONFIDENCE()`

```sql
CONFIDENCE(<text_column> MEANS '<condition>')   -- a DOUBLE in [0, 1]
```

The model's probability that the `MEANS` holds, read from its yes/no answer.
Goes wherever `MEANS` does. One model call per row,
never fused, and shared with the same `MEANS` in a `WHERE`: whichever runs
first pays.

```sql
SELECT id, CONFIDENCE(body MEANS 'customer is angry') AS anger
FROM tickets
WHERE CONFIDENCE(body MEANS 'customer is angry') > 0.8
ORDER BY anger DESC;
```

NULL when the text is NULL, the call fails, or the provider reports no
probabilities (Ollama does; Anthropic and OpenAI's reasoning models don't). `ORDER BY … DESC` puts NULLs
first; add `NULLS LAST`. Not to be confused with `WITH CONFIDENCE`, which
qualifies a recall target.

#### Semantic columns

```sql
ALTER TABLE <table> ADD SEMANTIC COLUMN <name> AS (<text_column> MEANS '<condition>');
ALTER TABLE <table> DROP SEMANTIC COLUMN [IF EXISTS] <name>;
REFRESH SEMANTIC COLUMN <table>(<name>);
EXPLAIN REFRESH SEMANTIC COLUMN <table>(<name>);
```

A named `MEANS`, read like any column. Nothing is stored in the table: reading
the column asks the question for every row that has no stored answer yet, and
the answers are kept, so the second read is free. It is the same question as
the `MEANS` it names — `WHERE angry` plans exactly like
`WHERE body MEANS 'the customer is angry'`, index and all, and either pays for
the other. `REFRESH` pays ahead of time, for every row.

```sql
ALTER TABLE tickets ADD SEMANTIC COLUMN angry AS (body MEANS 'the customer is angry');
SELECT id, angry FROM tickets;
SELECT count(*) FROM tickets WHERE angry;
```

`EXPLAIN REFRESH` shows the bill before you pay it, asking the model nothing:
rows, distinct texts, how many the store already answers, how many would be
asked, the estimated tokens, and the estimated cost at the model's list price
(NULL for a model semcast has no price for; $0 for Ollama or an OpenAI-compatible server on localhost; a fallback chain at
its first model's price). Estimates: four characters a token, each answer at
its output cap (an upper bound), list prices as of `prices_as_of`, no batch or
cache discounts. A text that repeats within a batch is asked once.

Saved with `--store` on a saved table, and dropped with its table. Writes go
to the table underneath: `INSERT` names its columns (`INSERT INTO tickets (id,
body) ...`), since a semantic column has no value to give; `UPDATE` can't set
one; and `DELETE`/`UPDATE` can't filter on one, as they can't on `MEANS`.

#### Refreshing a view

```sql
REFRESH SEMANTIC VIEW <view>;
EXPLAIN REFRESH SEMANTIC VIEW <view>;
```

Any view that asks a semantic question can be paid for ahead of time, so a
dashboard reading it gets stored answers. `REFRESH` reads the view to the
end, asking what the store hasn't answered; the next read of the same rows
asks nothing.

```sql
CREATE VIEW angry AS SELECT id FROM tickets WHERE body MEANS 'the customer is angry';
EXPLAIN REFRESH SEMANTIC VIEW angry;
REFRESH SEMANTIC VIEW angry;
```

`EXPLAIN REFRESH` asks nothing and returns one row per question the view
asks (`MEANS`, a `CASE` label, `CONFIDENCE`), with the column it reads and
the same counts and estimates as a semantic column's. It is an upper bound:
it counts every text of that column, as if no filter came before the
question, so after a refresh `to_ask` stays above zero by the texts that
filter skipped. A question over a computed expression shows NULL counts, as
do `RELEVANCE TO`, `MEANING OF`, `SEMANTIC DISTINCT ON` and `CAST`, whose cost
isn't one yes/no per text; they are listed, and a refresh pays for them.

#### `WITH RECALL`

```sql
<statement> WITH RECALL <fraction>
```

Requires a `MEANS`. Calibrates the index-pruning
threshold instead of guessing it. The scan labels a sample of surviving rows and sets the floor so
the given fraction of true matches survive. Without it, thresholds are best-effort.

The labels also train a small classifier over vectors the index already
holds, and the scan thresholds its probability instead of raw similarity — no
extra embedding or model call. Too few labels, or all one class, and it falls
back to similarity.

The target covers the whole funnel, not just the floor. On an indexed column
verify reads each row's best chunks, so calibration also asks that chunked
question of every sampled match (one call each): a match it misses, or fails
on, counts as lost. If chunks lose too many matches to meet the target,
verify reads the full text for that query, and the progress notice says so.
Without `WITH RECALL` nothing measures that loss, so verify always reads the
full text.

The target is the statement's. With several `MEANS` filters that can lose
matches (an index or a scorer under each), each gets an equal share of the
allowed loss: `WITH RECALL 0.9` over two such filters asks 0.95 of each, and
`WITH CONFIDENCE` is split the same way. A filter verified on full text loses
nothing and takes no share. `EXPLAIN` shows each filter's share. Once every
such filter has been calibrated before, the shares follow how much each one
pruned at each recall level: the loss goes where giving up recall drops the
most rows, and a filter whose pruning barely changes keeps its full recall.
Under `WITH CONFIDENCE` the shares stay equal: the history is a point
estimate, and a certified floor is stricter. Because history grows, a
repeated query may split differently, and return different rows, than its
first run did, always within the target. A view
can't carry `WITH RECALL`; put it on the query that reads the view.

```sql
SELECT meeting_id FROM meetings
WHERE transcript MEANS 'discussed offline sync'
WITH RECALL 0.9;
```

No index on the column? Start the server with `--scorer-model <small
model>` and `WITH RECALL` uses it instead: the scorer reads every row and
gives its P("yes"), the main model labels a sample, and only rows above the
calibrated floor reach the main model. A row the scorer can't score is
verified anyway. Without `WITH RECALL` the scorer is never asked.

A column with both an index and a scorer gets one funnel: the index floor,
then the scorer's, chosen together on one sample. The pair that meets the
target at the least expected cost wins: a strong index may need no scorer,
and a weak one can let the scorer do the pruning. `EXPLAIN` shows `then
scorer=… (floors chosen jointly)`.

#### `WITH CONFIDENCE`

```sql
<statement> WITH RECALL <fraction> WITH CONFIDENCE <fraction>
```

Requires a `WITH RECALL`. Turns the target from a point estimate on the sample
into a bound certified for the population: the floor is the highest whose
exact (Clopper–Pearson) lower bound on recall clears the target. Recall only
falls as the floor rises, so picking the floor from the same sample needs no
correction; drawing more labels does, so each tranche is tested at a share
of the confidence. A certified target thresholds raw similarity: the learned
proxy halves the labels a bound can use, so it is tried only for an estimate,
and only when it ranks better than similarity on the labels it trains on.

Certifying costs more and prunes less — that is the trade. The sample grows a
tranche at a time until the bound clears, and if it never does, the funnel
widens to keep every match it can rather than reporting a number it cannot
defend. `EXPLAIN` says which promise a plan makes: *estimated* or *certified
at*.

`WITH RECALL 1 WITH CONFIDENCE …` is rejected — no finite sample proves that
every match survives. Ask for 0.99.

```sql
SELECT meeting_id FROM meetings
WHERE transcript MEANS 'discussed offline sync'
WITH RECALL 0.9 WITH CONFIDENCE 0.95;
```

A sample without a single match certifies nothing: the stage keeps labeling,
up to 256 rows, then prunes nothing.

#### `WITH MAX_CALLS`, `WITH MAX_COST`

```sql
<statement> WITH MAX_CALLS <n>
<statement> WITH MAX_COST '<$x>'
SET semcast.max_calls = <n>;        -- this connection's default
SET semcast.max_cost = '<$x>';      -- RESET to clear
```

Hard caps on what one statement sends to models: completions, scorer calls,
calibration labels and embeddings alike. Stored answers and requests merged
onto one in flight are free. A request past the cap fails the statement
(`budget exceeded: …`) instead of shortening its result; answers it paid for
stay stored, so a rerun resumes. Calls never pass the cap; cost may pass it by
the input-token estimate error of requests in flight. `MAX_COST` needs a list
price for the model, and refuses one without. `EXPLAIN` flags an estimate over
the cap; the progress NOTICE shows spend. Composes with the other clauses, in
any order; `SUBMIT` carries both. Caps `CREATE SEMANTIC INDEX` and `REFRESH
SEMANTIC VIEW/COLUMN` too, not yet `REFRESH SEMANTIC INDEX`. `DISCARD ALL`
clears the connection defaults.

```sql
SELECT id FROM tickets WHERE body MEANS 'the customer is angry'
WITH RECALL 0.9 WITH MAX_CALLS 500 WITH MAX_COST '$0.50';
```

#### `RELEVANCE TO`

```sql
ORDER BY <text_column> RELEVANCE TO '<natural-language query>' LIMIT <k>
relevance(<text_column>, '<natural-language query>')   -- the score, as a value
```

Orders rows by how well the text answers the query, best first: the model
scores each row 0–1. `LIMIT` is required.

With a semantic index, two stages: the index picks 4× `k` candidates (at
least 32) by similarity, then one model call each scores their best chunks.
Cost tracks `k`, not the table, and the result is an approximate top-`k`: an
indexed row the index didn't surface as a candidate can't win. A row added
after the index was built is scored on its full text, one call each, until
`REFRESH SEMANTIC INDEX`.

Without an index (or over a computed expression), every row is scored on its
full text: one model call per distinct text, an exact top-`k`.

A NULL text, or a row the model failed to score, gets a NULL score, which
sorts last unless the query says `NULLS FIRST`: ordered by the `RELEVANCE
TO`/`relevance()` itself, by a select-list alias of an expression over it,
or by such an alias from a subquery or CTE in the `FROM`. Ordering by
position (`ORDER BY 2`) or across a `UNION` takes SQL's default; write
`NULLS LAST` there. An index is found by table name: rank `FROM meetings`,
not `FROM meetings m … m.transcript`, or every row is scored on its full
text.

```sql
SELECT meeting_id, title FROM meetings
ORDER BY transcript RELEVANCE TO 'offline sync' LIMIT 10;

SELECT meeting_id, relevance(transcript, 'offline sync') AS score
FROM meetings ORDER BY score DESC LIMIT 10;
```

The two forms are the same plan; `relevance()` also makes the score a value
you can select. A bare `ORDER BY relevance(...)` sorts best-first — write
`ASC` for worst-first.

#### `GROUP BY MEANING OF`

```sql
GROUP BY MEANING OF <text_column> [FOR '<aspect>'] [INTO <k>] [AS <label>]
meaning_of(<text_column> [, <k>])   -- the label, as a value
```

Groups rows by what they are about, when you don't already know the
categories. Two stages: each document's vector (the mean of its chunks') is
clustered, then one model call per group reads its most central documents
and names it. Model cost tracks the number of groups, not rows.

A semantic index supplies the vectors it already paid for. Without one (or
over a computed column), the column is embedded the same way (the session's
embedder, default chunking), and the chunk vectors are stored, so the next
query reads them back. The groups match an index's built with those
defaults; an index changes the cost.

`FOR '<aspect>'` groups by one aspect of the text (what a company builds, not
how its post reads): each row's aspect is first extracted as a short phrase,
one model call per row, stored like any extraction, and the phrases are
clustered and named. A row that never mentions the aspect lands in the NULL
group.

`INTO k` fixes the group count; without it, semcast sweeps a few values and
keeps the best-separated. Clustering is seeded, so the same corpus always
gives the same groups. The operator blocks — which group a row belongs to is
a fact about the whole table.

```sql
SELECT topic, count(*) FROM meetings
GROUP BY MEANING OF transcript INTO 8 AS topic;
```
```
         topic                | count
------------------------------+-------
 Billing errors and refunds   |     3
 Offline sync launch timing   |     3
```

`AS` names the label column so the `SELECT` list can use it. Rows the index
hasn't seen are embedded for the query and join a group (if that embedding
fails, they get a NULL label and the NOTICE says so); a NULL text gets a NULL
label rather than disappearing. Use `ONEOF` on a
[semantic type](#create-semantic-type) instead when you already know the
categories — it's one call per row.

#### `sem_agg()`

```sql
sem_agg(<text>, '<instruction>')   -- an aggregate, Utf8
```

One model call per group reads its texts and follows the instruction. Works
with any `GROUP BY` (including `MEANING OF`), beside `COUNT`/`SUM`, or with
none (whole table, one row).

```sql
SELECT product, count(*), sem_agg(complaint, 'the top complaint')
FROM tickets GROUP BY product;
```

Answers are stored by the group's set of texts: rerunning is free, row order
doesn't matter, a new row re-asks only its group. NULL texts are skipped; a
group without text, or whose call fails, is NULL. A group over the character
budget (`--agg-char-budget`; from `--ollama-num-ctx` with Ollama, else
48000) is map-reduced: stored partial answers per part, then one call
combining them, so appending to a big group re-asks one part. Changing the
budget re-asks no stored group. `DISTINCT`, `FILTER (WHERE …)`, `HAVING`
and `ROLLUP` work; `ORDER BY` inside the call and `OVER (...)` are refused
(a group is an unordered set).

#### `SEMANTIC DISTINCT ON`

```sql
SELECT SEMANTIC DISTINCT ON (<text_column>) ... [WITH SIMILARITY <fraction>]
```

Collapses rows that say the same thing. The cheapest thing semcast does —
**no model calls at all**: document vectors say how alike two documents are,
and "duplicate" is a threshold on that.

`WITH SIMILARITY` sets that threshold, defaulting to `0.9`. Higher is
stricter. Otherwise this is Postgres's `DISTINCT ON`: one row survives per
group, and `ORDER BY` decides which.

```sql
SELECT SEMANTIC DISTINCT ON (body) id, body FROM notes
WITH SIMILARITY 0.8;
```
```
 id |                     body
----+----------------------------------------------
  1 | my refund has still not arrived
  4 | the product launch slipped to the fourth quarter
  5 | an outage took the dashboard down for an hour
```

With a semantic index, the vectors it paid for are read back; without one
(or over a computed column), the column is embedded the way an index would
be, and the chunk vectors are stored for the next query; if the embedder
fails, the query fails. Rows an index hasn't seen are embedded for the query
too; if that fails, they fall back to exact-match dedupe rather than being
collapsed on a guess — duplicates stay in, never data out.

#### Semantic join

```sql
JOIN <t> ON <a.text> MEANS <b.text> [FOR '<relation>'] [AT MOST <n>]
```

An inner join a model decides: one yes/no call per candidate pair. Without
`FOR`, the relation is "A and B refer to the same entity".

| Candidates | When |
|---|---|
| every pair | distinct pairs ≤ `--max-join-pairs` (10000) |
| each left text's `n` nearest right texts, by embedding | `AT MOST n`, or over the guard (`n` = 5) |
| refused | over the guard with no embedder, or texts without a vector would exceed it |

- Vectors: a semantic index on either column, else the session embedder.
- Equality keys (`ON a.k = b.k AND …`) partition both sides first:
  candidates, the guard and top-k all count within key groups.
- Other `ON` conditions drop pairs before any call.
- The pair is ordered (`a`, then `b`); answers are stored, so a repeat is free.
- A failed or NULL pair is no match. `EXPLAIN` shows the mode and calls.

```sql
SELECT c.id, v.vid FROM companies c
JOIN vendors v ON c.name MEANS v.vname AT MOST 3;
```

#### `CREATE SEMANTIC TYPE`

```sql
CREATE SEMANTIC TYPE <Name> AS (
  <field> <type> '<doc line>',
  ...,
  TOGETHER ( <field> <type> '<doc>', <field> <type> '<doc>' )
);
```

Names a recurring extraction: fields, types, one doc line each (required).
semcast synthesizes the prompt and constrains decoding.

| Field type | Meaning |
|------------|---------|
| `TEXT` | prose |
| `INT`, `BOOL` | plain values |
| `REAL` | number; `CHECK (a..b)` validates at decode time |
| `ONEOF(a, b, c)` | closed category; `GROUP BY`-able |
| `LEVEL(a, b, c)` | ordered low→high |
| `T[]` | list of any of the above |

Fields are extracted independently. `TOGETHER` groups (two or more fields) are generated in
one shot, never pruned apart.

`CREATE OR REPLACE SEMANTIC TYPE` redefines a type; stored answers for unchanged fields
stay valid. `CREATE SEMANTIC TYPE IF NOT EXISTS` keeps an existing one. Views reading the type are
re-planned against the new definition; one it breaks refuses the replace. A query already
running when the type is replaced may fail on a field the new definition drops, or briefly
not find a view being re-planned; a prepared statement reading the type must be prepared again.
A view is re-planned from its text, as on a restart: one over a view redefined since reads the
new definition (one over a table made again, external or not, keeps its old plan). Remove one with `DROP SEMANTIC TYPE [IF EXISTS] <Name>`.

#### `CAST` and `EXTRACT`

```sql
CAST(<text_column> AS <SemanticType>)          -- all fields, as a struct
CAST(<text_column> AS <SemanticType>).<field>  -- one field
EXTRACT(<field> <type> '<doc>' FROM <text_column>)  -- one-off, no type needed
```

Run the extraction a semantic type describes; `EXTRACT` inlines a single
field without declaring a type first. Allowed in the `SELECT` list only.
Standard `EXTRACT(YEAR FROM ts)` is untouched.

Both work in the `SELECT` list, `WHERE`, `HAVING` and `GROUP BY` (not as a `ROLLUP`/`CUBE`
key); to join or sort on an extracted field, or compare it with a subquery (`IN`, `EXISTS`) or
another table's column, extract it in a subquery. A `HAVING`, or an outer `WHERE`, on a grouped
extracted key filters before grouping, as a `WHERE` does. Each clause extracts on
its own, so filtering on one field and selecting another costs a call per row for each. A row
the model fails on reads NULL in the `SELECT` list and groups with NULL, but in a `WHERE` a
condition on its fields is unknown, as a failed `MEANS` is: the row passes only if another `OR`
branch holds; a field the model answered stands even where another failed, and a field the
`WHERE` reads failing on more than the error ratio of the rows fails the statement. A condition
is unknown whole where a field it reads failed, even a `CASE` that wouldn't read it for that row.
Extracting both in a subquery and filtering
outside it costs one call, but there a failed row's NULL reads as "not stated".

```sql
SELECT CAST(transcript AS MeetingFacts).launch_stage FROM meetings;
SELECT EXTRACT(products TEXT[] 'product names discussed' FROM transcript) FROM meetings;
```

#### `semcast_verdicts`, `INVALIDATE VERDICTS`

```sql
SELECT expr_id, field, value, model_id, created_at FROM semcast_verdicts;
INVALIDATE VERDICTS WHERE model_id = 'ollama/qwen3.8:27b' AND created_at < '2026-12-01';
INVALIDATE ALL VERDICTS;
```

Every stored answer, one row each: `key`, `expr_id` (as `EXPLAIN` prints
it), `type_version` (the condition or type unit), `field`, `value`,
`model_id`, `prompt_version`, `is_error`, `created_at`. No document text.
`INVALIDATE` deletes the rows its `WHERE` picks, and every answer given in
the same call (a verdict's P("yes"), a type unit's other fields), so the
next query asks again; it returns `invalidated`. A bare `INVALIDATE VERDICTS` is refused.

#### `SUBMIT`, `CANCEL JOB`, `job_result()`

```sql
SUBMIT <statement>                 -- returns a job_id
SELECT ... FROM semcast_jobs       -- status, rows, model_calls, progress, error, ...
SELECT * FROM job_result('<job_id>')
CANCEL JOB '<job_id>'
```

Runs one statement detached from the connection, so a dropped link doesn't
throw away model calls already made. `status` is `queued`, `running`,
`succeeded`, `failed`, `cancelled` or `interrupted`.

Results are Parquet under `--jobs-dir`, so they never have to fit in memory
and finished jobs stay queryable across restarts. `--max-concurrent-jobs`
caps how many run at once; the rest wait in `queued`. Set it to what your
provider serves concurrently — against a single local model, more jobs is
slower, not faster.

A restart marks a job still in flight as `interrupted` rather than re-running
it: a job can be a CTAS or `CREATE SEMANTIC INDEX` that already partly
applied, so resuming is not idempotent and stays your call.

### Examples

**Ingest**

Query Parquet and CSV by path, mount them as tables, or materialize
them into memory. Paths resolve on the server, and may be `s3://`, `gs://`,
`az://`/`abfss://` or `http(s)://` URLs (`COPY ... TO` writes there too).
Credentials come from the server's environment only: `AWS_*` (keys,
`AWS_REGION`, `AWS_ENDPOINT` and `AWS_ALLOW_HTTP` for MinIO or R2,
`AWS_SKIP_SIGNATURE` for a public bucket), `GOOGLE_*`, `AZURE_*`, or the
cloud's instance metadata with `--instance-metadata-credentials`. `OPTIONS`
or a `LOCATION` carrying credentials are refused, since definitions are
saved as written. `AWS_PROFILE` is not read. `http(s)://` needs
`--allow-http-locations`: it lets any client make the server fetch any URL
it reaches (link-local and instance-metadata addresses stay refused).

```sql
SELECT * FROM 'data/meetings.parquet';
SELECT count(*) FROM 'data/part-*.parquet';

CREATE EXTERNAL TABLE meetings STORED AS CSV LOCATION 'data/meetings.csv'
  OPTIONS ('format.delimiter' ';');            -- header on by default

CREATE TABLE mem AS SELECT * FROM 'data/meetings.csv';

CREATE EXTERNAL TABLE calls STORED AS PARQUET LOCATION 's3://bucket/calls/';
```

**Index**

```sql
CREATE SEMANTIC INDEX ON meetings(transcript);
```

**Query**

The date filter runs free, the index prunes by similarity, the
model verifies the few survivors.

```sql
SELECT meeting_id, title FROM meetings
WHERE held_at >= CAST('2026-01-01' AS TIMESTAMP)
  AND transcript MEANS 'discussed the launch of offline sync in Atlas'
WITH RECALL 0.9;
```

Follow up with typed extraction — the `MEANS` verdicts are already cached,
so the model runs only to extract from the survivors:

```sql
CREATE SEMANTIC TYPE MeetingFacts AS (
  products  TEXT[] 'product names discussed in this meeting',
  decisions TEXT[] 'concrete decisions that were made',
  TOGETHER (
    launch_stage ONEOF(none, idea, planned, scheduled, shipped)
                       'the furthest launch stage discussed',
    stage_quote  TEXT  'the transcript line that shows that stage'
  )
);

SELECT meeting_id, CAST(transcript AS MeetingFacts).launch_stage AS stage
FROM meetings
WHERE transcript MEANS 'discussed the launch of offline sync in Atlas';
```

**Persist**

Save results as tables or files:

```sql
CREATE TABLE launches AS
  SELECT meeting_id, title FROM meetings
  WHERE transcript MEANS 'discussed the launch of offline sync in Atlas';

COPY launches TO 'out/launches.parquet' STORED AS PARQUET;
```

**Run it as a batch job**

A `MEANS` predicate is one model call per surviving row, and
`CREATE SEMANTIC INDEX` embeds a whole corpus — runs that take minutes to
hours. `SUBMIT` detaches the work from the connection, so a dropped link
doesn't throw away model calls already made:

```sql
SUBMIT SELECT meeting_id, title FROM meetings
       WHERE transcript MEANS 'discussed the launch of offline sync in Atlas'
       WITH RECALL 0.9;
```
```
         job_id
-------------------------
 job_1753711331000_0000
```

Disconnect, come back later, and poll with ordinary SQL — `semcast_jobs` is a
real table, so it filters, sorts, and joins like any other:

```sql
SELECT status, rows, model_calls, progress
FROM semcast_jobs
WHERE job_id = 'job_1753711331000_0000';

SELECT * FROM job_result('job_1753711331000_0000');
```

**dbt**

Stock `dbt-postgres`, no adapter. Set `dbname: datafusion`, the catalog dbt
qualifies every relation with:

```yaml
semcast:
  outputs:
    dev:
      type: postgres
      host: 127.0.0.1
      port: 5433
      dbname: datafusion   # semcast's catalog name
      schema: public
      user: any
      password: ""
```

Semcast syntax goes straight in a model:

```sql
select meeting_id, title
from {{ ref('meetings') }}
where transcript MEANS 'discussed launching offline sync in Atlas'
```

Working: `run`, `test`, `seed`, `snapshot`, table/view/ephemeral,
incremental (`append`, `delete+insert`, `merge`), and `docs generate`.
`UPDATE … FROM` and `MERGE`
rewrite the whole target table, so they cost a full read and write, and
are refused if another statement wrote the table meanwhile;
`MERGE` takes one `WHEN MATCHED` (`UPDATE`/`DELETE`) and one `WHEN NOT
MATCHED` (`INSERT … VALUES`), as dbt writes it, and refuses a target row
matched twice, as Postgres does. A write is refused, changing nothing, if
the model fails on any row it reads: that row would be touched or spared by
mistake. A `DELETE`/`UPDATE`
subquery must not read the target's row (correlated). Table models live in server memory and
are gone after a restart; views and external tables come back with
`--store`, and so do verdicts, so a rebuild asks the model nothing it
already answered. `ALTER TABLE … RENAME TO`, which dbt swaps models with,
refuses a table that has saved semantic columns, or that shares its bare name
with an indexed table (indexes are keyed by bare name).

Two differences from Postgres matter to a dbt project. A run is not
transactional: `BEGIN`/`ROLLBACK` do nothing, so a model whose post-hook
fails after the swap stays in place. And a view keeps reading the table it
was planned over until it is rebuilt: after `dbt run -s m`, views over `m`
show its old rows, so select them too (`-s m+`).

## Benchmark

[SemBench](https://sembench.github.io/SemBench/) (VLDB 2026) Movie scenario,
`sf_2000` regenerated with SemBench's own generator, scored with SemBench's
evaluator. One cold run on 2026-12-21: semcast with `--provider anthropic`
(`claude-haiku-5-5`) and `--max-join-pairs 20000`, so Q5–Q7 are semantic joins
that ask every unordered pair. The other rows are SemBench's published
results (paper snapshot of 2025-10-01, `sf_2000`, Gemini 2.5 Flash).

| System | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 | Q10 | Mean | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **semcast** | 1.00 | 1.00 | 0.82 | 0.74 | 0.90 | 0.60 | 0.59 | 0.89 | 0.74 | 0.43 | **0.771** | 2075 |
| BigQuery | 1.00 | 1.00 | 0.67 | 0.67 | 0.80 | 0.80 | 0.72 | 0.76 | 0.75 | 0.39 | 0.754 | 480 |
| Palimpzest | 1.00 | 1.00 | 0.64 | 0.74 | 0.40 | 0.95 | 0.61 | 0.86 | 0.79 | 0.42 | 0.740 | 1639 |
| LOTUS | 1.00 | 1.00 | 0.67 | 0.64 | 0.67 | 0.75 | 0.23 | 1.00 | 0.77 | 0.43 | 0.715 | 2542 |
| ThalamusDB | 1.00 | 0.55 | 0.50 | 0.87 | 0.98 | 0.96 | 0.57 | 1.00 | 0.00 | 0.00 | 0.643 | 950 |

Quality is SemBench's metric: F1 for retrieval (Q1, Q2, Q5–Q7),
1/(1 + relative error) for aggregates (Q3, Q4, Q8), Spearman for ranking
(Q9, Q10); a failed query scores 0.

- The joins are most of the time: Q5–Q7 ask 8,128 pairs each, about 600 s
  apiece at the default `--max-in-flight 8`. Labeling each review once and
  joining on the label asks 128 calls and scored 1.00, 1.00 and 0.49 on
  Q5–Q7 in an earlier run on SemBench's demo data.
- Not like for like: a different model, one run (SemBench averages five),
  and token cost is not measured, since the server does not report tokens.
- Reproduce with [`eval/README.md`](eval/README.md).

## Roadmap

- [x] `MEANS` — planner-integrated semantic predicate with batched verify
- [x] `CREATE SEMANTIC INDEX` — vector pre-filter stage, vectors kept in the store
- [x] `REFRESH SEMANTIC INDEX` — embeds only new text, prunes text gone from the column
- [x] `WITH RECALL` — sampled threshold calibration
- [x] Semantic types — `CREATE SEMANTIC TYPE`, `CAST`/`EXTRACT`, constrained decoding, field pushdown
- [x] pgwire server with funnel progress as NOTICE messages
- [x] Extended protocol, binary results and `pg_catalog`
- [x] Ingestion — Parquet/CSV, local or object storage: path-literal `SELECT`, `CREATE EXTERNAL TABLE`, CTAS, `COPY TO`
- [x] Batch jobs — `SUBMIT` a statement, poll `semcast_jobs`, read `job_result()`
- [x] Persistent, cross-session verdict cache and catalog — `--store`
- [x] Rank — `ORDER BY … RELEVANCE TO … LIMIT k` and `relevance()`: with an
      index, similarity picks the candidates and a rerank pass orders them;
      without one, every row is scored
- [x] Classify — `MEANS` in a `SELECT` list or a `CASE` branch, all branches
      fused into one model call per row
- [x] Semantic columns — `ALTER TABLE … ADD SEMANTIC COLUMN … AS (… MEANS …)`,
      a named question whose answers are stored; `REFRESH SEMANTIC COLUMN`
- [x] View refresh — `[EXPLAIN] REFRESH SEMANTIC VIEW v`: pay ahead for every
      semantic question a view asks, or quote it first
- [x] `CONFIDENCE(… MEANS …)` — the model's P("yes") as a column, sharing the
      `MEANS` cache
- [x] Cluster — `GROUP BY MEANING OF … INTO k`, one model call per group,
      auto-`k` by silhouette sweep
- [x] Semantic dedupe — `SEMANTIC DISTINCT ON … WITH SIMILARITY`, no model
      calls at all
- [x] Semantic aggregate — `sem_agg(text, 'instruction')`, one call per group,
      map-reduce over big groups
- [x] dbt — stock `dbt-postgres`: `run`, `test`, `seed`
- [x] Semantic join — `JOIN … ON a.x MEANS b.y [FOR '…'] [AT MOST n]`: every
      pair under a guard, else top-k blocking by embedding
- [x] Object storage — S3, GCS, Azure, http(s)
- [x] Query caps — `WITH MAX_CALLS`, `WITH MAX_COST`, `SET semcast.max_calls`
- [x] Fail loudly — `--max-error-ratio`, `WITH MAX_ERROR_RATIO`
- [x] Providers — OpenAI-compatible APIs, `--fallback-model`
- [x] Stored answers as a table — `semcast_verdicts`, `INVALIDATE VERDICTS`
- [x] Decision models — `--decision-model`: closed questions to a second
      model, a `/v1/systemone` decision model or any chat model
- [ ] Run artifacts — a query returns rows; the evidence lands beside it. Per-run
      table of calls, cost and funnel counts, plus a per-row table of verdict,
      margin and the chunk that decided it, joinable back to the result
- [ ] Eval harness — calls saved and recall vs. the LLM-on-every-row baseline
- [ ] Semantic join, next — listwise asks, `BLOCK BY`, `WITH RECALL`, outer joins
- [ ] `CREATE SEMANTIC PREDICATE` — reusable templates with `CHEAP USING` shortcuts
- [ ] Nested semantic types — lists of structs, so one document extracts to N
      correlated rows (line items on an invoice, products in a catalog page)
      instead of parallel `T[]` fields; `LEVEL` ordering semantics

Want something moved up? [Open an issue](https://github.com/robintiman/semcast/issues).

## Contributing

Feedback is as valuable as code. What are you querying? What syntax did you
expect that didn't work? [Bug reports][bug-url], [feature
requests][feature-url], and real usage examples all shape the roadmap.

Code contributions:

1. Fork, branch (`git checkout -b feature/thing`)
2. `cargo test`
3. Open a pull request

## License

Distributed under the Apache-2.0 License. See `LICENSE` for more information.

## Contact

Robin Timan — robintiman@gmail.com

Project Link: [https://github.com/robintiman/semcast](https://github.com/robintiman/semcast)

## Acknowledgments

* [LOTUS](https://github.com/lotus-data/lotus) — pioneered the calibrated-cascade technique
* [Apache DataFusion](https://datafusion.apache.org/) — the query engine semcast extends

<!-- MARKDOWN LINKS & IMAGES -->
[bug-url]: https://github.com/robintiman/semcast/issues/new?labels=bug
[feature-url]: https://github.com/robintiman/semcast/issues/new?labels=enhancement
