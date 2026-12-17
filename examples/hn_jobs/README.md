# HN "Who is hiring?" with dbt

A dbt project run against semcast with stock `dbt-postgres`: job posts from
the last three hiring threads, their fields extracted, monthly shares, and
what the companies build, clustered.

From the repository root:

```sh
uv run examples/hn_jobs/fetch.py --months 3   # data/hn_jobs/posts/<YYYY-MM>.parquet
cargo run --release -- serve --provider anthropic --model claude-haiku-5-5 \
    --embed-model nomic-embed-text --store data/hn_jobs/semcast.db
cd examples/hn_jobs
uv tool run --from dbt-core --with dbt-postgres dbt run --profiles-dir .
```

`--vars '{limit: 30}'` runs on a sample. `jobs` is incremental: a rerun asks
the model only about posts in the newest month it hasn't seen; stored
answers make a `--full-refresh` cheap too.

| Model | What |
|---|---|
| `stg_posts` | one row per top-level comment |
| `jobs` | job posts, `JobPost` fields, three `MEANS` flags |
| `monthly` | jobs, remote / AI / junior shares, median USD salary per month |
| `themes` | `GROUP BY MEANING OF product INTO 10` |
