# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow"]
# ///
"""Fetch "Ask HN: Who is hiring?" threads into one Parquet file per month.

    uv run examples/hn_jobs/fetch.py --months 3

Writes data/hn_jobs/posts/<YYYY-MM>.parquet: one row per top-level comment
(a job post), as plain text. Months already on disk are skipped, except the
newest, whose posts can still change.
"""

import argparse
import html
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

API = "https://hn.algolia.com/api/v1"
TITLE = re.compile(r"^Ask HN: Who is hiring\? \((\w+) (\d{4})\)$")
MONTHS = {m: i for i, m in enumerate(
    "January February March April May June July August September October November December".split(), 1)}


def get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "semcast-example"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def threads(n: int) -> list[tuple[str, int]]:
    """The newest n hiring threads as (YYYY-MM, story id), newest first."""
    found, page = [], 0
    while len(found) < n:
        hits = get(f"{API}/search_by_date?tags=story,author_whoishiring&hitsPerPage=50&page={page}")["hits"]
        if not hits:
            break
        for h in hits:
            if m := TITLE.match(h["title"]):
                found.append((f"{m[2]}-{MONTHS[m[1]]:02d}", int(h["objectID"])))
        page += 1
    return found[:n]


def to_text(raw: str) -> str:
    """HN comment HTML to plain text: paragraphs become blank lines, links keep their text."""
    s = re.sub(r"<p>", "\n\n", raw)
    s = re.sub(r"<[^>]+>", "", s)
    return html.unescape(s).strip()


def posts(story: int) -> list[dict]:
    rows = []
    for c in get(f"{API}/items/{story}")["children"]:
        if not c.get("text"):  # deleted or flagged
            continue
        rows.append({
            "post_id": c["id"],
            "posted_at": datetime.fromtimestamp(c["created_at_i"], tz=timezone.utc),
            "post": to_text(c["text"]),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--months", type=int, default=3, help="newest N threads (default 3)")
    ap.add_argument("--out", default="data/hn_jobs/posts", help="output directory")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([
        ("post_id", pa.int64()),
        ("month", pa.string()),
        ("posted_at", pa.timestamp("s", tz="UTC")),
        ("post", pa.string()),
    ])
    for i, (month, story) in enumerate(threads(args.months)):
        path = out / f"{month}.parquet"
        if path.exists() and i > 0:
            print(f"{month}: kept")
            continue
        rows = [r | {"month": month} for r in posts(story)]
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
        print(f"{month}: {len(rows)} posts")


if __name__ == "__main__":
    main()
