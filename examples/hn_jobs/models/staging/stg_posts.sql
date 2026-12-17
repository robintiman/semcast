-- One row per top-level comment in a "Who is hiring?" thread.
-- `--vars '{limit: 30}'` takes a sample for a quick run.
select post_id, month, posted_at, post
from hn_posts
{% if var('limit', none) %}
order by post_id
limit {{ var('limit') }}
{% endif %}
