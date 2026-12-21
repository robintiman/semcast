-- What the hiring companies build, grouped from the text, not a fixed list.
-- Clustered on the extracted product line, not the whole post: whole posts
-- share so much boilerplate that every group reads "software job".
-- Posts that don't say what the company builds have no product: one group.
select coalesce(topic, '(no product stated)') as topic, count(*) as jobs
from {{ ref('jobs') }}
group by MEANING OF product INTO 10 AS topic
order by jobs desc
