-- Job posts only, with their fields pulled out of the free text.
-- Incremental: a run reads only months not older than the newest one already
-- here (that month's thread is still collecting posts) and merges by post_id.
-- `--full-refresh` rebuilds; stored answers make either cheap to rerun.
{{ config(materialized='incremental', unique_key='post_id', incremental_strategy='merge') }}
select
    post_id,
    month,
    CAST(post AS JobPost).company         as company,
    CAST(post AS JobPost).product         as product,
    CAST(post AS JobPost).role            as role,
    CAST(post AS JobPost).seniority       as seniority,
    CAST(post AS JobPost).remote          as remote,
    CAST(post AS JobPost).salary_currency as salary_currency,
    CAST(post AS JobPost).salary_min      as salary_min,
    CAST(post AS JobPost).salary_max      as salary_max,
    post MEANS 'the company builds an AI or LLM product' as builds_ai,
    post MEANS 'the post hires junior or entry-level engineers' as hires_junior,
    post MEANS 'the post accepts remote applicants based in Europe' as remote_europe,
    post
from (
    select * from {{ ref('stg_posts') }}
    {% if is_incremental() %}
    where month >= (select max(month) from {{ this }})
    {% endif %}
) posts
where post MEANS 'this is a job posting from a company that is hiring'
