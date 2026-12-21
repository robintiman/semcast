-- The headline numbers, one row per month.
select
    month,
    count(*)                                                        as jobs,
    avg(case when remote = 'remote' then 1.0 else 0.0 end)          as remote_share,
    avg(case when builds_ai then 1.0 else 0.0 end)                  as ai_share,
    avg(case when hires_junior then 1.0 else 0.0 end)               as junior_share,
    avg(case when remote_europe then 1.0 else 0.0 end)              as remote_europe_share,
    -- A post may state only one end of its range.
    approx_median(case when salary_currency = 'usd'
                       then (coalesce(salary_min, salary_max)
                             + coalesce(salary_max, salary_min)) / 2.0 end) as median_usd_salary,
    avg(case when salary_min is not null or salary_max is not null
             then 1.0 else 0.0 end)                                 as salary_share
from {{ ref('jobs') }}
group by month
order by month
