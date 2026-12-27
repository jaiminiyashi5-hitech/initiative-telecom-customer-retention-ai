-- name: q01_filter
SELECT subscriber_id, name, city, monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT p.plan_id,
       COUNT(s.subscriber_id) AS subscribers,
       ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
       ROUND(100.0 * SUM(s.churned) / COUNT(s.subscriber_id), 2) AS churn_rate_pct
FROM plans p
INNER JOIN subscribers s ON s.plan_id = p.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;

-- name: q03_plan_leftjoin
SELECT p.plan_id, p.plan_name, COUNT(s.subscriber_id) AS subscribers
FROM plans p
LEFT JOIN subscribers s ON s.plan_id = p.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q04_idle_agents
SELECT a.agent_id, a.agent_name
FROM agents a
LEFT JOIN tickets t ON t.agent_id = a.agent_id
WHERE t.agent_id IS NULL
ORDER BY a.agent_id;

-- name: q05_set_operations
WITH billing AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'billing'
),
router AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'router'
),
union_all AS (
    SELECT subscriber_id FROM billing
    UNION ALL
    SELECT subscriber_id FROM router
),
union_distinct AS (
    SELECT subscriber_id FROM billing
    UNION
    SELECT subscriber_id FROM router
),
intersected AS (
    SELECT subscriber_id FROM billing
    INTERSECT
    SELECT subscriber_id FROM router
),
billing_only AS (
    SELECT subscriber_id FROM billing
    EXCEPT
    SELECT subscriber_id FROM router
)
SELECT
    (SELECT COUNT(*) FROM union_all) AS n_union_all,
    (SELECT COUNT(*) FROM union_distinct) AS n_union,
    (SELECT COUNT(*) FROM intersected) AS n_intersect,
    (SELECT COUNT(*) FROM billing_only) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH billing_closed AS (
    SELECT subscriber_id, resolution_hours
    FROM tickets
    WHERE category = 'billing' AND resolution_hours IS NOT NULL
),
per_subscriber AS (
    SELECT subscriber_id,
           COUNT(*) AS n_tickets,
           AVG(resolution_hours) AS avg_hours
    FROM billing_closed
    GROUP BY subscriber_id
),
overall AS (
    SELECT AVG(resolution_hours) AS avg_hours
    FROM billing_closed
)
SELECT p.subscriber_id, p.n_tickets, ROUND(p.avg_hours, 1) AS avg_hours
FROM per_subscriber p, overall o
WHERE p.avg_hours > o.avg_hours
ORDER BY p.avg_hours DESC, p.subscriber_id
LIMIT 5;

-- name: q07_top_per_city
WITH ranked AS (
    SELECT city,
           subscriber_id,
           monthly_charges_inr,
           ROW_NUMBER() OVER (
               PARTITION BY city
               ORDER BY monthly_charges_inr DESC, subscriber_id
           ) AS row_num,
           RANK() OVER (
               PARTITION BY city
               ORDER BY monthly_charges_inr DESC
           ) AS rnk,
           DENSE_RANK() OVER (
               PARTITION BY city
               ORDER BY monthly_charges_inr DESC
           ) AS dense_rnk,
           AVG(monthly_charges_inr) OVER (
               PARTITION BY city
           ) AS city_avg_charges_inr
    FROM subscribers
)
SELECT city, subscriber_id, monthly_charges_inr,
       row_num, rnk, dense_rnk,
       ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num;

-- name: q08_usage_trend
WITH usage_calc AS (
    SELECT subscriber_id,
           month,
           data_gb,
           LAG(data_gb) OVER (
               PARTITION BY subscriber_id ORDER BY month
           ) AS usage_sep_gb,
           AVG(data_gb) OVER (
               PARTITION BY subscriber_id
               ORDER BY month
               ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
           ) AS usage_3m_avg_gb
    FROM monthly_usage
)
SELECT subscriber_id,
       data_gb AS usage_oct_gb,
       usage_sep_gb,
       ROUND(100.0 * (data_gb - usage_sep_gb) / usage_sep_gb, 2)
           AS usage_change_pct,
       ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
FROM usage_calc
WHERE month = '2026-10'
ORDER BY subscriber_id;

-- name: q09_features
WITH ticket_stats AS (
    SELECT subscriber_id,
           COUNT(*) AS tickets_90d,
           AVG(resolution_hours) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_priority AS (
    SELECT subscriber_id, COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
usage_trend AS (
    SELECT subscriber_id,
           month,
           data_gb,
           LAG(data_gb) OVER (
               PARTITION BY subscriber_id ORDER BY month
           ) AS usage_sep_gb,
           AVG(data_gb) OVER (
               PARTITION BY subscriber_id
               ORDER BY month
               ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
           ) AS usage_3m_avg_gb
    FROM monthly_usage
)
SELECT s.subscriber_id,
       p.line,
       s.contract,
       s.tenure_months,
       s.monthly_charges_inr,
       s.support_calls_30d,
       s.autopay,
       ts.tickets_90d,
       ROUND(ts.avg_resolution_hours, 2) AS avg_resolution_hours,
       hp.high_priority_tickets,
       ROUND(100.0 * (u.data_gb - u.usage_sep_gb) / u.usage_sep_gb, 2)
           AS usage_change_pct,
       ROUND(u.usage_3m_avg_gb, 2) AS usage_3m_avg_gb,
       s.cancellation_reason,
       s.retention_offer_declined,
       s.churned
FROM subscribers s
INNER JOIN plans p ON p.plan_id = s.plan_id
INNER JOIN usage_trend u
    ON u.subscriber_id = s.subscriber_id AND u.month = '2026-10'
LEFT JOIN ticket_stats ts ON ts.subscriber_id = s.subscriber_id
LEFT JOIN high_priority hp ON hp.subscriber_id = s.subscriber_id
ORDER BY s.subscriber_id;
