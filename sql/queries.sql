-- Q1. Successful recharge revenue by plan.
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
    COUNT(DISTINCT s.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;


-- Q2. Subscribers who have never successfully recharged.
SELECT
    s.subscriber_id,
    s.city,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- Q3. City-wise spender rankings.
WITH subscriber_spend AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(SUM(r.amount_inr), 0) AS total_successful_spend
    FROM subscribers s
    LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
        AND r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_successful_spend,
    RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_spend DESC
    ) AS spend_rank,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_spend DESC
    ) AS dense_spend_rank,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_successful_spend DESC, subscriber_id
    ) AS row_num
FROM subscriber_spend
ORDER BY city, row_num;


-- Q4. Running successful recharge total for TP00010.
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
