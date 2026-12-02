-- Q1: successful recharge revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
    COUNT(DISTINCT r.subscriber_id) AS distinct_subscribers
FROM recharges AS r
INNER JOIN subscribers AS s ON s.subscriber_id = r.subscriber_id
INNER JOIN plans AS p ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

-- Q2: subscribers with no successful recharge
SELECT
    s.subscriber_id,
    s.tenure_months
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON r.subscriber_id = s.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3: spend ranks within each city
WITH subscriber_spend AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_successful_recharge_inr
    FROM subscribers AS s
    INNER JOIN recharges AS r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_successful_recharge_inr,
    RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge_inr DESC
    ) AS rank,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge_inr DESC
    ) AS dense_rank,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge_inr DESC, subscriber_id
    ) AS row_number
FROM subscriber_spend
ORDER BY city, rank, row_number;

-- Q4: TP00010 running successful recharge total
SELECT
    subscriber_id,
    recharge_id,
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
