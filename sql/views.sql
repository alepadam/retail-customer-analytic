-- ============================================================
-- clean_transactions
-- Structural cleaning: drop returns/cancellations (Invoice starting
-- with 'C'), non-positive quantity/price, and missing customer IDs.
-- This is the kind of cleaning that's permanent and rule-based, so
-- it lives in SQL rather than pandas (see README methodology note).
-- ============================================================
CREATE VIEW IF NOT EXISTS clean_transactions AS
SELECT
    invoice,
    stock_code,
    description,
    quantity,
    date(invoice_date) AS invoice_date,
    strftime('%Y-%m', invoice_date) AS year_month,
    price,
    customer_id,
    country,
    quantity * price AS line_total
FROM raw_transactions
WHERE quantity > 0
  AND price > 0
  AND customer_id IS NOT NULL
  AND invoice NOT LIKE 'C%';

-- ============================================================
-- returns (kept separate for a side analysis, not dropped silently)
-- ============================================================
CREATE VIEW IF NOT EXISTS returns AS
SELECT *
FROM raw_transactions
WHERE invoice LIKE 'C%';

-- ============================================================
-- customer_monthly
-- Aggregate spend/orders per customer per month, joined to macro data.
-- ============================================================
CREATE VIEW IF NOT EXISTS customer_monthly AS
SELECT
    ct.customer_id,
    ct.year_month,
    COUNT(DISTINCT ct.invoice)      AS order_count,
    SUM(ct.line_total)              AS total_spend,
    COUNT(DISTINCT ct.stock_code)   AS distinct_items,
    mm.cpi_index,
    mm.gbp_usd_rate
FROM clean_transactions ct
LEFT JOIN macro_monthly mm
    ON ct.year_month = mm.year_month
GROUP BY ct.customer_id, ct.year_month;

-- ============================================================
-- customer_rfm
-- Recency / Frequency / Monetary per customer, as of the latest
-- invoice date in the dataset (snapshot date).
-- ============================================================
CREATE VIEW IF NOT EXISTS customer_rfm AS
WITH snapshot AS (
    SELECT MAX(invoice_date) AS snapshot_date FROM clean_transactions
)
SELECT
    ct.customer_id,
    CAST(julianday((SELECT snapshot_date FROM snapshot)) - julianday(MAX(ct.invoice_date)) AS INTEGER) AS recency_days,
    COUNT(DISTINCT ct.invoice) AS frequency,
    SUM(ct.line_total) AS monetary,
    ct.country
FROM clean_transactions ct
GROUP BY ct.customer_id, ct.country;
