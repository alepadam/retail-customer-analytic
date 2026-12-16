-- Views are dropped and recreated on every run so edits to this file
-- always take effect (CREATE VIEW IF NOT EXISTS would keep old versions).
DROP VIEW IF EXISTS customer_rfm;
DROP VIEW IF EXISTS customer_monthly;
DROP VIEW IF EXISTS returns;
DROP VIEW IF EXISTS clean_transactions;

-- ============================================================
-- clean_transactions
-- Rule-based cleaning, kept in SQL so it is auditable:
--   * drop cancellation invoices (Invoice starting with 'C')
--   * subtract quantities that the customer later cancelled
--     (cancellation_adjustments); lines cancelled in full disappear
--   * drop non-product stock codes (excluded_stock_codes)
--   * drop non-positive quantity/price and missing customer IDs
-- Exact duplicate rows are removed earlier, at load time (src/db.py).
-- ============================================================
CREATE VIEW clean_transactions AS
SELECT
    r.row_id,
    r.invoice,
    r.stock_code,
    r.description,
    r.quantity - COALESCE(a.cancelled_qty, 0)              AS quantity,
    date(r.invoice_date)                                   AS invoice_date,
    strftime('%Y-%m', r.invoice_date)                      AS year_month,
    r.price,
    r.customer_id,
    r.country,
    (r.quantity - COALESCE(a.cancelled_qty, 0)) * r.price  AS line_total
FROM raw_transactions r
LEFT JOIN cancellation_adjustments a ON a.row_id = r.row_id
LEFT JOIN excluded_stock_codes x     ON x.stock_code = r.stock_code
WHERE x.stock_code IS NULL
  AND r.invoice NOT LIKE 'C%'
  AND r.quantity - COALESCE(a.cancelled_qty, 0) > 0
  AND r.price > 0
  AND r.customer_id IS NOT NULL;

-- ============================================================
-- returns (kept separate for a side analysis, not dropped silently)
-- ============================================================
CREATE VIEW returns AS
SELECT *
FROM raw_transactions
WHERE invoice LIKE 'C%';

-- ============================================================
-- customer_monthly
-- Aggregate spend/orders per customer per month, joined to macro data.
-- ============================================================
CREATE VIEW customer_monthly AS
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
-- One row per customer: Recency / Frequency / Monetary as of the latest
-- invoice date in the dataset (snapshot date). A customer who ordered
-- from more than one country is assigned the country they ordered from
-- most often (ties: the most recent one).
-- ============================================================
CREATE VIEW customer_rfm AS
WITH snapshot AS (
    SELECT MAX(invoice_date) AS snapshot_date FROM clean_transactions
),
country_ranked AS (
    SELECT
        customer_id,
        country,
        ROW_NUMBER() OVER (
            PARTITION BY customer_id
            ORDER BY COUNT(DISTINCT invoice) DESC, MAX(invoice_date) DESC
        ) AS rn
    FROM clean_transactions
    GROUP BY customer_id, country
)
SELECT
    ct.customer_id,
    CAST(julianday((SELECT snapshot_date FROM snapshot)) - julianday(MAX(ct.invoice_date)) AS INTEGER) AS recency_days,
    COUNT(DISTINCT ct.invoice) AS frequency,
    SUM(ct.line_total) AS monetary,
    cr.country
FROM clean_transactions ct
JOIN country_ranked cr
    ON cr.customer_id = ct.customer_id AND cr.rn = 1
GROUP BY ct.customer_id, cr.country;
