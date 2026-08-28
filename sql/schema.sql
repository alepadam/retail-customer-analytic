-- Raw tables. Loaded as-is from source files; never overwritten in place.
-- All cleaning happens downstream in views.sql, so the raw load stays
-- auditable and reproducible.

CREATE TABLE IF NOT EXISTS raw_transactions (
    invoice       TEXT,
    stock_code    TEXT,
    description   TEXT,
    quantity      INTEGER,
    invoice_date  TEXT,     -- stored as ISO text, parsed to date in views
    price         REAL,
    customer_id   TEXT,
    country       TEXT
);

CREATE TABLE IF NOT EXISTS macro_monthly (
    year_month    TEXT PRIMARY KEY,   -- format: 'YYYY-MM'
    cpi_index     REAL,
    gbp_usd_rate  REAL
);
