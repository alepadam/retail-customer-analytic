-- Raw tables. Rebuilt from the source files on every run of 01_data_loading_sql
-- (DROP + CREATE), so the database always matches data/raw/ exactly.
-- All cleaning happens downstream in views.sql, so the raw load stays
-- auditable and reproducible.

DROP TABLE IF EXISTS raw_transactions;
CREATE TABLE raw_transactions (
    row_id        INTEGER PRIMARY KEY,  -- stable id, used to link cancellations to purchases
    invoice       TEXT,
    stock_code    TEXT,
    description   TEXT,
    quantity      INTEGER,
    invoice_date  TEXT,     -- stored as ISO text, parsed to date in views
    price         REAL,
    customer_id   TEXT,
    country       TEXT
);

DROP TABLE IF EXISTS macro_monthly;
CREATE TABLE macro_monthly (
    year_month    TEXT PRIMARY KEY,   -- format: 'YYYY-MM'
    cpi_index     REAL,
    gbp_usd_rate  REAL
);

-- Quantity of each purchase line that was later cancelled by the same
-- customer (filled by src/db.py: build_cancellation_adjustments).
DROP TABLE IF EXISTS cancellation_adjustments;
CREATE TABLE cancellation_adjustments (
    row_id         INTEGER PRIMARY KEY,  -- raw_transactions.row_id of the purchase line
    cancelled_qty  INTEGER NOT NULL
);

-- Stock codes that are not products (postage, fees, manual adjustments,
-- test items). Excluded from all customer spend and frequency figures.
DROP TABLE IF EXISTS excluded_stock_codes;
CREATE TABLE excluded_stock_codes (
    stock_code  TEXT PRIMARY KEY,
    reason      TEXT NOT NULL
);
INSERT INTO excluded_stock_codes (stock_code, reason) VALUES
    ('POST',         'postage charge'),
    ('DOT',          'postage charge (dotcom)'),
    ('C2',           'carriage charge'),
    ('M',            'manual entry, not a product'),
    ('ADJUST',       'accounting adjustment'),
    ('ADJUST2',      'accounting adjustment'),
    ('BANK CHARGES', 'bank fee'),
    ('AMAZONFEE',    'marketplace fee'),
    ('D',            'discount line'),
    ('CRUK',         'charity commission'),
    ('B',            'bad debt adjustment'),
    ('S',            'samples'),
    ('TEST001',      'test product'),
    ('TEST002',      'test product'),
    ('PADS',         'placeholder item priced at 0.001');
