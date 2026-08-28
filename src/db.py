"""
Database connection and loading helpers for the retail analytics project.

Uses SQLite by default (zero setup). To switch to Postgres later, only
get_engine() needs to change — everything else uses SQLAlchemy and plain SQL.
"""
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "retail.db"
SQL_DIR = PROJECT_ROOT / "sql"


def get_engine(db_path: Path = DB_PATH):
    """Return a SQLAlchemy engine for the local SQLite database."""
    return create_engine(f"sqlite:///{db_path}")


def run_sql_file(engine, sql_path: Path) -> None:
    """
    Execute all statements in a .sql file against the given engine.

    Uses SQLite's own executescript() rather than splitting the file on ";"
    ourselves — a naive split breaks on any semicolon that appears inside a
    SQL comment (e.g. "-- ...files; never overwritten...") and mangles the
    script. executescript() correctly parses comments and statement
    boundaries. NOTE: this is SQLite-specific — if you switch get_engine()
    to Postgres later, this function needs to use psycopg2's raw connection
    execute() instead (which doesn't need this workaround, since it isn't
    naive-split-based to begin with).
    """
    sql_text = sql_path.read_text()
    raw_conn = engine.raw_connection()
    try:
        cursor = raw_conn.cursor()
        cursor.executescript(sql_text)
        raw_conn.commit()
    finally:
        raw_conn.close()


def load_online_retail(engine, xlsx_path: Path) -> None:
    """
    Load both sheets of the Online Retail II workbook into raw_transactions.

    A significant share of Online Retail II's rows have no Customer ID at
    all (guest/anonymous checkouts) — this is a well-known property of the
    dataset, not a data error. Those rows are dropped here, BEFORE casting
    customer_id to string. Casting a missing value straight to string first
    (the previous approach) turns pandas' <NA> into the literal text
    "<NA>" — which is not a real SQL NULL, so it silently passes the
    "customer_id IS NOT NULL" filter in clean_transactions and merges every
    anonymous transaction into one bogus "customer" with an enormous
    combined spend total, badly distorting RFM/CLV/churn analysis
    downstream. Dropping first avoids creating that string at all.
    """
    sheets = ["Year 2009-2010", "Year 2010-2011"]
    frames = []
    for sheet in sheets:
        df = pd.read_excel(xlsx_path, sheet_name=sheet)
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)

    combined = combined.rename(
        columns={
            "Invoice": "invoice",
            "StockCode": "stock_code",
            "Description": "description",
            "Quantity": "quantity",
            "InvoiceDate": "invoice_date",
            "Price": "price",
            "Customer ID": "customer_id",
            "Country": "country",
        }
    )

    n_before = len(combined)
    combined = combined.dropna(subset=["customer_id"]).copy()
    n_dropped = n_before - len(combined)
    if n_dropped > 0:
        print(
            f"Dropped {n_dropped:,} rows ({n_dropped/n_before:.1%}) with no "
            f"Customer ID (anonymous/guest transactions) — these can't be "
            f"attributed to a customer for RFM/CLV/churn analysis."
        )

    combined["invoice_date"] = pd.to_datetime(combined["invoice_date"]).astype(str)
    combined["customer_id"] = combined["customer_id"].astype("Int64").astype(str)

    combined.to_sql("raw_transactions", engine, if_exists="replace", index=False)


def load_macro_data(engine, cpi_csv: Path, fx_csv: Path) -> None:
    """
    Load and merge CPI + FX CSVs (as downloaded from FRED) into macro_monthly.
    FRED CSVs typically have columns: DATE, <SERIES_ID>.

    Handles two real-world gotchas:
    1. The FX series is daily, not monthly — aggregated to a monthly mean
       BEFORE merging. Merging raw daily rows against monthly CPI rows on
       year_month causes a one-to-many fan-out that silently inflates every
       downstream table that joins on year_month (order counts, spend, etc).
    2. FRED downloads sometimes default to a narrower date range than you
       need (e.g. "last 10 years" instead of the full history), so the two
       series may not fully overlap. Gaps are forward/backward-filled
       (macro indicators move slowly month to month, so nearest-known-value
       is a reasonable approximation) rather than left as NaN, which would
       otherwise silently propagate into features and crash sklearn much
       later with a much more confusing error message.
    """
    cpi = pd.read_csv(cpi_csv)
    fx = pd.read_csv(fx_csv)

    cpi.columns = ["date", "cpi_index"]
    fx.columns = ["date", "gbp_usd_rate"]

    # FRED marks some missing daily observations as "." — coerce to NaN
    # rather than leaving the column as text (which breaks .mean() silently).
    cpi["cpi_index"] = pd.to_numeric(cpi["cpi_index"], errors="coerce")
    fx["gbp_usd_rate"] = pd.to_numeric(fx["gbp_usd_rate"], errors="coerce")

    cpi["year_month"] = pd.to_datetime(cpi["date"]).dt.to_period("M").astype(str)
    fx["year_month"] = pd.to_datetime(fx["date"]).dt.to_period("M").astype(str)

    cpi_monthly = cpi.groupby("year_month", as_index=False)["cpi_index"].mean()
    fx_monthly = fx.groupby("year_month", as_index=False)["gbp_usd_rate"].mean()

    macro = pd.merge(cpi_monthly, fx_monthly, on="year_month", how="outer").sort_values("year_month")

    missing_before = macro[["cpi_index", "gbp_usd_rate"]].isna().sum()
    macro[["cpi_index", "gbp_usd_rate"]] = macro[["cpi_index", "gbp_usd_rate"]].ffill().bfill()
    missing_after = macro[["cpi_index", "gbp_usd_rate"]].isna().sum()

    if missing_before.sum() > 0:
        print(
            f"NOTE: macro data had gaps before filling — cpi_index: "
            f"{missing_before['cpi_index']} months, gbp_usd_rate: "
            f"{missing_before['gbp_usd_rate']} months missing. Filled using "
            f"forward/backward fill."
        )
    if missing_after.sum() > 0:
        raise ValueError(
            f"macro_monthly still has {int(missing_after.sum())} missing values "
            f"after filling — the CPI and FX CSVs likely have ZERO overlapping "
            f"months. Check the date ranges in data/raw/uk_cpi.csv and "
            f"data/raw/gbp_usd.csv (re-download with a wider date range if needed)."
        )

    print(
        f"macro_monthly loaded: {macro['year_month'].min()} to "
        f"{macro['year_month'].max()} ({len(macro)} months, fully populated)"
    )
    macro.to_sql("macro_monthly", engine, if_exists="replace", index=False)


def query(engine, sql: str) -> pd.DataFrame:
    """Run a SQL query and return the result as a DataFrame."""
    return pd.read_sql(text(sql), engine)