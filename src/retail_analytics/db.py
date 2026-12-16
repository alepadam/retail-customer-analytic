"""
Build the SQLite database: raw tables, cancellation links, macro data, views.

Uses SQLite (zero setup). To switch to Postgres, only get_engine() and
run_sql_file() need to change — everything else uses SQLAlchemy and plain SQL.

Build order (build_database() runs all of it; 01_data_loading_sql.ipynb runs
it step by step):
    schema.sql -> load_online_retail -> build_cancellation_adjustments
    -> load_macro_data -> views.sql
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

from .config import load_config

RAW_COLUMNS = [
    "row_id", "invoice", "stock_code", "description", "quantity",
    "invoice_date", "price", "customer_id", "country",
]
SHEETS = ["Year 2009-2010", "Year 2010-2011"]


def get_engine(db_path: Path | None = None):
    """SQLAlchemy engine for the project database (config.yaml: paths.database)."""
    db_path = db_path or load_config().path("database")
    return create_engine(f"sqlite:///{db_path}")


def query(engine, sql: str) -> pd.DataFrame:
    """Run a SQL query and return the result as a DataFrame."""
    return pd.read_sql(text(sql), engine)


def run_sql_file(engine, sql_path: Path) -> None:
    """
    Execute every statement in a .sql file.

    Uses SQLite's executescript() rather than splitting on ";" — a naive split
    breaks on semicolons inside comments. SQLite-specific: with Postgres, use
    the driver's raw connection execute() instead.
    """
    raw_conn = engine.raw_connection()
    try:
        raw_conn.cursor().executescript(Path(sql_path).read_text(encoding="utf-8"))
        raw_conn.commit()
    finally:
        raw_conn.close()


def _replace_rows(engine, df: pd.DataFrame, table: str) -> None:
    """Replace the rows of a table created by schema.sql, keeping its column types.

    (to_sql(if_exists="replace") would drop the schema.sql table and recreate it
    with pandas' guessed types.)
    """
    with engine.begin() as conn:
        conn.execute(text(f"DELETE FROM {table}"))
    df.to_sql(table, engine, if_exists="append", index=False, chunksize=50_000)


# ---------------------------------------------------------------------------
# Transactions
# ---------------------------------------------------------------------------
def prepare_raw_transactions(combined: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Turn the concatenated workbook sheets into raw_transactions rows.

    1. Rows with no Customer ID (guest checkouts) are dropped BEFORE
       customer_id is cast to text. Casting first turns pandas' <NA> into the
       literal text "<NA>", which passes SQL's "IS NOT NULL" and merges every
       guest order into one bogus customer.
    2. Exact duplicate rows are dropped, keeping the first copy. The two sheets
       overlap (both contain 2010-12-01 to 2010-12-09) and the file has other
       exact repeats as well.
    3. Rows get a stable row_id (ordered by time), used to link cancellations.
    """
    df = combined.rename(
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

    n_before = len(df)
    df = df.dropna(subset=["customer_id"]).copy()
    n_no_id = n_before - len(df)

    df["invoice"] = df["invoice"].astype(str)
    df["stock_code"] = df["stock_code"].astype(str)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    df["customer_id"] = df["customer_id"].astype("Int64").astype(str)

    n_rows = len(df)
    df = df.drop_duplicates(subset=RAW_COLUMNS[1:]).copy()
    n_dupes = n_rows - len(df)

    df = df.sort_values(["invoice_date", "invoice"], kind="stable")
    df["row_id"] = range(1, len(df) + 1)

    if verbose:
        print(f"Dropped {n_no_id:,} rows ({n_no_id / n_before:.1%}) with no Customer ID "
              f"(guest checkouts — can't be attributed to a customer).")
        print(f"Dropped {n_dupes:,} exact duplicate rows ({n_dupes / max(n_rows, 1):.1%}) — includes "
              f"2010-12-01 to 2010-12-09, which appears in both sheets of the workbook.")
    return df[RAW_COLUMNS]


def load_online_retail(engine, xlsx_path: Path | None = None) -> None:
    """Load both sheets of the Online Retail II workbook into raw_transactions."""
    xlsx_path = xlsx_path or load_config().raw_file("online_retail")
    frames = [pd.read_excel(xlsx_path, sheet_name=sheet) for sheet in SHEETS]
    df = prepare_raw_transactions(pd.concat(frames, ignore_index=True))
    _replace_rows(engine, df, "raw_transactions")
    print(f"raw_transactions loaded: {len(df):,} rows")


# ---------------------------------------------------------------------------
# Cancellations
# ---------------------------------------------------------------------------
def match_cancellations(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Link each cancellation line (invoice starting with 'C') to the purchase it
    cancels. Returns (adjustments, summary):
      adjustments: row_id of a purchase line, cancelled_qty
      summary:     cancellation lines and value per match type

    Without this, an order placed and cancelled minutes later stays in the data
    as a huge real purchase (customer 12346: 74,215 units, £77k; customer
    16446: 80,995 units, £168k) and dominates RFM, CLV and targeting.

    Matching, oldest cancellation first, against purchases by the same
    customer of the same stock code at the same unit price, made on or before
    the cancellation, with enough quantity still uncancelled:
      pass 1 ("full line"):    a line with exactly the cancelled quantity (latest first)
      pass 2 ("partial line"): the latest line with at least that quantity
      pass 3 ("manual correction"): an 'M' (Manual) credit that reverses, within
          24 hours, a same-customer purchase line of exactly the same value
          (customer 15098: 60 x £649.50 keyed instead of 1, reversed 3 minutes
          later by a £38,970 manual credit)
    Anything else is "unmatched": mostly charges such as postage, or purchases
    made before the data starts.
    """
    raw = raw.copy()
    raw["invoice_date"] = pd.to_datetime(raw["invoice_date"])
    is_c = raw["invoice"].str.startswith("C")
    cancels = raw[is_c & (raw["quantity"] < 0)].sort_values(["invoice_date", "row_id"])
    all_purchases = raw[~is_c & (raw["quantity"] > 0) & (raw["price"] > 0)]

    key = ["customer_id", "stock_code", "price"]
    purchases = all_purchases.merge(cancels[key].drop_duplicates(), on=key)
    candidates = {
        k: list(zip(g["row_id"], g["invoice_date"], g["quantity"], strict=True))
        for k, g in purchases.sort_values("invoice_date", ascending=False).groupby(key, sort=False)
    }
    remaining = dict(zip(purchases["row_id"], purchases["quantity"], strict=True))
    cancelled: dict[int, int] = {}
    status: list[tuple[str, float]] = []
    unmatched = []

    for c in cancels.itertuples(index=False):
        need = -int(c.quantity)
        options = [
            rid for rid, dt, _ in candidates.get((c.customer_id, c.stock_code, c.price), [])
            if dt <= c.invoice_date and remaining[rid] >= need
        ]
        exact = [rid for rid in options if remaining[rid] == need]
        if exact:
            rid, kind = exact[0], "full line"
        elif options:
            rid, kind = options[0], "partial line"
        else:
            unmatched.append(c)
            continue
        remaining[rid] -= need
        cancelled[rid] = cancelled.get(rid, 0) + need
        status.append((kind, c.quantity * c.price))

    by_customer = dict(tuple(all_purchases.groupby("customer_id")))
    for c in unmatched:
        hit = None
        g = by_customer.get(c.customer_id)
        if c.stock_code == "M" and g is not None:
            value = round(-c.quantity * c.price, 2)
            window = g[(g["invoice_date"] <= c.invoice_date)
                       & (g["invoice_date"] >= c.invoice_date - pd.Timedelta(hours=24))]
            for p in window.sort_values("invoice_date", ascending=False).itertuples(index=False):
                untouched = remaining.get(p.row_id, p.quantity) == p.quantity
                if untouched and round(p.quantity * p.price, 2) == value:
                    hit = p
                    break
        if hit is None:
            status.append(("unmatched", c.quantity * c.price))
        else:
            remaining[hit.row_id] = 0
            cancelled[hit.row_id] = int(hit.quantity)
            status.append(("manual correction", c.quantity * c.price))

    adjustments = pd.DataFrame(
        {"row_id": list(cancelled.keys()), "cancelled_qty": list(cancelled.values())},
        dtype="int64",
    )
    summary = (
        pd.DataFrame(status, columns=["match", "value"])
        .groupby("match")
        .agg(cancellation_lines=("value", "size"), value=("value", "sum"))
        .reindex(["full line", "partial line", "manual correction", "unmatched"])
        .fillna(0)
        .astype({"cancellation_lines": int})
    )
    summary["value"] = summary["value"].round(2)
    return adjustments, summary


def build_cancellation_adjustments(engine) -> pd.DataFrame:
    """Match cancellations (see match_cancellations) and store the result."""
    raw = query(engine, "SELECT row_id, invoice, stock_code, quantity, price, invoice_date, "
                        "customer_id FROM raw_transactions")
    adjustments, summary = match_cancellations(raw)
    _replace_rows(engine, adjustments, "cancellation_adjustments")
    original = raw.set_index("row_id")["quantity"]
    n_full = int((adjustments["cancelled_qty"].values
                  == original.loc[adjustments["row_id"]].values).sum())
    print(f"cancellation_adjustments loaded: {len(adjustments):,} purchase lines reduced "
          f"({n_full:,} of them cancelled in full)")
    return summary


# ---------------------------------------------------------------------------
# Macro data
# ---------------------------------------------------------------------------
def prepare_macro(cpi: pd.DataFrame, fx: pd.DataFrame, needed_months: list[str],
                  names: tuple[str, str] = ("uk_cpi.csv", "gbp_usd.csv")) -> pd.DataFrame:
    """
    Merge FRED CPI (monthly) and GBP/USD (daily) into one row per month.

    - FX is averaged to a monthly mean BEFORE merging (a daily join fans out).
    - FRED's "." for a missing day is treated as missing.
    - Gaps of at most 2 months are forward-filled; nothing is filled backwards.
    - Raises ValueError if either series misses any month in needed_months.
      (A previous version back-filled, which gave every 2009-2011 month the
      same GBP/USD rate, 1.3731, taken from a 2021-2026 download.)
    """
    cpi = cpi.copy()
    fx = fx.copy()
    cpi.columns = ["date", "cpi_index"]
    fx.columns = ["date", "gbp_usd_rate"]
    for df, col in [(cpi, "cpi_index"), (fx, "gbp_usd_rate")]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df["year_month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)

    cpi_m = cpi.dropna().groupby("year_month", as_index=False)["cpi_index"].mean()
    fx_m = fx.dropna().groupby("year_month", as_index=False)["gbp_usd_rate"].mean()
    macro = pd.merge(cpi_m, fx_m, on="year_month", how="outer")
    months = pd.period_range(macro["year_month"].min(), macro["year_month"].max(), freq="M").astype(str)
    macro = macro.set_index("year_month").reindex(months).rename_axis("year_month").ffill(limit=2)

    covered = macro.reindex(needed_months)
    problems = []
    for col, name in zip(["cpi_index", "gbp_usd_rate"], names, strict=True):
        missing = covered.index[covered[col].isna()]
        if len(missing) > 0:
            problems.append(f"- {col} ({name}) has no data for {len(missing)} of the "
                            f"{len(needed_months)} transaction months ({missing[0]} to {missing[-1]}).")
    if problems:
        raise ValueError(
            f"Macro data does not cover the transaction period {needed_months[0]} to "
            f"{needed_months[-1]}:\n" + "\n".join(problems)
            + "\nRe-download the file(s) with a date range that includes this period "
              "(see data/raw/README.md)."
        )
    return macro.dropna(how="all").reset_index()


def load_macro_data(engine, cpi_csv: Path | None = None, fx_csv: Path | None = None) -> None:
    """Load CPI + FX into macro_monthly. Requires raw_transactions to be loaded first."""
    cfg = load_config()
    cpi_csv = Path(cpi_csv or cfg.raw_file("cpi"))
    fx_csv = Path(fx_csv or cfg.raw_file("fx"))
    rng = query(engine, "SELECT MIN(invoice_date) AS first, MAX(invoice_date) AS last FROM raw_transactions")
    if rng["first"].isna().iloc[0]:
        raise RuntimeError("raw_transactions is empty — run load_online_retail() first.")
    needed = list(pd.period_range(rng["first"].iloc[0], rng["last"].iloc[0], freq="M").astype(str))
    macro = prepare_macro(pd.read_csv(cpi_csv), pd.read_csv(fx_csv), needed, (cpi_csv.name, fx_csv.name))
    _replace_rows(engine, macro[["year_month", "cpi_index", "gbp_usd_rate"]], "macro_monthly")
    print(f"macro_monthly loaded: {macro['year_month'].min()} to {macro['year_month'].max()} "
          f"({len(macro)} months); every transaction month {needed[0]} to {needed[-1]} is covered.")


# ---------------------------------------------------------------------------
# Checks + one-call build
# ---------------------------------------------------------------------------
DATA_CHECKS = {
    "no exact duplicate rows": """
        SELECT COUNT(*) AS n FROM (
            SELECT 1 FROM raw_transactions
            GROUP BY invoice, stock_code, description, quantity, invoice_date, price, customer_id, country
            HAVING COUNT(*) > 1)""",
    "one RFM row per customer": "SELECT COUNT(*) - COUNT(DISTINCT customer_id) AS n FROM customer_rfm",
    "no non-positive clean lines": """
        SELECT COUNT(*) AS n FROM clean_transactions WHERE quantity <= 0 OR line_total <= 0""",
    "no non-product codes in clean data": """
        SELECT COUNT(*) AS n FROM clean_transactions
        WHERE stock_code IN (SELECT stock_code FROM excluded_stock_codes)""",
    "macro covers every transaction month": """
        SELECT COUNT(*) AS n FROM (SELECT DISTINCT year_month FROM clean_transactions) t
        LEFT JOIN macro_monthly m USING (year_month)
        WHERE m.cpi_index IS NULL OR m.gbp_usd_rate IS NULL""",
}


def run_data_checks(engine, raise_on_fail: bool = True) -> pd.DataFrame:
    """Run DATA_CHECKS (each query must return n = 0) and print PASS/FAIL."""
    rows = []
    for name, sql in DATA_CHECKS.items():
        n = int(query(engine, sql).iloc[0]["n"])
        rows.append({"check": name, "violations": n, "passed": n == 0})
        print(f"{'PASS' if n == 0 else 'FAIL'}  {name}" + ("" if n == 0 else f" ({n:,} rows)"))
    result = pd.DataFrame(rows)
    if raise_on_fail and not result["passed"].all():
        raise AssertionError("A data check failed — see above.")
    return result


def build_database(engine=None) -> None:
    """Rebuild the whole database from data/raw/ (same steps as notebook 01)."""
    cfg = load_config()
    engine = engine or get_engine()
    run_sql_file(engine, cfg.path("sql_dir") / "schema.sql")
    load_online_retail(engine)
    print(build_cancellation_adjustments(engine).to_string())
    load_macro_data(engine)
    run_sql_file(engine, cfg.path("sql_dir") / "views.sql")
    run_data_checks(engine)
