"""Small synthetic datasets so the tests run without the real (uncommitted) raw data."""
from __future__ import annotations

import pandas as pd
import pytest

from retail_analytics.config import PROJECT_ROOT
from retail_analytics.db import get_engine, prepare_raw_transactions, run_sql_file

SQL_DIR = PROJECT_ROOT / "sql"


def workbook_rows(rows):
    """Rows in the workbook's own column names."""
    cols = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture
def sample_workbook():
    return workbook_rows([
        # customer 1: normal purchases in two countries (UK more often)
        ["1001", "85123A", "HEART", 6, "2010-01-05 10:00", 2.55, 1.0, "United Kingdom"],
        ["1002", "85123A", "HEART", 6, "2010-02-05 10:00", 2.55, 1.0, "United Kingdom"],
        ["1003", "22423", "CAKESTAND", 2, "2010-03-05 10:00", 12.75, 1.0, "France"],
        # duplicate of 1001 (as in the workbook's overlapping sheets)
        ["1001", "85123A", "HEART", 6, "2010-01-05 10:00", 2.55, 1.0, "United Kingdom"],
        # postage line: excluded from spend
        ["1002", "POST", "POSTAGE", 1, "2010-02-05 10:00", 18.0, 1.0, "United Kingdom"],
        # customer 2: a huge order cancelled 15 minutes later, plus a real purchase
        ["2001", "23166", "JAR", 74215, "2010-01-18 10:01", 1.04, 2.0, "United Kingdom"],
        ["C2002", "23166", "JAR", -74215, "2010-01-18 10:16", 1.04, 2.0, "United Kingdom"],
        ["2003", "22111", "BOTTLE", 4, "2010-02-01 09:00", 4.25, 2.0, "United Kingdom"],
        # customer 3: partial cancellation (10 bought, 4 cancelled)
        ["3001", "21212", "CASES", 10, "2010-01-10 12:00", 0.55, 3.0, "Germany"],
        ["C3002", "21212", "CASES", -4, "2010-01-12 12:00", 0.55, 3.0, "Germany"],
        # customer 4: mis-keyed line reversed by a manual credit of exactly its value
        ["4001", "22502", "BASKET", 60, "2010-06-10 15:28", 649.50, 4.0, "United Kingdom"],
        ["C4002", "M", "Manual", -1, "2010-06-10 15:31", 38970.00, 4.0, "United Kingdom"],
        ["4003", "22502", "BASKET", 1, "2010-06-10 15:33", 649.50, 4.0, "United Kingdom"],
        # cancellation of something bought before the data starts: unmatched
        ["C5001", "22333", "OLD", -3, "2010-01-02 09:00", 1.00, 5.0, "United Kingdom"],
        # guest checkout: dropped
        ["6001", "85123A", "HEART", 1, "2010-01-06 10:00", 2.55, None, "United Kingdom"],
    ])


@pytest.fixture
def engine(tmp_path, sample_workbook):
    from retail_analytics.db import _replace_rows, build_cancellation_adjustments

    eng = get_engine(tmp_path / "test.db")
    run_sql_file(eng, SQL_DIR / "schema.sql")
    _replace_rows(eng, prepare_raw_transactions(sample_workbook, verbose=False), "raw_transactions")
    build_cancellation_adjustments(eng)
    months = pd.period_range("2009-01", "2010-12", freq="M").astype(str)
    macro = pd.DataFrame({"year_month": months, "cpi_index": range(len(months)), "gbp_usd_rate": 1.5})
    _replace_rows(eng, macro, "macro_monthly")
    run_sql_file(eng, SQL_DIR / "views.sql")
    return eng
